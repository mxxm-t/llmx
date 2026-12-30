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
#include <memory>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <exception>
#include <limits>
#include <vector>
#include <atomic>

#include "backends/backend.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/op_checks.hpp"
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

#include "backends/cpu/storage.hpp"

namespace backend {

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
                const std::string id = gpu_plan::rule_name((size_t)op, i);
                if (!generic_) p.live.push_back(id);
                if (size_t& n = rows_->took[(size_t)op][i]) p.took[id] = n, n = 0;
                if (size_t& n = rows_->launches[(size_t)op][i]) p.launches[id + " " + kernel_name(row_at(op, i)->need_kernels[0])] = n, n = 0;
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

    void run_prefill(const std::function<void()>& work) override;

    // Run fn(0..threads_-1), each part once, on the caller and whichever workers come before the parts run out, so a worker still waiting for a CPU holds nothing up.
    // One thread may run several parts in a row, so no part may wait for another one (docs/src/backends-cpu.md).
    template <class F>
    void run_parallel(F&& fn);

    // Run fn(0..threads_-1) with fn(w) on worker w's own thread, for what belongs to a thread, such as its CPUs; worker 0 is the calling thread.
    // The first dispatch at a count starts the pool (a failed start fails this dispatch before any participant runs, and the next tries again), and it blocks until every participant has returned, so the job is referenced, not copied.
    template <class F>
    void run_on_workers(F&& fn);

    // Run fn, a loop over shared tasks that ignores its participant index, on the caller and whichever workers enter before the caller's own loop ends.
    // The dispatch waits for entrants only, so a worker still in the run queue never stalls it; the gate word holds the epoch, an open bit and the entrant count.
    template <class F>
    void run_entrants(F&& fn);

    void embed(Slice dst_s, WeightView weight, size_t nin,
               size_t nrows, const uint32_t* ids, size_t count) override;

    // Rows `ids` of a table into host floats, a zero row for an id of nrows or more.
    void embed_rows(float* dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count);

    void embed_ids(Slice dst_s, WeightView weight, size_t nin, size_t nrows, CSlice ids_s, size_t count) override;

    void argmax_rows(Slice ids_s, CSlice logits_s, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override;
    void argmax_part(Slice cands_s, CSlice logits_s, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override;
    void argmax_pick(Slice ids_s, CSlice cands_s, size_t rows, size_t slots, size_t n, CSlice after = {}) override;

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
                    size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    BufferPtr add_scratch_;
    size_t add_scratch_bytes_ = 0;

    // With row runs a generated token (extent 1) takes the decode dots and a prompt's rows the batched path, so a row computes the same however it is batched, as on a device (backend.hpp RowRuns); without them a one-column call is decode.
    void matmul(WeightView weight, CSlice X_s, Slice Y_s,
                size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;

    // Calls `each(first, count, decode)` over stretches of rows that take the same path.
    template <typename Fn>
    static void each_run(size_t nbatch, RowRuns runs, const Fn& each);

    // Decode columns of X against a quantized matrix through the 16-bit dots: every column quantized once, the rows of all of them split over the pool.
    void matvec_q8x(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols);

    static constexpr size_t kPromptDotsFrom = 4096;   // the narrowest K-quant row a prompt meets through the prompt dots (matmul_raw)

    // A prompt's columns of X against a quantized matrix through the prompt dots (q8_dots.hpp dot_block): every column quantized once, 16-row stretches handed to workers as they free up, so a row's weights are unpacked once for all columns.
    void matmul_q8_prompt(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols);

    // The matmul on host addresses, which an expert's matrix inside a stacked tensor needs; `decode` picks the decode dots, and otherwise a type with quantized dots takes the prompt dots and the rest the batched float path.
    void matmul_raw(uint32_t type, const uint8_t* data, const float* X, float* Y,
                    size_t nin, size_t nout, size_t nbatch, bool decode, Dtype dtype, const float* scales = nullptr, unsigned shift = 0);

    // Rows o0..o1 of a matrix in float against columns x(b), written at y(b) + o: rows dequantized DOT_ROWS at a time into worker w's buffer, then each column's dots, so every column gets the same sums however many share the call.
    template <class XF, class YF>
    void float_rows(int w, uint32_t type, const quant::QuantType* qt, const uint8_t* data, size_t rowbytes, size_t nin, size_t o0, size_t o1,
                    const float* scales, size_t ncols, const XF& x, const YF& y);

    // A row's weights widened to f32, MXFP4 and Q5_1 eight values per instruction with the scalar decoder's operations in its order, so every value keeps its bits.
    static void dequantize_row(uint32_t type, const quant::QuantType* qt, const uint8_t* src, float* dst, size_t nblocks);

    void matmul_group(std::initializer_list<Projection> projections,
                      CSlice X_s, size_t nin, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;

    // The row of an op's table that takes a call, counted as taken, or the family under the generic switch or where no row holds the call.
    template <size_t N>
    gpu_plan::Choice take(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) {
        const gpu_plan::Choice ch = gpu_plan::plan(rows, generic_ ? 0 : ~0ull, c);
        if (ch.rule != 0xff) ++rows_->took[(size_t)op][ch.rule];
        return ch;
    }
    // Counts a run of the kernel of the row that took a call, where it ran.
    void ran(gpu_plan::Op op, const gpu_plan::Choice& ch) {
        const uint16_t k = row_at(op, ch.rule)->need_kernels[0];
        ++rows_->launches[(size_t)op][ch.rule], ++launched_[k - 1];
    }
    bool generic_ = false;   // --kernels generic: no row is live
    // Each row's calls and launches since take_kernel_paths last read them, on the heap, so a backend on a stack stays small.
    struct RowCounts {
        size_t took[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {}, launches[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {};
    };
    const std::unique_ptr<RowCounts> rows_ = std::make_unique<RowCounts>();
    size_t launched_[kCpuKernels] = {};

    // Rows fused per activation load: the width dot_f32_x4 handles.
    static constexpr int DOT_ROWS = 4;
    // Values a four-row dot's lane chains run before they restart, their partials added to per-lane totals: one chain over a whole row of 20480 loses about five times what segments of 512 do (docs/src/backends-cpu.md).
    static constexpr size_t DOT_SEGMENT = 512;

    // A segment's accumulator added to its eight lane totals at t.
    static void add_lane(float* t, __m256 acc) { _mm256_store_ps(t, _mm256_add_ps(_mm256_load_ps(t), acc)); }
    // The last segment's accumulator added to its lane totals at t in a register and its eight lanes added in order through shuffles, so no accumulator is stored and read back.
    // Then the tail from i in explicit FMAs, so a column rounds alike in every four-row dot whatever the compiler contracts.
    static float total_then_tail(const float* t, __m256 acc, const float* row, const float* x, size_t i, size_t n);

    // Four rows against three columns reuse seven loads across twelve FMAs, with twelve accumulators and three activation registers.
    static void dot_f32_x4x3(const float* r, size_t stride,
                             const float* xa, const float* xb, const float* xc,
                             size_t n, float* outa, float* outb, float* outc);

    // Four rows against two columns reuse six loads across eight FMAs, with eight accumulators and two activation registers.
    static void dot_f32_x4x2(const float* r, size_t stride,
                             const float* xa, const float* xb, size_t n,
                             float* outa, float* outb);

    // Reuse one activation load across four weight rows, reducing loads per four FMAs from eight to five.
    static void dot_f32_x4(const float* r, size_t stride, const float* x,
                           size_t n, float* out);

    // Four independent accumulators hide FMA latency; changing the reduction order changes rounding.
    template<uint32_t Type>
    static float dot_float(const uint8_t* a, const float* b, size_t n);

    static float dot_f32(const float* a, const float* b, size_t n) {
        return dot_float<quant::GGML_TYPE_F32>((const uint8_t*)a, b, n);
    }

    // CPU-only: a host callback across host threads has no device analogue, so this is not on the Backend interface.
    // The batched ops above are how the model gets parallelism; this stays public for the backend's own tests.
    void parallel_for(int n, const std::function<void(int)>& fn);

    KVLayout kv_layout() const override { return {KV_BLOCK_TOKENS}; }

    std::unique_ptr<BlockKVStorage> kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim,
                                        size_t max_tokens, KVType k_type = KVType::f32,
                                        KVType v_type = KVType::f32,
                                        const std::vector<size_t>& auxiliary_widths = {}, const std::vector<AuxiliaryPool>& auxiliary_pools = {},
                                        const std::vector<KVShape>& layer_shapes = {}) override;

    // A row of floats into a cache side of either type; f16 rounds to nearest, eight at a time through F16C.
    void kv_store(uint8_t* dst, KVType type, const float* src, size_t n) const;
    // Replaces w[t - begin] by exp(w[t - begin] - top) over [begin, end) and returns their sum, each KV_BLOCK_TOKENS block of absolute positions summed from zero first (docs/PRECISION.md, Attention value sums).
    static float block_exp_sum(float* w, size_t begin, size_t end, float top);
    // dot(q, k) over an f16 key row.
    float dot_f32_f16(const float* q, const uint16_t* k, size_t n) const;

    void kv_write(size_t layer, const KVView* views, size_t n_views,
                  CSlice k_s, CSlice v_s, CSlice auxiliary = {}) override;

    // The terms of call row `row`, head h added to its scaled scores over [begin, end), the last at distance 0, and max_score taken again over them; the sink's exp(sink - max_score) for the denominator, or 0.
    float add_terms(const AttentionTerms& terms, float* scores, size_t row, size_t h, size_t heads, size_t begin, size_t end, float& max_score);

    void check_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, size_t heads);

    // Blocks are walked in table order and every reduction keeps token order: one global softmax over the scores and per-lane value accumulation across block edges, so the arithmetic is that of a contiguous history.
    // Views are independent, so batching preserves each sequence's arithmetic; terms, where given, add their bias to the scores and their sink to the denominator before the sums.
    void attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
                   Slice out_s, int n_head, int n_head_kv, int head_dim, const AttentionTerms* terms = nullptr) override;

    // Attend over the selected original KV rows, retaining the usual GQA mapping and cache storage types.
    void sparse_attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
                          CSlice ids_s, size_t id_stride, Slice out_s,
                          int n_head, int n_head_kv, int head_dim, size_t groups, size_t block_size, size_t /*dense*/ = 0) override;

    // Select whole compressed groups by the positive indexer score, then keep the visible partial tail in causal order.
    // The complete groups `view`'s rows complete, pooled into their rows of the auxiliary blocks (BlockKVStorage::auxiliary_pool), each turning at the positions `pos` gives where given (GroupPositions).
    void pool_view(CpuKVStorage& storage, size_t layer, const KVView& view, const IndexArgs& args, const float* gamma, const float* cosine, const float* sine,
                   const uint32_t* pos = nullptr, RopeStreams streams = {});

    // Each view's offset into a call's group positions: the groups its rows complete, of the views before it.
    static std::vector<size_t> group_offsets(const KVView* views, size_t n_views, size_t compression, const GroupPositions& at);

    void pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s,
                 const GroupPositions& positions = {}) override;

    void select_kv(CSlice Q_s, size_t layer, const KVView* views, size_t n_views, Slice ids_s,
                   const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s, const GroupPositions& positions = {}) override;

    // The dot of n floats in Accs accumulators of 8 lanes, 8 * Accs values a step and the last whole vectors one to each in turn, added in a pairwise tree, then across lanes and the tail in order.
    // One accumulator is the RMSNorm's order; 8 keep 20480 squares within about the error of an F32 tree sum (docs/src/backends-cpu.md).
    template <size_t Accs>
    static float dot_raw(const float* a, const float* b, size_t n);

    // The sum of squares, then a vectorized weighted scale.
    template <size_t Accs = 1>
    void rms_norm_raw(float* dst, const float* src, const float* w, size_t n, float eps);

    void rope_raw(float* x, const float* cos, const float* sin, int half) const;

    void rms_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s,
                       size_t rows, size_t n, size_t stride, float eps, RowRuns = {}) override;

    void norm_rope_partial(Slice dst_s, CSlice src_s, size_t rows, size_t src_stride, size_t src_head_stride,
                           size_t heads, size_t head_dim, size_t rope_dim, CSlice w_s, float eps,
                           CSlice cos_s, CSlice sin_s, const uint32_t* pos, const RopeForm& form, RopeStreams streams = {}) override;

    // The rotation of a rope form other than the plain one, pair by pair with rope_raw's multiply-adds, minus each angle's sine when inverse.
    static void rope_form_raw(float* x, const float* cos, const float* sin, size_t half, const RopeForm& form);

    // The widest rope half whose angles a row gathers, a 256-wide head rotated whole.
    static constexpr size_t kRopeHalfMax = 128;

    // RMS norm over each head's head_dim floats, then RoPE on its first 2 * half, from src's heads at src_head_stride into dst's at head_dim; in place when dst is src with contiguous heads.
    void norm_rope_raw(float* dst, size_t dst_stride, const float* src, size_t src_stride, size_t src_head_stride,
                       size_t rows, size_t heads, size_t head_dim, size_t half, const float* w, float eps,
                       const float* cos, const float* sin, const uint32_t* pos);

    void gather_rows(Slice dst_s, CSlice src_s, size_t width,
                     const uint32_t* rows, size_t count) override;

    void layer_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s, CSlice b_s, size_t rows, size_t n, size_t stride, float eps) override;

    void gelu(Slice dst_s, CSlice src_s, size_t n, GeluForm form) override;

    void add_bias(Slice dst_s, CSlice bias_s, size_t rows, size_t width, CSlice scale_s = {}) override;

    void column_softplus(Slice dst_s, CSlice src_s, size_t rows, size_t width, bool join) override;

    void mix_rows(Slice dst_s, CSlice table_s, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows,
                  size_t taps) override;

    void silu_mul(Slice dst_s, CSlice gate_s, CSlice up_s, size_t n, Glu glu, RowRuns = {}) override;

    void softcap(Slice x_s, size_t n, float cap) override;

    void clamped_relu_sq(Slice dst_s, CSlice src_s, size_t n, float cap) override;

    // The transcendental steps of the elementwise ops, each computed here only, with std::exp per element, since a vectorized approximation would shift the logits (docs/src/backends-cpu.md).
    static float silu_of(float x) { return x / (1.0f + std::exp(-x)); }
    // x under a sigmoid gate, a NaN x passing through as it is: the sigmoid of a NaN gate flips its sign, and which NaN a product of two keeps is the compiler's operand order.
    static float sigmoid_gate(float x, float g) { return std::isnan(x) ? x : x * sigmoid_of(g); }
    // GELU in double, rounded once: x times the normal CDF through erf, or its tanh approximation.
    static float gelu_of(float x, GeluForm form);
    // log(1 + exp(x)), taken as x above 20, the one softplus of the ops; the log is taken in double and rounded once, since not every C library rounds the float log1p correctly.
    static float softplus_of(float x) { return x > 20.0f ? x : (float)std::log1p((double)std::exp(x)); }
    // The linear attention's decay factor exp(g), 0 below 2^-126 as on every backend, so the factor does not depend on the host's denormal handling, though a state it scales below the normal range does (docs/QWEN35.md, Linear attention).
    static float decay_of(float g);

    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) override;
    void norm_one(Slice dst_s, CSlice src_s, CSlice w_s, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs, const NormSource& from,
                  const NormProduct& into);

    void silu_scaled(Slice dst_s, CSlice src_s, size_t rows, size_t width, float scale, RowRuns runs = {}) override;

    void mix_streams(Slice dst_s, CSlice src_s, CSlice gate_s, size_t rows, size_t streams, size_t dim,
                     RowRuns runs = {}) override;

    void inject_streams(Slice dst_s, CSlice block_s, CSlice gate_s, size_t rows, size_t streams, size_t dim) override;

    void hc_coeffs(Slice pre_s, Slice post_s, Slice comb_s, CSlice mixes_s, CSlice stream_s, CSlice scale_s, CSlice base_s,
                   size_t rows, size_t hc, size_t dim, float norm_eps, float eps, size_t iters) override;

    void hc_collapse_norm(Slice dst_s, CSlice stream_s, CSlice pre_s, CSlice w_s, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights = HcWeights::per_row) override;

    void hc_expand(Slice dst_s, CSlice f_s, CSlice stream_s, CSlice post_s, CSlice comb_s, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest, HcWeights weights = HcWeights::per_row) override;

    // U32 values held in a float slice, as the id ops read them.
    static uint32_t u32_at(const float* p, size_t i) {
        uint32_t v;
        std::memcpy(&v, p + i, sizeof v);
        return v;
    }
    static void put_u32(float* p, size_t i, uint32_t v) { std::memcpy(p + i, &v, sizeof v); }
    // The total order of the selections (docs/DEEPSEEK4.md, section 4.2): higher score first, then lower index.
    static bool ranks_above(float a, size_t ia, float b, size_t ib) { return a > b || (a == b && ia < ib); }
    static void refuse_nan(const float* p, size_t n, const char* what);
    // The k best of n scores in the selections' order, kept in a heap of k so a row of any length needs O(k) workspace, returned by ascending index.
    static void best_k(std::vector<std::pair<float, uint32_t>>& heap, const float* s, size_t n, size_t k);

    void model_format_qdq(Slice x_s, size_t count, ModelFormat format) override;

    void model_format_pack(Slice out_s, size_t stride, CSlice x_s, size_t rows, size_t dim, ModelFormat format) override;

    // A stored row's dim values as F32: the row itself where it holds F32, else its packed blocks decoded into `to`, each value the one multiply model_format_qdq gives.
    static const float* stored_row(const float* row, size_t dim, ModelFormat format, float* to);

    // Each row's view and position in a call over views' rows (sparse_attention_sink, indexer_scores), the views checked as readers of `layer`'s pooled rows of at least `dim` floats.
    struct PooledRows {
        std::vector<const KVView*> view;
        std::vector<size_t> position;
    };
    PooledRows pooled_rows(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op);

    void sparse_attention_sink(Slice out_s, CSlice q_s, CSlice kv_s, CSlice ids_s, CSlice sink_s, size_t rows, size_t heads, size_t dim,
                               size_t kv_rows, size_t k, float scale, size_t layer, const KVView* views, size_t n_views, CSlice entry_ids_s,
                               size_t entry_k, ModelFormat kv_format, ModelFormat entry_format, const SinkTerms& terms = {}) override;

    void unit_rows(Slice dst_s, Slice norms_s, CSlice src_s, size_t rows, size_t n, float gain, float eps, RowScale mode) override;

    void sigmoid_gate_rows(Slice msg_s, CSlice q_s, CSlice s_s, CSlice v_s, CSlice bias_s, CSlice scale_s, size_t rows, size_t width, const uint32_t* q_rows,
                       const uint32_t* from) override;

    void matmul_at_ids(Slice out_s, CSlice x_s, CSlice w_s, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids_s, size_t groups, size_t k,
                       size_t per, CSlice add_s, size_t add_stride) override;

    void tap_weighted_rows(Slice dst_s, CSlice src_s, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base_s, CSlice coeff_s, size_t coeff_stride,
                           size_t group, bool accumulate) override;

    void chain_pick(Slice next_s, CSlice score_s, CSlice cand_s, size_t seqs, size_t steps, size_t k) override;

    void topk_rows(Slice ids_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t k, uint32_t offset) override;

    void candidate_blocks(Slice blocks_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t block_size, size_t k) override;

    void compress_pool(Slice out_s, CSlice kv_s, CSlice score_s, CSlice w_s, size_t groups, size_t ratio, size_t dim, float eps) override;

    void indexer_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, CSlice w_s, float w_scale, size_t heads, size_t dim,
                        ModelFormat key_format, size_t n, CSlice blocks_s, size_t block_k, size_t block_size, IndexForm form = IndexForm::weighted_relu) override;

    // IndexForm::raw_blocks, a task a row and block: each key row is read once for every head, and a NaN dot makes its block's score NaN, as candidate_blocks then refuses.
    void raw_index_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size);

    void pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows_s) override;

    void signed_sqrt_gate(Slice dst_s, CSlice key_s, CSlice query_s, CSlice value_s,
                          size_t rows, size_t groups, size_t dim, RowRuns runs = {}, ZeroSign zero = ZeroSign::none) override;

    void gated_rms_norm(Slice dst_s, CSlice x_s, CSlice z_s, CSlice w_s, size_t rows, size_t heads, size_t dim, float eps,
                        RowRuns = {}, NormGate gate = NormGate::silu) override;

    void sigmoid_mul(Slice dst_s, CSlice x_s, CSlice gate_s, size_t rows, size_t heads, size_t dim,
                     size_t gate_stride, size_t gate_head_stride, RowRuns = {}) override;

    void tanh_gate_add(Slice dst_s, CSlice x_s, CSlice y_s, CSlice gate_s, size_t rows, size_t heads, size_t dim, size_t gate_stride) override;

    // Norms and dots in double; each product rounds to float in the reference's order, scale, then the clip, then the row's scale.
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns = {}) override;
    void clip_rows(const ClipRows& item, size_t rows);

    // Each mix in turn, per row: each item's inverse RMS, then per query the softmax over the items' scaled dots and the weighted sum of the normed items, in double.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns = {}) override;
    void mix_queries(Slice out_s, CSlice src_s, CSlice q_s, size_t rows, size_t n, size_t nq, size_t dim, size_t stride, float eps);

    void gate_mix(Slice out_s, CSlice h_s, CSlice m_s, CSlice f_s, CSlice g_s, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form,
                  RowRuns runs, CSlice norm, float eps) override;

    void copy_rows(Slice dst_s, size_t dst_stride, CSlice src_s, size_t src_stride, size_t rows, size_t width, bool add) override;

    // One task per view and block of channels: a ring carried to dst, the (taps - 1) * dilation history rows loaded into a local window before any write, then the rows in order, so out may be x.
    // A tap's product order is the oldest tap first and an fma toward the current one, zero samples included.
    void conv_one(Slice out_s, CSlice x_s, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) override;

    // One task per row and key-value head: its query heads' bias rows built from the table (R axpys), scores, a two-pass softmax with the sink, then the values; new rows are stored once every task is done.
    void attention_rel_sink(Slice out_s, Slice q_s, CSlice k_s, CSlice v_s, Slice rel_s, CSlice table_s, CSlice sink_s, size_t heads, size_t kv_heads, size_t D,
                            size_t R, size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views,
                            size_t ring_offset, size_t ring_rows, RowRuns = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override;

    // One invocation per (view, channel): the channel's carried rows, then its rows in order through a window of the last kConvTaps - 1 raw values, which it leaves in slot dst.
    void causal_conv_silu(Slice out_s, CSlice x_s, CSlice w_s, size_t layer, const StateView* views, size_t n_views) override;

    // One step and no floor run delta_rows<false>, compiled as the plain rule of qwen35 with no steps loop or clamp; the rest run delta_rows<true>.
    void gated_delta_rule(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                          size_t layer, const StateView* views, size_t n_views,
                          float decay_floor = -std::numeric_limits<float>::infinity()) override;

    // A prologue over the rows (the normed q and k of every K head, each V head's betas and decay), then one task per (view, V head), each on one thread, so no thread count or grouping of rows changes a bit.
    template <bool kProduct>
    void delta_rows(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                    size_t layer, const StateView* views, size_t n_views, size_t rows, float decay_floor);

    // The per-token recurrence of one (sequence, V head) over n rows, on the state S laid out [K row][V column] and updated in place: decay first, m from the decayed state, the rank-1 write, then the read.
    // Each V column's arithmetic is its own and every multiply-add an explicit FMA, so columns run 32, 8 or 1 at a time with the same bits, and the sums over K run in row order.
    template <bool kProduct>
    static void delta_rule_head(float* S, size_t Dk, size_t Dv, size_t n, const float* qn, const float* kn, size_t normed_stride,
                                const float* v, size_t v_stride, const float* betas, const float* decays, size_t gate_stride,
                                float* out, size_t out_stride, size_t product_steps, size_t k_step, size_t v_step, size_t beta_step);

    void add(Slice dst_s, CSlice src_s, size_t n) override;

    void route_experts(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule,
                       Slice ids_s, Slice weights_s) override;

    // route_experts' biased rules: the score, the pick by score + bias, then times scale the weight s / (sum + 1e-20) for sqrt_softplus (model.py:811-829 at e5decd76) and s / sum for sigmoid (docs/MINIMAX.md).
    void route_biased(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids_s, Slice weights_s);

    void matmul_experts(std::initializer_list<Projection> projections, CSlice X_s, size_t nin,
                        size_t nrows, const Routing& routing, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;

    // The slots' products land in scratch; each row's weighted sum is then formed in slot order and added, the order the interface fixes.
    void matmul_experts_add(WeightView weight, CSlice X_s, Slice Y_s, size_t nin, size_t nout,
                            size_t nrows, const Routing& routing, RowRuns runs = {}, Dtype dtype = Dtype::f16, const Buffer* from = nullptr) override;

    // A step of generated rows alone in three pool dispatches instead of six, keeping the base bits (docs/src/backends-cpu.md, moe_step).
    // A dense product whose op has no row dot runs that op itself, in its place in the order.
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;

private:
    // One expert stack's storage: `count` matrices of `rows` rows of `nin` values, matrix e in place or where read_experts read it.
    struct Mat {
        uint32_t type = 0;
        const uint8_t* data = nullptr;
        size_t row_bytes = 0, stride = 0;
        size_t bytes = 0;   // a matrix's bytes read from the file: its window where it has one
        const format::FileReader* file = nullptr;   // the stack's file, read from at file_at, for a buffer adopted with it
        uint64_t file_at = 0;
        std::vector<const uint8_t*> read{};         // each read expert's matrix, empty when the call reads in place
        const uint8_t* matrix(size_t e) const { return read.empty() ? data + e * stride : read[e]; }
    };
    // Rows o0 to o1 of matrix e of `w` against activation row c, in xq's decode dots or row_dot over float x of `width` values, into out[o0..o1).
    void products(bool quantized, const Mat& w, size_t e, size_t o0, size_t o1, const q8::Activations& xq, const float* x, size_t width, size_t c, const float* sc, float* out);
    // `count` matrices of `rows` rows, or the window of `rows` rows from `first` in matrices of `pitch` rows.
    static Mat mat(const WeightView& w, size_t nin, size_t rows, size_t count, size_t first = 0, size_t pitch = 0);

    // A window of `rows` rows from `first` must lie inside a matrix of `pitch` rows, and an F8_E4M3 grid, laid out by whole matrices, takes none.
    static void check_window(size_t first, size_t rows, size_t pitch, bool fp8);

    // The bytes a call reads into staging at most; a worker reads ExpertSlots::kPiece at a time.
    static constexpr size_t kExpertsRead = size_t(1) << 30;
    // Each stack read from its file gets the experts `used` marks read at their offsets into its own staging, in pieces over the pool: a few large reads where its mapping would fault a page at a time.
    // A call whose picked matrices pass kExpertsRead, such as a long prompt's every expert, reads them in place instead (docs/src/backends-cpu.md, Experts read from their files).
    void read_experts(std::initializer_list<Mat*> stacks, const std::vector<char>& used);

    // Whether moe_step takes the three dispatches: f16 steps of generated tokens' rows alone whose routed products have a row dot (decode_dot), every type but F8_E4M3.
    bool decode_step(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const;

    // A GLU's limits: a clamp of 0 or more, or the softcap form's two positive caps.
    static void check_glu(const Glu& glu);

    // The GLU of one element, the clamps in the reference's order (model.py:847-850 at e5decd76), a NaN passing through both; quick_gelu in docs/MINIMAX.md's order; silu_mul and moe_step take it.
    // The softcap form in HF's order, each cap tanh(x / cap) * cap (Inkling2LoopSoftcappedSwiGLU).
    static float swiglu(float g, float u, const Glu& glu);

    // fn(0..n-1) over the pool, each task taken by the next free participant.
    template <typename Fn>
    void tasks(size_t n, const Fn& fn);

    // Validate the companion span and shape before any output is written; an F8_E4M3 grid's count against its matrices is checked where nin and nout are known (fp8_scales).
    static const float* weight_scales(WeightView weight, size_t experts = 1);

    // An F8_E4M3 weight's grid, checked to hold one scale per 128 inputs of every 2^shift rows of `experts` matrices of `nout` rows of `nin` inputs.
    static const float* fp8_scales(WeightView weight, size_t nin, size_t nout, size_t experts = 1);

    // An F8_E4M3 row's codes widened exactly to F32 through the one decoder (quant::Registry's, e4m3_value), eight lanes a gather from its table.
    static void fp8_widen(const uint8_t* codes, float* out, size_t n);

    // An F8_E4M3 product's activations: rounded once to binary16 under f16, the 16-bit inputs whose products with the exact codes are summed in F32; bf16 arrives rounded already (dtype_input).
    const float* fp8_input(const float* x, size_t n, Dtype dtype);
    std::vector<float> fp8_x_;

    // One widened F8_E4M3 row's 128-input partial against `x`, in the arithmetic of the four-row dots' columns (one accumulator a lane, the lanes summed in order), so a row rounds alike alone and among others.
    static float fp8_partial(const float* w, const float* x);

    // One widened F8_E4M3 row `w` against `x`: each 128-input partial times its grid scale `g[b]`, accumulated in input order by explicit FMAs, as fp8_rows does.
    static float fp8_dot(const float* w, const float* x, size_t nin, const float* g);

    // Rows o0..o1 of an F8_E4M3 matrix against columns x(c), written at y(c) + o: four rows widened at a time into worker w's buffer, then each block's partials.
    // The four-row dots take three, two or one columns at once, and every column gets fp8_dot's bits.
    template <class XF, class YF>
    void fp8_rows(int w, const uint8_t* data, size_t nin, size_t o0, size_t o1, const float* grid, unsigned shift, size_t ncols, const XF& x, const YF& y);

    // The words of the CPU's refusals (backends/op_checks.hpp).
    static constexpr op_checks::Refusals kRefusals{"backend: ", "backend: ", false, "argmax over more ids than 32 bits hold", "row mix without its taps", "a row mix reads a row past its table"};

    static void validate_float_slice(CSlice slice, size_t count);

    static bool same_slice(CSlice a, size_t a_count, CSlice b, size_t b_count) {
        return a.buffer == b.buffer && a.offset == b.offset && a_count == b_count;
    }

    const float* dtype_input(CSlice input, size_t n, Dtype dtype);
    std::vector<float> dtype_x_;

    // A routing's entries by expert: entry order within each expert, experts in id order.
    struct Grouping {
        std::vector<uint32_t> order;
        std::vector<size_t> start;   // n_expert + 1 offsets into order
    };
    Grouping group_by_expert(const Routing& routing, size_t entries) const;

    static bool is_kquant(uint32_t type) {
        return type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K || type == quant::GGML_TYPE_Q6_K;
    }


    // Whether a type's rows meet quantized activations: the decode dots for a generated token's rows, the prompt dots for a prompt's.
    bool quantized_dots(uint32_t type, size_t nin, Dtype dtype) const { return dtype == Dtype::f16 && q8::has_dot(type) && nin % 32 == 0; }

    // How a generated token's row of a type meets its activations: the decode dots, row_dot, or neither, when only the product's own op computes it.
    // A routed entry (expert_products) has row_dot for every type but F8_E4M3; a dense row (matmul_raw) for float storage, Q8_0, IQ4 and the K-quants, the rest taking float_rows.
    enum class RowDot : uint8_t { q8, row, none };
    RowDot decode_dot(uint32_t type, size_t nin, Dtype dtype, bool routed) const;

    // The quantized activations for a type, the rows split across the pool when there are enough of them.
    void prepare_x() { prepare_q8(xq8_); }
    void prepare_q8(q8::Activations& a);

    // Whether each token row of a call is a generated token's, from its runs as matmul reads them.
    static std::vector<char> decode_rows(size_t nrows, RowRuns runs);

    // out[e*nout ..] = expert id(e)'s matrix times X row e / per, X having xrows rows and entry e belonging to token row e / k.
    // Decode entries share one pool dispatch and prompt entries share unpacked expert rows (one float matmul per expert without prompt dots), and each entry keeps its arithmetic regardless of the entries routed beside it.
    void expert_products(WeightView weight, size_t n_expert, const float* X, size_t xrows, size_t per, size_t k,
                         float* out, size_t nin, size_t nout, const Grouping& g, const std::vector<char>& decode, Dtype dtype, size_t window = 0, size_t pitch = 0);

    // One weight row against one activation row in float: a dense decode row of float storage, Q8_0, IQ4 or a K-quant, and a routed decode entry of any type, each through its fused dot where it has one.
    // Types without one, routed Q4_0 and Q4_1 decode among them, take the dequantized dot in double, where their dense decode keeps the batched float path.
    float row_dot(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales = nullptr);

    // Whether row_dot widens a row of this type to f32 and sums it in double (dot_row_dequant) rather than taking a dot of its own.
    static bool widened(uint32_t type, const float* scales);

    // row_dot of nr rows `rowbytes` apart against one activation row, with the bits of nr calls; widened rows go eight at a time through widen_rows and dot_widened.
    void row_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out);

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
    void spread(size_t rows, const Fn& fn);

    // Element-wise dispatch over contiguous spans.
    // The threshold keeps decode (where n is a few thousand) on the calling thread.
    template <typename Fn>
    void chunk(size_t n, const Fn& fn);

    // Row-range dispatch for the row dots: `work(r0, r1)` over one contiguous range per participant, each a whole number of `grain` rows.
    // Below `min_rows` rows per worker the dispatch costs more than it saves.
    template <typename Fn>
    void split_rows(size_t n, const Fn& work, size_t min_rows = 8, size_t grain = 1);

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
        void sum_in_place(size_t rows, size_t width, const MixShape* = nullptr) override {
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
            const size_t n = size_mul(rows, width), first = size_mul(base, width_);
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
    void start_pool();

    void stop_pool();

    void worker(int idx);

    // Fused Q4_K dots factor sum((d*q - m)*x) into d*sum(q*x) - m*sum(x); Q6_K sums (d*sc_g)*sum(q*x) per signed group.
    // Each Q6_K 32-value sub-block has two 16-value groups with scales sc[2k] and sc[2k+1].
    float dot_row_q6_K(const uint8_t* row, const float* x, size_t nblocks);

    // Same factorisation as Q4_K: the value is d*(q + 16*hbit) - m, so the dot is d*sum((q + 16*hbit)*x) - m*sum(x) and no dequantized value is materialised.
    // The fifth bit comes from qh, whose mask shifts left by two every 64 values while qh itself does not advance.
    float dot_row_q5_K(const uint8_t* row, const float* x, size_t nblocks);

    // Applies each scale before multiplying by the activation and accumulates in double: a K-quant row whose fused dot overflowed, and a routed decode row of a type without a fused dot.
    float dot_row_dequant(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales = nullptr);

    // nr rows widened eight at a time into this thread's scratch, each scaled by scales[0] where it has one, then summed by dot_widened.
    void dequant_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out);

    // n rows of nin values widened to f32 into buf (dequantize_row), each value then times scales[0] where there is one, rounded to f32 before any activation product.
    static void widen_rows(uint32_t type, const quant::QuantType* qt, const uint8_t* rows, size_t rowbytes, size_t nin, size_t nblocks, size_t n, const float* scales, float* buf);

    // Dots of up to eight f32 rows of nin values, a multiple of four as every widened type's block is, with x: each a double sum from zero of (double)w * (double)x in index order rounded to f32, four rows a vector and one lane a row.
    static void dot_widened(const float* rows, size_t n, const float* x, size_t nin, float* out);

    float dot_row_q4_K(const uint8_t* row, const float* x, size_t nblocks);

    static float hsum256(__m256 v);


    // Dot product of one Q8_0 row (nblocks blocks, nin = nblocks*32) with x, AVX2 fused dequant+FMA.
    float dot_row_impl(const uint8_t* row, const float* x, size_t nblocks);
};

} // namespace backend

#include "backends/cpu/worker_pool.hpp"
#include "backends/cpu/row_ops.hpp"
#include "backends/cpu/products.hpp"
#include "backends/cpu/row_dots.hpp"
#include "backends/cpu/attention.hpp"
#include "backends/cpu/index.hpp"
#include "backends/cpu/streams.hpp"
#include "backends/cpu/delta.hpp"
#include "backends/cpu/experts.hpp"
