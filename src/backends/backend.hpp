#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <new>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "backends/expert_shape.hpp"
#include "backends/held_queues.hpp"
#include "backends/long_waits.hpp"
#include "core/checked.hpp"
#include "quant/model_formats.hpp"
#include "quant/types.hpp"

// Backends own storage and parallelize primitive ops; models use buffer handles and own multi-device placement.
// The execution and ownership contracts are in docs/DEVICE-EXECUTION.md.

namespace format { class FileReader; }

namespace backend {

// Storage owned by the backend that allocated it.
// Models pass buffer handles to compute ops; host-visible results can be read after retirement.
class Buffer {
public:
    virtual ~Buffer() = default;
    virtual size_t size() const = 0;
    // Non-null for nonempty host-addressable allocations: Memory::host_visible, host_coherent and host, and all host-backend storage.
    // What it points at is current only after wait() or sync().
    virtual const void* host_ptr() const = 0;
    // The file whose bytes at file_offset() are this buffer's, for a weight adopted with its file (Backend::adopt_file), else null.
    virtual const format::FileReader* file() const { return nullptr; }
    virtual uint64_t file_offset() const { return 0; }
};
using BufferPtr = std::shared_ptr<Buffer>;

// Throws unless `bytes` bytes from byte `off` lie inside the buffer.
inline void span(const Buffer& b, size_t off, size_t bytes) {
    if (off > b.size() || bytes > b.size() - off)
        throw std::runtime_error("backend: buffer range outside the allocation");
}

// Size arithmetic for storage and operands: a product or sum that would wrap throws instead.
inline size_t size_mul(size_t a, size_t b) { return size_t(core::checked_mul(a, b, "backend: size overflows")); }
inline size_t size_add(size_t a, size_t b) { return size_t(core::checked_add(a, b, "backend: size overflows")); }

// device memory may be unreachable from the host; host_visible permits host_ptr() access after retirement, and host_coherent is host memory the device and the host read while the other writes (the expert ring's).
// host is plain process memory read through host_ptr() after retirement, which a GPU backend moves through a pinned ring of its own and never pins (docs/src/backends-gpu.md, Plain host memory); all use the same storage on a host backend.
enum class Memory { device, host_visible, host_coherent, host };

// An allocation a device's runtime refused for want of memory, and whether the device's own memory lacked it rather than the host's.
class AllocationRefused : public std::bad_alloc {
    bool on_device_;
public:
    explicit AllocationRefused(bool on_device) noexcept : on_device_(on_device) {}
    bool on_device() const noexcept { return on_device_; }
};

// A submission.
// `submit()` hands everything enqueued so far to the device and returns one; `wait()` blocks until that submission has retired.
using Ticket = uint64_t;

// The tickets a device backend hands out in order and the greatest one seen retired, read from any thread while the recording thread hands them out (Backend::wait).
class TicketLedger {
public:
    Ticket last() const noexcept { return last_.load(std::memory_order_acquire); }
    // The greatest ticket seen retired.
    Ticket done() const noexcept { return done_.load(std::memory_order_acquire); }
    Ticket take() noexcept { return ++last_; }
    // The last ticket taken, given back by a submission that failed before its work was queued.
    void give_back() noexcept { --last_; }
    // Whether a wait on `t` has nothing to wait for: no ticket, one not yet handed out, or one already seen retired.
    bool settled(Ticket t) const noexcept { return t == 0 || t > last() || t <= done_.load(std::memory_order_acquire); }
    void retired(Ticket t) noexcept {
        Ticket before = done_.load(std::memory_order_relaxed);
        while (before < t && !done_.compare_exchange_weak(before, t, std::memory_order_release, std::memory_order_relaxed)) {}
    }
private:
    std::atomic<Ticket> last_{0}, done_{0};
};

// An operand identifies backend storage with a buffer and a float offset.
struct Slice {
    Buffer* buffer = nullptr;
    size_t offset = 0;
};
struct CSlice {
    const Buffer* buffer = nullptr;
    size_t offset = 0;
    CSlice() = default;
    CSlice(const Buffer* b, size_t o) : buffer(b), offset(o) {}
    CSlice(const Slice& s) : buffer(s.buffer), offset(s.offset) {}
};

// Whether a's an floats and b's bn floats share a float of one buffer; an empty range shares nothing.
inline bool overlaps(CSlice a, size_t an, CSlice b, size_t bn) {
    return an && bn && a.buffer == b.buffer && a.offset < size_add(b.offset, bn) && b.offset < size_add(a.offset, an);
}

// int8 rounds the inputs of matrix products to 8 bits (docs/PRECISION.md): a speed option below the default precision, which auto never chooses.
enum class Dtype { f32, f16, bf16, int8 };
enum class MatrixPath { f32, f16, bf16, block_int16, block_int8, f16_mma, bf16_mma };

// The dispatched matrix forms, accumulated without allocating; read after the work has completed.
class MatrixPaths {
public:
    void record(MatrixPath path) { bits_ |= 1u << unsigned(path); }
    std::vector<std::string> take() {
        static const char* const names[] = {"f32", "f16", "bf16", "block-int16", "block-int8", "f16-mma", "bf16-mma"};
        std::vector<std::string> paths;
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
            if (bits_ & (1u << i)) paths.emplace_back(names[i]);
        bits_ = 0;
        return paths;
    }
private:
    uint32_t bits_ = 0;
};
// A GPU backend's kernel plan record since the last reading (docs/CLI.md, matrix-paths): its live rows as "op:rule", the calls each row took, each row's launches as "op:rule kernel", and the fallbacks no row chose by kind.
// Beside them the model's count of the device's expert cache pulls by the path each was read on (ExpertSlots::RingCounts), which the backend leaves empty.
struct KernelPaths {
    std::vector<std::string> live;
    std::map<std::string, size_t> took, launches, fallbacks, pulls, lands;
    // The launches no row decided, as "reason kernel" (gpu_plan::unplanned_reason).
    std::map<std::string, size_t> unplanned;
};
inline const char* dtype_name(Dtype dtype) {
    switch (dtype) {
        case Dtype::f32: return "f32";
        case Dtype::f16: return "f16";
        case Dtype::bf16: return "bf16";
        case Dtype::int8: return "int8";
    }
    return "unknown";
}

// A matrix or embedding operand, with optional F32 weight scales: NVFP4's one per matrix or per expert, or F8_E4M3's grid, one per 128 inputs of every 2^scale_shift rows of each expert, read at (row >> scale_shift) * (nin / 128) + k / 128.
struct WeightView {
    uint32_t type;
    CSlice data;
    CSlice scales = {};
    size_t scale_count = 0;
    unsigned scale_shift = 0;
    // An F32 matrix whose prompt rows outside the F32 class may take a GPU backend's wide tile (F32 sums split by the run's extent) in place of the exact order; a model's plan asks for it per weight.
    bool wide = false;
};

struct Projection {
    WeightView weight;
    Slice out;
    size_t rows;
    // A routed projection may take a window of each expert's matrix: rows from `first` in a matrix of `pitch` rows, 0 for `rows` (Op::expert_window).
    size_t first = 0, pitch = 0;
    // A matmul_group item may read its own input rows in place of the call's X (Backend::matmul_group); none reads X.
    CSlice in{};
    Projection() = default;
    // Keep the weight operand grouped: the old flat layout would fill its scale fields.
    Projection(WeightView w, Slice y, size_t n) : weight(w), out(y), rows(n) {}
};

// The input a group's projection reads: its own, or the call's X.
inline CSlice input_of(const Projection& p, CSlice X) { return p.in.buffer ? p.in : X; }

// The rows of a matmul grouped by the prompt they belong to, so a device picks a row's kernel by `extent` rather than by the call's width and a prompt computes the same however its rows are batched (docs/VULKAN.md, batch invariance).
// `end` is one past the run's last row, `extent` the position past the prompt's last token (1 for a generated one) and `reply` whether it continues a reply (BatchEntry::reply); without runs a backend chooses by the call's width.
struct RowRun {
    size_t end;
    size_t extent;
    bool reply = false;
    size_t prompt = 0;  // the rows its prompt runs in all, those of other passes too and a reused prefix not (BatchEntry::prompt); zero for the run's own
    bool ends = false;  // its last row is its prompt's last, after which the reply starts
    uint32_t turn = 0;  // the request whose picks its rows add to (ExpertTier::Turn), 0 for the row requests share
    size_t before = 0;  // the rows its prompt ran before it, a reused prefix not among them
    bool turn_ends = false;  // its prompt is known to end where another speaker's turn begins, so the reply is no more of the prompt's text
    bool netted = false;  // its prompt's picks join its request's set of counts at each layer, and an end net is asked of them (ExpertNet::seen)
    bool afresh = false;  // the set holds another history's prompts, so its counts start here
    size_t skipped = 0;  // the first rows of its prompt whose picks do not join the set, which has them from an earlier request or began behind them (ExpertNet::Held)
    bool answered = false;  // an end net has answered its request at an earlier prompt end, so rows read again ask nothing
};
struct RowRuns {
    const RowRun* runs = nullptr;
    size_t n = 0;
};

inline float sigmoid_of(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// How route_experts ranks a row's logits and weighs its picks (docs/src/backends-backend.md); bias and scale belong to the sqrt_softplus and sigmoid scores.
// A biased rule's `bias_stride`, when not 0, gives each row its own bias, row r's at bias + r * bias_stride floats.
struct RouteRule {
    enum class Score : uint8_t { softmax, sqrt_softplus, sigmoid };
    Score score;
    bool normalize;
    CSlice bias;
    float scale;
    size_t bias_stride = 0;
    // eps joins the sum of the picks' weights before a normalizing rule divides by it; every factory sets it.
    float eps = 0.0f;
    // Whether a sigmoid rule's bias joins the logit rather than the score in the pick, nemochonk Flash's router (Op::logit_bias_routing); the weights are the scores either way.
    bool logit_bias = false;
    // The score a biased rule ranks by for one router product, before its bias; softmax ranks as the product itself.
    static float sqrt_softplus_of(float x) { return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))); }
    static float product_of(float x) { return x; }
    float (*ranks_by() const)(float) { return score == Score::softmax || logit_bias ? product_of : score == Score::sigmoid ? sigmoid_of : sqrt_softplus_of; }
    static RouteRule softmax(bool normalize) { return {Score::softmax, normalize, {}, 1.0f, 0, 0.0f}; }
    static RouteRule sqrt_softplus(CSlice bias, float scale, bool normalize) { return {Score::sqrt_softplus, normalize, bias, scale, 0, 1e-20f}; }
    static RouteRule sigmoid(CSlice bias, float scale, bool normalize, float eps = 0.0f) { return {Score::sigmoid, normalize, bias, scale, 0, eps}; }
    static RouteRule sigmoid_logit_bias(CSlice bias, float scale, bool normalize) { return {Score::sigmoid, normalize, bias, scale, 0, 0.0f, true}; }
    // A device kernel builds in its score factory's eps, 0 for softmax and 1e-20 for sqrt_softplus, and refuses another.
    void factory_eps(const std::string& backend) const {
        if (eps != (score == Score::sqrt_softplus ? 1e-20f : 0.0f)) throw std::runtime_error(backend + ": route_experts has no routing eps but its rule's default");
    }
    // The normalize flag of a softmax rule, for a backend that refuses the other scores by name.
    bool softmax_only(const char* backend) const {
        if (score != Score::softmax || bias.buffer || scale != 1.0f) throw std::runtime_error(std::string(backend) + ": route_experts has no " + (score == Score::sigmoid ? "sigmoid" : "sqrt_softplus") + " scores");
        factory_eps(backend);
        return normalize;
    }
};

// What reads a product matrix a role marks (Role::repack): products and the fused steps, or a router whose scores and picks moe_router gives by itself.
enum class MatrixReader : uint8_t { product, router };
// The GLU silu_mul applies after its clamps: silu(g) * u, or quick_gelu, MiniMax-M3.1's g * sigmoid(1.702 g) * (u + 1) (docs/MINIMAX.md, The forward pass).
// softcap is L tanh(g / L) * sigmoid(g) * U tanh(u / U), L the limit and U the up limit, which clamp nothing in this form.
enum class GluForm : uint8_t { silu, quick_gelu, softcap };
// A GLU's form and caps: `limit` clamps silu and quick_gelu (0 for none) and caps the gate in softcap, `up_limit` caps up, in softcap only.
struct Glu {
    float limit = 0.0f;
    GluForm form = GluForm::silu;
    float up_limit = 0.0f;
};

// Backend::depthwise_conv's activation, residual and history layout: tail keeps the last (taps - 1) * dilation raw rows, oldest first, after the slot's common state prefix.
// ring keeps raw rows at position mod ring_rows from ring_offset floats into the slot, the pass's last ring_rows rows written, so a rewind inside the headroom still finds its history.
enum class ConvAct : uint8_t { none, silu };
enum class ConvResidual : uint8_t { none, input, given };
enum class ConvHistory : uint8_t { tail, ring };
// A per-head step on the finished output rows, as the op it names takes them: l2_clip at threshold post_limit, or group_rms_norm against post_w with eps post_limit.
enum class ConvPost : uint8_t { none, l2_clip, rms_norm };
// Weights w are [channel][tap], the last tap current; dyn, when given, adds dyn[row][c / (channels / dyn_heads)][taps - 1 - k] to tap k, rows dyn_stride floats apart.
struct DepthwiseConv {
    CSlice w;
    size_t channels = 0, taps = 0, dilation = 1;
    ConvAct act = ConvAct::none;
    ConvResidual residual_from = ConvResidual::none;
    CSlice residual;
    float divisor = 1.0f;
    CSlice dyn;
    size_t dyn_heads = 0, dyn_stride = 0;
    ConvHistory history = ConvHistory::tail;
    size_t ring_offset = 0, ring_rows = 0;
    // Output row g at g * out_stride floats (0: channels); accumulate adds the finished value to the output's own with one f32 add, so a residual add needs no launch of its own.
    size_t out_stride = 0;
    bool accumulate = false;
    // The output's post step over post_heads heads of channels / post_heads; a norm's rows are contiguous (out_stride 0 or channels).
    ConvPost post = ConvPost::none;
    size_t post_heads = 0;
    float post_limit = 0.0f;
    CSlice post_w;
};
struct MoeStep;
// A product that forms a convolution's input first, y = weight times x as matmul(weight, x, y, nin, channels, rows, runs, dtype), or with a `step` moe_step(*step, h, y, nin, rows, runs, dtype); the item's x is then y.
// A device may run the convolution in the product's store, so y is the only other thing it writes; with no weight data and no step the item has no product (docs/src/backends-backend.md).
struct ConvProduct {
    WeightView weight;
    CSlice x;
    Slice y;
    size_t nin = 0;
    RowRuns runs;
    Dtype dtype = Dtype::f16;
    const MoeStep* step = nullptr;
    Slice h{};
};
// One convolution of Backend::depthwise_conv's list form, out and x as the single call takes them, and the product that forms x.
struct ConvRows {
    Slice out;
    CSlice x;
    DepthwiseConv conv;
    ConvProduct from{};
};
struct KVView;
// A convolution list whose items k and v are a KV layer's new rows: after the list (and its post steps) they are written as kv_write(layer, views, n_views, k's out, v's out).
// The KV views name the state views' sequences in the same order.
struct ConvKv {
    size_t layer = 0;
    const KVView* views = nullptr;
    size_t n_views = 0, k = 0, v = 1;
};
// What a device's depthwise_conv_items took beyond the convolutions: nothing, every item's post step, or the post steps and the ConvKv write too.
enum class ConvDone : uint8_t { none, posts, posts_kv };

// One tensor of Backend::l2_clip: rows `stride` floats apart holding heads * dim floats from their start, scale[h][d] and row_scale[r] applied where they have data.
struct ClipRows {
    Slice x;
    CSlice scale, row_scale;
    size_t heads = 0, dim = 0, stride = 0;
    float threshold = 0.0f;
};
// The most tensors one l2_clip call takes.
inline constexpr size_t kClipItems = 4;
// One mix of Backend::query_mix: n items of a src row mixed by each of nq queries into out, nq * dim floats a row.
// Where norm[0] has data every query q (nq at most kQueryMixNorms, all set) is RMS-normed against norm[q] with norm_eps, as rms_norm_rows gives it over rows nq * dim apart, and out holds the normed rows.
inline constexpr size_t kQueryMixNorms = 3;
struct QueryMixRows {
    Slice out;
    CSlice src, queries;
    size_t n = 0, nq = 0;
    CSlice norm[kQueryMixNorms] = {};
    float norm_eps = 0.0f;
};
// The most mixes one query_mix call takes.
inline constexpr size_t kQueryMixItems = 2;
// attention_rel_sink's q (heads of dim) and rel (heads of R) clipped first as l2_clip clips them, each times its scale, then both times row_scale, over `rows` rows; a q_limit of 0 is no clip.
// With a clip, q and rel hold unspecified values after the call.
struct RelClip {
    CSlice q_scale, rel_scale, row_scale;
    size_t rows = 0;
    float q_limit = 0.0f, rel_limit = 0.0f;
};

// The scores indexer_scores writes: deepseek41's weighted ReLU sum over heads per pooled row, or MiniMax-M3.1's raw per-head block maxima (docs/MINIMAX.md, The forward pass).
// raw_blocks writes out[r][h][b] for b below n, the largest F32 dot of q[r][h] with key t, t's auxiliary row, over block b's positions up to the row's own, -inf past them, and takes no w, blocks or key format but f32.
enum class IndexForm : uint8_t { weighted_relu, raw_blocks };

// A routed feed-forward step's operands (Backend::moe_step): the shared expert's, beside the routed experts' below.
// Its gate and up project one row a token into `out`, its row gate, an F32 vector, gives one value a row and has no data on an ungated expert.
struct MoeShared {
    Projection gate, up;
    WeightView down;
    Slice act;
    Projection row_gate;
    Glu glu{};
};
class ExpertTier;
// The shape of what a layer's experts are guessed from: its router of `type`, `nin` values a stream to `experts` scores, and with `bias` a score's bias.
struct GuessShape {
    uint32_t type = 0;
    size_t nin = 0, experts = 0, streams = 1;
    bool bias = false;
    // What a device that does not hold the layer copies of it, for the placement's count and the load alike: the bytes of the router, norm, bias, fn, base and scale (ExpertAhead), 0 for one the layer has not.
    std::array<size_t, 6> copies() const {
        const size_t f = sizeof(float), mixed = streams > 1 ? streams : 0;
        return {size_mul(experts, quant::row_bytes(type, nin)), size_mul(nin, f), bias ? size_mul(experts, f) : 0, size_mul(size_mul(mixed * mixed, nin), f), mixed * f, mixed ? f : 0};
    }
};

// What a step on this device needs to guess the experts of a coming layer from the residual it routes (kernels/f32_expert_guess.h): that layer's routing weights here, and the record's line in host memory.
struct ExpertAhead {
    WeightView router;
    size_t experts = 0, streams = 1;
    CSlice norm, bias, fn, base, scale;      // the layer's norm weights, and where they have data its router's bias and, with four streams, its mixer's rows, their bases and their one scale
    RouteRule::Score score = RouteRule::Score::softmax;
    float eps = 0, mix_eps = 0;
    uint32_t layer = 0;                      // the layer's number in the tier
    size_t guesses = 0;                      // how many of a record's first experts a guess may take
    std::shared_ptr<Buffer> line;            // host-coherent, the record's (ExpertRecord::kBytes)
    std::vector<std::shared_ptr<Buffer>> keep;
};

// Deals a pool's slots to its layers of `counts` slots each, ascending by layer: the first `floor` of each lie first, the others so that any last slots of the pool are of every layer in the share it holds.
inline std::vector<std::vector<uint32_t>> deal_slots(const std::vector<size_t>& counts, size_t floor) {
    struct Turn {
        double at;
        size_t layer;
    };
    std::vector<Turn> turns;
    for (size_t j = 0; j < counts.size(); ++j)
        for (size_t s = 0; s < counts[j]; ++s) turns.push_back({s < floor ? -1.0 : (double(s - floor) + 0.5) / double(counts[j] - floor), j});
    std::stable_sort(turns.begin(), turns.end(), [](const Turn& a, const Turn& b) { return a.at < b.at; });
    std::vector<std::vector<uint32_t>> out(counts.size());
    for (size_t i = 0; i < turns.size(); ++i) out[turns[i].layer].push_back(uint32_t(i));
    return out;
}
// The most of a pool's last slots that may leave its layers of `counts` slots each, dealt as deal_slots deals them, while each keeps `floor` or, with fewer, all it has.
inline size_t lendable_slots(const std::vector<size_t>& counts, size_t floor) {
    size_t n = 0;
    for (const size_t c : counts) n += c - std::min(c, std::max<size_t>(1, floor));
    return n;
}
// A cached layer that keeps `slots` of its experts, each of whose stacks takes its own `stride` bytes an expert.
struct PoolLayer {
    size_t layer, slots, experts;
    std::vector<size_t> stride;
};
// The pools one device's partial layers share, each a list of places in `layers`: layers of one expert count and strides, up to 65535 slots and `limit` bytes a stack (Backend::slot_stack_limit).
inline std::vector<std::vector<size_t>> pool_layers(const std::vector<PoolLayer>& layers, size_t limit) {
    std::vector<std::vector<size_t>> pools;
    for (size_t j = 0; j < layers.size(); ++j) {
        const PoolLayer& l = layers[j];
        if (std::count(l.stride.begin(), l.stride.end(), size_t(0))) throw std::logic_error("backend: layer " + std::to_string(l.layer) + " has a stack of 0 bytes an expert in its pool of slots");
        const auto pool = std::find_if(pools.begin(), pools.end(), [&](const std::vector<size_t>& p) {
            size_t total = l.slots;
            for (const size_t m : p) total += layers[m].slots;
            return layers[p[0]].experts == l.experts && layers[p[0]].stride == l.stride && total <= 0xffff && std::all_of(l.stride.begin(), l.stride.end(), [&](size_t s) { return total <= limit / s; });
        });
        if (pool == pools.end()) pools.push_back({j});
        else pool->push_back(j);
    }
    return pools;
}
// What a reply is expected to pick at a layer, asked as its prompt ends of a small net over the prompt's own picks and added to the counts the layer's experts are ranked by (docs/MOE-OFFLOAD.md, The end net).
struct ExpertNet {
    static constexpr size_t kSets = 1 + kExpertTurns;                // a set a request's row of picks (RowRun::turn), the shared row's unused
    static constexpr double kMostWeight = 256;                      // a file's, so that the answers of every set fit a flag word's adds
    static constexpr size_t kMostExperts = 1024, kMostHidden = 256;  // what a kernel's block takes; the experts are a multiple of 4 and the hidden values a power of two from 16 on
    static constexpr size_t kFeatures = 7, kShares = 15;            // the factors of an answer, and the shares of it a prompt's second half chooses from
    static constexpr size_t kSumLanes = 16, kAnswerLanes = 8;       // the lanes that share a hidden value's row and an expert's, which a launch's blocks follow from
    size_t hidden = 0;
    float weight = 0;      // the picks of a reply its answer stands for
    CSlice net;            // the layer's weights as RouteHeadEnd::pack lays them out
    Slice seen;            // kSets of seen_words: the prompt rows a history ran, its tail's weight, then a count an expert over all rows and one over the tail, and from the ask at its half the answer, the need by the counts alone and the counts
    static bool takes(size_t experts, size_t hidden) { return experts && experts % 4 == 0 && experts <= kMostExperts && hidden >= 16 && hidden <= kMostHidden && kMostHidden % hidden == 0; }
    static size_t seen_words(size_t experts) { return 2 + 5 * experts; }
    // Behind the sets, what one launch of an ask leaves the next: the hidden values, then by expert the answer and the need by the counts alone.
    static size_t work_at(size_t experts) { return kSets * seen_words(experts); }
    static size_t work_words(size_t experts, size_t hidden) { return hidden + 2 * experts; }
    static size_t words(size_t experts, size_t hidden) { return work_at(experts) + work_words(experts, hidden); }
    // The F32 values, padded to 16 bytes, then the F16 matrices.
    static size_t floats(size_t experts, size_t hidden) { return (3 * experts + hidden + kFeatures + hidden * kFeatures + kShares + 3) / 4 * 4; }
    static size_t bytes(size_t experts, size_t hidden) { return floats(experts, hidden) * sizeof(float) + 4 * experts * hidden * sizeof(uint16_t); }
    // What the net is asked behind a stretch of a prompt's rows: nothing, at its half an answer to judge by the rows after it, at its end the whole answer, or the share of it the second half bears out.
    enum class Ask : uint32_t { none, half, whole, weighed };
    static bool counts(const RowRun& r) { return r.netted && r.turn; }
    // Whether the net is asked behind the run's last row; a request that reads its history again keeps the one answer it has.
    static bool asks(const RowRun& r) { return counts(r) && r.ends && !r.answered; }
    // What a request's set holds of its history, by the history's rows.
    struct Held {
        size_t joined = 0;  // the prompts' rows up to here have joined it, 0 where it holds none of this history
        size_t from = 0;    // where the rows of the prompt in progress that join begin
        bool answered = false;  // the net has answered the request in progress
        void start(bool goes_on) { from = joined = goes_on ? joined : 0, answered = false; }
    };
    // Calls f(run, from, rows, starts, ask) for each stretch of rows whose picks join a set, in order; a prompt's half ends a stretch wherever its passes are cut.
    template <class F>
    static void each(RowRuns runs, F&& f) {
        for (size_t i = 0, from = 0; i < runs.n; from = runs.runs[i++].end) {
            const RowRun& r = runs.runs[i];
            if (!counts(r)) continue;
            // The prompt the net judges is the rows that join: `before` of them ran before this run's.
            const size_t before = std::max(r.before, r.skipped) - r.skipped;
            from += std::min(r.end - from, r.skipped > r.before ? r.skipped - r.before : 0);
            if (r.end == from) continue;
            const size_t rows = r.end - from, after = before + rows, half = (r.prompt ? r.prompt - r.skipped : after) / 2;
            size_t at = from;
            if (!r.turn_ends && !r.answered && half > before && half <= after) at = from + half - before, f(r, from, at - from, r.afresh, Ask::half);
            if (at < r.end) f(r, at, r.end - at, at == from && r.afresh, !asks(r) ? Ask::none : r.turn_ends || !half || after <= half ? Ask::whole : Ask::weighed);
        }
    }
};
// A layer's device expert cache (MoeStep::slots, Placement::expert_slots): `slots` experts of each stack in device memory, the state choosing them, and each stack's host source.
// A step pulls its missing experts into slots through the device's ring in waves and runs its entries in rounds of what the slots hold (docs/src/backends-backend.md, moe_step).
struct ExpertSlots {
    Slice state;
    std::weak_ptr<Buffer> state_owner;  // the state's buffer, at offset 0, which the ring zeroes on a fault while it lives
    size_t slots = 0, n_expert = 0;
    // The slots the layer may use now, which its steps' rounds and waves are planned over, 0 for every slot of its pool; `slots` stays the pool's, which the state, the stacks and the products are sized by.
    size_t view = 0;
    size_t usable() const { return view ? view : slots; }
    bool full = false;  // without a tier: every slot holds an expert from the load, so at most n_expert - slots are outside them until a fault empties the slots; a tier's own record says it (ExpertTier::full)
    // The share of the layer's picks its slots are expected to hold: a routing profile's picks of the experts in slots from the load, else the slots of the experts.
    double cover = 0;
    // The slots are a pool's, shared by the layers whose states lie in one buffer at layer_words each, then the pool's owner[slots], age[slots] and the words of its last lend.
    // The layer's own slots at the load are `dealt`, ascending, or the first of the pool, and `tag` is its place in the pool.
    std::vector<uint32_t> dealt;
    size_t home(size_t s) const { return dealt.empty() ? s : dealt[s]; }
    uint32_t tag = 0;
    size_t pool_at = 0;  // words from the state to the pool's owner words, 0 for a pool of this layer alone
    // A layer's state words: the step clock, map[n_expert] (pool slot + 1, 0 none), list[n_expert] (the view's pool slots), the counts, flags[n_expert] and picks[turn_words], padded to kStateAlign; an owner word is tag << 16 | expert + 1, 0 none.
    // The counts are the picked experts found in slots, the experts the waves pulled and each ring half's last wave's pulls, which its pull reads from device memory; faults and unplaced experts are the ring's (ExpertRing::faulted).
    static constexpr size_t kStateAlign = 16;
    // The picks are the rows that picked each expert since the load, modulo 2^32, a card's hits among them; nothing sets them back, so a reader adds what they grew by.
    // Each request has a row of n_expert of its own (kExpertTurns), then as many rows its end net's answers (ExpertNet), then a word a request those stored whole.
    static size_t answers_at(size_t n_expert) { return (1 + kExpertTurns) * n_expert; }
    static size_t whole_at(size_t n_expert) { return 2 * answers_at(n_expert); }
    static size_t turn_words(size_t n_expert) { return whole_at(n_expert) + 1 + kExpertTurns; }
    static size_t layer_words(size_t n_expert) { return (1 + 3 * n_expert + 4 + turn_words(n_expert) + kStateAlign - 1) / kStateAlign * kStateAlign; }
    size_t list_at() const { return 1 + n_expert; }
    size_t counts_at() const { return list_at() + n_expert; }
    size_t flags_at() const { return counts_at() + 4; }
    size_t picks_at() const { return flags_at() + n_expert; }  // the end of the words a fault and a load's restore write
    size_t owner_at() const { return pool_at ? pool_at : layer_words(n_expert); }
    size_t age_at() const { return owner_at() + slots; }
    // The words of the pool's last lend (ExpertLend::words), at most as many as its slots and layers give, since its lists share no slot.
    size_t lend_at() const { return age_at() + slots; }
    // A close's needs follow them (ExpertLend::need).
    size_t lend_words() const { return 2 + 2 * slots + 2 * pool_layers() + ExpertNeed::most(n_expert); }
    size_t words() const { return lend_at() + lend_words(); }  // from the state to the pool's end, the words its kernels may touch
    // The words() a load gives: the view's own slots listed (home), every slot empty and every count 0.
    std::vector<uint32_t> fresh() const {
        std::vector<uint32_t> w(words(), 0);
        for (size_t i = 0; i < usable() && i < n_expert; ++i) w[list_at() + i] = uint32_t(home(i));
        return w;
    }
    const ExpertNet* net = nullptr;  // where given, the net a prompt's end asks what its reply picks
    Slice picks;  // where given, turn_words of host-coherent memory the step stores the new picks by request of each expert it picked into, for the host's tier (ExpertTier::heard_from)
    struct Stack {
        Buffer* dst = nullptr;
        const uint8_t* host = nullptr;  // the first expert in host memory
        size_t stride = 0;              // an expert's bytes in a slot
        const format::FileReader* file = nullptr;  // where given, the file the ring reads misses from, the first expert at file_at (Buffer::file)
        uint64_t file_at = 0;
        ExpertShape::Part part{};        // the bytes of the host's expert the slots hold, where a member of a tensor group holds less than all of them
    } stack[ExpertShape::kMost];
    // Whether stack i's experts all lie as far into a page in its file, its stored expert being whole pages, so that one offset in the frame puts each one's direct read in place.
    bool one_phase(size_t i) const { return stack[i].file && (stack[i].part.whole ? stack[i].part.whole : stack[i].stride) % core::page_size() == 0; }
    // Every count, stride and offset of an expert's bytes comes from here.
    ExpertShape shape() const {
        size_t stride[ExpertShape::kMost], phase[ExpertShape::kMost];
        ExpertShape::Part part[ExpertShape::kMost];
        for (size_t i = 0; i < ExpertShape::kMost; ++i) {
            const Stack& s = stack[i];
            stride[i] = s.stride, part[i] = s.part;
            phase[i] = one_phase(i) ? size_t(s.file_at % core::page_size()) : ExpertShape::kAny;
        }
        return {stride, part, phase};
    }
    // Whether every stack is read from its file.
    bool from_file() const {
        const size_t n = shape().stacks;
        return n && std::all_of(stack, stack + n, [](const Stack& s) { return !s.stride || s.file; });
    }
    ExpertTier* tier = nullptr;  // where given, the host's tier that keeps experts read from the file (backends/expert_tier.hpp), and the layer's number there
    uint32_t tier_layer = 0;
    const ExpertAhead* next = nullptr;    // where given, the `coming` layers after it, ascending, whose experts the layer's step guesses beside its first wave, from the residual that step reads
    size_t coming = 0;
    bool foretells = false;               // whether the tier forecasts from those guesses' records, and from the step's own picks, in place of the rows of its short steps (ExpertTier::short_step)
    const Buffer* ahead = nullptr;  // host-coherent memory on the layer's device that a decode step copies its router's input rows into for the tier's forecast (ExpertTier::ahead)
    // The ring's work for the layer, which its reader adds to: waves, the experts they pulled, the time it waited for a wave to retire and then read its experts, and the bytes it read.
    // Of those, one-row steps' (decode) alone: the steps, the experts their waves pulled and the reads, during which the step's pull holds the device.
    struct RingCounts {
        std::atomic<uint64_t> waves{0}, pulled{0}, wait_ns{0}, read_ns{0}, bytes{0};
        std::atomic<uint64_t> kept{0};  // of those pulled, the experts the host's tier served from memory
        std::atomic<uint64_t> one_steps{0}, one_pulled{0}, one_kept{0}, one_read_ns{0};
        // Of read_ns, by link (docs/src/backends-expert_ring.md): the time any copy to the ring or from a slot ran, the time any file read ran, the waves that had both, and the time their finished copies waited for their reads.
        std::atomic<uint64_t> copy_ns{0}, disk_ns{0}, mixed{0}, held_ns{0};
        // The steps the lookup served from slots with the fused kernels, and those it gave back to the cache's step.
        std::atomic<uint64_t> look_steps{0}, look_back{0};
        std::atomic<uint64_t> asked{0}, judged{0};  // the prompts at whose end the layer's net was asked (ExpertSlots::net), and those whose second half weighed its answer
        // Guesses copied ahead (ExpertStage): those begun, those refused, those whose landed bytes a pull used in whole or in part or not at all, and the bytes used, landed in vain and still under way at the step's wave.
        std::atomic<uint64_t> ahead{0}, ahead_refused{0}, ahead_whole{0}, ahead_part{0}, ahead_wrong{0}, ahead_used{0}, ahead_unused{0}, ahead_late{0};
        // Of those pulled, by the path the device read them on: in place from a frame of the host's tier, or from the ring with no frame, a frame not registered yet, one refused, or a device that reads none in place.
        std::atomic<uint64_t> in_frame{0}, no_frame{0}, late{0}, unpinned{0}, no_place{0};
        // The pulls whose frame Backend::land copied into the slot, a path of its own, then those of in_frame it did not: the backend has no copy engine for it, products still read the wave's slots, the wave copies slots back, or land() refused.
        std::atomic<uint64_t> landed{0}, land_engine{0}, land_runs{0}, land_order{0}, land_back{0}, land_refused{0};
        std::atomic<uint64_t> land_early{0};  // the stacks landed while their wave's other reads still ran
        std::atomic<uint64_t> land_queued{0}, land_ahead{0};  // the bytes queued by Backend::copy_behind while the wave before still read, and those of them issued before the card waited for their wave
        // The pulls of the first and the last kEnds one-row steps, and of them those the tier served; a last step's entry counts where `at` names it, its number from 1 (ExpertRing::Source::nth).
        static constexpr size_t kEnds = 32;
        std::atomic<uint64_t> first_pulled{0}, first_kept{0}, at[kEnds]{}, last_pulled[kEnds]{}, last_kept[kEnds]{};
        // The ring's reader alone adds.
        void add_ends(uint64_t nth, uint64_t n, uint64_t from_tier) {
            if (nth <= kEnds) first_pulled.fetch_add(n, std::memory_order_relaxed), first_kept.fetch_add(from_tier, std::memory_order_relaxed);
            const size_t i = nth % kEnds;
            if (at[i].load(std::memory_order_relaxed) != nth) at[i].store(nth, std::memory_order_relaxed), last_pulled[i].store(0, std::memory_order_relaxed), last_kept[i].store(0, std::memory_order_relaxed);
            last_pulled[i].fetch_add(n, std::memory_order_relaxed), last_kept[i].fetch_add(from_tier, std::memory_order_relaxed);
        }
        // Card time (docs/src/backends-expert_ring.md): of wait_ns, the waits behind a pull of the same step that copied experts and those behind none, and the reader's time from a wave's reads to its next wave.
        std::atomic<uint64_t> pull_wait_ns{0}, empty_wait_ns{0}, after_ns{0};
        std::atomic<uint64_t> rest_pulled{0};  // of those pulled, whose copies ran beside a step's products or behind its last wave, in no wait counted above
        void clear() {
            for (auto& a : at) a.store(0, std::memory_order_relaxed);
            for (auto* c : {&first_pulled, &first_kept, &waves, &pulled, &wait_ns, &read_ns, &bytes, &kept, &one_steps, &one_pulled, &one_kept, &one_read_ns, &copy_ns, &disk_ns, &mixed, &held_ns, &look_steps, &look_back, &asked, &judged, &ahead, &ahead_refused, &ahead_whole, &ahead_part, &ahead_wrong, &ahead_used, &ahead_unused, &ahead_late, &in_frame, &no_frame, &late, &unpinned,
                       &no_place, &landed, &land_engine, &land_runs, &land_order, &land_back, &land_refused, &land_early, &land_queued, &land_ahead, &pull_wait_ns, &empty_wait_ns, &after_ns, &rest_pulled})
                c->store(0, std::memory_order_relaxed);
        }
    };
    RingCounts* counts = nullptr;
    // Experts read from a file are read in pieces of this many bytes over a pool, by the ring's reader and the CPU's read_experts.
    static constexpr size_t kPiece = size_t(2) << 20;
    // The pool's layers, each a state of layer_words before the owner words, and the words from the pool's first state to this layer's.
    size_t pool_layers() const { return (tag * layer_words(n_expert) + owner_at()) / layer_words(n_expert); }
    size_t pool_from() const { return tag * layer_words(n_expert); }
};
// Pool slots that change layer as a layer opens or closes (ExpertTier::lend_to, give_back): each goes empty, its owner's map entry cleared where it names the slot.
// Each listed layer, by tag, then takes its new list of pool slots, ascending (Backend::expert_lend).
struct ExpertLend {
    std::vector<uint32_t> slots;
    struct List {
        uint32_t tag = 0;
        std::vector<uint32_t> slots;
    };
    std::vector<List> lists;
    // At a layer's close, the need of its experts (ExpertTier::needs), or empty: the layer's most needed experts then move from `slots` over less needed ones in its own list first.
    // `serial` is the pool's from before the return, which those moves' waves carry (ExpertRing::Source).
    ExpertNeed need{};
    uint64_t serial = 0;
    ExpertShare share{};  // a close's place in its tensor group, whose members move alike
    // With needs, the experts still in `slots` then stay there, found by the closing layer until a wave of the slot's lister takes it.
    bool stays() const { return !need.empty(); }
    // The closing layer's own list, which a close names.
    const std::vector<uint32_t>& own(const ExpertSlots& c) const {
        for (const List& l : lists)
            if (l.tag == c.tag) return l.slots;
        throw std::logic_error("expert lend: a close without its layer's list");
    }
    // Where words() has that list's slots and the needs.
    size_t own_at(const ExpertSlots& c) const {
        size_t at = 2 + slots.size();
        for (const List& l : lists) {
            if (l.tag == c.tag) return at + 2;
            at += 2 + l.slots.size();
        }
        throw std::logic_error("expert lend: a close without its layer's list");
    }
    size_t need_at() const {
        size_t at = 2 + slots.size();
        for (const List& l : lists) at += 2 + l.slots.size();
        return at;
    }
    // The words the device reads: the count of slots and the slots, the count of lists, then each list's tag, length and slots, and at a close the needs and the open requests.
    // A slot, tag or list outside the pool of `c` is refused.
    std::vector<uint32_t> words(const ExpertSlots& c) const {
        const auto bad = [](const char* what) { throw std::logic_error(std::string("expert lend: ") + what); };
        std::vector<uint32_t> w{uint32_t(slots.size())};
        for (const uint32_t s : slots) {
            if (s >= c.slots) bad("a slot outside the pool");
            w.push_back(s);
        }
        w.push_back(uint32_t(lists.size()));
        for (const List& l : lists) {
            if (l.tag >= c.pool_layers() || l.slots.size() > c.n_expert) bad("a list outside the pool");
            if (!std::is_sorted(l.slots.begin(), l.slots.end()) || (!l.slots.empty() && l.slots.back() >= c.slots)) bad("a list not of ascending pool slots");
            w.push_back(l.tag), w.push_back(uint32_t(l.slots.size()));
            w.insert(w.end(), l.slots.begin(), l.slots.end());
        }
        if (need.empty()) return w;
        if (need.words.size() != c.n_expert || need.open.size() > ExpertNeed::kMostOpen) bad("needs of another expert count or of more requests than are counted");
        w.insert(w.end(), need.words.begin(), need.words.end());
        w.push_back(uint32_t(need.open.size()));
        for (const ExpertNeed::Open& o : need.open) w.push_back(o.turn), w.push_back(o.weight);
        if (w.size() > c.lend_words()) bad("more words than its pool holds for one");
        return w;
    }
};
// The F32 router's n_expert scores into router.out, a row's k picks and weights, each stack's n_expert matrices of gate.rows rows writing k rows a token, and the slot the SiLU writes.
// moe_step's input formed in the step (MoeStep::input): src RMS-normed against norm into h, as rms_norm_rows gives it.
struct MoeInput {
    CSlice src, norm;
    float eps;
};
// `rule` picks and weighs the experts, `glu` is their GLU, `zero` clears y first, `scratch` holds the GLU's entry runs and `input`, where set, forms h first.
// Where a step stands in a held pass, which runs every step of a layer before the next layer: not in one, in one, or its layer's last step there.
enum class HeldStep : uint8_t { none, open, last };
// What lets another pass record on the device between two waves or two rounds of a cached step (ExpertRing::run), with no wave outstanding.
struct WavePause {
    std::function<bool()> due;         // whether another pass goes before the next wave
    std::function<size_t()> run;       // records that pass, and gives its rows
};
// The latent a step's experts run in (MoeStep::latent): `down` takes the rows `x`, which the router reads too, to `in`, the experts sum into `sum`, and `up` raises the sum normed by `norm` into y.
// Without `up`, on a member of a tensor group, y takes the shared expert alone and the caller joins the sums.
struct MoeLatent {
    Slice x;
    WeightView down;
    Slice in, sum;
    size_t width = 0;
    CSlice norm;
    float eps = 0.0f;
    WeightView up;
};
struct MoeStep {
    Projection router;
    size_t k;
    RouteRule rule;
    Slice ids, weights;
    Projection gate, up;
    WeightView down;
    Slice act;
    const MoeShared* shared;
    const Buffer* zero;
    std::vector<RowRun>* scratch;
    Glu glu{};
    const MoeInput* input = nullptr;
    const ExpertSlots* slots = nullptr;  // the layer's device expert cache, or none
    HeldStep held = HeldStep::none;      // with slots under a host tier: the layer's experts keep their frames until its last step (ExpertTier::take)
    CSlice residual{};                   // the pass's residual as the step finds it, which a guess for the next layer reads (ExpertSlots::next)
    uint64_t pass = 0;                   // the pass's number under a host tier, not 0 on a held step, which the tier follows from layer to layer
    // Set, the step belongs to a second run of the pass, which waits for no expert (docs/MOE-OFFLOAD.md): one row whose experts outside the slots add nothing, the others' weights raised to the sum of all.
    // It leaves the cache as it was and writes its picks to this host-coherent record (ExpertRecord), which the tier takes as names for the pass itself.
    Buffer* again = nullptr;
    const WavePause* pause = nullptr;    // where given, asked between two waves and two rounds of the step
    const MoeLatent* latent = nullptr;   // the latent the experts run in, or none, where they read h and add to y; `zero` then clears its sum
    bool gated() const { return gate.weight.data.buffer != nullptr; }
    // Whether every expert has a gate, reads h and adds to y, the only step a fused kernel or a plan row describes: asked before either reads the gate, whose width and type are 0 where there is none.
    bool plain() const { return gated() && !latent && (!shared || shared->gate.weight.data.buffer); }
    // The rows the router reads, the rows the experts' sum lies in and the width of both ends of an expert.
    Slice routed(Slice h) const { return latent ? latent->x : h; }
    Slice total(Slice y) const { return latent ? latent->sum : y; }
    size_t width(size_t nin) const { return latent ? latent->width : nin; }
    ExpertShare share{};                 // with slots on a tensor group: the member this step is, and the step's name, which every member's gives
};

// The gate gated_rms_norm applies to each head: silu(z) or sigmoid(z) times the normed head, or silu_first, the head times silu(z) and then normed with its own dim of a heads x dim weight (docs/NEMOCHONK.md, GDP).
enum class NormGate : uint8_t { silu, sigmoid, silu_first };
// What unit_rows divides a row by: its root mean square, its length, or nothing.
enum class RowScale : uint8_t { rms, l2, none };

// A linear-attention layer's step up to its output product (Backend::delta_step): the products, the conv into `conv`, the delta rule into `out`, then out's norm by `norm` gated by `norm_gate`.
struct DeltaStep {
    Projection qkv, gate, alpha, beta;
    CSlice conv_w, a, dt_bias, norm;
    Slice conv, out;
    float eps;
    NormGate norm_gate;
    float decay_floor = -std::numeric_limits<float>::infinity();
    // The caller ran the products into their slots, so the step reads the four outputs and no matrix.
    bool projected = false;
};
// Refuses a step whose products are still to run and lack a matrix, which would read what their slots held before.
inline void check_products(const DeltaStep& d) {
    for (const Projection* p : {&d.qkv, &d.gate, &d.alpha, &d.beta})
        if (!p->weight.data.buffer) throw std::runtime_error("backend: a delta step without a product's matrix");
}

// Calls `each(first, count, key)` over the stretches of adjacent runs whose `key(run)` is equal, once the runs are known to be in row order and to end at row `n`.
// Every run is checked before the first call, so a malformed list reaches no rows; a caller handles a call without runs itself.
template <typename Key, typename Each>
void for_each_run(size_t n, RowRuns runs, const Key& key, const Each& each) {
    size_t end = 0;
    for (size_t i = 0; i < runs.n; ++i) {
        if (runs.runs[i].end < end) throw std::runtime_error("backend: row runs out of order");
        end = runs.runs[i].end;
    }
    if (end != n) throw std::runtime_error("backend: row runs do not cover the batch");
    size_t start = 0;
    for (size_t i = 0; i < runs.n;) {
        const auto k = key(runs.runs[i]);
        size_t j = i + 1;
        while (j < runs.n && key(runs.runs[j]) == k) ++j;
        const size_t stop = runs.runs[j - 1].end;
        if (stop > start) each(start, stop - start, k);
        start = stop;
        i = j;
    }
}

// A call's runs must be in order and end at its rows, as matmul's are, though an op that reads no extent still takes them.
inline void check_runs(size_t rows, RowRuns runs) {
    if (!runs.n) return;
    if (!runs.runs) throw std::runtime_error("backend: row runs without storage");
    for_each_run(rows, runs, [](const RowRun&) { return 0; }, [](size_t, size_t, int) {});
}

// `runs` over rows each repeated k times, as a routed step's entries or a row's groups are, written to `scratch`, which the view reads.
inline RowRuns scale_runs(RowRuns runs, size_t k, std::vector<RowRun>& scratch) {
    scratch.clear();
    for (size_t i = 0; i < runs.n; ++i) scratch.push_back(runs.runs[i]), scratch.back().end *= k;
    return {scratch.data(), scratch.size()};
}

// The extent of the run holding row `row` of a call of `n` rows, or `fallback` for a call without runs.
inline size_t run_extent(RowRuns runs, size_t n, size_t row, size_t fallback) {
    if (!runs.n) return fallback;
    if (!runs.runs || runs.runs[runs.n - 1].end != n) throw std::runtime_error("backend: row runs do not cover the batch");
    for (size_t i = 1; i < runs.n; ++i)
        if (runs.runs[i].end < runs.runs[i - 1].end) throw std::runtime_error("backend: row runs out of order");
    for (size_t i = 0; i < runs.n; ++i)
        if (row < runs.runs[i].end) return runs.runs[i].extent;
    throw std::runtime_error("backend: row runs do not cover the batch");
}

// The backend owns KV storage and its block layout; models keep logical views (docs/KV-CACHE.md).
// A block id indexes the same block in every layer of one KVStorage.
struct KVLayout {
    size_t block_tokens;
};

// Whole blocks of `block_tokens` for `tokens` positions, without the usual +bt-1 overflow.
inline size_t blocks_for(size_t tokens, size_t block_tokens) {
    return tokens / block_tokens + (tokens % block_tokens != 0);
}

// How a cache side is stored; the CLI's --cache-type-k and --cache-type-v.
// native is a model's declared cache format (docs/DEEPSEEK4.md, section 4.3), which a model resolves before its storages; K and V rows under it are F32.
enum class KVType { f32, f16, native };
inline size_t kv_elem_bytes(KVType t) { return t == KVType::f16 ? 2 : 4; }
// The same three names on every backend.
inline KVType kv_type_of(const std::string& name) {
    if (name == "f32") return KVType::f32;
    if (name == "f16") return KVType::f16;
    if (name == "native") return KVType::native;
    throw std::runtime_error("unknown cache type '" + name + "' (f32, f16 or native)");
}
inline const char* kv_type_name(KVType t) { return t == KVType::f16 ? "f16" : t == KVType::native ? "native" : "f32"; }

// A layer's pooled rows in its KV blocks: one row of `width` F32 values for each complete group of `tokens` positions, or none where `tokens` is 0 (BlockKVStorage::auxiliary_pool).
struct AuxiliaryPool {
    size_t tokens = 0, width = 0;
};

// A layer's K and V heads and their width, where one layer differs from the storage's others.
struct KVShape {
    size_t heads = 0, dim = 0;
};

class KVStorage {
public:
    virtual ~KVStorage() = default;
    virtual size_t max_blocks() const = 0;
    // Bytes retained for blocks now, and the most held across successful growths (a growth copies, so old plus new is held for a moment).
    // A growth that failed part way is not counted.
    virtual size_t allocated_bytes() const = 0;
    virtual size_t peak_bytes() const = 0;
    // Backs every block of the budget at once, so no later write grows the storage.
    virtual void back_all() = 0;
};

// The one KVStorage, which every backend's cache derives from and kv_alloc hands out (backends/kv_storage.hpp).
class BlockKVStorage;

// One sequence's history in one storage: logical block i is physical block blocks[i], `length` entries are committed, and `nq` rows of this pass belong to the sequence.
// Row b is at position length + b and attends through it, so the table must cover length + nq; `extent` is the rows' RowRun extent, 0 when unknown.
struct KVView {
    KVStorage* storage;
    const int32_t* blocks;
    size_t n_blocks;
    size_t length;
    size_t nq;
    size_t extent = 0;
    // A non-causal view's rows attend every position of the view, length + nq, as a vision encoder's rows see their whole image (docs/VISION.md, section 3).
    bool causal = true;
    // A row at position p attends only positions above p - window, 0 for all, a sliding window (Op::attention_window, docs/SPECULATIVE.md, section 11); a non-causal row still sees the view's later rows.
    size_t window = 0;
    // The positions at the view's start that hold no row: no row attends them, and a pooled layer's groups count from here (Op::attention_first, pooled_groups).
    size_t first = 0;
    // On a non-causal windowed view every row reads the view's last `window` positions, as a DSpark block reads its context and its own rows, where otherwise a row's window starts below its own position.
    bool tail_window = false;
};

// The complete groups of `c` positions among a view's first `n`, counted from its first held position (KVView::first).
inline size_t pooled_groups(size_t n, size_t first, size_t c) { return n > first ? (n - first) / c : 0; }
inline size_t pooled_groups(size_t n, const KVView& v, size_t c) { return pooled_groups(n, v.first, c); }
// The slot of group g's pooled row, the slot of c positions its last position falls in, so the row's block is one the view holds.
inline size_t pooled_slot(size_t g, const KVView& v, size_t c) { return (v.first + (g + 1) * c - 1) / c; }

// Extra terms of a causal attention's scores by query row and head: a relative bias, rel by table, and a per-head sink (docs/src/backends-backend.md, AttentionTerms).
struct AttentionTerms {
    CSlice rel;     // [rows][n_head][rank]
    CSlice table;   // [rank][extent]
    size_t rank = 0, extent = 0;
    CSlice sink;    // [rows][n_head]
};

// The query rows of a call with terms, after refusing a non-causal view and a bias without its rank, extent or slices.
inline size_t attention_terms_rows(const AttentionTerms& terms, const KVView* views, size_t n_views) {
    if (bool(terms.rank) != bool(terms.rel.buffer) || (terms.rank && (!terms.extent || !terms.table.buffer)))
        throw std::runtime_error("backend: attention terms with a bias missing its rank, extent or table");
    size_t rows = 0;
    for (size_t i = 0; i < n_views; ++i) {
        if (!views[i].causal) throw std::runtime_error("backend: attention terms on a non-causal view");
        rows = size_add(rows, views[i].nq);
    }
    return rows;
}


// DeepSeek-V4.1's storage formats as model math (quant/model_formats.hpp): the window's FP8 under a power-of-two scale per 32, the index keys' FP4 under one per 32, the entries' FP4 under an E4M3 scale per 16.
// A reader of stored rows takes f32 for rows held as F32 values and a format for rows held as its packed blocks (the cache type native).
enum class ModelFormat : uint8_t { fp8_power, fp4_power, fp4_e4m3, f32 };
// Values a block of the format holds and the bytes it packs into, one value of four bytes for f32.
inline size_t format_block_values(ModelFormat f) {
    namespace mf = quant::model_formats;
    return f == ModelFormat::fp8_power ? mf::FP8_POWER_VALUES : f == ModelFormat::fp4_power ? mf::FP4_POWER_VALUES : f == ModelFormat::fp4_e4m3 ? mf::FP4_E4M3_VALUES : 1;
}
inline size_t format_block_bytes(ModelFormat f) {
    namespace mf = quant::model_formats;
    return f == ModelFormat::fp8_power ? mf::FP8_POWER_BYTES : f == ModelFormat::fp4_power ? mf::FP4_POWER_BYTES : f == ModelFormat::fp4_e4m3 ? mf::FP4_E4M3_BYTES : 4;
}
// The 32-bit words a row of `n` values takes in the format: its whole blocks' bytes, then zero bytes to the next word.
inline size_t format_words(ModelFormat f, size_t n) {
    const size_t blocks = n / format_block_values(f);
    if (blocks * format_block_values(f) != n) throw std::runtime_error("backend: a row that is not whole blocks of its model format");
    return (size_mul(blocks, format_block_bytes(f)) + 3) / 4;
}

// Which dims of a head norm_rope_partial rotates and which way (docs/src/backends-backend.md); the default is the plain rope.
struct RopeForm {
    bool adjacent = false;
    size_t offset = 0;
    bool inverse = false;
    bool plain() const { return !adjacent && !offset && !inverse; }
};

// Several positions a row for a rope: row r's stream k is pos[r * count + k], and frequency j turns by stream of[j]'s (docs/VISION.md, section 4).
// One stream, the default, is the plain rope.
struct RopeStreams {
    size_t count = 1;
    const uint8_t* of = nullptr;
};

// The positions the groups a call pools are rotated at: for each view in order, each group its rows complete, `streams.count` positions a group (RopeStreams).
// With none a group turns at its first token's index, as a history without images has it.
struct GroupPositions {
    const uint32_t* pos = nullptr;
    RopeStreams streams{};
};

// GELU as x times the normal CDF of x, or its tanh approximation (Op::gelu).
enum class GeluForm { tanh, erf };

// The width of the linear-attention layers' causal conv, 4 in every qwen35 file; a slot carries the kConvTaps - 1 raw rows before a sequence's next token.
inline constexpr size_t kConvTaps = 4;

// The epsilon of the linear-attention layers' L2 norms of q and k, which no file carries (docs/QWEN35.md, What the converter folds).
inline constexpr float kL2NormEps = 1e-6f;

// One linear-attention layer's recurrent state for one sequence (docs/QWEN35.md, The recurrent state): K heads of k_dim and V heads of v_dim, V head j reading K head j mod k_heads.
struct StateShape {
    size_t k_heads = 0, v_heads = 0, k_dim = 0, v_dim = 0;
    // The delta rule's steps a token, each with its own key, value and beta: 1 in qwen35, 3 in nemochonk's DeltaProduct.
    size_t steps = 1;
    // The conv's channels, those of a raw projection row [q: k_heads k_dim | k: steps x k_heads k_dim | v: steps x v_heads v_dim], step-major.
    size_t channels() const { return size_add(size_mul(size_mul(1 + steps, k_heads), k_dim), size_mul(size_mul(steps, v_heads), v_dim)); }
    // Floats of each V head's matrix, laid out [K row][V column].
    size_t matrix_floats() const { return size_mul(k_dim, v_dim); }
    // Floats of a slot: every V head's matrix, V head by V head, then the conv's kConvTaps - 1 carried rows of channels(), oldest first.
    size_t slot_floats() const {
        return size_add(size_mul(v_heads, matrix_floats()), size_mul(kConvTaps - 1, channels()));
    }
};

// The recurrent state of `layers` linear-attention layers, made whole by Backend::state_alloc and never grown: one buffer per layer, holding every slot back to back, all F32.
// It refuses a buffer that cannot hold its slots, so an op resolving a slot stays inside its buffer.
class StateStorage {
public:
    StateStorage(std::vector<BufferPtr> buffers, size_t slots, const StateShape& shape,
                 const std::vector<size_t>& tail_floats = {})
        : buffers_(std::move(buffers)), slots_(slots), shape_(shape), tail_floats_(tail_floats) {
        if (!tail_floats_.empty() && tail_floats_.size() != buffers_.size())
            throw std::runtime_error("backend: state tail count differs from its layers");
        std::vector<size_t> bytes(buffers_.size());
        for (size_t l = 0; l < buffers_.size(); ++l)
            bytes[l] = size_mul(slots_, slot_bytes(l));
        for (size_t l = 0; l < buffers_.size(); ++l)
            if (!buffers_[l] || buffers_[l]->size() < bytes[l])
                throw std::runtime_error("backend: state buffer smaller than its slots");
    }
    size_t layers() const { return buffers_.size(); }
    size_t slots() const { return slots_; }
    const StateShape& shape() const { return shape_; }
    size_t slot_floats(size_t l) const {
        if (l >= buffers_.size()) throw std::runtime_error("backend: state layer outside the storage");
        return size_add(shape_.slot_floats(), tail_floats_.empty() ? 0 : tail_floats_[l]);
    }
    size_t slot_bytes(size_t l) const { return size_mul(slot_floats(l), sizeof(float)); }
    Buffer& layer(size_t l) const {
        if (l >= buffers_.size()) throw std::runtime_error("backend: state layer outside the storage");
        return *buffers_[l];
    }

private:
    std::vector<BufferPtr> buffers_;
    size_t slots_;
    StateShape shape_;
    std::vector<size_t> tail_floats_;
};

// One sequence's rows of a pass in one StateStorage: `nq` rows, in view order, continue a history of `length` tokens.
// The state is read from slot `src` and written to slot `dst`, the same slot except in a verify, and length 0 reads a zero state whatever `src` holds, so a recycled slot needs no clearing.
struct StateView {
    StateStorage* storage = nullptr;
    size_t src = 0, dst = 0;
    size_t length = 0;
    size_t nq = 0;
};

// Throws unless every view has rows, names a storage holding `layer` with slots inside it and the first view's shape, and writes a slot no other view reads or writes, so the views do not depend on their order.
// Returns the rows of all the views.
inline size_t check_state_views(const StateView* views, size_t n_views, size_t layer) {
    if (n_views && !views) throw std::runtime_error("backend: state op without views");
    size_t rows = 0;
    for (size_t i = 0; i < n_views; ++i) {
        const StateView& v = views[i];
        if (!v.storage) throw std::runtime_error("backend: state view without storage");
        if (layer >= v.storage->layers()) throw std::runtime_error("backend: state layer outside the storage");
        if (v.src >= v.storage->slots() || v.dst >= v.storage->slots())
            throw std::runtime_error("backend: state slot outside the storage");
        if (!v.nq) throw std::runtime_error("backend: state view without rows");
        const StateShape& a = v.storage->shape();
        const StateShape& b = views[0].storage->shape();
        if (a.k_heads != b.k_heads || a.v_heads != b.v_heads || a.k_dim != b.k_dim || a.v_dim != b.v_dim ||
            v.storage->slot_floats(layer) != views[0].storage->slot_floats(layer))
            throw std::runtime_error("backend: state views of different shapes");
        for (size_t j = 0; j < i; ++j) {
            const StateView& u = views[j];
            if (u.storage != v.storage) continue;
            if (u.dst == v.dst || u.dst == v.src || u.src == v.dst)
                throw std::runtime_error("backend: a state slot written by one view is used by another");
        }
        rows = size_add(rows, v.nq);
    }
    return rows;
}

// The sign signed_sqrt_gate gives a dot of zero: none, the three-way sign (0 at +0 and -0, a gate of 0.5), or kept, the zero's own sign bit as copysign takes it.
enum class ZeroSign : uint8_t { none, kept };
// Whether an mHC op reads each row's own weights (pre, post and comb), or one row's for every row.
enum class HcWeights : uint8_t { per_row, shared };
// How hc_expand reads a row's hc x hc mix: comb[source][dest] (deepseek4) or comb[dest][source] (sensenova_loop).
enum class CombOrder : uint8_t { source_dest, dest_source };
// The ops some backends lack, which a model's plan names for each part that issues one, so a backend without one refuses the model at load rather than in a pass (Backend::implements).
// sqrt_softplus_routing to sparse_attention_blocks, glu_softcap and gate_mix_sigmoid_lerp are modes of other calls, each named in docs/src/backends-backend.md beside the call it changes.
enum class Op : uint8_t { causal_conv_silu, gated_delta_rule, gated_rms_norm, norm_rope_partial, sigmoid_mul, routed_experts, mixed_experts, argmax_rows, embed_ids,
                          group_rms_norm, silu_scaled, mix_streams, inject_streams, signed_sqrt_gate, depthwise_conv, select_kv, sparse_attention,
                          layer_norm, gelu, add_bias, mix_rows, rope_streams, attention_full, hc_coeffs, hc_collapse_norm, hc_expand,
                          sparse_attention_sink, topk_rows, candidate_blocks, compress_pool, indexer_scores, model_format_qdq, model_format_pack, pool_write,
                          sqrt_softplus_routing, silu_mul_clamp, rope_forms, sigmoid_routing, glu_quick_gelu, raw_index_scores, sparse_attention_blocks, attention_window,
                          unit_rows, sigmoid_gate_rows, matmul_at_ids, chain_pick, tap_weighted_rows,
                          l2_clip, query_mix, tanh_gate_mix, depthwise_conv_ring, attention_rel_sink, glu_softcap, softcap, expert_window, copy_rows, attention_first, tanh_gate_add, gate_mix_sigmoid_lerp,
                          delta_product, norm_gate_first, clamped_relu_sq, logit_bias_routing, column_softplus };
inline const char* op_name(Op op) {
    switch (op) {
        case Op::causal_conv_silu: return "causal_conv_silu";
        case Op::gated_delta_rule: return "gated_delta_rule";
        case Op::gated_rms_norm: return "gated_rms_norm";
        case Op::norm_rope_partial: return "norm_rope_partial";
        case Op::sigmoid_mul: return "sigmoid_mul";
        case Op::routed_experts: return "routed_experts";
        case Op::mixed_experts: return "mixed_experts";
        case Op::argmax_rows: return "argmax_rows";
        case Op::embed_ids: return "embed_ids";
        case Op::group_rms_norm: return "group_rms_norm";
        case Op::silu_scaled: return "silu_scaled";
        case Op::mix_streams: return "mix_streams";
        case Op::inject_streams: return "inject_streams";
        case Op::signed_sqrt_gate: return "signed_sqrt_gate";
        case Op::depthwise_conv: return "depthwise_conv";
        case Op::select_kv: return "select_kv";
        case Op::sparse_attention: return "sparse_attention";
        case Op::layer_norm: return "layer_norm";
        case Op::gelu: return "gelu";
        case Op::add_bias: return "add_bias";
        case Op::column_softplus: return "column_softplus";
        case Op::mix_rows: return "mix_rows";
        case Op::rope_streams: return "rope_streams";
        case Op::attention_full: return "attention_full";
        case Op::hc_coeffs: return "hc_coeffs";
        case Op::hc_collapse_norm: return "hc_collapse_norm";
        case Op::hc_expand: return "hc_expand";
        case Op::sparse_attention_sink: return "sparse_attention_sink";
        case Op::topk_rows: return "topk_rows";
        case Op::candidate_blocks: return "candidate_blocks";
        case Op::compress_pool: return "compress_pool";
        case Op::indexer_scores: return "indexer_scores";
        case Op::pool_write: return "pool_write";
        case Op::model_format_qdq: return "model_format_qdq";
        case Op::model_format_pack: return "model_format_pack";
        case Op::sqrt_softplus_routing: return "sqrt_softplus_routing";
        case Op::silu_mul_clamp: return "silu_mul_clamp";
        case Op::rope_forms: return "rope_forms";
        case Op::sigmoid_routing: return "sigmoid_routing";
        case Op::glu_quick_gelu: return "glu_quick_gelu";
        case Op::raw_index_scores: return "raw_index_scores";
        case Op::sparse_attention_blocks: return "sparse_attention_blocks";
        case Op::l2_clip: return "l2_clip";
        case Op::query_mix: return "query_mix";
        case Op::tanh_gate_mix: return "tanh_gate_mix";
        case Op::depthwise_conv_ring: return "depthwise_conv_ring";
        case Op::attention_rel_sink: return "attention_rel_sink";
        case Op::glu_softcap: return "glu_softcap";
        case Op::softcap: return "softcap";
        case Op::expert_window: return "expert_window";
        case Op::copy_rows: return "copy_rows";
        case Op::attention_first: return "attention_first";
        case Op::attention_window: return "attention_window";
        case Op::unit_rows: return "unit_rows";
        case Op::sigmoid_gate_rows: return "sigmoid_gate_rows";
        case Op::matmul_at_ids: return "matmul_at_ids";
        case Op::chain_pick: return "chain_pick";
        case Op::tap_weighted_rows: return "tap_weighted_rows";
        case Op::tanh_gate_add: return "tanh_gate_add";
        case Op::gate_mix_sigmoid_lerp: return "gate_mix_sigmoid_lerp";
        case Op::delta_product: return "delta_product";
        case Op::norm_gate_first: return "norm_gate_first";
        case Op::clamped_relu_sq: return "clamped_relu_sq";
        case Op::logit_bias_routing: return "logit_bias_routing";
    }
    return "an unknown op";
}

// The most devices a tensor group holds (docs/TENSOR-SPLIT.md, section 4.6); a backend's collective sizes its storage by it.
constexpr size_t kMaxTensorWidth = 16;
// The ids argmax_part and argmax_pick carry as float values, every one exact below 2^24.
constexpr size_t kExactIds = size_t(1) << 24;

// The entry norm a group's sum takes along (Collective::sum_norm): each member's norm weight and output, the rows' runs, or `gather` alone with neither.
// `readers` are the weights of every product reading the output, each a plain product of all its rows at `runs` and `dtype`, whose twin is the only whole copy; with any other reader a caller passes none.
struct EntryNorm {
    std::vector<CSlice> w;
    std::vector<Slice> dst;
    float eps = 0.0f;
    RowRuns runs;
    bool gather = false;
    std::vector<WeightView> readers{};
    Dtype dtype = Dtype::f16;
};

// A hyper-connection mix's shape (Backend::hyper_mix), fixed for a loaded model: its weights' types, the inject's kNoInject where it makes no inject gates, and its sizes.
struct MixShape {
    static constexpr uint32_t kNoInject = ~uint32_t(0);
    uint32_t down = 0, up = 0, inject = kNoInject;
    size_t streams = 0, dim = 0, low_rank = 0;
    float eps = 0.0f;
    Dtype dtype = Dtype::f16;
};

// A tensor group's sum over backends of one kind, made once at load (docs/TENSOR-SPLIT.md, section 4.3): sum_into adds the members' partial rows (partial() says where) into every member's residual in member order.
class Collective {
public:
    virtual ~Collective() = default;
    // Where member `member` writes the partial rows of its next sum: storage the collective owns, on that member, for the rows and width it was made for.
    virtual Slice partial(size_t member) = 0;
    // The sums made so far by each route the collective has, for --verbose; empty where it has one route.
    virtual std::string report() const { return {}; }
    // Each member's residual rows, `rows` rows of `width` floats at residual[m], gain ((p0 + p1) + ...) + p(W-1) of the members' partial rows, enqueued on every member.
    virtual void sum_into(const std::vector<Slice>& residual, size_t rows, size_t width) = 0;
    // Each member's partial rows, `rows` rows of `width` floats, replaced by the sum sum_into adds, for any width the reserved rows hold.
    // `next`: the mix every member runs next, after the inject of the summed rows (Backend::inject_streams), so a backend may hold the sum for that launch; null where another op reads them.
    virtual void sum_in_place(size_t rows, size_t width, const MixShape* next = nullptr) = 0;
    // sum_into's sum fused with the next sublayer's entry norm into dst[m] against w[m] with its twin, or with `gather` the stage's last sum making every residual whole again (docs/TENSOR-SPLIT.md, section 4.3).
    // A member's residual and dst hold only its stripe after it, its twin the whole rows; false, with nothing enqueued, where the collective does not take these rows, and the caller sums and norms apart.
    virtual bool sum_norm(const std::vector<Slice>& residual, size_t rows, size_t width, const EntryNorm& e) {
        (void)residual;
        (void)rows;
        (void)width;
        (void)e;
        return false;
    }
    // The same sum from row `base` at the made width in two calls, a cut pass's other part recorded between them: in place, or added to residual[m], equal on every member, where send is given it.
    // `lane` (0 or 1) is the part's, its sums alternate send and finish and the lanes' rows do not overlap; a collective that never copies beside its work (copies_beside) is never cut and may refuse both.
    virtual void send(size_t, size_t, size_t, size_t, const std::vector<Slice>*) { throw std::logic_error("backend: a sum in two calls on a collective whose passes are not cut"); }
    virtual void finish(size_t, size_t, size_t, size_t) { throw std::logic_error("backend: a sum in two calls on a collective whose passes are not cut"); }
    // Every lane sent and not finished forgotten, its sum ordered before the members' later work, after a failure between a send and its finish.
    virtual void drop() noexcept {}
    // Whether a lane's sum of `floats` floats copies beside the members' work, so a pass cut in two parts overlaps one part's sum with the other part's work; not where the members compute as they are called.
    virtual bool copies_beside(size_t floats) const {
        (void)floats;
        return false;
    }
    // Every member done with what the last sum submitted on it (`back` 0), or the sum before it (1); nothing to wait for where the members compute as they are called.
    virtual void wait(size_t back) noexcept { (void)back; }
    // Whether one of its sums gave up waiting for a member or was cancelled for a member's failed launch, true from then on; no call throws it, so whoever reads or keeps rows asks once their tickets have retired.
    // Any thread may ask, and it waits for no later sum.
    virtual bool gave_up() noexcept { return false; }
};

// A crossing's order between the sender of a host-visible buffer and the readers copying from it on their queues, kept on the devices with no host wait (docs/MULTI-DEVICE.md, Execution structure); one a buffer, from Backend::handoff.
// begin and sent come on the sender's recording thread, take and taken on a reader's, each recorded with its queue's next submission; the host orders them, a send's sent before its takes and each served reader's taken before the next begin.
class Handoff {
public:
    virtual ~Handoff() = default;
    // Whether reader `reader` (an index into the readers handoff was given) copies through this handoff; one it does not serve takes the host path, its host waiting for the sender's submission.
    virtual bool serves(size_t reader) const = 0;
    // Whether its order is events, each crossing a device-side wait that a token pays at every round, rather than counters in host memory (docs/MULTI-DEVICE.md, stage rounds).
    virtual bool by_events() const = 0;
    // On the sender, before it writes the buffer: its queue waits until every served reader's last taken() is done.
    virtual void begin() = 0;
    // On the sender, once the host has ordered every reader's last taken() before it: whether they are all done, so a begin() now would wait for none.
    virtual bool clear() const = 0;
    // On the sender, after its writes: the rows are there for the served readers.
    virtual void sent() = 0;
    // On a served reader: its queue waits for the last sent(), then copies `bytes` at `src_off` of the buffer `src` into dst.
    virtual void take(size_t reader, Buffer& dst, size_t dst_off, const Buffer& src, size_t src_off, size_t bytes) = 0;
    // On a served reader, after its takes of one sent(): as far as this reader goes, the buffer may be written again.
    virtual void taken(size_t reader) = 0;
};

// The allocation unit a device's reading shows: the largest power of two from 256 B to 64 MiB that rounds `request` bytes to the `took` bytes a fresh allocation took, none where no unit does.
inline std::optional<size_t> allocation_unit(size_t request, size_t took) {
    for (size_t u = (size_t)64 << 20; u >= 256; u >>= 1)
        if ((request + u - 1) / u * u == took) return u;
    return std::nullopt;
}

// The units a device takes allocations in, its small pages up to kLargeFrom bytes and its large pages past it, 2 MiB each until probe reads them or where a reading gives none.
struct AllocationUnits {
    static constexpr size_t kLargeFrom = (size_t)1 << 20;
    size_t small_unit = (size_t)2 << 20, large_unit = (size_t)2 << 20;
    // `taken(bytes, n)` gives the bytes each of n fresh allocations of `bytes` took as the backend counts them, 0 where it could not tell.
    // Returns a line's text where a reading gave no unit, else nothing.
    template <typename Taken>
    std::string probe(const Taken& taken) {
        const size_t few = taken(4, 64), many = taken(kLargeFrom + 4, 4);
        const std::optional<size_t> small = allocation_unit(4, few), large = allocation_unit(kLargeFrom + 4, many);
        small_unit = small.value_or(small_unit);
        large_unit = large.value_or(large_unit);
        // A small page is never larger than a large one, so a small reading that gave no unit takes the large one's, and more bytes never round to fewer.
        small_unit = std::min(small_unit, large_unit);
        if (small && large) return "";
        return "fresh allocations took no whole allocation unit (4 bytes took " + std::to_string(few) + ", " + std::to_string(kLargeFrom + 4) + " took " + std::to_string(many) + "), so buffers to 1 MiB count in units of " +
               std::to_string(small_unit) + " bytes and larger ones of " + std::to_string(large_unit);
    }
    // The bytes an allocation of `bytes` takes in whole units.
    size_t rounded(size_t bytes) const {
        if (!bytes) return 0;
        const size_t unit = bytes > kLargeFrom ? large_unit : small_unit;
        return size_mul((bytes + unit - 1) / unit, unit);
    }
};

// A device's operations and memory; a backend takes one caller at a time, so its calls never come from two threads at once.
// What the scratch of one device's passes follows: a pass's rows and the widest shapes its layers and head run there (docs/src/backends-backend.md, PassWidths).
struct PassWidths {
    // A call of more than three matrices of one input: its width and each matrix's outputs.
    struct Group {
        size_t in = 0;
        std::vector<size_t> out;
        bool operator==(const Group& o) const { return in == o.in && out == o.out; }
    };
    size_t rows = 0;                    // a pass's rows: a prompt's batch, decode and draft rows together
    size_t reply_rows = 0;              // a server pass's decode and draft rows, which the per-row attention takes beside a prompt's, 0 outside a server
    size_t apart_rows = 0;              // the rows of a pass let in between two waves of a cached step (WavePause) where that takes more than reply_rows
    size_t heads = 0, head_dim = 0;     // the widest attention: query heads (a member's share) and their width
    bool dense_attention = false;       // some layer runs the dense attention kernel, beside any sparse or sink one
    bool relative_attention = false;    // some layer runs attention_rel_sink, whose rows split their keys into parts
    bool attention_terms = false;       // some layer runs attention with terms, whose rows keep their parts all at once
    size_t context = 0;                 // the longest view a pass reads, in positions
    size_t sparse_ids = 0;              // a sparse attention row's ids (its id stride), 0 without one
    size_t sparse_named = 0;            // a sink attention row's named entries, 0 without one
    size_t index_compression = 0;       // the indexer's positions a score, 0 without an indexer
    size_t routed = 0;                  // routed slots a row, 0 without experts
    bool expert_cache = false;          // routed layers run through the device expert cache, whose round names each entry's slot
    size_t expert_in = 0, expert_out = 0;   // a routed slot's widest input row (its act) and output row
    size_t shared_ff = 0;               // the fused routed step's shared act row, 0 without one
    size_t product_in = 0;              // the widest row a product reads
    size_t product_out = 0;             // the most outputs one product call of up to three matrices writes together, and no less than any one matrix's
    size_t draft_products = 0, draft_in = 0, draft_out = 0;   // on the head's device, an embedded drafter's widest product: its rows a pass row, their input and its outputs, 0 without one
    size_t float_out = 0;               // the most outputs one product of F32, F16 or BF16 weights writes, 0 without one (float_product_out)
    bool mxfp4 = false;                 // some product's weights are MXFP4, whose split parts take 8 bytes a value (mxfp4_product)
    bool float_head = false;            // on the head's device, the head's matrix is F32, F16 or BF16, a product of vocab outputs over logit_rows
    size_t streams = 0, mix_width = 0;  // a hyper-connection mix's streams and row, 0 without one
    size_t logit_rows = 0, vocab = 0;   // on the head's device, the logits rows a pass keeps in host memory and their width (a member's share)
    size_t dot_ids = 0, dot_width = 0, dot_groups = 0;  // on the head's device, the candidates a drafted sequence's matmul_at_ids scores, their head row's width and the sequences a chain drafts, 0 without such a drafter
    std::vector<Group> product_groups;  // the calls of more than three matrices, each of which splits as its own call would, at a member's outputs
    // Adds a call to `product_groups` once, and its input and widest matrix to the products'.
    void take(Group g) {
        if (g.out.empty() || std::find(product_groups.begin(), product_groups.end(), g) != product_groups.end()) return;
        product_in = std::max(product_in, g.in);
        product_out = std::max(product_out, *std::max_element(g.out.begin(), g.out.end()));
        product_groups.push_back(std::move(g));
    }
    size_t topk_picks = 0, topk_items = 0, topk_compression = 0;   // a topk_rows row's picks and its most scores, or the context's positions over topk_compression where that is set
};

// Where a grouped norm reads its rows: groups [0, split) from src with rows stride floats apart, the rest from `rest` with rows rest_stride apart.
// The default reads every group from contiguous rows of src; resolve fills in what a caller left out.
struct NormSource {
    CSlice rest;
    size_t split = 0, stride = 0, rest_stride = 0;
    NormSource resolve(CSlice src, size_t groups, size_t width) const {
        NormSource r = *this;
        if (!r.rest.buffer) r = {src, groups, stride, 0};
        if (!r.stride) r.stride = width;
        if (!r.rest_stride) r.rest_stride = width;
        return r;
    }
    bool contiguous(CSlice src, size_t groups, size_t width) const {
        return split == groups && stride == width && rest.buffer == src.buffer && rest.offset == src.offset;
    }
};
// A product of a grouped norm's rows, y = weight times each normed row, as matmul(weight, dst, y, groups * dim, nout, rows, runs, dtype) after the norm; no weight data, none.
// With one, the norm's dst is scratch: a backend may form the product from the sources and leave dst unwritten.
struct NormProduct {
    WeightView weight;
    Slice y;
    size_t nout = 0;
    Dtype dtype = Dtype::f16;
};
// One grouped norm of a list (group_rms_norm's items): its output, source, split source and product.
struct NormRows {
    Slice dst;
    CSlice src;
    NormSource from;
    NormProduct into;
};
// The gate of Op::tanh_gate_mix: a tanh forget and gain, or a sigmoid interpolation (Backend::tanh_gate_mix).
enum class MixForm : uint8_t { tanh, sigmoid_lerp };
// An item of tanh_gate_mix: its out, h and m rows, its packed f and g (no g for sigmoid_lerp), the norm its out then takes, if any, and its gate.
// Where forget names a weight, the call computes f and g first as forget's and gain's outputs, each of its own input of `rank` values a row in `dtype`, that input being down's grouped norm product where down is set (Backend::gate_downs).
struct GateMixItem {
    Slice out;
    CSlice h, m, f, g;
    CSlice norm = {};
    MixForm form = MixForm::tanh;
    Projection forget = {}, gain = {};
    size_t rank = 0;
    Dtype dtype = Dtype::f16;
    NormRows down = {};
    CSlice down_w = {};
};

// A product's input formed and its output stored by one descriptor each (Backend::rows_product, docs/src/backends-backend.md, Row products).
// A ring convolution with its residual, as one item of depthwise_conv's list over the slots of `layer`; a sink's convolution reads its item's rows in place of x.
struct RowConv {
    Slice out;
    CSlice x;
    DepthwiseConv conv;
    size_t layer = 0;
    const StateView* views = nullptr;
    size_t n_views = 0;
};
// A query mix (QueryMixRows) over src rows `stride` floats apart of dim-wide items, with `eps`; `before`, where set, is a mix that feeds no product, run first in the same call.
struct RowMix {
    QueryMixRows mix;
    size_t dim = 0, stride = 0;
    float eps = 0.0f;
    const QueryMixRows* before = nullptr;
};
// A tanh gate, out = (1 - tanh(f)) * h + tanh(g) * m, as tanh_gate_mix takes it.
struct RowGate {
    Slice out;
    CSlice h, m, f, g;
    size_t width = 0, out_stride = 0, h_stride = 0, m_stride = 0;
};
// An RMS norm of rows `stride` floats apart, as rms_norm_rows gives it, or with groups above 1 or a split source (`from`) as group_rms_norm over groups of width / groups.
struct RowNorm {
    Slice dst;
    CSlice src, w;
    size_t width = 0, stride = 0;
    float eps = 0.0f;
    size_t groups = 1;
    NormSource from = {};
};
// A tensor group member's handle on a sum its products push and its next source takes, which the collective that opens it defines (docs/src/backends-backend.md, Row products).
struct RowSum;
// The most planes one source forms, each gated and normed on its own from the shared stages.
inline constexpr size_t kRowPlanes = 3;
// The stages that form the rows a product reads, in this order, each optional and naming its own operands: take, conv, mix, then per plane gate and norm, then twin.
// row[j] is what items of plane j read, plane j's last stage's output; `runs` are the runs the stages take, as their own calls would.
struct RowSource {
    CSlice row[kRowPlanes] = {};
    size_t planes = 1;
    // Where set, the first stage's input is a member's partial rows, whose sum a device may take here; the base reads it as the collective left it.
    const RowSum* take = nullptr;
    const RowConv* conv = nullptr;
    const RowMix* mix = nullptr;
    const RowGate* gate[kRowPlanes] = {};
    const RowNorm* norm[kRowPlanes] = {};
    // The formed rows feed integer products, so a device may write their twins as it forms them; the base leaves the twins to the products.
    bool twin = false;
    RowRuns runs = {};
};
// What a product's store does with an item's rows: plain, glu (the pair's GLU), conv (a convolution's input), push (a member's partial) or logits (the head's product).
enum class RowStore : uint8_t { plain, glu, conv, push, logits };
// glu: this item is the gate and the next its up, act = silu_mul of the pair with `glu`, and `twin` as RowSource's; conv: `conv` reads the item's rows.
// push: the rows are a member's partial (Collective::partial) under `sum`, which a device may send to its peers as it stores them; logits: matmul_logits softcapped by `cap`, 0 for none.
struct RowSink {
    RowStore store = RowStore::plain;
    Slice act;
    Glu glu;
    bool twin = false;
    const RowConv* conv = nullptr;
    const RowSum* sum = nullptr;
    float cap = 0.0f;
};
// One projection of a row product, reading plane `plane` of the source unless it names its own input, and its store.
// With a `step` the item is that routed step (moe_step) of the row into p.out through `h`, alone in its call, and p's weight is unused.
struct RowItem {
    Projection p;
    RowSink sink;
    size_t plane = 0;
    const MoeStep* step = nullptr;
    Slice h{};
};
// The most items one row product takes.
inline constexpr size_t kRowItems = 6;

// The faults of a device's expert ring, kept apart from the ring so any thread may ask while the recording thread empties or replaces it.
class RingFaults {
public:
    // Those met and one that stands, which a word other than zero in the ring's header tells.
    uint64_t count() const noexcept {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = 0; i < n_; ++i)
            if (reinterpret_cast<const std::atomic<uint32_t>*>(words_ + i)->load(std::memory_order_acquire)) return met_ + 1;
        return met_;
    }
    // The ring's `n` words from here on; none before its memory goes.
    void watch(const uint32_t* words, size_t n) noexcept {
        std::lock_guard<std::mutex> lock(m_);
        words_ = words, n_ = n;
    }
    // The fault that stands is thrown now: it stays counted, and its words are not read again until the ring is empty (watch).
    void meet() noexcept {
        std::lock_guard<std::mutex> lock(m_);
        ++met_, n_ = 0;
    }

private:
    mutable std::mutex m_;
    const uint32_t* words_ = nullptr;
    size_t n_ = 0;
    uint64_t met_ = 0;
};

// Whether the host took over three quarters of `bound_ms`, a device's bound on waiting for it, for its part of a probe begun at `since`.
// A wait which that bound ended then says nothing of the device, and the probe tries again.
inline bool host_late(std::chrono::steady_clock::time_point since, int bound_ms) {
    return std::chrono::steady_clock::now() - since > std::chrono::milliseconds(bound_ms * 3 / 4);
}

// The other processes that hold work queues on a device, as the system lists them (Backend::other_use).
struct DeviceUse {
    int processes = 0;
    std::string names;   // "llmx pid 4711", comma separated, empty where the system does not name them to this process
    size_t bytes = 0;    // the device memory the named ones hold
};

class Backend {
public:
    virtual ~Backend() = default;

    // A collective over `members`, this backend first, every one of this backend's kind, for sums of up to `rows` rows of `width` floats; null where this backend has none on this platform.
    // `conv_reads`: the model issues ring convolutions (Op::depthwise_conv_ring), which read the rows of its sums in place, so a backend may hold every such sum for the convolution's launch from the first.
    virtual std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width, bool conv_reads = false) {
        (void)members, (void)rows, (void)width, (void)conv_reads;
        return nullptr;
    }
    // The tensor groups of `width` over `devices`, this backend first, for sums of `rows` x `summed` floats: a permutation of `devices`, each consecutive `width` a group in member order.
    // The listing where this backend times no grouping (times_groups).
    virtual std::vector<size_t> member_order(const std::vector<Backend*>& devices, size_t width, size_t rows, size_t summed) {
        (void)width, (void)rows, (void)summed;
        std::vector<size_t> order(devices.size());
        for (size_t d = 0; d < order.size(); ++d) order[d] = d;
        return order;
    }
    // Whether member_order times the groups it forms, so a grouping read from the topology alone would name an order it may undo.
    virtual bool times_groups() const { return false; }
    // The device-side order for crossings from this backend's host-visible buffers to `readers`; null where it serves none of them, and every crossing goes through the host.
    virtual std::unique_ptr<Handoff> handoff(const std::vector<Backend*>& readers) {
        (void)readers;
        return nullptr;
    }
    // The PCI root complex above the backend's device, as the system names it, which a tensor group's startup report gives; empty where there is none or the system does not say.
    virtual std::string pci_root() const { return {}; }
    // What a member of a collective over `members` members keeps of this backend's memory for each row of `width` floats a sum takes (join), which the fit counts.
    virtual size_t collective_bytes_per_row(size_t members, size_t width) const {
        (void)members, (void)width;
        return 0;
    }

    // Complete native policies, preferred first; emulation alone does not add a policy to auto's choices, and int8, never preferred, is listed last where a backend runs it.
    virtual std::vector<Dtype> native_dtypes() const { return {Dtype::f32}; }
    virtual bool emulates_dtype(Dtype) const { return false; }
    virtual std::string dtype_path(Dtype dtype) const { return dtype_name(dtype); }

    // A model's stage swaps in its own evidence, then restores the caller's on every exit.
    void swap_matrix_paths(MatrixPaths& paths) noexcept { std::swap(matrix_paths_, paths); }


    // Whether the implemented weight-reading ops support this storage type on this device, checked before a model adopts its weights.
    virtual bool supports_type(uint32_t type) const { (void)type; return false; }
    // The refusal of an op a backend does not implement, which implements() keeps every model needing it from reaching (docs/ROCM.md, Outcome and scope).
    [[noreturn]] static void lacks(Op op) { throw std::runtime_error(std::string("backend: ") + op_name(op) + " is not implemented"); }
    // Whether this backend runs `op`; one that does not refuses it by name when it is called anyway.
    virtual bool implements(Op op) const {
        (void)op;
        return false;
    }

    // While on, the ops recorded need not run in order, the caller's promise that none of them reads or writes what another writes; turned off, everything recorded before runs before what follows.
    // A rerun of many independent state layers records them so (docs/SPECULATIVE.md, section 7); a backend that computes as it records ignores it.
    virtual void unordered(bool on) { (void)on; }
    // Whether a device runs the generic kernels and the file's weight layouts in place of the kernel plan's faster kernels (--kernels generic), the reference path; a plan row gives its bits.
    virtual void generic_kernels(bool on) { (void)on; }
    // Whether a device may run reordered prompt tiles and attention lanes with their own frozen HF budget (--numerics relaxed); default exact keeps the exact sum order.
    virtual void relaxed_numerics(bool on) { (void)on; }
    // The kernel plan's record since the last reading, which clears it; empty on a backend without a plan.
    virtual KernelPaths take_kernel_paths() { return {}; }

    // The generated tokens a decode pass's products read each weight once for, past which another row costs a weight read of its own: what drafts ride on beside other requests' rows (docs/SPECULATIVE.md, section 3).
    virtual size_t decode_columns() const { return 1; }

    // Set the worker thread count hint; 0 leaves the current count unchanged.
    virtual void set_threads(int n) = 0;

    // Number of worker threads this backend will actually use (after the last set_threads, or auto-detected).
    // Reported by the CLI; a device backend returns whatever is meaningful for it, or 0.
    virtual int threads_available() const = 0;

    // Bytes this backend can still allocate for weights, caches and activations, as the device or the operating system reports them now; nothing when it cannot tell.
    // A placement across several devices is fitted against it (docs/MULTI-DEVICE.md).
    virtual std::optional<size_t> memory_available() const { return std::nullopt; }
    // The most memory_available() can come to, the device's whole memory; nothing where it states none.
    virtual std::optional<size_t> memory_total() const { return std::nullopt; }
    // Whether memory_available() counts what other processes hold on the device, so that it rises as an ended one gives its memory back, which a fit waits for (model/place.hpp, settle).
    virtual bool memory_counts_others() const { return true; }

    // The other processes computing on the device at this moment; nothing where the system does not say (docs/src/backends-devices.md, check_shared).
    virtual std::optional<DeviceUse> other_use() const { return std::nullopt; }
    // Keeps `claim` (DeviceClaim) for as long as this backend lives, past the end of its own device state.
    void hold_claim(std::shared_ptr<const void> claim) { claim_ = std::move(claim); }

    // What adopting a matrix of this quant type and shape keeps resident on this backend: its bytes, and any copy the backend makes of it, so a fit counts it.
    // `product` is a matrix products read, priced with the copy prepare_matrix makes; `repack` is one its role lets a load repack in place (Role::repack), priced at that layout, or at its rows and the copy a load keeps beside them.
    virtual size_t resident_bytes(uint32_t type, size_t nin, size_t rows, size_t bytes, bool product, bool repack = false, MatrixReader reader = MatrixReader::product) const {
        (void)type; (void)nin; (void)rows; (void)product; (void)repack; (void)reader;
        return bytes;
    }
    // The bytes alloc takes for a buffer of `bytes` as the device rounds it, so a fit counts what each cache buffer takes; never less for more bytes, since a fit takes the growth of a buffer as a difference.
    virtual size_t allocation_bytes(size_t bytes) const { return bytes; }
    // The bytes the parts of a shared buffer, such as a pass's slots, start on: a cache line, or more where the device's kernels take a buffer from coarser offsets.
    virtual size_t slice_alignment() const { return 64; }
    // Bytes each cache layer's values take beside their own in the one buffer that then holds every layer's, placed apart from the keys; 0 where each layer's values are a buffer of their own.
    virtual size_t value_room() const { return 0; }
    // The most bytes one buffer alloc makes may take as allocation_bytes gives them, past which it fails however much memory is free; none where the device states no such limit.
    virtual std::optional<size_t> allocation_limit() const { return std::nullopt; }
    // Makes the copy resident_bytes counts for a product matrix of `rows` rows of `nin`, once as the model is built, so no pass makes it; later writes into the matrix keep it current.
    virtual void prepare_matrix(WeightView weight, size_t nin, size_t rows) { (void)weight; (void)nin; (void)rows; }
    // Repacks a marked product matrix in place into the layout resident_bytes priced, or keeps the copy it priced beside the rows, once its rows are whole, at once or at the write that completes a streamed upload.
    // Says whether the matrix takes that layout; a repacked matrix takes no later writes.
    virtual bool repack_matrix(WeightView weight, size_t nin, size_t rows, MatrixReader reader = MatrixReader::product) { (void)weight; (void)nin; (void)rows; (void)reader; return false; }
    // A resident gate and up pair, or the down stack alone with an empty second view. Stacks keep their byte count and a pair changes together.
    virtual bool repack_experts(WeightView, WeightView, size_t, size_t, size_t, size_t) { return false; }
    // The dtype a run's products take on this backend, given before its fit and its build, so a copy only that dtype reads is counted and made for that run alone, and not at all without `copies`.
    // Returns whether the backend counts and makes such copies under these settings, none by default.
    virtual bool set_run_dtype(Dtype dtype, bool copies) { (void)dtype; (void)copies; return false; }
    // Maximum extra device bytes repacks and side copies may take beyond file rows, from leftover memory after the generic fit (SIZE_MAX for unbounded).
    virtual void set_repack_budget(size_t bytes) { (void)bytes; }

    // Host memory the backend holds for its own use, such as staging for uploads, which counts against the host rather than against memory_available().
    virtual size_t host_resident() const { return 0; }

    // Whether memory_available() is the host's free memory, which the host tier and the rest of the host share, as the CPU's is.
    virtual bool memory_is_host() const { return false; }

    // Whether Memory::host_visible buffers are host memory the device reads in place, so they take none of memory_available() and a fit counts them with the host's (held_bytes).
    virtual bool visible_on_host() const { return false; }

    // Whether adopt() reads the caller's memory in place rather than copying it into the backend's own, so weights placed here cost no memory of this backend.
    virtual bool reads_in_place() const { return false; }

    // Whether this backend is the CPU itself, so experts placed on the CPU beside it are already where they run; a device may read in place and still not be the CPU.
    virtual bool is_cpu() const { return false; }

    // Whether this backend builds a kernel on its first launch, so the first pass of each shape pays the build; a server warms such a backend's shapes before it serves (docs/SERVER.md, Warm-up).
    virtual bool builds_on_first_use() const { return false; }

    // Prompt rows a pass takes on this backend, as a member of a tensor group of `width` in a split of `stages`, where the caller names none and the fit leaves room for them (plan_placement); 0 leaves the model's default.
    virtual size_t prompt_rows(size_t /*width*/, size_t /*stages*/) const { return 0; }

    // The widest pass of prompt rows that still reads a prompt faster here, which the fit tries first and halves down to prompt_rows (plan_placement); 0 names none above prompt_rows.
    virtual size_t prompt_rows_most(size_t /*width*/, size_t /*stages*/) const { return 0; }

    // What makes this backend's arithmetic its own, as text: with the same build, two backends of one identity give the same bits for the same work at the same row classes (docs/design/DISK-TIER.md, The entry file).
    // A backend that cannot say gives an identity no other backend shares.
    virtual std::string identity() const { return "unknown " + std::to_string((uintptr_t)this); }

    // How the device's queue was chosen, for --verbose; empty where there was no choice.
    virtual std::string queue_report() const { return {}; }
    // The driver's statistics for every kernel the backend has compiled, one line each, for --profile; empty where the device reports none.
    virtual std::string kernel_statistics() const { return {}; }

    // The class of rows of this RowRun extent: rows of two extents of one class take the same arithmetic in every op of this backend, so they give the same bits.
    // A backend claims only what it proves, so by default every extent is a class of its own (docs/SPECULATIVE.md, section 1).
    virtual size_t row_class(size_t extent) const { return extent; }

    // Where a backend made to time its work (make_backend's diagnostics) held its caller since it was made, in milliseconds: waiting on tickets, for a free command slot and for staging, and in uploads (write) apart from those waits.
    // A backend that computes as it records never waits, and one not made to time its work reports nothing.
    struct HostTimes {
        double ticket_ms = 0, slot_ms = 0, staging_ms = 0, write_ms = 0;
        double launch_ms = 0;   // in the runtime's calls that issue held work to the device, where a backend holds work (the GPU core)
    };
    virtual HostTimes host_times() const { return {}; }
    // Device time per kernel since the last reading, on a backend made to time its work, which waits for its queue to read it; empty where the backend keeps none.
    // `kernels` names the output head's (matmul_logits) with " head" after the kernel's, `dispatches` counts the kernels timed, and `gaps` holds the device time between each timed op's end and the next one's start, 0 where they overlap.
    struct KernelTimes {
        std::vector<std::pair<std::string, double>> kernels;
        size_t dispatches = 0;
        std::vector<double> gaps;
        size_t unresolved = 0;  // timed ops whose events gave no time, left out of kernels so a short reading is not taken for a short interval
        bool coarse = false;   // the device's events misplace a few microseconds, so fills and kernels that short are not measured
        size_t ops = 0, untimed = 0;   // the ops timed, and those past a backend's cap on the ops a reading times, which it counts but does not time
    };
    virtual KernelTimes kernel_times() { return {}; }
    // The graph runs launched and built since the last reading, where the backend launches its kernels in runs (docs/src/backends-gpu.md, Runs); zeros elsewhere.
    virtual std::pair<size_t, size_t> take_runs() { return {0, 0}; }
    // The device time of the work recorded since the last call, in milliseconds, by timestamps on a backend made to time its work, which waits for its queue to read them; negative where the backend keeps none.
    virtual double device_ms() { return -1.0; }
    // The time the device was held by submissions a+1 through b, in milliseconds: each from its first operation after its waits on other devices to its last, asked after b retired without waiting; negative once the backend no longer keeps them.
    virtual double busy_ms(Ticket a, Ticket b) = 0;
    // The last ticket submit handed out, which busy_ms takes as `a` to time the submissions after it.
    virtual Ticket last_ticket() const noexcept = 0;

    // The scratch passes of widths `w` take on this backend beside weights, caches and activations, such as split partials and merge state, rounded as the device allocates it; the fit prices it and reserve_scratch makes it.
    virtual size_t scratch_bytes(const PassWidths& w) const {
        (void)w;
        return 0;
    }
    // Makes the scratch scratch_bytes(w) prices, once as a model is built, so no pass grows it.
    virtual void reserve_scratch(const PassWidths& w) { (void)w; }
    // Memory a fit leaves free beside the scratch, out of the `free` bytes the fit read: what the device's runtime takes as passes run, which ignores `free`, or on the host a share of it (CpuBackend::host_reserve).
    virtual size_t memory_kept(size_t free) const {
        (void)free;
        return 0;
    }

    // Invoke once on the caller and complete all cleanup before returning.
    virtual void run_prefill(const std::function<void()>& work) { work(); }

    // Zero-filled backend storage.
    virtual BufferPtr alloc(size_t bytes, Memory where = Memory::device) = 0;

    // Makes the pinned memory through which this backend moves Memory::host buffers, which the first such copy makes otherwise, holding up the device; a caller that will keep such buffers asks at its load.
    virtual void ready_plain() {}

    // Make src reachable by this backend's ops.
    // A backend that reads in place (reads_in_place) borrows src for the returned buffer's life and does not read it inside adopt; one that copies has consumed src when adopt returns, so the caller may release it then.
    virtual BufferPtr adopt(const void* src, size_t bytes) = 0;
    // A weight whose `bytes` at src are also the bytes at `offset` of `file`: a backend that reads in place may read the parts an op uses from the file instead, and any other adopts src.
    virtual BufferPtr adopt_file(const void* src, size_t bytes, std::shared_ptr<const format::FileReader> file, uint64_t offset) {
        (void)file, (void)offset;
        return adopt(src, bytes);
    }

    // Storage for a weight the caller fills with write before any op reads it; it need not be zeroed, and the backend keeps it as it keeps an adopted weight.
    virtual BufferPtr alloc_weight(size_t bytes) { return alloc(bytes); }

    // A buffer over the caller's page-aligned memory that copy and copy_rows read from in place, or null where this backend cannot read it so.
    // The caller keeps the memory for the buffer's life and leaves it unchanged until the copies out of it retire.
    virtual BufferPtr wrap_host(void* memory, size_t bytes) {
        (void)memory;
        (void)bytes;
        return nullptr;
    }

    // For a device of a placement over several: between its submissions the device waits on itself rather than going idle, so its clock stays up while another device runs its part of a pass (docs/MULTI-DEVICE.md).
    // Each true adds a holder and each false removes one, so a backend kept by several models holds while any asks; a backend without such a wait ignores it, and false must not throw.
    virtual void hold_between_submissions(bool on) { (void)on; }

    // Ops enqueue on one stream; submit() flushes and returns a monotonic ticket, and wait(t) retires that submission and everything before it.
    // Results require wait(), sync() or read(); CPU ops complete eagerly (docs/DEVICE-EXECUTION.md).
    virtual Ticket submit() = 0;
    // The copy() calls enqueued between begin_beside and submit_beside run beside the device's other work, after what is already enqueued but for a write() to a plain buffer they read, which needs a sync() first (docs/src/backends-backend.md).
    // Later work does not wait for them, so a caller releases nothing they touch until the ticket is done; write() and read() stay outside, since their staging is freed in submit() order.
    virtual void begin_beside() {}
    virtual Ticket submit_beside() { return submit(); }
    // Whether copies between begin_beside and submit_beside run on a second stream, beside later work, rather than in order with it.
    virtual bool runs_beside() const { return false; }
    // Work enqueued after this call waits on the device for submission t of submit_beside to retire, without the host waiting; a backend whose submissions all run in order has nothing to wait for.
    virtual void wait_device(Ticket t) { (void)t; }
    // Retirement cannot throw, since callers release storage afterward, and a backend is one thread's: every call is by the recording thread, but wait(t) of a submitted ticket may come from another (docs/SERVER.md, the round).
    // A group's queue calls may be made on a thread of their own, which a ticket is waited for on first; a ticket whose call failed there retires without its work.
    virtual void wait(Ticket t) noexcept = 0;
    // The waits that last past their limit, which any thread may ask while they go on.
    LongWaits long_waits;
    // The time the system's driver has kept the device's queues of this process stopped, which any thread may ask.
    HeldQueues held_queues;
    // After wait(t), before reading in place what submission t wrote: throws where its call failed, so no result of a failed submission is read.
    virtual void raise(Ticket t) { (void)t; }
    // Faults of the expert ring, which spoil the rows of every pass on the device since and not of one submission: those met and one that still stands.
    // Any thread may ask, and a fault behind a retired ticket is in the answer (Model::rows_lost); raise(t) leaves it standing.
    uint64_t faults() const noexcept { return ring_faults.count(); }
    RingFaults ring_faults;
    // A standing fault's ring emptied, on the recording thread or with none recording, with what caused it, empty where none stood; throws where that failed, the ring then serving no step.
    virtual std::string clear_faults() { return {}; }
    // Whether submission t has retired, asked without waiting where the backend can tell; any thread may ask, as it may wait.
    // It may read not done for a retired ticket while another thread is still in wait(t), so a caller asks again rather than treating false as final.
    virtual bool done(Ticket t) noexcept {
        wait(t);
        return true;
    }
    // Also retires work behind no ticket, including on failure paths.
    virtual void sync() noexcept = 0;

    // Copy to host memory after retiring earlier ops, throwing a failed submission's failure first; logits can instead use host_visible storage after a wait and raise.
    virtual void read(const Buffer& src, size_t off, void* dst, size_t bytes) = 0;

    // Storage to storage, within this backend. The KV cache grows with it.
    virtual void copy(Buffer& dst, size_t dst_off,
                      const Buffer& src, size_t src_off, size_t bytes) = 0;

    // Enqueue a host-to-storage copy, consuming the source before returning so callers can reuse staging immediately.
    virtual void write(Buffer& dst, size_t off, const void* src, size_t bytes) = 0;

    // Y[b*nout + o] = dot(row_o, X + b*nin) for all b in [0,nbatch) and o in [0,nout); X and Y are row-major with nbatch rows.
    // `type` is the quant type the registry is keyed by (the GGUF id), so every block format gets the batched path.
    virtual void matmul(WeightView weight, CSlice X,
                        Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) = 0;

    // The output head: its results are the logits a caller reads directly, so a backend may keep more precise activations for it than for the projections inside the layers.
    // A cap above 0 softcaps the logits as softcap does, which a device may apply before its logits leave device memory.
    virtual void matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch,
                               RowRuns runs = {}, Dtype dtype = Dtype::f16, float cap = 0.0f) {
        matmul(weight, X, Y, nin, nout, nbatch, runs, dtype);
        if (cap != 0.0f) softcap(Y, size_mul(nout, nbatch), cap);
    }

    // Y += W X, the projection whose output joins the residual stream: the model asks for the sum and each backend produces it its own way.
    // The CPU computes the product into scratch and adds; a device folds the add into the matmul's store, one dispatch fewer per projection.
    virtual void matmul_add(WeightView weight, CSlice X,
                            Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) = 0;

    // Gather `count` rows of an embedding table into `dst`, row-major, `nin` floats each; an id of `nrows` or more writes a zero row, as a member of a split table gathers the ids it does not hold.
    // This is an op rather than a model-side read because the table is a Buffer: a device backend holds it in its own memory and the model cannot address it.
    virtual void embed(Slice dst, WeightView weight,
                       size_t nin, size_t nrows, const uint32_t* ids,
                       size_t count) = 0;

    // embed with the ids read on the device, `count` 32-bit integers in float-sized slots at `ids`, as a draft chain feeds a drafted token back (docs/SPECULATIVE.md, section 7): an id of `nrows` or more writes a zero row.
    virtual void embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) {
        (void)dst; (void)weight; (void)nin; (void)nrows; (void)ids; (void)count;
        lacks(Op::embed_ids);
    }

    // For each of `rows` rows of `n` logits, the id of the largest, ties to the lowest, as a 32-bit integer in a float-sized slot of `ids`.
    // It is `n` where the largest is not finite or a logit is NaN, or where the row's id in `after`, when given, is `n` or more; `skip`, where below `n`, is passed over as if the row lacked it (detail::argmax in inference/sampler.hpp).
    virtual void argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) {
        (void)ids; (void)logits; (void)rows; (void)n; (void)after; (void)skip;
        lacks(Op::argmax_rows);
    }
    // argmax_rows over a vocabulary split into slices on several devices, around a sum of the candidates (docs/src/backends-backend.md).
    // argmax_part writes a row's (largest, its id as a float value, NaN or +inf flag) at slot `slot` of `slots` and zeros in the others; the row's id `skip` is passed over where the slice holds it.
    virtual void argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) {
        (void)cands; (void)logits; (void)rows; (void)n; (void)first; (void)slot; (void)slots; (void)skip;
        lacks(Op::argmax_rows);
    }
    // The slice's own id that argmax_part passes over for the row's id `skip`, `n` where the slice of `n` ids from `first` does not hold it.
    static size_t part_skip(size_t skip, size_t first, size_t n) { return skip >= first && skip - first < n ? skip - first : n; }
    // argmax_pick gives each row's id from its summed candidates as argmax_rows gives it over the whole row of `n`.
    virtual void argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after = {}) {
        (void)ids; (void)cands; (void)rows; (void)slots; (void)n; (void)after;
        lacks(Op::argmax_rows);
    }

    // Independent projections of the same X, or of an item's own input of the same shape (Projection::in); outputs must not overlap each other, any input, or any weights.
    // Outputs are observable after wait(), sync() or read(), as for matmul.
    virtual void matmul_group(std::initializer_list<Projection> projections,
                              CSlice X, size_t nin, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) {
        for (const auto& p : projections) {
            if (!p.weight.data.buffer) throw std::runtime_error("backend: projection without storage");
            matmul(p.weight, input_of(p, X), p.out, nin, p.rows, nbatch, runs, dtype);
        }
    }
    // True where an item reads its own input (Projection::in): a backend without a grouped build for it takes the base's call per projection.
    static bool own_inputs(std::initializer_list<Projection> projections) {
        for (const auto& p : projections)
            if (p.in.buffer) return true;
        return false;
    }

    // Up to kRowItems projections of the rows `src` forms, each stored as its sink says (RowSource, RowSink); outputs as matmul_group's, and nin the formed rows' width.
    // The base runs the stages, the products and the stores as today's separate calls, and a device may fuse any of them where it gives the same bits; no pointer is kept past the call.
    void rows_product(const RowSource& src, std::initializer_list<RowItem> items, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) {
        rows_product_items(src, items.begin(), items.size(), nin, rows, runs, dtype);
    }

    virtual KVLayout kv_layout() const = 0;

    // Allocates block-backed K/V up to max_tokens, each layer at n_head_kv and head_dim or at its own optional layer shape (BlockKVStorage::shapes).
    // Optional auxiliary widths specify F32 values per token for each layer, and pools the pooled rows each layer's blocks also keep (AuxiliaryPool); a layer of no heads holds those rows alone.
    virtual std::unique_ptr<BlockKVStorage> kv_alloc(size_t layers, size_t n_head_kv,
                                                size_t head_dim, size_t max_tokens,
                                                KVType k_type = KVType::f32,
                                                KVType v_type = KVType::f32,
                                                const std::vector<size_t>& auxiliary_widths = {},
                                                const std::vector<AuxiliaryPool>& auxiliary_pools = {},
                                                const std::vector<KVShape>& layer_shapes = {}) = 0;

    // Store token-major [rows, n_head_kv, head_dim] rows, laid out in view order: view v owns the next views[v].nq rows, which go to positions length to length + nq of its sequence, and several views carry several sequences in one call.
    virtual void kv_write(size_t layer, const KVView* views, size_t n_views,
                          CSlice k, CSlice v, CSlice auxiliary = {}) = 0;

    // Causal GQA: Q/out are [rows, n_head, head_dim] in the same view order, and row b of view v attends through views[v].length + b.
    // A device backend gets every sequence of the pass in one launch; `terms`, where given, adds AttentionTerms to the causal softmax.
    virtual void attention(CSlice Q, size_t layer, const KVView* views,
                           size_t n_views, Slice out,
                           int n_head, int n_head_kv, int head_dim, const AttentionTerms* terms = nullptr) = 0;
    // Attention whose output is then gated in place by sigmoid_mul over `rows` rows, the gate read at its strides as sigmoid_mul reads it; a backend may skip what only the ungated output needed.
    struct OutputGate {
        CSlice gate;
        size_t rows, stride, head_stride;
        RowRuns runs;
    };
    virtual void gated_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g,
                                 const AttentionTerms* terms = nullptr) {
        attention(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim, terms);
        output_gate(out, (size_t)n_head, (size_t)head_dim, g);
    }

    // A gated attention layer from its projections: q and k normed per head and rotated over rope_dim, k and v written to the cache, then gated_attention (docs/QWEN35.md).
    // raw holds each head's q and gate 2 * head_dim apart; q and k receive the formed heads, which a backend that forms them on chip may leave unwritten.
    struct GatedLayer {
        Slice q;
        CSlice raw;
        Slice k;
        CSlice v;
        size_t rope_dim;
        CSlice q_w, k_w;
        float eps;
        CSlice cos, sin;
        const uint32_t* pos;
        RopeStreams streams;
    };
    virtual void gated_attention_layer(const GatedLayer& in, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g) {
        const size_t D = (size_t)head_dim, Hq = (size_t)n_head, Hkv = (size_t)n_head_kv;
        norm_rope_partial(in.q, in.raw, g.rows, g.stride, g.head_stride, Hq, D, in.rope_dim, in.q_w, in.eps, in.cos, in.sin, in.pos, RopeForm{}, in.streams);
        norm_rope_partial(in.k, in.k, g.rows, Hkv * D, D, Hkv, D, in.rope_dim, in.k_w, in.eps, in.cos, in.sin, in.pos, RopeForm{}, in.streams);
        kv_write(layer, views, n_views, in.k, in.v);
        gated_attention(in.q, layer, views, n_views, out, n_head, n_head_kv, head_dim, g);
    }

    struct IndexArgs {
        size_t heads, dim, rope_dim, compression, budget;
        float eps;
        // The most positions a row may see and still take every one: all its groups fit the budget, so its ids are its visible positions in order.
        size_t whole() const { return (budget / compression + 1) * compression - 1; }
    };
    // Q is already normalized and rotated; the groups each view's rows complete are pooled first (pool_kv), and every complete group's pooled key is read from the auxiliary blocks.
    // Output is U32 token IDs in chronological order, padded with UINT32_MAX to budget + compression - 1 per row; equal scores prefer the earlier group.
    virtual void select_kv(CSlice, size_t, const KVView*, size_t, Slice,
                           const IndexArgs&, CSlice, CSlice, CSlice, const GroupPositions& = {}) {
        lacks(Op::select_kv);
    }
    // The complete groups the views' rows complete, their raw auxiliary keys averaged, normalized and rotated at the group's first position, into their pooled rows of the auxiliary blocks (BlockKVStorage::auxiliary_pool).
    // select_kv pools its own rows' groups; a caller that writes a pooled layer's auxiliary rows without selecting them pools them here, so every complete group of a history has its row.
    virtual void pool_kv(size_t, const KVView*, size_t, const IndexArgs&, CSlice, CSlice, CSlice, const GroupPositions& = {}) {
        lacks(Op::select_kv);
    }

    // Causal GQA over chronological unique U32 IDs, id_stride slots per query and id group in view order; padding and IDs outside the causal prefix are ignored, and an empty selection yields zeros.
    // A row's groups of ids are group-major, KV head h reading group h / (n_head_kv / groups), and an id names block_size positions in order (Op::sparse_attention_blocks where either is above 1).
    virtual void sparse_attention(CSlice, size_t, const KVView*, size_t, CSlice, size_t, Slice, int, int, int, size_t /*groups*/ = 1, size_t /*block_size*/ = 1,
                                  size_t /*dense*/ = 0) {
        lacks(Op::sparse_attention);
    }
    // Sparse attention whose output is then gated in place by sigmoid_mul over g.rows rows, matching gated_attention; a backend may fuse the gate and its activation twin into the merge.
    virtual void gated_sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out,
                                        int n_head, int n_head_kv, int head_dim, const OutputGate& g,
                                        size_t groups = 1, size_t block_size = 1, size_t dense = 0) {
        sparse_attention(Q, layer, views, n_views, ids, id_stride, out, n_head, n_head_kv, head_dim, groups, block_size, dense);
        output_gate(out, (size_t)n_head, (size_t)head_dim, g);
    }

    // dst[i] = src[i] * rsqrt(mean(src^2) + eps) * w[i]  (RMS norm), the one-row case of rms_norm_rows.
    void rms_norm(Slice dst, CSlice src, CSlice w, size_t n, float eps) {
        rms_norm_rows(dst, src, w, 1, n, n, eps);
    }

    // The batched forms below exist so the model layer holds no elementwise loops and needs no host parallelism of its own.
    // Each is one call per layer instead of one per row (or per head, per row), which is what makes the graph expressible on a device: see docs/ROADMAP.md #4a.

    // RMS norm of `rows` rows of `n` floats against a shared weight, row r at src/dst + r*stride, src and dst aliasing only if identical.
    // `runs`, when given, are those of the matmul that reads dst next, so a device can write dst's activations in the form that matmul's kernel reads.
    virtual void rms_norm_rows(Slice dst, CSlice src, CSlice w,
                               size_t rows, size_t n, size_t stride, float eps, RowRuns runs = {}) = 0;

    // Per-head RMS norm over `head_dim` floats, then RoPE on `rope_dim` of them in `form`, pair j at pos[r] in `cos`/`sin` tables of rope_dim / 2 entries a position, without the norm where `w` has no buffer.
    // Head h of row r starts at src + r * src_stride + h * src_head_stride, dst may alias src only if identical and contiguous, and `streams` give a row several positions (docs/src/backends-backend.md).
    virtual void norm_rope_partial(Slice /*dst*/, CSlice /*src*/, size_t /*rows*/, size_t /*src_stride*/, size_t /*src_head_stride*/,
                                   size_t /*heads*/, size_t /*head_dim*/, size_t /*rope_dim*/, CSlice /*w*/, float /*eps*/,
                                   CSlice /*cos*/, CSlice /*sin*/, const uint32_t* /*pos*/, const RopeForm& /*form*/, RopeStreams /*streams*/ = {}) {
        lacks(Op::norm_rope_partial);
    }

    // Normalize and rotate q and k in place over the whole head, then write k and v into the views' KV blocks using the primitive ops' row layouts.
    // A device may fuse these consecutive ops; k must still hold its normalized, rotated rows afterward.
    struct RopeArgs {
        CSlice cos, sin;
        size_t half;
        const uint32_t* pos;
        float eps;
    };
    virtual void norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w,
                              Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                              const RopeArgs& rope, size_t rows, size_t layer,
                              const KVView* views, size_t n_views) {
        const size_t dim = 2 * rope.half;
        norm_rope_partial(q, q, rows, q_stride, dim, n_head, dim, dim, q_w, rope.eps, rope.cos, rope.sin, rope.pos, backend::RopeForm{});
        norm_rope_partial(k, k, rows, kv_stride, dim, n_head_kv, dim, dim, k_w, rope.eps, rope.cos, rope.sin, rope.pos, backend::RopeForm{});
        kv_write(layer, views, n_views, k, v);
    }
    // Partial norm-rope on strided Q, dense K, and an optional indexer query (when n_head_iq > 0), plus kv_write with optional auxiliary rows.
    struct NormRopeKvAux {
        Slice q;
        CSlice q_src;
        size_t q_src_stride, q_src_head_stride;
        size_t n_head, head_dim;
        CSlice q_w;
        Slice k;
        CSlice v;
        size_t n_head_kv;
        CSlice k_w;
        Slice iq;
        size_t n_head_iq, iq_dim;
        CSlice iq_w;
        CSlice auxiliary;
        size_t rope_dim;
        float eps;
        CSlice cos, sin;
        const uint32_t* pos;
        RopeStreams streams;
    };
    virtual void norm_rope_kv_aux(const NormRopeKvAux& a, size_t rows, size_t layer, const KVView* views, size_t n_views) {
        norm_rope_partial(a.q, a.q_src, rows, a.q_src_stride, a.q_src_head_stride, a.n_head, a.head_dim, a.rope_dim,
                          a.q_w, a.eps, a.cos, a.sin, a.pos, RopeForm{}, a.streams);
        norm_rope_partial(a.k, a.k, rows, a.n_head_kv * a.head_dim, a.head_dim, a.n_head_kv, a.head_dim, a.rope_dim,
                          a.k_w, a.eps, a.cos, a.sin, a.pos, RopeForm{}, a.streams);
        if (a.n_head_iq)
            norm_rope_partial(a.iq, a.iq, rows, a.n_head_iq * a.iq_dim, a.iq_dim, a.n_head_iq, a.iq_dim, a.rope_dim,
                              a.iq_w, a.eps, a.cos, a.sin, a.pos, RopeForm{}, a.streams);
        kv_write(layer, views, n_views, a.k, a.v, a.auxiliary);
    }

    // The vision encoder's ops (docs/VISION.md, section 3), which a backend declares through implements.
    // LayerNorm of `rows` rows of `n` floats, row r at src/dst + r*stride: the mean and biased variance of the row, then (x - mean) / sqrt(var + eps) * w + b.
    virtual void layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) {
        (void)dst; (void)src; (void)w; (void)b; (void)rows; (void)n; (void)stride; (void)eps;
        lacks(Op::layer_norm);
    }
    // dst[i] = gelu(src[i]) in the given form.
    virtual void gelu(Slice dst, CSlice src, size_t n, GeluForm form) {
        (void)dst; (void)src; (void)n; (void)form;
        lacks(Op::gelu);
    }
    // dst row r += bias, `rows` rows of `width` floats; given a `scale` of `width` floats, each row becomes (row + bias) * scale, a layer scale on a product's output.
    virtual void add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale = {}) {
        (void)dst; (void)bias; (void)rows; (void)width; (void)scale;
        lacks(Op::add_bias);
    }
    // dst[j] = the sum of log(1 + exp(src[r * width + j])) over `rows` rows, one or more, and of dst[j] too with `join`: 1 - exp(-dst[j]) is then the chance that any row takes j where src holds logits of independent rows.
    virtual void column_softplus(Slice dst, CSlice src, size_t rows, size_t width, bool join) {
        (void)dst; (void)src; (void)rows; (void)width; (void)join;
        lacks(Op::column_softplus);
    }
    // dst row r += the sum over k of weight[r*taps + k] times table row idx[r*taps + k], the taps taken in order; a row past `table_rows` is refused.
    virtual void mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) {
        (void)dst; (void)table; (void)width; (void)table_rows; (void)idx; (void)weight; (void)rows; (void)taps;
        lacks(Op::mix_rows);
    }

    // dst[i] = silu(gate[i]) * up[i], the SwiGLU elementwise stage, or with a limit L > 0 silu(min(gate[i], L)) * clamp(up[i], -L, L) (docs/DEEPSEEK4.md, section 4.2), 0 clamping nothing, then `glu.form`'s GLU (Glu).
    // `runs`, when given, group dst's rows of n / rows floats, `rows` being the last run's end, by prompt as matmul's runs do, for the matmul that reads dst next, as for rms_norm_rows.
    virtual void silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs = {}) = 0;

    // x[i] = cap tanh(x[i] / cap) over n floats, a model's final logit softcap.
    virtual void softcap(Slice x, size_t n, float cap) {
        (void)x; (void)n; (void)cap;
        lacks(Op::softcap);
    }

    // dst = relu(cap tanh(src / cap))^2 over n floats, nemochonk's clamped squared ReLU; dst may equal src.
    virtual void clamped_relu_sq(Slice dst, CSlice src, size_t n, float cap) {
        (void)dst; (void)src; (void)n; (void)cap;
        lacks(Op::clamped_relu_sq);
    }

    // dst[i] += src[i], the residual add.
    virtual void add(Slice dst, CSlice src, size_t n) = 0;

    // dst row i = src row rows[i], `width` floats each.
    // Compacts the rows of a pass that want logits, which a batch mixing prefill and decode entries leaves non-contiguous, so the output head runs once over exactly those rows.
    virtual void gather_rows(Slice dst, CSlice src, size_t width,
                             const uint32_t* rows, size_t count) = 0;

    // Mixture of experts (docs/EXECUTION.md): a layer's router scores pick `k` of `n_expert` experts per token row, slot j of row r being entry r*k + j.
    // `ids` holds the chosen experts as 32-bit integers in float-sized slots, so they live in the activation arena and never leave the device.
    struct Routing {
        CSlice ids, weights;
        size_t k, n_expert;
        // Where `ids` are slots of a pool of `n_expert`: each entry's own expert of `experts`, which a grouped call groups by, and the slots the layer lists.
        // The pool's size says nothing of a call's work, so no choice of a kernel reads it.
        CSlice own{};
        size_t experts = 0, most = 0;
        // The experts a call's entries are taken to spread over, for the choice of a build alone: a closed layer has experts on the card beyond its list (ExpertLend::stays).
        size_t distinct() const { return most ? most : n_expert; }
        CSlice groups() const { return own.buffer ? own : ids; }
        size_t group_count() const { return own.buffer ? experts : n_expert; }
        // The most groups of at most `chunk` entries of one expert that `entries` entries make, whichever experts they read: a grouping's room.
        size_t group_room(size_t entries, size_t chunk) const { return (entries + std::min(group_count(), entries) * (chunk - 1)) / chunk; }
        // The same routing from entry `first` on.
        Routing at(size_t first) const {
            Routing r = *this;
            r.ids.offset += first;
            if (r.own.buffer) r.own.offset += first;
            return r;
        }
    };

    // The id of a pick where a row has no candidate: its probabilities are not finite, from a NaN or infinite score or every score -inf.
    static constexpr uint32_t kNoExpert = 0xffffffffu;
    // A probability below FLT_MIN counts as 0, so such picks go by lower id whatever a device's denormal mode; HF orders them by value, which changes no output, since their weights are below 1e-38.


    // For each of `rows` rows of `scores` (n_expert floats each), the k experts the rule ranks highest, the highest first and ties to the lower id, with their weights.
    // A row without a candidate gives k picks of kNoExpert with weights 0: under softmax its probabilities are not finite, under sqrt_softplus and sigmoid a score + bias is not.
    virtual void route_experts(CSlice /*scores*/, size_t /*rows*/, size_t /*n_expert*/, size_t /*k*/, const RouteRule& /*rule*/,
                               Slice /*ids*/, Slice /*weights*/) {
        lacks(Op::routed_experts);
    }

    // Routed projections of one X: entry e = r*k + j of projection p is out[e*rows_p + o] = dot(row o of expert ids[e], X row r), for up to three projections, an entry of kNoExpert left unwritten.
    // A projection's data holds its n_expert matrices of `rows` rows each back to back; `runs` are matmul's, over the `nrows` token rows.
    virtual void matmul_experts(std::initializer_list<Projection> /*projections*/, CSlice /*X*/, size_t /*nin*/,
                                size_t /*nrows*/, const Routing& /*routing*/, RowRuns /*runs*/ = {}, Dtype /*dtype*/ = Dtype::f16) {
        lacks(Op::routed_experts);
    }

    // The routed projection whose output joins the residual stream: Y row r += sum over j in order of weights[e] * dot(expert ids[e], X row e), e = r*k + j, an entry of kNoExpert adding nothing.
    // The weighted sum is formed first and then added, so a row's result does not depend on how its slots were computed; with `from`, each row of Y is first its first nout floats (repeat_row), which a device may read in the sum's launch.
    virtual void matmul_experts_add(WeightView /*weight*/, CSlice /*X*/, Slice /*Y*/, size_t /*nin*/, size_t /*nout*/,
                                    size_t /*nrows*/, const Routing& /*routing*/, RowRuns /*runs*/ = {}, Dtype /*dtype*/ = Dtype::f16,
                                    const Buffer* /*from*/ = nullptr) {
        lacks(Op::routed_experts);
    }

    // DeepSeek-V4.1's grouped output projection, matmul_experts at k = 1 over each row's groups, group_ids naming each pair's group (docs/src/backends-backend.md).
    void matmul_grouped(const Projection& p, CSlice X, size_t nin, size_t rows, size_t groups, CSlice group_ids, RowRuns runs, Dtype dtype,
                        std::vector<RowRun>& scratch) {
        matmul_experts({p}, X, nin, rows * groups, Routing{group_ids, {}, 1, groups}, scale_runs(runs, groups, scratch), dtype);
    }

    // moe_step's input h formed from m.input where it is set; every moe_step path forms it before reading h, here or fused into its routing launch.
    void moe_input(const MoeStep& m, Slice h, size_t nin, size_t rows, RowRuns runs) {
        if (m.input) rms_norm_rows(h, m.input->src, m.input->norm, rows, nin, nin, m.input->eps, runs);
    }
    // moe_step's routing (after its input, moe_input): the router's F32 scores of each row, then the rule's picks and weights from them; a device may form both in one launch where it gives the same bits.
    virtual void moe_router(const MoeStep& m, Slice h, size_t nin, size_t rows, RowRuns runs) {
        moe_input(m, h, nin, rows, runs);
        matmul(m.router.weight, h, m.router.out, nin, m.router.rows, rows, runs, Dtype::f32);
        route_experts(m.router.out, rows, m.router.rows, m.k, m.rule, m.ids, m.weights);
    }
    // Whether moe_step runs a step under a device expert cache (MoeStep::slots), which a placement with --expert-cache asks of its device before it is built; not const, since a device may run a probe to answer.
    virtual bool caches_experts() { return false; }
    // Why caches_experts() could not tell and answered false, empty where it could; a start then gives this reason rather than that the device has no cache.
    virtual std::string cache_undecided() const { return {}; }
    // Whether the device's cache steps ask a net what a reply picks as its prompt ends (ExpertSlots::net).
    virtual bool asks_net() const { return false; }
    // The most bytes of one expert cache slot stack, which a pool's layers share (Model's pools): what one binding of the device reaches.
    virtual size_t slot_stack_limit() const { return SIZE_MAX; }
    // Writes lend `d` into the pool of cached layer `c` in one launch on the device's queue, after every step recorded before it; only a backend that caches experts is asked.
    virtual void expert_lend(const ExpertSlots&, const ExpertLend&) { throw std::logic_error("expert_lend on a backend without an expert cache"); }
    // A registration of a host tier's frame that this device's expert pull reads in place at its host address, held until the handle goes, or null where the device copies it through the ring (ExpertTier::take).
    // Dropping the handle waits for no device work: the tier lets a frame go only once no pull reads it.
    virtual std::shared_ptr<void> pin_frame(void* memory, size_t bytes) {
        (void)memory, (void)bytes;
        return nullptr;
    }
    // At load, for each tiered layer of this device's expert cache, before the tier's frames are filled: makes the device's ring, whose host memory the tier then leaves.
    // A backend that reads the frames in place also becomes the tier's registrar and opens the engine it copies slots back on, once.
    virtual void ready_frames(const ExpertSlots&) {}
    // Queues copies of slots[p] of a cached layer's pool into the frame dst[p], each stack at its offset in shapes[p], the shape of the held expert's own layer; false on a backend that cannot.
    // A reader's thread calls it while the step that gives the slots away waits for its wave, once the submission `after` that last wrote them is done.
    virtual bool queue_expert_slots(const ExpertSlots&, const uint32_t*, uint8_t* const*, const ExpertShape* const*, size_t, Ticket) { return false; }
    // Writes `value` to the 64-bit word `at` bytes into the host-mapped buffer `words` through the device's own alias of it, behind every one queued before; false on a backend that cannot.
    // A pull that waits for the word on the device thus overwrites no slot before its copy back.
    virtual bool ticket_expert_slots(const Buffer& words, size_t at, uint64_t value) {
        (void)words, (void)at, (void)value;
        return false;
    }
    // One host wait for every copy queue_expert_slots queued, which throws where one failed: a wave's failure and the ring's drain take it, a wave that goes on does not.
    virtual void wait_expert_slots() {}
    // A hint: nothing the pass computes reads it, and a backend or a shape without the kernels makes none.
    // Whether a cached step guesses coming layer `a` of `nin` values a stream on this device, constant for the loaded model; where it does not, the host's planner guesses for the layer.
    virtual bool takes_guess(const ExpertAhead& /*a*/, size_t /*nin*/) { return false; }
    // Whether a copy of queue_expert_slots failed after its call took it, which no ticket says; the backend then fails too. land() has its own look (wait_landings).
    virtual bool copies_failed() { return false; }
    // One copy of land(): `bytes` of this process's memory at `from` to device memory at dst_off of `dst`, of which no twin or repack is made.
    // With a `run` below `bytes` they are runs of that many bytes, `pitch` apart at `from` and one after another in `dst` (lands_runs).
    struct Piece {
        const void* from;
        Buffer* dst;
        size_t dst_off, bytes;
        std::shared_ptr<void> hold;  // a registration `from` lies in and the memory under it (pin_frame), which land() keeps only where a failed copy may still read them
        size_t run = 0, pitch = 0;
        size_t runs() const { return run ? bytes / run : 1; }
        // The bytes from its first to its last in this process's memory.
        size_t span() const { return runs() > 1 ? (runs() - 1) * pitch + run : bytes; }
    };
    // Set in a word beside the value where what it speaks for failed, a land() call's copy or an expert wave's fill: above every value, and not the top bit, since a stream's wait may compare as signed and would never pass it.
    static constexpr uint64_t kLandFailed = uint64_t(1) << 62;
    // Whether moe_step takes a step of a second run of a pass (MoeStep::again).
    virtual bool runs_again() const { return false; }
    // Whether land() copies beside the device's other work, fixed for the backend's life.
    virtual bool lands() const { return false; }
    // Whether land() and copy_behind() take pieces of `n` runs of `run` bytes, `pitch` apart, or of fewer of them that a queued copy left; fixed as lands() is.
    virtual bool lands_runs(size_t /*run*/, size_t /*pitch*/, size_t /*n*/) const { return false; }
    // Copies the pieces beside the device's other work, behind the calls made before, then stores `value` in the word at word_off of `words`, which a piece may also read (docs/src/backends-backend.md, Copies beside the work).
    // `after` is the last submission on a destination, which must be done; false issued nothing, and a later failure gives the word with kLandFailed.
    virtual bool land(const Piece* /*pieces*/, size_t /*n*/, Ticket /*after*/, Buffer& /*words*/, size_t /*word_off*/, uint64_t /*value*/) { return false; }
    // A host wait until every land() call made before has ended and the backend looks at none of their words again, which their owner may then set back.
    // A copy that failed, or none ending while the device runs for 10 s or for 120 s by the wall clock, is the backend's failure, and the words that have not come get kLandFailed.
    virtual void wait_landings() noexcept {}
    // A copy to the device nobody waits for yet, which goes in pieces behind every land() (docs/src/backends-backend.md, Copies nobody waits for yet); its caller keeps the handle, and any thread may make the calls below.
    struct Behind;
    using BehindPtr = std::shared_ptr<Behind>;
    // What became of one: `sent` bytes were issued and `there` have landed, counted from its first piece on, a piece of several runs by whole runs.
    // Only landed and cut say that its memory and its destination are free; a failed one fails the backend, which keeps both until it goes, since another copy may still run.
    struct BehindAt {
        enum class State : uint8_t { waiting, going, landed, cut, failed } state = State::cut;
        size_t sent = 0, there = 0;
    };
    // Queues one behind those `needed` before it, or behind every guess; null with nothing queued where land() would refuse the pieces.
    virtual BehindPtr copy_behind(const Piece* /*pieces*/, size_t /*n*/, Ticket /*after*/, bool /*needed*/) { return nullptr; }
    // A guess that turned out right goes on ahead of every guess.
    virtual void copy_needed(const BehindPtr&) {}
    // No further byte of it is issued.
    virtual void copy_cut(const BehindPtr&) {}
    virtual BehindAt copy_at(const BehindPtr&) { return {}; }
    // Issues what has room, as every call here and land() do; true while a queued copy has not ended, whose later pieces need such calls.
    // The expert ring's reader makes them wherever it waits for a wave, so a copy queued on another thread while no wave comes is that thread's to drive.
    virtual bool copies_go_on() { return false; }
    // Whether a fit may give this device, with no --expert-cache named, a cache that holds only part of a layer's experts: not where misses are measured slower than the CPU's experts (issue 2129).
    virtual bool partial_expert_caches() const { return true; }

    // The GLU of two products of X's rows into act, the dense form of moe_act: gate and up as matmul_group gives them, then silu_mul's GLU; a device may form act in one launch where it gives the same bits, leaving gate.out and up.out unwritten.
    virtual void glu_products(const Projection& gate, const Projection& up, Slice act, Glu glu, CSlice X, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        if (gate.weight.data.buffer) matmul_group({gate, up}, X, nin, rows, runs, dtype);
        else matmul(up.weight, X, up.out, nin, up.rows, rows, runs, dtype);
        glu_act(act, gate, up, rows, glu, runs);
    }
    // The activation of `rows` rows of gate and up products, or where the expert has no gate clamped_relu_sq of up alone under the GLU's limit.
    void glu_act(Slice act, const Projection& gate, const Projection& up, size_t rows, Glu glu, RowRuns runs = {}) {
        if (gate.weight.data.buffer) return silu_mul(act, gate.out, up.out, rows * up.rows, glu, runs);
        if (glu.form != GluForm::silu || !(glu.limit > 0.0f)) throw std::logic_error("backend: an expert without a gate has no GLU, only the limit of its activation");
        clamped_relu_sq(act, up.out, rows * up.rows, glu.limit);
    }
    // The experts' products a step's activation reads: gate and up, or up alone.
    void moe_products(const MoeStep& m, CSlice x, size_t nin, size_t rows, const Routing& routing, RowRuns runs, Dtype dtype) {
        if (m.gated()) matmul_experts({m.gate, m.up}, x, nin, rows, routing, runs, dtype);
        else matmul_experts({m.up}, x, nin, rows, routing, runs, dtype);
    }
    // The rows a step's experts read: h, or the latent formed from the step's own.
    CSlice moe_enter(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        const MoeLatent* l = m.latent;
        if (!l) return h;
        matmul(l->down, l->x, l->in, nin, l->width, rows, runs, dtype);
        return l->in;
    }
    // What follows the experts' sum: a latent's norm and its raise into y, then the shared expert.
    void moe_leave(const MoeStep& m, CSlice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        if (const MoeLatent* l = m.latent; l && l->up.data.buffer) {
            rms_norm_rows(l->sum, l->sum, l->norm, rows, l->width, l->width, l->eps, runs);
            matmul(l->up, l->sum, y, l->width, nin, rows, runs, dtype);
        }
        moe_shared(m, h, y, nin, rows, runs, dtype);
    }

    // moe_step's routed act (after its routing, moe_router): the experts' gate and up products of h, then their GLU into m.act; a device may form the act in one launch where it gives the same bits, leaving m.gate.out and m.up.out unwritten.
    virtual void moe_act(const MoeStep& m, CSlice h, size_t nin, size_t rows, const Routing& routing, RowRuns runs, Dtype dtype) {
        moe_products(m, h, nin, rows, routing, runs, dtype);
        // The routed down projection reads the activation's output as entries row after row, so its twin lies flat.
        glu_act(m.act, m.gate, m.up, rows * m.k, m.glu);
    }

    // A routed feed-forward step over the normed rows h (MoeStep): routing, the experts' SwiGLU and weighted down sum, then a shared expert's SwiGLU under its row gate, joining y.
    // The base runs those ops in that order; a device may fuse them where it gives the same bits.
    virtual void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) {
        if (m.slots) throw std::runtime_error("backend: no device expert cache on this backend");
        const size_t width = m.width(nin);
        moe_router(m, m.routed(h), nin, rows, runs);
        const Routing routing{m.ids, m.weights, m.k, m.router.rows};
        const CSlice x = moe_enter(m, h, nin, rows, runs, dtype);
        moe_act(m, x, width, rows, routing, runs, dtype);
        matmul_experts_add(m.down, m.act, m.total(y), m.up.rows, width, rows, routing, runs, dtype, m.zero);
        moe_leave(m, h, y, nin, rows, runs, dtype);
    }
    // A step's shared expert, its GLU under its row gate joining y, or written there where a latent's sum stays apart, where it has one.
    void moe_shared(const MoeStep& m, CSlice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        if (!m.shared) return;
        const MoeShared& s = *m.shared;
        const bool gated = s.row_gate.weight.data.buffer != nullptr;
        if (gated) matmul(s.row_gate.weight, h, s.row_gate.out, nin, 1, rows, runs, dtype);
        glu_products(s.gate, s.up, s.act, s.glu, h, nin, rows, runs, dtype);
        if (gated) sigmoid_mul(s.act, s.act, s.row_gate.out, rows, s.up.rows, 1, 1, 0, runs);
        if (m.latent && !m.latent->up.data.buffer) matmul(s.down, s.act, y, s.up.rows, nin, rows, runs, dtype);
        else matmul_add(s.down, s.act, y, s.up.rows, nin, rows, runs, dtype);
    }

    // Copy the first `width` floats of `row` into each of `rows` rows of dst, then double the copied rows, so clearing needs no host buffer or per-token upload.
    void repeat_row(Slice dst, const Buffer& row, size_t rows, size_t width) { repeat_row(dst, CSlice{&row, 0}, rows, width); }
    void repeat_row(Slice dst, CSlice row, size_t rows, size_t width) {
        if (!rows) return;
        copy(*dst.buffer, dst.offset * sizeof(float), *row.buffer, row.offset * sizeof(float), width * sizeof(float));
        for (size_t done = 1; done < rows;) {
            const size_t count = std::min(done, rows - done);
            copy(*dst.buffer, (dst.offset + done * width) * sizeof(float), *dst.buffer, dst.offset * sizeof(float), count * width * sizeof(float));
            done += count;
        }
    }

    // The ops of the qwen35 layers (docs/QWEN35.md, The forward pass), with norm_rope_partial above.

    // The recurrent state of `layers` linear-attention layers with `slots` slots each, allocated now and zero-filled, so no pass allocates state.
    // A shape of all zeros holds every layer's tail alone, as an entries layer's slot does.
    std::unique_ptr<StateStorage> state_alloc(size_t layers, size_t slots, const StateShape& shape,
                                             const std::vector<size_t>& tail_floats = {}) {
        const bool tails = !shape.k_heads && !shape.k_dim && !shape.v_dim && !shape.v_heads && !tail_floats.empty() &&
                           std::none_of(tail_floats.begin(), tail_floats.end(), [](size_t n) { return n == 0; });
        if (!layers || !slots || (!tails && (!shape.k_heads || !shape.k_dim || !shape.v_dim || !shape.v_heads || shape.v_heads % shape.k_heads)))
            throw std::runtime_error("backend: invalid state shape");
        if (!tail_floats.empty() && tail_floats.size() != layers)
            throw std::runtime_error("backend: state tail count differs from its layers");
        std::vector<size_t> bytes(layers);
        for (size_t l = 0; l < layers; ++l) {
            const size_t stride = size_add(shape.slot_floats(), tail_floats.empty() ? 0 : tail_floats[l]);
            bytes[l] = size_mul(size_mul(slots, stride), sizeof(float));
        }
        std::vector<BufferPtr> buffers;
        buffers.reserve(layers);
        for (size_t l = 0; l < layers; ++l) buffers.push_back(alloc(bytes[l]));
        return std::make_unique<StateStorage>(std::move(buffers), slots, shape, tail_floats);
    }

    // The linear-attention layers' causal conv, then SiLU: out[t][c] = silu(sum over tap i of w[c * kConvTaps + i] * x[t - kConvTaps + 1 + i][c]), w being `ssm_conv1d` as stored, so tap kConvTaps - 1 multiplies row t.
    // x and out are the views' rows of the storage's channels(), in view order; a view reads the rows before its first from slot src, rows before its sequence's start being zero, and leaves its last kConvTaps - 1 raw rows in slot dst.
    virtual void causal_conv_silu(Slice /*out*/, CSlice /*x*/, CSlice /*w*/, size_t /*layer*/, const StateView* /*views*/, size_t /*n_views*/) {
        lacks(Op::causal_conv_silu);
    }

    // The gated delta rule of the linear-attention layers (docs/QWEN35.md, Linear attention, steps 3 to 5), token by token for every (view, V head) from slot src's matrices into slot dst's.
    // qkv holds the conv's output rows [q | k | v] of channels(); q and k are L2-normed with kL2NormEps, q scaled by 1 / sqrt(k_dim), beta is sigmoid(b), and the decay exp(max(a * softplus(alpha + dt_bias), decay_floor)) is 0 below 2^-126.
    virtual void gated_delta_rule(Slice /*out*/, CSlice /*qkv*/, CSlice /*alpha*/, CSlice /*b*/, CSlice /*a*/, CSlice /*dt_bias*/,
                                  size_t /*layer*/, const StateView* /*views*/, size_t /*n_views*/,
                                  float /*decay_floor*/ = -std::numeric_limits<float>::infinity()) {
        lacks(Op::gated_delta_rule);
    }

    // dst = RMSNorm(x; w) times the selected gate of z over each head; w is one dim-wide weight shared by every head, or under silu_first heads x dim, a dim each.
    // dst may alias x only if identical, and never z; `runs` as for rms_norm_rows.
    virtual void gated_rms_norm(Slice /*dst*/, CSlice /*x*/, CSlice /*z*/, CSlice /*w*/, size_t /*rows*/, size_t /*heads*/, size_t /*dim*/, float /*eps*/,
                                RowRuns /*runs*/ = {}, NormGate /*gate*/ = NormGate::silu) {
        lacks(Op::gated_rms_norm);
    }

    // The step of DeltaStep over the `rows` rows of `mixed`, nin wide, the views' rows in view order: the products unless they ran (DeltaStep::projected), causal_conv_silu, gated_delta_rule and gated_rms_norm.
    // A device may fuse them where it gives the same bits, leaving every slot but `conv` as the base leaves it, so a retract's rerun reads the products' rows it saved.
    virtual void delta_step(const DeltaStep& d, CSlice mixed, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs = {},
                            Dtype dtype = Dtype::f16) {
        if (!d.projected) check_products(d), delta_products(d, mixed, nin, rows, runs, dtype);
        causal_conv_silu(d.conv, d.qkv.out, d.conv_w, layer, views, n_views);
        gated_delta_rule(d.out, d.conv, d.alpha.out, d.beta.out, d.a, d.dt_bias, layer, views, n_views, d.decay_floor);
        const size_t heads = d.alpha.rows;
        gated_rms_norm(d.out, d.out, d.gate.out, d.norm, rows, heads, heads ? d.gate.rows / heads : 0, d.eps, runs, d.norm_gate);
    }
    // delta_step's products, qkv alone and then gate, alpha and beta as one group: the calls whose bits a fused step that reads alpha and beta from them keeps.
    void delta_products(const DeltaStep& d, CSlice mixed, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        unordered(true);
        matmul(d.qkv.weight, mixed, d.qkv.out, nin, d.qkv.rows, rows, runs, dtype);
        matmul_group({d.gate, d.alpha, d.beta}, mixed, nin, rows, runs, dtype);
        unordered(false);
    }

    // dst[r][h][d] = x[r][h][d] * sigmoid(gate[r * gate_stride + h * gate_head_stride + d]), x and dst being `rows` rows of heads * dim floats.
    // The output gate reads each query head's gate in place from `attn_q`'s rows, a scale of one value per row is heads = the row's width, dim = 1 and gate_head_stride = 0, and dst may alias x only if identical; `runs` as for silu_mul.
    virtual void sigmoid_mul(Slice /*dst*/, CSlice /*x*/, CSlice /*gate*/, size_t /*rows*/, size_t /*heads*/, size_t /*dim*/,
                             size_t /*gate_stride*/, size_t /*gate_head_stride*/, RowRuns /*runs*/ = {}) {
        lacks(Op::sigmoid_mul);
    }

    // dst[r][h][d] = x[r][h][d] + tanh(gate[r * gate_stride + h]) * y[r][h][d], `rows` rows of heads * dim floats; dst may alias x only if identical.
    virtual void tanh_gate_add(Slice /*dst*/, CSlice /*x*/, CSlice /*y*/, CSlice /*gate*/, size_t /*rows*/, size_t /*heads*/, size_t /*dim*/, size_t /*gate_stride*/) {
        lacks(Op::tanh_gate_add);
    }

    // A per-head L2 clip in place of each item's `rows` rows (ClipRows): each head of dim floats times scale[h][d] where scale has data, then times min(1, threshold / (norm + 1e-6)), then times row_scale[r] where that has data.
    // Items must not overlap; more than kClipItems are refused.
    virtual void l2_clip(std::initializer_list<ClipRows> /*items*/, size_t /*rows*/, RowRuns /*runs*/ = {}) {
        lacks(Op::l2_clip);
    }

    // Each item's attention-residual mix (QueryMixRows): n_i, the unweighted RMS norm with `eps` of item i of a row's n items of dim floats, mixed by each of nq queries as sum_i softmax_i(dot(q, n_i) / sqrt(dim)) n_i.
    // A src row holds its items dim floats apart, rows `stride` apart, and out holds nq * dim floats a row, query by query; a normed item has nq at most kQueryMixNorms, and n above 16 or more than kQueryMixItems items are refused.
    virtual void query_mix(std::initializer_list<QueryMixRows> /*items*/, size_t /*rows*/, size_t /*dim*/, size_t /*stride*/, float /*eps*/, RowRuns /*runs*/ = {}) {
        lacks(Op::query_mix);
    }

    // dst row r = src row r, or dst row r + src row r when `add`, over `rows` rows of width floats, rows dst_stride and src_stride floats apart; a dst row overlaps no other row of src.
    virtual void copy_rows(Slice /*dst*/, size_t /*dst_stride*/, CSlice /*src*/, size_t /*src_stride*/, size_t /*rows*/, size_t /*width*/, bool /*add*/) {
        lacks(Op::copy_rows);
    }

    // Gated mixes over width floats a row, out = (1 - tanh(f)) * h + tanh(g) * m (MixForm::tanh) or m + sigmoid(f) * (h - m) without g (MixForm::sigmoid_lerp), out, h and m their own stride apart, f and g packed, out maybe h or m.
    // With a norm, an item's out is then rms_norm_rows of itself as that call in place gives it; no item's out meets another item's operands.
    virtual void tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs = {},
                               float eps = 0.0f) {
        if (!width || out_stride < width || h_stride < width || m_stride < width) throw std::runtime_error("backend: invalid gate mix dimensions");
        if (!rows) return;
        gate_downs(items, rows, width, eps, runs);
        gate_products(items, rows, runs);
        for (const GateMixItem& it : items) gate_mix(it.out, it.h, it.m, it.f, it.g, rows, width, out_stride, h_stride, m_stride, it.form, runs, it.norm, eps);
    }
    // One item's mix of tanh_gate_mix, its products formed, and then its norm.
    virtual void gate_mix(Slice /*out*/, CSlice /*h*/, CSlice /*m*/, CSlice /*f*/, CSlice /*g*/, size_t /*rows*/, size_t /*width*/, size_t /*out_stride*/, size_t /*h_stride*/,
                          size_t /*m_stride*/, MixForm /*form*/, RowRuns /*runs*/, CSlice /*norm*/, float /*eps*/) {
        lacks(Op::tanh_gate_mix);
    }
    // The forget and gain products of tanh_gate_mix's items that name them, one matmul_group call for up to two items, before any mix.
    void gate_products(std::initializer_list<GateMixItem> items, size_t rows, RowRuns runs) {
        const GateMixItem* it = items.begin();
        const size_t n = items.size();
        for (size_t i = 0; i < n; ++i)
            if (!it[i].forget.weight.data.buffer != !it[0].forget.weight.data.buffer || (it[i].forget.weight.data.buffer && (!it[i].gain.weight.data.buffer || it[i].rank != it[0].rank)))
                throw std::runtime_error("backend: a gate mix's items name their products alike");
        if (!n || !it[0].forget.weight.data.buffer) return;
        if (n == 2) return matmul_group({it[0].forget, it[0].gain, it[1].forget, it[1].gain}, {}, it[0].rank, rows, runs, it[0].dtype);
        if (n == 3)
            return matmul_group({it[0].forget, it[0].gain, it[1].forget, it[1].gain, it[2].forget, it[2].gain}, {}, it[0].rank, rows, runs, it[0].dtype);
        for (size_t i = 0; i < n; ++i) matmul_group({it[i].forget, it[i].gain}, {}, it[i].rank, rows, runs, it[i].dtype);
    }
    // The down steps of tanh_gate_mix's items that name them, one group_rms_norm call of all of them, before any product.
    void gate_downs(std::initializer_list<GateMixItem> items, size_t rows, size_t width, float eps, RowRuns runs) {
        const GateMixItem* it = items.begin();
        const size_t n = items.size();
        if (!n || !it[0].down.into.weight.data.buffer) return;
        NormRows d[3];
        if (n > 3) throw std::runtime_error("backend: a gate mix's down steps are at most three");
        for (size_t i = 0; i < n; ++i) {
            if (!it[i].down.into.weight.data.buffer || it[i].down_w.buffer != it[0].down_w.buffer || it[i].down_w.offset != it[0].down_w.offset)
                throw std::runtime_error("backend: a gate mix's items name their down steps alike");
            d[i] = it[i].down;
        }
        group_rms_norm(d, n, it[0].down_w, rows, 2, width, eps, runs);
    }

    // A causal depthwise convolution (DepthwiseConv): out = (residual + act(acc)) / divisor, acc = sum over taps k of w_k(c) x(pos - (taps - 1 - k) dilation), x zero before 0.
    // Earlier rows come from the slot's history and out may be exactly x or the residual; Op::depthwise_conv_ring names every use but a tail, SiLU, a given residual, divisor 1 and out apart from x.
    void depthwise_conv(Slice out, CSlice x, const DepthwiseConv& conv, size_t layer, const StateView* views, size_t n_views) {
        const ConvRows one{out, x, conv};
        conv_items(&one, 1, layer, views, n_views, nullptr);
    }
    // Several convolutions over one layer's state, as the single calls in order, then each item's post step and the `kv` write; a device runs items that touch no other's writes in one launch.
    void depthwise_conv(std::initializer_list<ConvRows> items, size_t layer, const StateView* views, size_t n_views, const ConvKv* kv = nullptr) {
        conv_items(items.begin(), items.size(), layer, views, n_views, kv);
    }
    // As that call, then `then`'s query mix over the views' rows, which reads what the convolutions wrote; a device may run both in one launch.
    void depthwise_conv(std::initializer_list<ConvRows> items, size_t layer, const StateView* views, size_t n_views, const RowMix& then) {
        if (depthwise_conv_mix(items.begin(), items.size(), layer, views, n_views, then)) return;
        conv_items(items.begin(), items.size(), layer, views, n_views);
        const size_t rows = check_state_views(views, n_views, layer);
        if (then.before) query_mix({*then.before, then.mix}, rows, then.dim, then.stride, then.eps);
        else query_mix({then.mix}, rows, then.dim, then.stride, then.eps);
    }

    // softmax(scale q.k + bias, plus a per-row, per-head sink logit of zero value) over keys at distance d below window (0 for all), bias = sum_r rel[row][h][r] table[r][d] for d below extent.
    // Keys before a view's length come from the ring ([k|v] rows at ring_offset, position mod ring_rows) or the pooled [k|v] rows, later ones from k_new and v_new, which the op then stores in the ring's last ring_rows rows or the pool.
    virtual void attention_rel_sink(Slice /*out*/, Slice /*q*/, CSlice /*k_new*/, CSlice /*v_new*/, Slice /*rel*/, CSlice /*table*/, CSlice /*sink*/, size_t /*heads*/,
                                    size_t /*kv_heads*/, size_t /*dim*/, size_t /*R*/, size_t /*extent*/, size_t /*window*/, float /*scale*/, size_t /*layer*/,
                                    const StateView* /*rings*/, const KVView* /*pool*/, size_t /*n_views*/, size_t /*ring_offset*/, size_t /*ring_rows*/,
                                    RowRuns /*runs*/ = {}, const OutputGate& /*gate*/ = {}, const RelClip& /*clip*/ = {}) {
        lacks(Op::attention_rel_sink);
    }
    // attention_rel_sink's clip as its own l2_clip, for a backend that does not take it in the attention.
    void clip_rel(Slice q, Slice rel, size_t heads, size_t dim, size_t R, const RelClip& c) {
        if (c.q_limit > 0.0f)
            l2_clip({{q, c.q_scale, c.row_scale, heads, dim, heads * dim, c.q_limit}, {rel, c.rel_scale, c.row_scale, heads, R, heads * R, c.rel_limit}}, c.rows);
    }

    // Normalize each dim-wide group separately with its own weight slice into each row of groups * dim floats; dst may equal src when the source is contiguous.
    // `into` names a product of the normed rows the call also runs (NormProduct).
    void group_rms_norm(Slice dst, CSlice src, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs = {}, const NormSource& from = {},
                        const NormProduct& into = {}) {
        const NormRows one{dst, src, from, into};
        group_rms_norm_items(&one, 1, w, rows, groups, dim, eps, runs);
    }
    // Several grouped norms of one shape and weight, as the single calls in order, so their dsts may be one scratch row where each names a product; a device may run the products in one launch.
    void group_rms_norm(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs = {}) {
        group_rms_norm_items(items, n, w, rows, groups, dim, eps, runs);
    }

    // dst = silu(src * scale) for rows of width floats; dst may equal src.
    virtual void silu_scaled(Slice /*dst*/, CSlice /*src*/, size_t /*rows*/, size_t /*width*/, float /*scale*/, RowRuns /*runs*/ = {}) {
        lacks(Op::silu_scaled);
    }

    // Reduce each row's streams * dim normalized values with elementwise sigmoid(gate), dividing the sum across streams by streams into dim outputs.
    virtual void mix_streams(Slice /*dst*/, CSlice /*src*/, CSlice /*gate*/, size_t /*rows*/, size_t /*streams*/, size_t /*dim*/,
                             RowRuns /*runs*/ = {}) {
        lacks(Op::mix_streams);
    }

    // A route head's weights on its device and its hidden rows' scratch (docs/MOE-OFFLOAD.md, The route head).
    struct RouteHead {
        WeightView hidden, direct, mix;
        CSlice bias, out_bias;
        size_t width = 0, hidden_rows = 0, experts = 0;
        Slice h;   // rows * hidden_rows floats
    };
    // The logits of a route head over `rows` rows into out: mix gelu(hidden x + bias) + out_bias + direct x.
    // x is rows of width router inputs of the source layer; a backend may fuse the steps where it gives the same bits.
    virtual void route_head(const RouteHead& head, CSlice x, Slice out, size_t rows, Dtype dtype) {
        matmul(head.hidden, x, head.h, head.width, head.hidden_rows, rows, {}, dtype);
        add_bias(head.h, head.bias, rows, head.hidden_rows);
        gelu(head.h, head.h, size_mul(rows, head.hidden_rows), GeluForm::erf);
        matmul(head.mix, head.h, out, head.hidden_rows, head.experts, rows, {}, dtype);
        add_bias(out, head.out_bias, rows, head.experts);
        matmul_add(head.direct, x, out, head.width, head.experts, rows, {}, dtype);
    }

    // The weights and slots of a hyper-connection mix (hyper_mix): norm, down and up weights, optional inject gate weights, and the slots the steps write.
    struct HyperMix {
        CSlice norm;
        WeightView down, up;
        WeightView inject;     // no data where the mix makes no inject gates
        Slice normed, low, gates, inject_gates;
    };
    // The learned mix of a row's streams: the grouped norm, its down product (and the inject gates' product beside it), silu scaled by 1 / streams, the up product, and mix_streams into out.
    // A backend may run the steps as one launch with the steps' bits, and a generated int8 row right after its inject_streams may run both as one launch under the entry rule (docs/PRECISION.md, What each part computes in).
    virtual void hyper_mix(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low_rank, float eps, RowRuns runs, Dtype dtype) {
        const size_t width = streams * dim;
        const bool inject = m.inject.data.buffer != nullptr;
        group_rms_norm(m.normed, x, m.norm, rows, streams, dim, eps, runs);
        // Both Q8_0 products read the normalized streams and write distinct slots.
        if (inject && m.down.type == quant::GGML_TYPE_Q8_0 && m.inject.type == m.down.type &&
            (dtype == Dtype::int8 || (rows == 1 && dtype == Dtype::f16)) && rows && generated_rows(rows, runs)) {
            matmul_group({{m.down, m.low, low_rank}, {m.inject, m.inject_gates, streams}}, m.normed, width, rows, runs, dtype);
        } else {
            if (inject) unordered(true);
            matmul(m.down, m.normed, m.low, width, low_rank, rows, runs, dtype);
            if (inject) {
                matmul(m.inject, m.normed, m.inject_gates, width, streams, rows, runs, dtype);
                unordered(false);
            }
        }
        silu_scaled(m.low, m.low, rows, low_rank, 1.0f / float(streams), runs);
        matmul(m.up, m.low, m.gates, low_rank, width, rows, runs, dtype);
        mix_streams(out, m.normed, m.gates, rows, streams, dim, runs);
    }

    // Add each dim-wide block row to every residual stream, weighted by 2 * sigmoid(gate[row][stream] / streams); dst holds the residual in place.
    virtual void inject_streams(Slice /*dst*/, CSlice /*block*/, CSlice /*gate*/, size_t /*rows*/, size_t /*streams*/, size_t /*dim*/) {
        lacks(Op::inject_streams);
    }

    // For each normalized key/query group, g = dot(key, query) / sqrt(dim), then sigmoid(sign(g) * sqrt(max(abs(g), 1e-6))) gates the row's shared dim-wide value, sign(0) as `zero` gives it.
    virtual void signed_sqrt_gate(Slice /*dst*/, CSlice /*key*/, CSlice /*query*/, CSlice /*value*/, size_t /*rows*/, size_t /*groups*/, size_t /*dim*/,
                                  RowRuns /*runs*/ = {}, ZeroSign /*zero*/ = ZeroSign::none) {
        lacks(Op::signed_sqrt_gate);
    }

    // The mHC coefficients pre, post and the hc x hc comb of each row of hc streams of dim floats, from its (2 + hc) * hc mixes in the reference's order (docs/DEEPSEEK4.md, section 4.2).
    virtual void hc_coeffs(Slice /*pre*/, Slice /*post*/, Slice /*comb*/, CSlice /*mixes*/, CSlice /*stream*/, CSlice /*scale*/, CSlice /*base*/,
                           size_t /*rows*/, size_t /*hc*/, size_t /*dim*/, float /*norm_eps*/, float /*eps*/, size_t /*iters*/) {
        lacks(Op::hc_coeffs);
    }

    // The collapse of hc streams to one dim-wide row, u = sum over k in order of pre[k] X_k, then its RMSNorm with w; dst is disjoint from the inputs.
    virtual void hc_collapse_norm(Slice /*dst*/, CSlice /*stream*/, CSlice /*pre*/, CSlice /*w*/, size_t /*rows*/, size_t /*hc*/, size_t /*dim*/, float /*eps*/,
                                  HcWeights /*weights*/ = HcWeights::per_row) {
        lacks(Op::hc_collapse_norm);
    }

    // hc_coeffs of the streams, then hc_collapse_norm of the same streams with pre_in, the pre an earlier sublayer left; neither reads what the other writes, so a backend may run them side by side.
    virtual void hc_coeffs_collapse(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, Slice dst,
                                    CSlice pre_in, CSlice w, size_t rows, size_t hc, size_t dim, float eps) {
        hc_coeffs(pre, post, comb, mixes, stream, scale, base, rows, hc, dim, eps, hc_eps, iters);
        hc_collapse_norm(dst, stream, pre_in, w, rows, hc, dim, eps);
    }

    // The expansion of a sublayer's dim-wide output f back to hc streams, X'_k = post[k] f + sum over j in order of comb[j][k] X_j, or comb[k][j] where `order` is dest_source; dst may be the stream exactly, in place.
    virtual void hc_expand(Slice /*dst*/, CSlice /*f*/, CSlice /*stream*/, CSlice /*post*/, CSlice /*comb*/, size_t /*rows*/, size_t /*hc*/, size_t /*dim*/,
                           CombOrder /*order*/ = CombOrder::source_dest, HcWeights /*weights*/ = HcWeights::per_row) {
        lacks(Op::hc_expand);
    }

    // Quantize and dequantize `count` floats in place in `format`'s blocks, each block on its own, so a row's values do not depend on its neighbours; count is whole blocks.
    virtual void model_format_qdq(Slice /*x*/, size_t /*count*/, ModelFormat /*format*/) { lacks(Op::model_format_qdq); }
    // Each of `rows` rows of dim values packed into format_words(format, dim) words of out from word r * stride, its blocks' codes and scales those model_format_qdq decodes to.
    virtual void model_format_pack(Slice /*out*/, size_t /*stride*/, CSlice /*x*/, size_t /*rows*/, size_t /*dim*/, ModelFormat /*format*/) {
        lacks(Op::model_format_pack);
    }

    // Attention of each query head over the kv rows its row's k U32 ids name, UINT32_MAX naming none, one row of dim values in kv_format serving as K and V (docs/DEEPSEEK4.md, section 4.2).
    // With views, each row's entry_k entry ids, or without entry_ids the ids 0 to entry_k - 1, also name the first dim values, in entry_format, of its view's pooled rows of `layer`, below (p + 1) / tokens, under one softmax with a sink.
    enum class GateForm : uint8_t { identity, tanh };
    struct SinkTerms {
        CSlice place_bias, gate, tail;
        size_t tail_rows;
        GateForm gate_form;
        const uint32_t* host_ids;   // the ids in host memory, read during the call in place of the `ids` slice, for the few rows of a reply step
    };
    virtual void sparse_attention_sink(Slice /*out*/, CSlice /*q*/, CSlice /*kv*/, CSlice /*ids*/, CSlice /*sink*/, size_t /*rows*/, size_t /*heads*/,
                                       size_t /*dim*/, size_t /*kv_rows*/, size_t /*k*/, float /*scale*/, size_t /*layer*/, const KVView* /*views*/,
                                       size_t /*n_views*/, CSlice /*entry_ids*/, size_t /*entry_k*/, ModelFormat /*kv_format*/, ModelFormat /*entry_format*/,
                                       const SinkTerms& /*terms*/ = {}) {
        lacks(Op::sparse_attention_sink);
    }

    // The k best of each row's n scores by score, then lower index, as U32 positions in ascending order plus offset; a pick at or past the row's U32 length is UINT32_MAX.
    // Scores here and in candidate_blocks are numbers or -inf: the CPU refuses a NaN, and a device kernel, which cannot see one, leaves its picks over a NaN unspecified.
    virtual void topk_rows(Slice /*ids*/, CSlice /*scores*/, CSlice /*lens*/, size_t /*rows*/, size_t /*n*/, size_t /*k*/, uint32_t /*offset*/) {
        lacks(Op::topk_rows);
    }

    // dst row r = gain * src row r / (sqrt(max(s, FLT_MIN)) + eps), s the mean or sum of its squares by `mode`, or gain * src row r under RowScale::none; `norms` gets each row's sqrt where it has a buffer.
    virtual void unit_rows(Slice /*dst*/, Slice /*norms*/, CSlice /*src*/, size_t /*rows*/, size_t /*n*/, float /*gain*/, float /*eps*/, RowScale /*mode*/) {
        lacks(Op::unit_rows);
    }

    // A sigmoid gate over gathered rows: msg row r = sigmoid(q[q_rows[r]] + s[from[r]] + bias) * v[from[r]] * scale[q_rows[r]], `width` wide, or zeros where from[r] is UINT32_MAX.
    virtual void sigmoid_gate_rows(Slice /*msg*/, CSlice /*q*/, CSlice /*s*/, CSlice /*v*/, CSlice /*bias*/, CSlice /*scale*/, size_t /*rows*/, size_t /*width*/,
                               const uint32_t* /*q_rows*/, const uint32_t* /*from*/) {
        lacks(Op::sigmoid_gate_rows);
    }

    // out[g*k*k + j*k + c] = the sum over `width` of x row g*per+j times the per-column weight row w + g*w_stride times head row ids[g*k+c], plus add[g*add_stride + ids[g*k+c]] where `add` has a buffer, for j below per <= k and c below k.
    // An id of nrows or more scores -inf, and rows j from per to k of each group are left unwritten.
    virtual void matmul_at_ids(Slice /*out*/, CSlice /*x*/, CSlice /*w*/, size_t /*w_stride*/, WeightView /*head*/, size_t /*width*/, size_t /*nrows*/, CSlice /*ids*/,
                                size_t /*groups*/, size_t /*k*/, size_t /*per*/, CSlice /*add*/, size_t /*add_stride*/) {
        lacks(Op::matmul_at_ids);
    }

    // A walk over k candidates a step: for each of `seqs` chains, j = the best of score[i][0], then next[t*seqs+i] = cand[(t*seqs+i)*k + j] and j = the best of score[(t+1)*seqs+i][j], a tie to the lower index.
    virtual void chain_pick(Slice /*next*/, CSlice /*score*/, CSlice /*cand*/, size_t /*seqs*/, size_t /*steps*/, size_t /*k*/) {
        lacks(Op::chain_pick);
    }

    // dst row r (+)= the sum over t below `taps` of (base[t*width + c] + coeff[r*coeff_stride + t*(width/group) + c/group]) * src row idx[r*taps + t], channel c of `width`, an idx of UINT32_MAX adding nothing.
    // A convolution whose kernel each row shifts by coefficients shared within groups of `group` channels; dst must not overlap src.
    virtual void tap_weighted_rows(Slice /*dst*/, CSlice /*src*/, size_t /*width*/, const uint32_t* /*idx*/, size_t /*rows*/, size_t /*taps*/, CSlice /*base*/,
                                   CSlice /*coeff*/, size_t /*coeff_stride*/, size_t /*group*/, bool /*accumulate*/) {
        lacks(Op::tap_weighted_rows);
    }

    // The k best blocks of block_size positions of each row, each scored by its best position, the block of the row's newest position pinned first.
    // Picks scoring -inf are dropped and the rest written as ascending U32 ids padded with UINT32_MAX.
    virtual void candidate_blocks(Slice /*blocks*/, CSlice /*scores*/, CSlice /*lens*/, size_t /*rows*/, size_t /*n*/, size_t /*block_size*/, size_t /*k*/) {
        lacks(Op::candidate_blocks);
    }

    // One pooled row a group of ratio rows, each channel the kv values weighted by the softmax of their scores over the group, then its RMSNorm with w.
    virtual void compress_pool(Slice /*out*/, CSlice /*kv*/, CSlice /*score*/, CSlice /*w*/, size_t /*groups*/, size_t /*ratio*/, size_t /*dim*/, float /*eps*/) {
        lacks(Op::compress_pool);
    }

    // Index scores out[r][t] = sum over heads of w[r][h] w_scale ReLU(q[r][h] dot key[t]), key t the last dim values, in key_format, of the view's pooled row t of `layer`.
    // A position at or past (p + 1) / tokens, or outside the row's candidate blocks where they are given, is -inf; IndexForm::raw_blocks writes MiniMax-M3.1's scores instead.
    virtual void indexer_scores(Slice /*out*/, CSlice /*q*/, size_t /*layer*/, const KVView* /*views*/, size_t /*n_views*/, CSlice /*w*/, float /*w_scale*/,
                                size_t /*heads*/, size_t /*dim*/, ModelFormat /*key_format*/, size_t /*n*/, CSlice /*blocks*/ = {}, size_t /*block_k*/ = 0,
                                size_t /*block_size*/ = 0, IndexForm /*form*/ = IndexForm::weighted_relu) {
        lacks(Op::indexer_scores);
    }

    // The pooled rows of `layer`'s groups each view's rows complete, in view order and each view's groups in order, stored into their blocks as kv_write stores token rows; a row is the storage's pool width.
    virtual void pool_write(size_t /*layer*/, const KVView* /*views*/, size_t /*n_views*/, CSlice /*rows*/) { lacks(Op::pool_write); }
protected:
    // Whether every run is a generated row, as a call without runs is when it holds one row.
    static bool generated_rows(size_t rows, RowRuns runs) {
        bool generated = runs.n ? true : rows == 1;
        for (size_t r = 0; r < runs.n; ++r) generated = generated && runs.runs[r].extent == 1;
        return generated;
    }
    void record_matrix_path(MatrixPath path) { matrix_paths_.record(path); }
    // group_rms_norm's product of its normed rows, for a backend that runs it as its own call.
    void norm_product(CSlice normed, const NormProduct& into, size_t rows, size_t width, RowRuns runs) {
        if (into.weight.data.buffer) matmul(into.weight, normed, into.y, width, into.nout, rows, runs, into.dtype);
    }
    // rows_product's one implementation, its n items in order.
    virtual void rows_product_items(const RowSource& src, const RowItem* it, size_t n, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        const size_t convs = check_row_items(src, it, n);
        // A lone plain item read from the formed row is the product a grouped norm may run (NormProduct).
        NormProduct into;
        if (n == 1 && !it->step && (it->sink.store == RowStore::plain || it->sink.store == RowStore::push) && !it->p.in.buffer && !it->plane)
            into = {it->p.weight, it->p.out, it->p.rows, dtype};
        if (source_calls(src, rows, nin, into)) return;
        if (it->step) {
            const RowConv* c = it->sink.conv;
            if (!c) return moe_step(*it->step, it->h, it->p.out, nin, rows, runs, dtype);
            ConvProduct from;
            from.y = it->p.out, from.nin = nin, from.runs = runs, from.dtype = dtype, from.step = it->step, from.h = it->h;
            const ConvRows one{c->out, it->p.out, c->conv, from};
            return conv_items(&one, 1, c->layer, c->views, c->n_views);
        }
        Projection p[kRowItems];
        for (size_t i = 0; i < n; ++i) {
            p[i] = it[i].p;
            if (!p[i].in.buffer && it[i].plane) p[i].in = src.row[it[i].plane];
        }
        const CSlice X = src.row[0];
        if (n == 1 && it->sink.store == RowStore::conv) {
            // A lone convolution's product forms its input (ConvProduct), as one device runs the convolution in the product's store.
            const RowConv& c = *it->sink.conv;
            const ConvRows one{c.out, p->out, c.conv, {p->weight, input_of(*p, X), p->out, nin, runs, dtype}};
            return conv_items(&one, 1, c.layer, c.views, c.n_views);
        }
        if (n == 1 && it->sink.store == RowStore::logits) return matmul_logits(p->weight, input_of(*p, X), p->out, nin, p->rows, rows, runs, dtype, it->sink.cap);
        row_projections(p, n, X, nin, rows, runs, dtype);
        for (size_t i = 0; i < n; ++i)
            if (it[i].sink.store == RowStore::glu) silu_mul(it[i].sink.act, p[i].out, p[i + 1].out, size_mul(rows, p[i].rows), it[i].sink.glu, runs);
        if (!convs) return;
        ConvRows list[kRowItems];
        size_t m = 0;
        const RowConv* first = nullptr;
        for (size_t i = 0; i < n; ++i)
            if (const RowConv* c = it[i].sink.conv) {
                if (!first) first = c;
                list[m++] = {c->out, p[i].out, c->conv, {}};
            }
        conv_items(list, m, first->layer, first->views, first->n_views);
    }
    // A row product's refusals, its count of convolution stores.
    static size_t check_row_items(const RowSource& src, const RowItem* it, size_t n) {
        if (!n || n > kRowItems) throw std::runtime_error("backend: a row product of no items or more than it takes");
        if (!src.planes || src.planes > kRowPlanes) throw std::runtime_error("backend: a row source of no planes or more than it forms");
        size_t convs = 0;
        const RowConv* first = nullptr;
        for (size_t i = 0; i < n; ++i) {
            const RowSink& k = it[i].sink;
            if (it[i].plane >= src.planes) throw std::runtime_error("backend: a row item of a plane its source does not form");
            if ((k.store == RowStore::conv) != (k.conv != nullptr)) throw std::runtime_error("backend: a row store's convolution without its store, or the store without one");
            if ((k.store == RowStore::push) != (k.sum != nullptr)) throw std::runtime_error("backend: a row store's sum without its push, or the push without one");
            if (k.store == RowStore::glu && (i + 1 == n || it[i + 1].sink.store != RowStore::plain || it[i + 1].p.rows != it[i].p.rows))
                throw std::runtime_error("backend: a GLU store without its up item");
            if ((k.store == RowStore::logits || it[i].step) && n != 1) throw std::runtime_error("backend: a logits store or a routed step beside other items");
            if (it[i].step && k.store != RowStore::plain && k.store != RowStore::push && k.store != RowStore::conv)
                throw std::runtime_error("backend: a routed step's store is plain, push or conv");
            if (k.conv && first && (k.conv->layer != first->layer || k.conv->views != first->views || k.conv->n_views != first->n_views))
                throw std::runtime_error("backend: a row product's convolutions over different slots");
            if (k.conv && !first) first = k.conv;
            convs += k.conv != nullptr;
        }
        return convs;
    }
    // RowSource's stages as their own calls with the source's runs, a norm that renormalizes a one-query mix or a gate in place folded into that call.
    // True where plane 0's grouped norm also ran `into` over its nin-wide rows.
    bool source_calls(const RowSource& s, size_t rows, size_t nin, const NormProduct& into) {
        if (s.conv) {
            const ConvRows one{s.conv->out, s.conv->x, s.conv->conv, {}};
            conv_items(&one, 1, s.conv->layer, s.conv->views, s.conv->n_views);
        }
        const RowNorm* norm[kRowPlanes] = {s.norm[0], s.norm[1], s.norm[2]};
        const auto in_place = [](const RowNorm* n, Slice out, size_t width, size_t stride) {
            return n && n->groups == 1 && !n->from.rest.buffer && same_rows(n->src, out) && same_rows(n->dst, out) && n->width == width && n->stride == stride;
        };
        if (s.mix) {
            QueryMixRows m = s.mix->mix;
            if (!s.gate[0] && s.planes == 1 && m.nq == 1 && !m.norm[0].buffer && in_place(norm[0], m.out, s.mix->dim, s.mix->dim))
                m.norm[0] = norm[0]->w, m.norm_eps = norm[0]->eps, norm[0] = nullptr;
            if (s.mix->before) query_mix({*s.mix->before, m}, rows, s.mix->dim, s.mix->stride, s.mix->eps, s.runs);
            else query_mix({m}, rows, s.mix->dim, s.mix->stride, s.mix->eps, s.runs);
        }
        bool product = false;
        for (size_t j = 0; j < s.planes; ++j) {
            const RowNorm*& n = norm[j];
            if (const RowGate* g = s.gate[j]) {
                const bool fold = in_place(n, g->out, g->width, g->out_stride);
                tanh_gate_mix({GateMixItem{g->out, g->h, g->m, g->f, g->g, fold ? n->w : CSlice{}}}, rows, g->width, g->out_stride, g->h_stride, g->m_stride, s.runs, fold ? n->eps : 0.0f);
                if (fold) n = nullptr;
            }
            if (!n) continue;
            if (n->groups > 1 || n->from.rest.buffer) {
                if (!n->groups || n->width % n->groups) throw std::runtime_error("backend: a row norm's groups do not divide its width");
                const bool with = !j && s.planes == 1 && into.weight.data.buffer && same_rows(s.row[0], n->dst) && nin == n->width;
                group_rms_norm(n->dst, n->src, n->w, rows, n->groups, n->width / n->groups, n->eps, s.runs, n->from, with ? into : NormProduct{});
                product = product || with;
            } else {
                rms_norm_rows(n->dst, n->src, n->w, rows, n->width, n->stride, n->eps, s.runs);
            }
        }
        return product;
    }
    static bool same_rows(CSlice a, CSlice b) { return a.buffer == b.buffer && a.offset == b.offset; }
    // A row product's projections, as matmul for one and matmul_group for several.
    void row_projections(const Projection* p, size_t n, CSlice X, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        switch (n) {
            case 1: matmul(p->weight, input_of(*p, X), p->out, nin, p->rows, rows, runs, dtype); return;
            case 2: matmul_group({p[0], p[1]}, X, nin, rows, runs, dtype); return;
            case 3: matmul_group({p[0], p[1], p[2]}, X, nin, rows, runs, dtype); return;
            case 4: matmul_group({p[0], p[1], p[2], p[3]}, X, nin, rows, runs, dtype); return;
            case 5: matmul_group({p[0], p[1], p[2], p[3], p[4]}, X, nin, rows, runs, dtype); return;
            default: matmul_group({p[0], p[1], p[2], p[3], p[4], p[5]}, X, nin, rows, runs, dtype); return;
        }
    }
    // An attention's output gate (OutputGate), for a backend that runs it as its own call.
    void output_gate(Slice out, size_t heads, size_t dim, const OutputGate& g) {
        if (g.gate.buffer) sigmoid_mul(out, out, g.gate, g.rows, heads, dim, g.stride, g.head_stride, g.runs);
    }
    // The products of a convolution list's items that carry one, for a backend that runs them as their own calls before the convolutions.
    void conv_products(const ConvRows* items, size_t n, size_t rows) {
        for (size_t i = 0; i < n; ++i) {
            const ConvProduct& p = items[i].from;
            if (p.step)
                moe_step(*p.step, p.h, p.y, p.nin, rows, p.runs, p.dtype);
            else if (p.weight.data.buffer)
                matmul(p.weight, p.x, p.y, p.nin, items[i].conv.channels, rows, p.runs, p.dtype);
        }
    }
    // depthwise_conv's one implementation: its n items in order, and what it took beyond them (ConvDone).
    virtual ConvDone depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv* /*kv*/) {
        conv_products(items, n, check_state_views(views, n_views, layer));
        for (size_t i = 0; i < n; ++i) conv_one(items[i].out, items[i].x, items[i].conv, layer, views, n_views);
        return ConvDone::none;
    }
    // One item of depthwise_conv_items, its product formed.
    virtual void conv_one(Slice /*out*/, CSlice /*x*/, const DepthwiseConv& /*conv*/, size_t /*layer*/, const StateView* /*views*/, size_t /*n_views*/) { lacks(Op::depthwise_conv); }
    // depthwise_conv with a mix after it, both run by the device where it returns true; false leaves them to the two calls.
    virtual bool depthwise_conv_mix(const ConvRows* /*items*/, size_t /*n*/, size_t /*layer*/, const StateView* /*views*/, size_t /*n_views*/, const RowMix& /*then*/) {
        return false;
    }
    // group_rms_norm's one implementation: its n items in order.
    virtual void group_rms_norm_items(const NormRows* /*items*/, size_t /*n*/, CSlice /*w*/, size_t /*rows*/, size_t /*groups*/, size_t /*dim*/, float /*eps*/,
                                      RowRuns /*runs*/) {
        lacks(Op::group_rms_norm);
    }

private:
    std::shared_ptr<const void> claim_;
    // The convolutions, then the post steps and the KV write a device left to the ops they name.
    void conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv* kv = nullptr) {
        if (kv && (kv->k == kv->v || kv->k >= n || kv->v >= n)) throw std::runtime_error("backend: a convolution's KV write names items it does not have");
        const ConvDone done = depthwise_conv_items(items, n, layer, views, n_views, kv);
        if (done == ConvDone::posts_kv) return;
        if (done == ConvDone::none) conv_posts(items, n, layer, views, n_views);
        if (kv) kv_write(kv->layer, kv->views, kv->n_views, items[kv->k].out, items[kv->v].out);
    }
    void conv_posts(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views) {
        const size_t rows = check_state_views(views, n_views, layer);
        for (size_t i = 0; i < n; ++i) {
            const DepthwiseConv& a = items[i].conv;
            if (a.post == ConvPost::none) continue;
            const size_t C = a.channels, heads = a.post_heads, stride = a.out_stride ? a.out_stride : C;
            if (!heads || C % heads) throw std::runtime_error("backend: a convolution's post step over heads that do not divide its channels");
            if (a.post == ConvPost::l2_clip) {
                l2_clip({{items[i].out, {}, {}, heads, C / heads, stride, a.post_limit}}, rows);
            } else {
                if (stride != C) throw std::runtime_error("backend: a convolution's norm over rows apart");
                group_rms_norm(items[i].out, items[i].out, a.post_w, rows, heads, C / heads, a.post_limit);
            }
        }
    }
    MatrixPaths matrix_paths_;
};

using BackendPtr = std::shared_ptr<Backend>;

// Whether a pass's argmax rows are drawn on the device: not on the CPU, which keeps its rows in host memory already, and only where the backend implements the op.
inline bool argmax_on_device(const Backend& b) { return !b.is_cpu() && b.implements(Op::argmax_rows); }

} // namespace backend
