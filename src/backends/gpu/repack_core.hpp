#pragma once
#include "backends/gpu/backend_core.hpp"

// The repack of weights at load, members of GpuBackend: the layout the plan gives a matrix, its extra memory, and the kernels that write it.

namespace backend {
namespace {

template <class Api>
inline gpu_plan::Choice GpuBackend<Api>::repack_layout(uint32_t type, size_t nin, size_t rows, MatrixReader reader) const {
    if (!copies_) return {};
    return gpu_plan::repack(kRepackRows, live_[(size_t)gpu_plan::Op::repack], {{(int)type, kAnyT, kAnyT}, rows, nin, 1, 1, (run_dtype_ == Dtype::int8 ? gpu_plan::kInt8 : 0u) | (reader == MatrixReader::router ? gpu_plan::kOwnRouter : 0u)}, false);
}

template <class Api>
inline size_t GpuBackend<Api>::repack_extra_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const {
    if (id == kCopyBF16) return alloc_bytes(size_mul(size_mul(nin, rows), 2));
    if (id == kCopyQ8T) return alloc_bytes(file_bytes);
    const size_t packed = alloc_bytes(layout_bytes(id, nin, rows)), raw = alloc_bytes(file_bytes);
    return packed > raw ? packed - raw : 0;
}

template <class Api>
inline size_t GpuBackend<Api>::repack_peak_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const {
    if (id == kCopyBF16) return alloc_bytes(size_mul(size_mul(nin, rows), 2));
    if (id == kCopyQ8T) return alloc_bytes(file_bytes);
    return alloc_bytes(layout_bytes(id, nin, rows));
}

template <class Api>
inline bool GpuBackend<Api>::repack_matrix(WeightView weight, size_t nin, size_t rows, MatrixReader reader) {
    const gpu_plan::Choice row = weight.data.buffer ? repack_layout(weight.type, nin, rows, reader) : gpu_plan::Choice{};
    const uint8_t id = layout_of(row);
    if (!id) return false;
    GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*weight.data.buffer));
    const uint8_t had = b.layout ? b.layout : b.half ? kCopyBF16 : b.q8_tile ? kCopyQ8T : b.pending;
    if (had) return had == id && b.layout_rows == rows && b.layout_nin == nin && !weight.data.offset;
    if (b.host_ptr() || weight.data.offset || b.size() != quant::row_bytes(weight.type, nin, rows)) return false;
    const size_t extra = repack_extra_bytes(id, nin, rows, b.size());
    if (repack_budget_ != SIZE_MAX && size_add(repack_used_, extra) > repack_budget_) {
        const Fallback fb = (id == kCopyBF16 || id == kCopyQ8T) ? Fallback::copy_memory : Fallback::repack_memory;
        return fell_back(fb, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " matrix keeps generic layout: leftover fit budget full"; }), false;
    }
    repack_used_ = size_add(repack_used_, extra);
    b.pending = id, b.layout_rows = rows, b.layout_nin = nin, b.pending_rule = took(gpu_plan::Op::repack, row).id;
    return b.tracks || pack_matrix(b);
}

template <class Api>
inline bool GpuBackend<Api>::repack_experts(WeightView first, WeightView second, size_t nin, size_t rows, size_t experts, size_t picks) {
    if (!copies_ || run_dtype_ != Dtype::int8 || !first.data.buffer || first.data.buffer == second.data.buffer) return false;
    const bool pair = second.data.buffer != nullptr;
    const auto choice = gpu_plan::repack(kRepackRows, live_[(size_t)gpu_plan::Op::repack],
        {{(int)first.type, pair ? (int)second.type : kAnyT, kAnyT}, experts, nin, rows, picks, gpu_plan::kInt8}, true);
    const auto id = layout_of(choice);
    const bool planar = choice.pick == gpu_plan::Pick::mxfp4_planar_repack && !pair;
    if (!planar && (choice.pick != gpu_plan::Pick::expert_repack || (pair ? id != kLayoutExp80 && id != kLayoutQ4Pair : id != kLayoutExp20))) return false;
    const size_t total = size_mul(rows, experts);
    const auto whole = [&](WeightView weight) {
        const GpuBuffer<Api>& b = as_gpu<Api>(*weight.data.buffer);
        return !b.host_ptr() && !weight.data.offset && !weight.scale_count && !b.layout && !b.pending && !b.half && !b.q8_tile &&
               b.size() == quant::row_bytes(weight.type, nin, total);
    };
    if (!whole(first) || (pair && !whole(second))) return false;
    const Ruled rule = took(gpu_plan::Op::repack, choice);
    for (const WeightView& weight : {first, second}) {
        if (!weight.data.buffer) break;
        auto& b = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*weight.data.buffer));
        b.pending = id, b.layout_rows = total, b.layout_nin = nin, b.pending_rule = rule.id;
        if (!b.tracks) pack_matrix(b);
    }
    return true;
}

template <class Api>
inline bool GpuBackend<Api>::pack_matrix(GpuBuffer<Api>& b) {
    const uint8_t id = b.pending;
    const size_t rows = b.layout_rows, nin = b.layout_nin;
    const Ruled rule{{}, b.pending_rule};
    b.pending = 0;
    if (id == kLayoutMxfp4Planar4) {
        launch(rule, kPackMXFP4Planar4, (unsigned)(rows / 4), 1, Args((unsigned char*)b.data(), (unsigned)(nin / 32)));
        b.layout = id;
        return true;
    }
    if (id == kLayoutExp20) {
        launch(rule, kExp20Pack, (unsigned)(rows / 32), 1, Args((unsigned*)b.data()));
        b.layout = id;
        return true;
    }
    if (id == kLayoutExp80 || id == kLayoutQ4Pair) {
        launch(rule, id == kLayoutQ4Pair ? kQ4PairPack : kExp80Pack, (unsigned)(rows / layout_rows_group(id)), 1, Args((unsigned*)b.data()));
        b.layout = id;
        return true;
    }
    const size_t extra = repack_extra_bytes(id, nin, rows, b.size());
    if (!headroom(repack_peak_bytes(id, nin, rows, b.size()))) {
        repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
        const Fallback fb = (id == kCopyBF16 || id == kCopyQ8T) ? Fallback::copy_memory : Fallback::repack_memory;
        return fell_back(fb, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " matrix keeps generic layout: no headroom above reserved pass memory"; }), false;
    }
    auto refund = [&](bool ok) {
        if (!ok) repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
        return ok;
    };
    if (id == kCopyBF16) return refund(copy_half(b, rule));
    if (id == kCopyQ8T) return refund(copy_q8_tile(b, rule));
    BufferPtr fresh;
    try {
        fresh = alloc(layout_bytes(id, nin, rows), Memory::device);
    } catch (const DeviceOutOfMemory&) {
        repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
        return fell_back(Fallback::repack_memory, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " Q4_K matrix keeps the file's rows: no memory for its repack"; }), false;
    }
    GpuBuffer<Api>& f = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*fresh));
    // Every pack takes (file rows, records, rows, superblocks a row), a thread for each row superblock.
    const unsigned long long n = rows, kblocks = nin / 256;
    const Kernel pack = kPackQ4KTile8;
    launch(rule, pack, (unsigned)((n * kblocks + kThreads - 1) / kThreads), 1, Args((const unsigned*)b.data(), (unsigned*)f.data(), n, kblocks));
    b.swap_memory(f);
    b.layout = id;
    fresh.reset();
    record();   // the ticket the file's rows are freed behind
    return true;
}

template <class Api>
inline bool GpuBackend<Api>::copy_q8_tile(GpuBuffer<Api>& b, const Ruled& rule) {
    try {
        Api::check(Api::set_device(dev_.index), "set_device");
        b.q8_tile = std::make_shared<GpuBuffer<Api>>(b.size(), false, graves_, false, 0);
    } catch (const DeviceOutOfMemory&) {
        b.q8_tile.reset();
        return fell_back(Fallback::copy_memory, [&] { return std::to_string(b.layout_rows) + " x " + std::to_string(b.layout_nin) + " Q8_0 matrix keeps no tile copy: no memory for it"; }), false;
    }
    const unsigned nblk = (unsigned)(b.layout_nin / 32), nout = (unsigned)b.layout_rows;
    launch(rule, kPackQ8Tile8, nout / 64u, nblk, Args((const unsigned char*)b.data(), (unsigned char*)as_gpu<Api>(*b.q8_tile).data(), nblk, nout), 1, 64);
    return true;
}

template <class Api>
inline const uint8_t* GpuBackend<Api>::q8_tile_of(const WeightView& weight, size_t nin, size_t nout) const {
    if (weight.type != quant::GGML_TYPE_Q8_0 || !weight.data.buffer || weight.data.offset) return nullptr;
    const GpuBuffer<Api>& b = as_gpu<Api>(*weight.data.buffer);
    if (!b.q8_tile || b.layout_nin != nin || b.layout_rows != nout) return nullptr;
    return (const uint8_t*)as_gpu<Api>(*b.q8_tile).data();
}

} // namespace
} // namespace backend
