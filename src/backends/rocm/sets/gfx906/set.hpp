#pragma once
// The gfx906 kernel set's host side (docs/src/backends-rocm.md): its code objects and its launches, reached by the shared GPU core through HipApi::KernelSet.
// Included after backends/gpu/backend_core.hpp, whose names it uses.

namespace backend {
namespace {

struct Gfx906Set {
    // The 256-wide attention tile and the Q4_K and Q8_0 tiles, a module each, only where the build lists gfx906 (cmake/embed_modules.cmake); each loads on gfx906 without xnack alone.
#if defined(LLMX_ROCM_SET_MODULE)
    static constexpr const unsigned char* tile_module = llmx_rocm_tile256_module;
    static constexpr const unsigned char* set_module = llmx_rocm_gfx906set_module;
#else
    static constexpr const unsigned char* tile_module = nullptr;
    static constexpr const unsigned char* set_module = nullptr;
#endif

    // The Q4_K tile in place of the generic 8-bit tile on a call the generic tile runs unsplit, one launch a projection over the whole inner dimension.
    // False where it cannot run: silently on a device without the set or a shape no row of it holds, which the generic tile takes by choice, and each other kind of reason reported on stderr once.
    template <class B>
    static bool q4k_tile8(B& b, const typename B::Proj* proj, size_t nproj, const uint8_t* q, const float* d, const void* xs, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t nblk, int add,
                          bool lt8) {
        const size_t nsb = nblk / 8, widest = std::max_element(proj, proj + nproj, [](const typename B::Proj& x, const typename B::Proj& y) { return x.nout < y.nout; })->nout;
        // A repacked call's kernel reads lt8 records, 8 rows a tile at the tile stride nsb * 1184 (docs/src/backends-gpu.md, Q4_K repack).
        const Kernel k = lt8 ? kQ4KTTile8Gfx906 : kQ4KTile8Gfx906;
        const size_t stride = lt8 ? nsb * 1184 : nsb * 144, span = lt8 ? (widest + 7) / 8 * stride : widest * stride;
        // The kernel's offsets: a weight's in 32 bits, its rows' stride in 24 (v_mul_u32_u24) and the output's in 32.
        const bool wide = span > 0xffffffffull || stride >= (1u << 24) || rows * widest * 4 > 0xffffffffull;
        // A shape the set's tile does not win is the generic tile's by choice, not a fallback (kPromptTileRows).
        const typename B::Ruled tile_rule = b.ask(gpu_plan::Op::prompt_tile, B::kPromptTileRows, B::tile_call(B::kQ4KT, proj, nproj, rows, nblk * 32, true, lt8));
        if (tile_rule.pick != gpu_plan::Pick::set_tile) return false;
        if (xrow != 1) return b.fell_back(B::Fallback::set_row_major, [] { return std::string("the gfx906 set's Q4_K tile runs the generic tile: the twin is row-major"); }), false;
        if (wide) return b.fell_back(B::Fallback::set_wide, [] { return std::string("the gfx906 set's Q4_K tile runs the generic tile: a weight or output is too wide for its 32-bit offsets"); }), false;
        b.took(tile_rule);
        // -0 starts a sum the tile writes whole, as the generic tile's does.
        const unsigned tinit = add ? 0u : 0x80000000u;
        for (size_t pi = 0; pi < nproj; ++pi)
            b.launch(tile_rule, k, (unsigned)((proj[pi].nout + 63) / 64), (unsigned)((rows + 15) / 16),
                   Args(lt8 ? proj[pi].tile8 : proj[pi].w, q, d, xs, proj[pi].y + at * proj[pi].nout, B::u32(nsb), B::u32(proj[pi].nout), B::u32(rows), B::u32(stride), xblock, tinit, B::u32(add)), 1, 64);
        return true;
    }
    // The Q8_0 tile on the packed side copy (q8_tile) in place of the generic 8-bit tile on a call the generic tile runs unsplit, one launch a projection over the whole inner dimension.
    template <class B>
    static bool q8_tile8(B& b, const typename B::Proj* proj, size_t nproj, const uint8_t* q, const float* d, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t nblk, int add) {
        if (!b.kernels_[kQ8Tile8Gfx906] || rows < 16) return false;
        size_t widest = 0;
        bool wide = (uint64_t)xblock * 32ull > 0xffffffffull;
        for (size_t pi = 0; pi < nproj; ++pi) {
            if (!proj[pi].q8_tile || proj[pi].nout < 128 || proj[pi].nout % 128 != 0) return false;
            widest = std::max(widest, proj[pi].nout);
            if (rows * proj[pi].nout * 4 > 0xffffffffull) wide = true;
        }
        const typename B::Ruled tile_rule = b.ask(gpu_plan::Op::prompt_tile, B::kPromptTileRows, gpu_plan::Call{{B::kQ8T, B::kAnyT, B::kAnyT}, rows, nblk * 32, widest, nproj, gpu_plan::kInt8, B::kCopyQ8T});
        if (tile_rule.pick != gpu_plan::Pick::set_q8_tile) return false;
        if (xrow != 1) return b.fell_back(B::Fallback::set_row_major, [] { return std::string("the gfx906 set's Q8_0 tile runs the generic tile: the twin is row-major"); }), false;
        if (wide) return b.fell_back(B::Fallback::set_wide, [] { return std::string("the gfx906 set's Q8_0 tile runs the generic tile: a weight or output is too wide for its 32-bit offsets"); }), false;
        b.took(tile_rule);
        const unsigned gy = (unsigned)((rows + 15) / 16);
        for (size_t pi = 0; pi < nproj; ++pi) {
            const unsigned gx = (unsigned)(proj[pi].nout / 128);
            b.launch(tile_rule, kQ8Tile8Gfx906, gx, gy,
                     Args(proj[pi].q8_tile, q, d, proj[pi].y + at * proj[pi].nout, B::u32(nblk), B::u32(proj[pi].nout), B::u32(rows), xblock, B::u32(add), gx, gy), 1, 64);
        }
        return true;
    }
};

}  // namespace
}  // namespace backend
