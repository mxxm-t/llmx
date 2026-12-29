#pragma once
// int16.gpu's tile geometry, unaligned reads and small values as floats, which its fragments and step_pair.gpu take.
namespace {

constexpr int kTileOut = 64, kTileOutTall = 128, kTileRows = 64, kNarrowRows = 16, kMidRows = 32;   // a narrow routed tile's rows, a group of up to 16 entries, and a K-type's mid tile's, up to 32
constexpr unsigned kStreamRows = 8;   // the most entries of a group the 8-bit twin's routed stream takes but Q8_0's, which takes kNarrowRows (routed_stream)
constexpr unsigned kThinRows = 8;   // the most entries of a group MXFP4's 16-bit thin build takes (k_thin)

// A tile call: up to kTileProj projections of one X and one twin, projection p's output tiles from workgroup start[p] on, the inner dimension in parts of kper blocks (blockIdx.z the part).
// A split call writes part z of projection p at partials + parts * nrows * (outputs of the projections before p) + z * nrows * nout[p], which llmx_tile_reduce adds in part order.
constexpr unsigned kTileProj = 6;   // every projection of one input in a layer (q, gate, sink, rel, k and v of an Inkling sliding layer) takes one call
struct TileCall {
    const unsigned char* w[kTileProj];
    float* y[kTileProj];
    unsigned long long nout[kTileProj];
    unsigned start[kTileProj];
    unsigned nproj;
    unsigned long long nin, nrows;
    int add;
    unsigned kper, parts;
    unsigned ranged;         // whether a half tile forms a sum left without a finite value again from its F32 inputs (half_again)
    float* partials;
    unsigned xrow, xblock;   // the twin's blocks from one row to the next and from one block to the next (TwinMap, kernels/f32.gpu)
    const void* xs;          // the twin's half sums from the call's first row (kernels/quant.h, twin_sums)
    const float* f[kTileProj];   // as RowCall's
};
// The projection of a call's workgroup bx: the starts rise, so it is the count of later projections starting at or below bx.
// CUDA takes the last projection starting at or below bx in one chain of selects, which keeps the tall K tiles within their 128 registers on sm_120.
__device__ inline unsigned tile_proj(const TileCall& c, unsigned bx) {
#if GPU_WAVE == 32
    static_assert(kTileProj == 6, "the chain names every projection");
    return c.nproj > 5 && bx >= c.start[5] ? 5 : c.nproj > 4 && bx >= c.start[4] ? 4 : c.nproj > 3 && bx >= c.start[3] ? 3 : c.nproj > 2 && bx >= c.start[2] ? 2 : c.nproj > 1 && bx >= c.start[1] ? 1 : 0;
#else
    unsigned pi = 0;
#pragma unroll
    for (unsigned p = 1; p < kTileProj; ++p) pi += p < c.nproj && bx >= c.start[p];
    return pi;
#endif
}
// The output tile bx and row tile by of a workgroup when the grid runs in bands of 8 output tiles, a band taking every row tile before the next starts.
// A band's weights then stay in cache while each of its row tiles reads them; the grid and each output's sums are unchanged (docs/DEVICE-TUNING.md, gfx12 Q4_K matrix tile order).
__device__ __forceinline__ void tile_band(unsigned& bx, unsigned& by) {
    constexpr unsigned BAND = 8;
    const unsigned wg = blockIdx.x + gridDim.x * blockIdx.y, span = BAND * gridDim.y, first = wg / span * BAND, band = gridDim.x - first < BAND ? gridDim.x - first : BAND;
    bx = first + wg % span % band, by = wg % span / band;
}
// A routed tile call's groups (kernels/f32_moe_route.h, llmx_moe_group): group first + blockIdx.y a tile of its expert's rows, its columns its entries.
// The call never splits, so an entry's sums do not depend on the entries beside it.
struct TileGroups {
    const unsigned* tab;
    unsigned long long order0, per, first;
    unsigned long long stride[3];
};
// Blocks of 32 staged a barrier as the Vulkan tile stages them, four for the 8-bit twin and two for the 16-bit one, a step loading while the previous one computes but in the tall 16-bit build.
// Each value sits at a 32-bit byte offset from a uniform base, which the host bounds (`backend_core.hpp`, the tile launch).
template <typename T> __device__ inline T at(const void* base, unsigned off) { return *(const GPU_PACKED(T)*)((const unsigned char*)base + off); }
// WQ quant words as one load: their words are 4-byte aligned, which a global vector load takes.
template <int WQ> using QWords = gpu_words<WQ>;
template <typename QT, int RO> struct TileStep { static constexpr int n = sizeof(QT) == 1 && RO == 4 ? 4 : 2; static constexpr bool ahead = RO == 4 || sizeof(QT) == 1; };
// Under the tensor-core tiles, warps MW along the outputs and RW rows each: lane t's fragment f is d[f % 4] of its 8-row product f / 4, at this output and row of the tile.
template <int MW> __device__ inline int mma_out(int t, int f) { return 16 * (t / 32 % MW) + t % 32 / 4 + 8 * (f % 4 / 2); }
template <int MW, int RW> __device__ inline int mma_row(int t, int f) { return t / 32 / MW * RW + 8 * (f / 4) + 2 * (t % 4) + f % 2; }
// An integer sum as a float: plain, or under BIASED one the tensor cores accumulated from kSumBias, the bits of 1.5 * 2^23, whose float less that is the sum exactly for |sum| < 2^22.
// The tiles' 8-bit sums stay below 2^20, so an add replaces the conversion, which sm_80 to sm_90 run at a quarter of the FP32 rate.
constexpr int kSumBias = 0x4B400000;
// The bits of 1.5 * 2^31, whose float less that is 256 times an integer sum added to them exactly for |sum| < 2^22: the byte planes' high sums.
constexpr int kHighBias = 0x4F400000;
template <bool BIASED> __device__ inline float sum_float(int v) { return BIASED ? __int_as_float(v) - 12582912.0f : (float)v; }
// A small integer as a float, under EXACT by an add from kSumBias rather than a conversion, exact for |v| < 2^22, for the byte-plane tiles, which run no I2F.
template <bool EXACT, typename T> __device__ inline float small_float(T v) { return EXACT ? __int_as_float(kSumBias + (int)v) - 12582912.0f : (float)v; }
// A scale times an integer sum, under BIASED one fma against the scale times 1.5 * 2^23, which rounds the product once wherever the scale times 3 is exact, as for a half scale times a byte (docs/PRECISION.md).
template <bool BIASED> __device__ inline float scaled_sum(float ds, int v) { return BIASED ? fmaf(ds, __int_as_float(v), -12582912.0f * ds) : ds * (float)v; }
// A tile thread's four adjacent outputs from oo, a multiple of 4, as one 16-byte store for each row row(j) with the scalar stores' values val(j), where nout and the destination keep every row 16-byte aligned, else false and no store.
// A routed call writes y whole (one part, no add) at its entries' rows, a dense one y, added to under add, or its part's partials; one store writes whole 64-byte lines where four scalar ones each wrote a quarter (docs/DEVICE-TUNING.md).
template <bool ROUTED, int TJ, typename Row, typename Val>
__device__ __forceinline__ bool quad_store(const TileCall& c, unsigned pi, unsigned long long nout, unsigned long long nrows, unsigned long long oo, const unsigned* ent, Row row, Val val) {
    if constexpr (ROUTED) {
        // Kept as one condition and one guarded store: any other shape moved the compiled routed tiles.
        if (c.parts != 1 || c.add || nout % 4 != 0 || ((unsigned long long)c.y[pi] & 15) != 0) return false;
        if (oo >= nout) return true;
        float* yb = c.y[pi] + oo;
        for (int j = 0; j < TJ; ++j) {
            const unsigned long long b = row(j);
            if (b < nrows) *(float4*)(yb + ent[b] * nout) = val(j);
        }
        return true;
    } else {
        float* y = c.y[pi];
        if (c.parts > 1) {
            // The part's partials at the scalar stores' offset.
            unsigned long long before = 0;
            for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
            y = c.partials + c.parts * nrows * before + blockIdx.z * nrows * nout;
        }
        if (nout % 4 != 0 || ((unsigned long long)y & 15) != 0) return false;
        if (oo >= nout) return true;
        const bool add = c.parts == 1 && c.add;
        float* yb = y + oo;
        for (int j = 0; j < TJ; ++j) {
            const unsigned long long b = row(j);
            if (b >= nrows) continue;
            float4* const p = (float4*)(yb + b * nout);
            float4 v = val(j);
            if (add) {
                const float4 old = *p;
                v = make_float4(old.x + v.x, old.y + v.y, old.z + v.z, old.w + v.w);
            }
            *p = v;
        }
        return true;
    }
}
} // namespace
