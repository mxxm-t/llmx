#pragma once
// int16.gpu's row kernels, a build for each count of columns and rows.

// Every kernel here runs blocks of kThreads, which __launch_bounds__ tells the compiler, since its default of 1024 threads spilled the tile's prefetch to scratch.
// The row kernel's builds: R output rows a wave and G columns whose loads issue together, the host choosing by the call's columns and rows (product_core.hpp, rows_launch).
#define LLMX_ROWS(name, C, QT, R, G)                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const QT* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) { \
        q8_0_rows<C, QT, R, G>(c, q, dx, nin, ncols, add);                                                                                             \
    }
LLMX_ROWS(llmx_q8_0_rows16_1, 1, short, 2, 1)
#ifdef LLMX_DOT16
LLMX_ROWS(llmx_q8_0_rows16_1_single, 1, short, 1, 1)
// Each wave reads four output rows before the first product. Inactive rows read the first valid row and skip their store.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_rows16_1_walk1(RowCall c, const short* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    constexpr unsigned waves = kThreads / 64;
    const unsigned long long first = (unsigned long long)blockIdx.x * (4 * waves) + threadIdx.x / 64;
    if (first >= c.total) return;
    const unsigned lane = threadIdx.x % 64, parts = (unsigned)(nin / 32) * 4;
    WalkTwin<1> t;
    walk_twin<1>(t, q, dx, lane, parts);
    Row row[4];
    WalkRow<1> w[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned long long o = first + j * waves;
        row[j] = row_of(c, first_lane((unsigned)(o < c.total ? o : first)), nin / 32 * kQ8);
        walk_load<1>(w[j], row[j].w, lane, parts);
    }
    schedule_barrier();
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned long long o = first + j * waves;
        if (o >= c.total) break;
        float acc[1][1] = {{walk_dot<1>(w[j], t, lane, parts)}};
        const Row r[1] = {row[j]};
        store_sums<1, 1>(acc, r, lane, o, c, ncols, add);
    }
}
#endif
// The walk builds of one column, H passes a lane (product_core.hpp, block_rows).
#define LLMX_WALK(name, H)                                                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const short* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) { \
        q8_0_walk<H>(c, q, dx, nin, ncols, add);                                                                                                         \
    }
LLMX_WALK(llmx_q8_0_rows16_1_walk2, 2)
LLMX_WALK(llmx_q8_0_rows16_1_walk3, 3)
LLMX_WALK(llmx_q8_0_rows16_1_walk5, 5)
// A group of two to six projections of one column in one launch: two calls over the grid's y, each block taking its call's rows as the build does, call b on its own twin (product_core.hpp, rows_pair).
#define LLMX_PAIR(name, body)                                                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall a, RowCall b, const short* q, const float* dx, unsigned long long nin, int ncols, int add, const short* qb, \
                                                                const float* dxb LLMX_SEEN) {                                                                                        \
        const bool s = blockIdx.y != 0;                                                                                                                                        \
        body(pair_call(a, b), s ? qb : q, s ? dxb : dx, nin, ncols, add);                                                                                                      \
    }
LLMX_PAIR(llmx_q8_0_rows16_1_pair, (q8_0_rows<1, short, 2, 1>))
LLMX_PAIR(llmx_q8_0_rows16_1_walk2_pair, q8_0_walk<2>)
LLMX_PAIR(llmx_q8_0_rows16_1_walk3_pair, q8_0_walk<3>)
LLMX_PAIR(llmx_q8_0_rows16_1_walk5_pair, q8_0_walk<5>)
LLMX_ROWS(llmx_q8_0_rows16_2, 2, short, 2, 2)
LLMX_ROWS(llmx_q8_0_rows16_2_r4, 2, short, 4, 2)
LLMX_ROWS(llmx_q8_0_rows16_4, 4, short, 2, 4)
LLMX_ROWS(llmx_q8_0_rows16_4_r4, 4, short, 4, 4)
LLMX_ROWS(llmx_q8_0_rows16_8, 8, short, 2, 4)
LLMX_ROWS(llmx_q8_0_rows16_8_r4, 8, short, 4, 4)
LLMX_ROWS(llmx_q8_0_rows16_16, 16, short, 2, 4)
LLMX_ROWS(llmx_q8_0_rows8_1, 1, signed char, 2, 1)
LLMX_ROWS(llmx_q8_0_rows8_2, 2, signed char, 2, 2)
LLMX_ROWS(llmx_q8_0_rows8_2_r4, 2, signed char, 4, 2)
LLMX_ROWS(llmx_q8_0_rows8_4, 4, signed char, 2, 4)
LLMX_ROWS(llmx_q8_0_rows8_4_r4, 4, signed char, 4, 4)
LLMX_ROWS(llmx_q8_0_rows8_8, 8, signed char, 2, 4)
LLMX_ROWS(llmx_q8_0_rows8_8_r4, 8, signed char, 4, 4)
LLMX_ROWS(llmx_q8_0_rows8_16, 16, signed char, 4, 8)
// The one-column builds whose store also runs a ring convolution (ConvCols, row_ops_core.hpp conv_in_store).
#define LLMX_ROWS_CONV(name, QT)                                                                                                                                \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const QT* q, const float* dx, unsigned long long nin, int ncols, int add, ConvCols m LLMX_SEEN) { \
        q8_0_rows<1, QT, 2, 1, ConvCols>(c, q, dx, nin, ncols, add, m);                                                                                         \
    }
LLMX_ROWS_CONV(llmx_q8_0_rows16_1_conv, short)
LLMX_ROWS_CONV(llmx_q8_0_rows8_1_conv, signed char)
#define LLMX_HALF(name, C, R, G)                                                                                                                                \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) { \
        q8_0_rows_half<C, R, G>(c, q, dx, nin, ncols, add);                                                                                                     \
    }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_one<1, kSteps>(c, q, dx, nin, add);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1p(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_pair(c, q, dx, nin, add);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1r2(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_one<2, 2>(c, q, dx, nin, add);
}
// The one-column builds by row width: kNarrowSteps under two spans of blocks, kSteps at two rows a wave from the profile's q8_decode_four_steps_from (product_core.hpp, product_twin).
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1s1(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_one<1, kNarrowSteps>(c, q, dx, nin, add);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1r2s1(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_one<2, kNarrowSteps>(c, q, dx, nin, add);
}
// The held builds by the row's spans of blocks, two to nine (kernel_table.hpp, kHeldSpans).
#define LLMX_HELD(name, NS)                                                                                                                                           extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {         q8_0_half_held<NS>(c, q, dx, nin, add, blockIdx.x);                                                                                                                     }
LLMX_HELD(llmx_q8_0_half8_1h2, 2)
LLMX_HELD(llmx_q8_0_half8_1h3, 3)
LLMX_HELD(llmx_q8_0_half8_1h4, 4)
LLMX_HELD(llmx_q8_0_half8_1h5, 5)
LLMX_HELD(llmx_q8_0_half8_1h6, 6)
LLMX_HELD(llmx_q8_0_half8_1h7, 7)
LLMX_HELD(llmx_q8_0_half8_1h8, 8)
LLMX_HELD(llmx_q8_0_half8_1h9, 9)
// The held builds as pair builds: two calls over the grid's y, call b on its own twin, so up to six projections of one or two inputs take one launch (product_core.hpp, rows_pair).
#define LLMX_HELD_PAIR(name, NS) extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall a, RowCall b, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add, const signed char* qb, const float* dxb LLMX_SEEN) { q8_0_half_held<NS>(pair_call(a, b), blockIdx.y ? qb : q, blockIdx.y ? dxb : dx, nin, add, blockIdx.x); }
LLMX_HELD_PAIR(llmx_q8_0_half8_1h2_pair, 2)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h3_pair, 3)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h4_pair, 4)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h5_pair, 5)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h6_pair, 6)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h7_pair, 7)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h8_pair, 8)
LLMX_HELD_PAIR(llmx_q8_0_half8_1h9_pair, 9)
// The held builds over a list of up to four calls, each block one call's rows on that call's twin (product_core.hpp, inputs_list).
#define LLMX_HELD_LIST(name, NS) extern "C" __global__ void __launch_bounds__(kThreads) name(RowList l, unsigned long long nin, int add LLMX_SEEN) { const unsigned bx = blockIdx.x; const int i = (bx >= l.start[0]) + (bx >= l.start[1]) + (bx >= l.start[2]); q8_0_half_held<NS>(list_call(l, i), pick4(i, l.q[0], l.q[1], l.q[2], l.q[3]), pick4(i, l.dx[0], l.dx[1], l.dx[2], l.dx[3]), nin, add, bx - pick4(i, 0u, l.start[0], l.start[1], l.start[2])); }
LLMX_HELD_LIST(llmx_q8_0_half8_1h2_list, 2)
LLMX_HELD_LIST(llmx_q8_0_half8_1h3_list, 3)
LLMX_HELD_LIST(llmx_q8_0_half8_1h4_list, 4)
LLMX_HELD_LIST(llmx_q8_0_half8_1h5_list, 5)
LLMX_HELD_LIST(llmx_q8_0_half8_1h6_list, 6)
LLMX_HELD_LIST(llmx_q8_0_half8_1h7_list, 7)
LLMX_HELD_LIST(llmx_q8_0_half8_1h8_list, 8)
LLMX_HELD_LIST(llmx_q8_0_half8_1h9_list, 9)
// The walking held builds that also take the sum (q8_0_half_walk); past five spans CUDA, whose 32-lane waves never select them, holds them to one block an SM so they keep their registers.
#define LLMX_HELD_WALK(name, NS) extern "C" __global__ void LLMX_TILE8_BOUNDS(NS > 5 ? 1 : 4) name(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add, GroupTail t LLMX_SEEN) { q8_0_half_walk<NS>(c, q, dx, nin, add, t); }
LLMX_HELD_WALK(llmx_q8_0_half8_1h2w, 2)
LLMX_HELD_WALK(llmx_q8_0_half8_1h3w, 3)
LLMX_HELD_WALK(llmx_q8_0_half8_1h4w, 4)
// line: dot4 20, fma 5, ds128 5, load128 7, scratch 0, barrier 4, vgpr<=64
LLMX_HELD_WALK(llmx_q8_0_half8_1h5w, 5)
LLMX_HELD_WALK(llmx_q8_0_half8_1h6w, 6)
LLMX_HELD_WALK(llmx_q8_0_half8_1h7w, 7)
LLMX_HELD_WALK(llmx_q8_0_half8_1h8w, 8)
LLMX_HELD_WALK(llmx_q8_0_half8_1h9w, 9)
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_half8_1r2s4(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    q8_0_half_one<2, kSteps>(c, q, dx, nin, add);
}
#if defined(__gfx906__) && defined(LLMX_DOT16)
LLMX_HALF(llmx_q8_0_half8_5_r4, 5, 4, 4)
#endif
LLMX_HALF(llmx_q8_0_half8_2, 2, 2, 2)
LLMX_HALF(llmx_q8_0_half8_2_r4, 2, 4, 2)
LLMX_HALF(llmx_q8_0_half8_4, 4, 2, 4)
LLMX_HALF(llmx_q8_0_half8_4_r4, 4, 4, 4)
LLMX_HALF(llmx_q8_0_half8_8, 8, 2, 4)
LLMX_HALF(llmx_q8_0_half8_8_r4, 8, 4, 4)
// Builds over 8 columns compute every column they hold, so the host takes the narrowest that holds the call, 9 and 10 columns taking the 11-column build; at two rows a wave they stay within two waves a SIMD (docs/STATUS.md).
LLMX_HALF(llmx_q8_0_half8_11, 11, 2, 4)
LLMX_HALF(llmx_q8_0_half8_12, 12, 2, 4)
LLMX_HALF(llmx_q8_0_half8_13, 13, 2, 4)
LLMX_HALF(llmx_q8_0_half8_14, 14, 2, 4)
LLMX_HALF(llmx_q8_0_half8_15, 15, 2, 4)
LLMX_HALF(llmx_q8_0_half8_16, 16, 2, 4)
// Four rows a wave halve the twin loads a weight row takes, measured faster once the call gives row_four_waves_per_cu waves a compute unit (docs/STATUS.md, dense Q8_0 at 16 columns).
LLMX_HALF(llmx_q8_0_half8_16_r4, 16, 4, 4)
// A call past 16 columns in one launch, blockIdx.y its 16-column chunk, each chunk the 16-column build's body and so its bits; the last chunk may hold 9 to 15 columns (docs/STATUS-2026-12.md, Dense Q8_0 past 16 columns in one launch).
// The chunk is the column map's first column, so the call's pointers stay the kernel's arguments: a CUDA target reads those from constant memory, where a pointer moved to the chunk holds registers through the block loop.
struct ChunkCols {
    unsigned at;
    __device__ unsigned long long x(int c) const { return (unsigned long long)(at + (unsigned)c); }
    __device__ unsigned long long y(int c) const { return (unsigned long long)(at + (unsigned)c); }
    __device__ void store(float* y, float s, int add, unsigned long long) const { *y = add ? *y + s : s; }
};
// At 9 to 16 columns a wave64 block shares each twin load across four outputs.
// Schedule the two eight-column chunks close together so both can reuse the same weights.
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_rows16_16_r4(RowCall c, const short* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    // Take the chunk bit from above the low four block bits. For incomplete groups use adjacent pairs.
    const unsigned long long id = blockIdx.x + (unsigned long long)gridDim.x * blockIdx.y;
    const unsigned long long mask = gridDim.x % 16 == 0 ? 15 : 0;
    const unsigned long long block = ((id >> 1) & ~mask) | (id & mask);
    const unsigned base = 8 * ((id & (mask + 1)) != 0);
    q8_0_rows<8, short, 4, 4, ChunkCols, true>(c, q, dx, nin, ncols - (int)base, add, ChunkCols{base}, block);
}
#endif
#define LLMX_HALF_CHUNKS(name, R)                                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) { \
        const unsigned base = 16u * blockIdx.y;                                                                                                                 \
        q8_0_rows_half<16, R, 4, ChunkCols>(c, q, dx, nin, ncols - (int)base, add, ChunkCols{base});                                                            \
    }
LLMX_HALF_CHUNKS(llmx_q8_0_half8_16y, 2)
LLMX_HALF_CHUNKS(llmx_q8_0_half8_16y_r4, 4)
