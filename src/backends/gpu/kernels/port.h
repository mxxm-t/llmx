// The only file naming vendor intrinsics, but for three f32.gpu sites docs/src/backends-gpu.md names: the kernels reach every lane exchange, byte operation, integer dot, scoped atomic, fence and clock through these wrappers.
// Under HIP each wrapper expands to exactly the builtin or inline assembly the kernels called before it, so moving a call behind one changes no code object.
#pragma once

// The trailing pointers a Windows HIP module's kernels take when a parameter is a struct holding device pointers, unread, so the runtime sees every allocation the call names (docs/src/backends-gpu.md, Seen allocations).
#if defined(LLMX_SEEN_SLOTS)
#define LLMX_SEEN                                                                                                                                          \
    , void *seen0, void *seen1, void *seen2, void *seen3, void *seen4, void *seen5, void *seen6, void *seen7, void *seen8, void *seen9, void *seen10, void *seen11, \
        void *seen12, void *seen13, void *seen14, void *seen15, void *seen16, void *seen17, void *seen18, void *seen19, void *seen20, void *seen21, void *seen22,   \
        void *seen23
#define LLMX_SEEN_COUNT 24
#else
#define LLMX_SEEN
#endif

#if defined(__HIP__)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// The lanes of a wave as the host counts the device's (caps.subgroup_size), which the kernels' shapes take: 64 on gfx9, 32 elsewhere, wave64.gpu's 64-lane build for gfx12 included.
#if defined(__GFX9__)
#define GPU_WAVE 64
#else
#define GPU_WAVE 32
#endif
// 1 on gfx12, where wave64.gpu builds the 128-wide halves prompt tile in 64-lane waves in place of f32.gpu's 32-lane build, with the same shape and bits.
#if defined(__GFX12__)
#define GPU_WAVE64_TILE 1
#else
#define GPU_WAVE64_TILE 0
#endif
// 1 where dot4_i8 is the one instruction the code is compiled with: gfx9 and CUDA; the plain module's other targets leave out the kernels that need it.
#if defined(__GFX9__)
#define GPU_DOT4 1
#else
#define GPU_DOT4 0
#endif
// 1 where the backend takes the f32 module's 8-bit dot kernels, gfx906, the one target CMake builds the dot module for, whose load marks the dot; the other gfx9 targets leave them out.
#if defined(__gfx906__)
#define GPU_DOT4_TAKEN 1
#else
#define GPU_DOT4_TAKEN 0
#endif
// 1 where the int8 class runs in one module on the four-way dot and the 8-bit integer tensor cores: never under HIP, whose dot module (LLMX_DOT16) and delta step rows (rows.h, dot8) take dot4_i8.
#define GPU_IMMA8 0
// 1 where the module has BF16 weights' TF32 and BF16 tensor-core prompt tiles (int16_float_tiles.h, bf16_tile): never under HIP, where BF16 prompts take the F32 wide tile (f32_tile).
#define GPU_FLOAT_MMA 0
// 1 where llmx_delta_step issues its state stores after the gated norm, the order measured on gfx906: HIP; CUDA issues them before it, as holding the state across the norm spills at 255 registers on sm_70, sm_75, sm_80 and sm_90.
#define GPU_DELTA_STATE_LATE 1
// 1 where k_rows places a column's twin block in 32 bits: gfx906's dot module, where every such build's block loop was read to get shorter; no other target was timed.
#if defined(__gfx906__) && defined(LLMX_DOT16)
#define GPU_ROW_TWIN32 1
#else
#define GPU_ROW_TWIN32 0
#endif
// 1 where rel_lanes issues a step's loads after the step before it, the order measured on gfx906: HIP; CUDA issues them at the step, as the other order spills llmx_attention_rel_lanes_g4 at 128 registers on sm_86.
#define GPU_REL_LANES_AHEAD 1
// 1 where every thread of a gated sparse merge takes the splits' largest maximum itself: CUDA and 32-lane waves, where merge_sums was slower at some counts of splits (docs/DEVICE-TUNING.md).
#if GPU_WAVE == 32
#define GPU_MERGE_EACH 1
#else
#define GPU_MERGE_EACH 0
#endif
// 1 where merge_sums adds a group of splits without a branch and its last one to three in one step: gfx906, where it was measured; every other target keeps a branch a split until it is timed (docs/DEVICE-TUNING.md).
#if defined(__gfx906__)
#define GPU_MERGE_GROUPS 1
#else
#define GPU_MERGE_GROUPS 0
#endif
// 1 where a dense decode attention's launch is a grid with the splits in y, so that the host chooses their order: gfx906, where it was measured (docs/DEVICE-TUNING.md).
#if defined(__gfx906__)
#define GPU_SPLITS_ACROSS 1
#else
#define GPU_SPLITS_ACROSS 0
#endif
// llmx_delta_step_row's state loads and stores: nontemporal on gfx906, where they were measured, plain on every other target until it is measured there (docs/DEVICE-TUNING.md).
#if defined(__gfx906__)
#define GPU_STATE_LOAD(p) __builtin_nontemporal_load(p)
#define GPU_STATE_STORE(v, p) __builtin_nontemporal_store(v, p)
#else
#define GPU_STATE_LOAD(p) (*(p))
#define GPU_STATE_STORE(v, p) (*(p) = (v))
#endif
// The launch bounds of the dense int8 tiles, which HIP leaves at the block size so gfx9 keeps its code.
#define LLMX_TILE8_BOUNDS(blocks) __launch_bounds__(kThreads)
// The launch bounds of a block of `threads` held to `blocks` an SM, which HIP leaves at the block size (kernels/f32_exact_rows.h, LLMX_COLS).
#define LLMX_BLOCK_BOUNDS(threads, blocks) __launch_bounds__(threads)
// A block of `threads` held to the registers that keep `waves` waves a SIMD, 256 / waves on gfx9 (docs/src/backends-gpu.md).
#define LLMX_WAVES_BOUNDS(threads, waves) __launch_bounds__(threads) LLMX_WAVES(waves)
// A kernel held to the registers that keep `waves` waves a SIMD, beside launch bounds of its own; CUDA has no such bound.
#define LLMX_WAVES(waves) __attribute__((amdgpu_waves_per_eu(waves)))
// A loop unrolled whole on gfx9, whose 64-lane waves keep the unrolled state in registers; wave32 targets keep the compiler's choice and their code.
#if GPU_WAVE == 64
#define LLMX_UNROLL _Pragma("unroll")
#else
#define LLMX_UNROLL
#endif
// A kernel's by-value struct parameter, which HIP leaves as it is so gfx9 keeps its code.
#define LLMX_GRID_CONST
// A device helper CUDA must inline so its caller keeps no call frame; HIP inlines as it chooses, so gfx9 keeps its code.
#define LLMX_FLAT
// The end of the whole unit at i of n floats, passed to the group helpers by a caller whose units are all whole: n on HIP, so gfx9 keeps its code.
#define LLMX_UNIT_END(i, n) (n)

// The value of lane (this lane xor m), or of lane (this lane + d), within groups of width lanes, the whole wave where no width is given.
template <typename T> __device__ __forceinline__ auto shuffle_xor(T v, int m) { return __shfl_xor(v, m); }
template <typename T> __device__ __forceinline__ auto shuffle_xor(T v, int m, int width) { return __shfl_xor(v, m, width); }
template <typename T> __device__ __forceinline__ auto shuffle_down(T v, int d) { return __shfl_down(v, d); }
template <typename T> __device__ __forceinline__ auto shuffle_down(T v, int d, int width) { return __shfl_down(v, d, width); }
template <typename T> __device__ __forceinline__ auto shuffle_up(T v, int d, int width) { return __shfl_up(v, d, width); }
// v of lane l, a lane each lane may choose.
template <typename T> __device__ __forceinline__ auto shuffle_lane(T v, int l) { return __shfl(v, l); }
// The integer sum over each aligned group of W lanes, which every lane of the group returns.
template <int W> __device__ __forceinline__ int segment_sum(int v) {
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, W);
    return v;
}

// The value of lane (this lane xor M) for M = 1 or 2 by DPP quad_perm within each group of four lanes: selector 0xB1 is [1,0,3,2] (xor 1), 0x4E is [2,3,0,1] (xor 2).
// Both pass row mask 0xF, bank mask 0xF and bound_ctrl false, so every lane writes and reads its partner.
template <int M, typename T> __device__ __forceinline__ auto lane_xor_quad(T v) {
    static_assert(M == 1 || M == 2, "quad_perm exchanges cover xor 1 and 2");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    return __builtin_amdgcn_mov_dpp(v, M == 1 ? 0xB1 : 0x4E, 0xF, 0xF, false);
}
// The value of lane (this lane xor 1) where only that pair of lanes is known to run the exchange.
template <typename T> __device__ __forceinline__ auto pair_lane(T v) { return lane_xor_quad<1>(v); }
// The value of lane (this lane xor M) for M = 4, 8 or 16 by ds_swizzle's bit mode within groups of 32 lanes: offset 0x1F | (M << 10) is and-mask 0x1F, or-mask 0, xor-mask M.
template <int M, typename T> __device__ __forceinline__ auto lane_xor_swizzle(T v) {
    static_assert(M == 4 || M == 8 || M == 16, "swizzle exchanges cover xor 4, 8 and 16");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    return __builtin_amdgcn_ds_swizzle(v, 0x1F | (M << 10));
}
// The value of lane (this lane xor M) for M = 4, 7 or 8 by DPP within each row of 16 lanes: 0x141 is the half-row mirror (xor 7), 0x128 the row rotate by 8 (xor 8).
// Xor 4 takes two moves: the lower 4 lanes of each 8 take row_shl:4, the upper row_shr:4, chosen by bank masks.
template <int M, typename T> __device__ __forceinline__ auto lane_xor_row(T v) {
    static_assert(M == 4 || M == 7 || M == 8, "row exchanges cover xor 4, 7 and 8");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    if constexpr (M == 4) return __builtin_amdgcn_update_dpp(__builtin_amdgcn_update_dpp(v, v, 0x104, 0xF, 0x5, false), v, 0x114, 0xF, 0xA, false);
    else return __builtin_amdgcn_mov_dpp(v, M == 7 ? 0x141 : 0x128, 0xF, 0xF, false);
}
// a + b of lane (this lane xor M), M = 1, 2, 4 or 8 within a row of 16 lanes, by the DPP moves above with an old value of zero, which the compiler folds into the add as v_add_f32_dpp.
// A move with no old value (mov_dpp) stays a v_mov_b32 of its own beside the add.
template <int M> __device__ __forceinline__ float add_lane_xor(float a, float b) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8, "row exchanges cover xor 1, 2, 4 and 8");
    const int x = __float_as_int(b);
    if constexpr (M == 4) return a + __int_as_float(__builtin_amdgcn_update_dpp(__builtin_amdgcn_update_dpp(0, x, 0x104, 0xF, 0x5, false), x, 0x114, 0xF, 0xA, false));
    else return a + __int_as_float(__builtin_amdgcn_update_dpp(0, x, M == 1 ? 0xB1 : M == 2 ? 0x4E : 0x128, 0xF, 0xF, false));
}
// shuffle_down(v, H, 16) for lanes whose partner lies in their row of 16, by DPP row_shl:H with no LDS queue; a lane past its row keeps its own value, as the shuffle gives it.
template <int H> __device__ __forceinline__ float row_down(float v) {
    static_assert(H >= 1 && H <= 15, "row shifts cover 1 to 15 lanes");
    return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x100 | H, 0xF, 0xF, false));
}
// The value of lane (this lane xor m), m below W, where only this lane's group of W lanes is known to run the exchange.
// The partner is in the group, so DPP moves give it with no LDS round trip, whose wait would drain the LDS reads in flight.
template <int W, typename T> __device__ __forceinline__ T group_xor(T v, int m) {
    static_assert(sizeof(T) == 4, "a group exchange moves 32 bits");
    const int b = __builtin_bit_cast(int, v);
    const int r = m == 1 ? lane_xor_quad<1>(b) : m == 2 ? lane_xor_quad<2>(b) : m == 4 ? lane_xor_row<4>(b) : m == 8 ? lane_xor_row<8>(b) : m == 16 ? lane_xor_swizzle<16>(b) : __shfl_xor(b, m);
    return __builtin_bit_cast(T, r);
}

// v of the first active lane, the same in every lane, so the compiler may keep it in a scalar register.
template <typename T> __device__ __forceinline__ auto first_lane(T v) { return __builtin_amdgcn_readfirstlane(v); }
// The lane's place in its wave of either width, whose upper half counts nothing in a wave of 32.
__device__ __forceinline__ unsigned lane_index() { return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)); }
// v of lane l, l the same in every lane (v_readlane_b32).
__device__ __forceinline__ unsigned lane_at(unsigned v, unsigned l) { return (unsigned)__builtin_amdgcn_readlane((int)v, (int)l); }
// The largest v over the wave: xor 1 and 2 by quad DPP, the half-row and row mirrors (0x141, 0x140), then each row of 16 lanes by readlane.
__device__ __forceinline__ unsigned wave_umax(unsigned v) {
    v = max(v, (unsigned)lane_xor_quad<1>(v));
    v = max(v, (unsigned)lane_xor_quad<2>(v));
    v = max(v, (unsigned)__builtin_amdgcn_mov_dpp((int)v, 0x141, 0xF, 0xF, false));
    v = max(v, (unsigned)__builtin_amdgcn_mov_dpp((int)v, 0x140, 0xF, 0xF, false));
    unsigned m = lane_at(v, 0);
#pragma unroll
    for (int r = 16; r < GPU_WAVE; r += 16) m = max(m, lane_at(v, r));
    return m;
}
// The largest v over the wave by fmaxf through wave_umax's moves.
__device__ __forceinline__ float wave_fmax(float v) {
    v = fmaxf(v, __int_as_float(lane_xor_quad<1>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(lane_xor_quad<2>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, false)));
    float m = __uint_as_float(lane_at(__float_as_uint(v), 0));
#pragma unroll
    for (int r = 16; r < GPU_WAVE; r += 16) m = fmaxf(m, __uint_as_float(lane_at(__float_as_uint(v), r)));
    return m;
}
// A bit a lane of the wave, set where that lane's p is nonzero.
__device__ __forceinline__ unsigned long long wave_ballot(int p) { return __ballot(p); }
// Whether p is nonzero in every active lane of the wave.
__device__ __forceinline__ bool wave_all(int p) { return __all(p); }

// Bytes n to n + 3 of the 64-bit value hi:lo, lo the low word, n taken mod 4 (v_alignbyte).
__device__ __forceinline__ unsigned byte_align(unsigned hi, unsigned lo, unsigned n) { return __builtin_amdgcn_alignbyte(hi, lo, n); }
// Bits s to s + 31 of the 64-bit value hi:lo, lo the low word, s taken mod 32 (v_alignbit); the kernels pass s = 16.
__device__ __forceinline__ unsigned bit_align(unsigned hi, unsigned lo, unsigned s) { return __builtin_amdgcn_alignbit(hi, lo, s); }
// Byte i of the result is selector byte i over the bytes of hi:lo, lo bytes 0-3: 0-7 that byte, 8, 9, 10 and 11 the top bit of byte 1, 3, 5 and 7 spread over 8 bits, 12 gives 0x00 and 13 or more 0xFF (v_perm_b32).
// The kernels pass the selectors 0x0B090A08, 0x08010A00, 0x09030B02, 0x0C010C00 and 0x0C030C02, and selectors of bytes 0-7 alone as table lookups into (0x0C080604, 0x03020100) and (0xF4F8FAFC, 0xFDFEFF00).
__device__ __forceinline__ unsigned byte_perm(unsigned hi, unsigned lo, unsigned sel) { return __builtin_amdgcn_perm(hi, lo, sel); }

// s plus the four products of a's and b's signed bytes, or of their two signed 16-bit halves, without saturation (v_dot4_i32_i8, v_dot2_i32_i16).
__device__ __forceinline__ int dot4_i8(int a, int b, int s) { return __builtin_amdgcn_sdot4(a, b, s, false); }
#ifdef LLMX_DOT16
// Unsigned weights times the low bytes of the 16-bit activations.
__device__ __forceinline__ unsigned dot4_u8(unsigned a, unsigned b, unsigned s) { return __builtin_amdgcn_udot4(a, b, s, false); }
#endif
__device__ __forceinline__ int dot2_i16(int a, int b, int s) {
    typedef short halves __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_sdot2(__builtin_bit_cast(halves, a), __builtin_bit_cast(halves, b), s, false);
}
// 1 on gfx11 and gfx12, which have the mixed-sign four-way dot (v_dot4_i32_iu8) and no 16-bit pair dot: the 16-bit twin's row dots run on its byte planes there (int16.gpu, KSplit).
#if defined(__GFX11__) || defined(__GFX12__)
#define GPU_SUDOT4 1
// s plus the four products of a's and b's bytes, a's signed where AS and b's where BS, without saturation (v_dot4_i32_iu8).
template <bool AS, bool BS> __device__ __forceinline__ int sudot4(int a, int b, int s) { return __builtin_amdgcn_sudot4(AS, a, BS, b, s, false); }
#else
#define GPU_SUDOT4 0
#endif
// s plus the two products of a's and b's binary16 halves, in F32 (v_dot2_f32_f16).
__device__ __forceinline__ float dot2_f16(unsigned a, unsigned b, float s) {
    typedef _Float16 halves __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(halves, a), __builtin_bit_cast(halves, b), s, false);
}

// No instruction is scheduled across this point.
__device__ __forceinline__ void schedule_barrier() { __builtin_amdgcn_sched_barrier(0); }
// The end of a group of f32 sums on gfx90a and later gfx9, where the compiler otherwise pairs sums of different groups in packed instructions and holds both groups' values; no instruction, and nothing elsewhere.
__device__ __forceinline__ void sums_apart() {
#if defined(__GFX9__) && !defined(__gfx906__) && !defined(__gfx908__)
    asm volatile("" ::: "memory");
#endif
}
// A pause of the wave in a spin wait, about 64 clocks.
__device__ __forceinline__ void spin_pause() { __builtin_amdgcn_s_sleep(1); }
// Two values the compiler keeps in scalar registers from here on, by an empty asm that ties them to the s constraint.
__device__ __forceinline__ void pin_scalar(unsigned& a, unsigned& b) { asm volatile("" : "+s"(a), "+s"(b)); }
// A copy of v the compiler cannot see through, so what is computed from it again is not held in registers since its first use; `again_block` is for a value every lane shares.
__device__ __forceinline__ unsigned again(unsigned v) {
    asm volatile("" : "+v"(v));
    return v;
}
__device__ __forceinline__ unsigned again_block(unsigned v) {
    asm volatile("" : "+s"(v));
    return v;
}
// The scalar data cache invalidated (s_dcache_inv), and no memory access the compiler moves across the call.
// A scalar load may pass an invalidate that is not waited for: gfx12 counts scalar memory apart and waits here, and on earlier targets the waits for shared memory cover it (docs/src/backends-gpu.md).
__device__ __forceinline__ void scalar_cache_inv() {
    __builtin_amdgcn_s_dcache_inv();
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_kmcnt 0x0" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}
#if defined(__gfx906__)
// A buffer resource of `bytes` from p, whose loads past the end read 0, and its 16- and 8-byte loads at a byte offset.
using buffer_rsrc = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ buffer_rsrc buffer_resource(const void* p, int bytes) { return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, bytes, 0x00020000); }
__device__ __forceinline__ uint4 buffer_load128(buffer_rsrc r, int v) { auto q = __builtin_amdgcn_raw_buffer_load_b128(r, v, 0, 0); return make_uint4(q[0], q[1], q[2], q[3]); }
__device__ __forceinline__ uint2 buffer_load64(buffer_rsrc r, int v) { auto q = __builtin_amdgcn_raw_buffer_load_b64(r, v, 0, 0); return make_uint2(q[0], q[1]); }
// The value of the lane N places along this lane's row of 16, by DPP row_ror.
template <int N> __device__ __forceinline__ float row_ror(float v) { return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x120 + N, 0xf, 0xf, false)); }
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
// The gfx12 matrix unit's 8-bit integer product, 16 by 16 over 16 values added to c (v_wmma_i32_16x16x16_iu8): lane 16 * (k / 8) + i holds a's row i, or b's column i, at byte k % 8 of its two words.
// c[v] at lane 16 * h + j is the sum of a's row v + 8 * h and b's column j; the sums wrap in 32 bits, so they are exact wherever the dot builds' are.
typedef int mat_i2 __attribute__((ext_vector_type(2)));
typedef int mat_i8 __attribute__((ext_vector_type(8)));
template <bool A_SIGNED, bool B_SIGNED> __device__ __forceinline__ mat_i8 mat_iu8(mat_i2 a, mat_i2 b, mat_i8 c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false); }
// The f16 product of a 64-lane wave, 16 by 16 over 16 values added to c in F32 (v_wmma_f32_16x16x16_f16, wave64.gpu alone): lane l holds a's row or b's and c's column l % 16, at the four inner indices (c's rows) from 4 * mat_group(l).
typedef _Float16 mat_h4 __attribute__((ext_vector_type(4)));
typedef float mat_f4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ mat_f4 mat_f16(mat_h4 a, mat_h4 b, mat_f4 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12(a, b, c); }
__device__ __forceinline__ int mat_group(int lane) { return ((lane >> 4) & 1) * 2 + (lane >> 5); }
// Four halves by the transposed load of 8 by 8 blocks of halves (global_load_tr_b128), each lane giving the address of its share of a block; wave64.gpu says how its tile lays them out.
__device__ __forceinline__ mat_h4 load_transposed_h4(const _Float16* p) {
    typedef __fp16 halves4 __attribute__((vector_size(8)));
    return (mat_h4)__builtin_amdgcn_global_load_tr_b128_v4f16((halves4 __attribute__((address_space(1)))*)const_cast<_Float16*>(p));
}
// x of lane l ^ 16 (v_permlanex16) and of lane l ^ 32 (v_permlane64) in a 64-lane wave.
__device__ __forceinline__ float lane_x16(float x) { return __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0x76543210u, 0xfedcba98u, false, false)); }
__device__ __forceinline__ float lane_x32(float x) { return __uint_as_float(__builtin_amdgcn_permlane64(__float_as_uint(x))); }
// 2^x by the unit's v_exp_f32 alone, without the library's scaling of its range.
__device__ __forceinline__ float exp2_unit(float x) { return __builtin_amdgcn_exp2f(x); }
#endif
// A clock at a constant rate whatever the shader clock, for deadlines.
__device__ __forceinline__ auto wall_clock() { return wall_clock64(); }

// Atomic loads and stores at a stated order and scope: block is the workgroup, device the whole device, system every device and the host.
template <typename P> __device__ __forceinline__ auto atomic_load_relaxed_block(P p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
template <typename P> __device__ __forceinline__ auto atomic_load_relaxed_device(P p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
template <typename P> __device__ __forceinline__ auto atomic_load_acquire_device(P p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT); }
template <typename P> __device__ __forceinline__ auto atomic_load_relaxed_system(P p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
template <typename P> __device__ __forceinline__ auto atomic_load_acquire_system(P p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
template <typename P, typename V> __device__ __forceinline__ void atomic_store_relaxed_block(P p, V v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
template <typename P, typename V> __device__ __forceinline__ void atomic_store_relaxed_system(P p, V v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
template <typename P, typename V> __device__ __forceinline__ void atomic_store_release_system(P p, V v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
template <typename P, typename V> __device__ __forceinline__ auto atomic_add_acq_rel_block(P p, V v) { return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP); }
// An acquire fence at device scope.
__device__ __forceinline__ void fence_acquire_device() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
// An acquire fence at system scope.
__device__ __forceinline__ void fence_acquire_system() { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
__device__ __forceinline__ void fence_release_system() { __atomic_thread_fence(__ATOMIC_RELEASE); }
__device__ __forceinline__ void wave_sync() { __syncthreads(); }   // a barrier where one wave is left, which on AMD is the block's
// Shared memory one lane of a wave wrote, visible to the wave's other lanes: a wave runs its LDS operations in order, so only the compiler is held.
__device__ __forceinline__ void lanes_sync() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); }
// A 64-bit value every lane holds alike, read from the first lane into scalar registers, for values the compiler cannot prove uniform.
__device__ __forceinline__ unsigned long long lane0_u64(unsigned long long v) { return (unsigned long long)__builtin_amdgcn_readfirstlane((unsigned)(v >> 32)) << 32 | (unsigned)__builtin_amdgcn_readfirstlane((unsigned)v); }
// A grid barrier of resident blocks in three steps, each called by every thread: stores_sync before the arrive, grid_arrive and grid_wait by the whole first wave, acquire_sync after.
// On gfx9 before gfx940 the barriers wait on LDS alone and the counter goes on the scalar path; elsewhere they are __syncthreads and device-scope atomics (docs/src/backends-gpu.md, port.h).
#if defined(__GFX9__) && !defined(__gfx940__) && !defined(__gfx941__) && !defined(__gfx942__) && !defined(__gfx950__)
__device__ __forceinline__ void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void stores_sync() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void grid_arrive(unsigned* bar) {
    unsigned one = 1u;
    // A caller's pointer can sit in vector registers, which the scalar atomic cannot take.
    bar = (unsigned*)lane0_u64((unsigned long long)bar);
    asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "+s"(one) : "s"(bar) : "memory");
}
#define GPU_GRID_SCALAR 1
__device__ __forceinline__ void acquire_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\tbuffer_wbinvl1_vol" ::: "memory"); }
#else
__device__ __forceinline__ void lds_sync() { __syncthreads(); }
__device__ __forceinline__ void stores_sync() { __threadfence(); __syncthreads(); }
__device__ __forceinline__ void grid_arrive(unsigned* bar) { if (threadIdx.x == 0) atomicAdd(bar, 1u); }
#define GPU_GRID_SCALAR 0
__device__ __forceinline__ void acquire_sync() { __syncthreads(); fence_acquire_device(); }
#endif
// The device library's tanhf.
__device__ __forceinline__ float gpu_tanhf(float x) { return tanhf(x); }
// A constexpr host table read in device code, which HIP reads in place.
#define GPU_TABLE(a) (a)

// Pointer qualifiers: memory no lane writes during the launch, which the compiler may read through scalar loads, and global memory.
#define GPU_CONSTANT_SPACE __attribute__((address_space(4)))
#define GPU_GLOBAL_SPACE __attribute__((address_space(1)))
// N 32-bit words as one vector, under HIP the same type as gpu_vector and under CUDA one of 4-byte alignment. Memory holds them as GPU_PACKED.
template <int N> using gpu_words = unsigned __attribute__((ext_vector_type(N)));
// A T in memory that is aligned to 4 bytes at most, read whole in one load. The alignment stands on a struct, as clang drops one written in a type alias without a warning.
template <typename T> struct __attribute__((packed, aligned(alignof(T) < 4 ? alignof(T) : 4))) gpu_packed {
    T v;
    __device__ __forceinline__ operator T() const { return v; }
};
#define GPU_PACKED(T) gpu_packed<T>
// A word in private memory that is read back at other types with no barrier between; a typedef, since clang drops the attribute in a using.
typedef unsigned gpu_alias_word __attribute__((may_alias));
#define GPU_ALIAS_WORD gpu_alias_word
// A private word's declared type: T under HIP, unsigned under CUDA.
#define GPU_PRIVATE_WORD(T) T
// N 32-bit words aligned to their whole size.
template <int N> using gpu_vector = unsigned __attribute__((ext_vector_type(N)));
// The vector at p in one volatile load, so a spin on it sees each peer's store.
template <int N> __device__ __forceinline__ gpu_vector<N> load_volatile(const gpu_vector<N>* p) { return *(const volatile gpu_vector<N>*)p; }
// The vector to p in one store.
template <int N> __device__ __forceinline__ void store_vector(gpu_vector<N>* p, gpu_vector<N> v) { *p = v; }
// The word of 64-byte line `line` of the kernel's code from here to the symbol `to`, read into L2, or 0 past it or `cap` lines; `volatile` behind `cap` makes the asm a write to memory for the compiler (docs/src/backends-gpu.md).
#define GPU_CODE_PREFETCH_AT(to, line, cap, ...) ({ unsigned long long pc_; int ahead_; asm __VA_ARGS__("s_getpc_b64 %0\n\ts_mov_b32 %1, " to "-." : "=s"(pc_), "=s"(ahead_)); gpu_code_line(pc_, ahead_, line, cap); })
// The prefetch to the label GPU_CODE_END(end) places at the kernel's last statement.
#define GPU_CODE_PREFETCH(end, line, cap, ...) GPU_CODE_PREFETCH_AT(".L" #end, line, cap, __VA_ARGS__)
#define GPU_CODE_END(end) asm volatile(".L" #end ":")
// The prefetch to the empty function GPU_CODE_STOP(stop) defines right after the kernel, for a kernel whose last statement is not its last code.
// Its own alignment of 4 keeps it at the kernel's end under the build's page alignment of functions (LLMX_HIP_FLAGS).
#define GPU_CODE_PREFETCH_TO(stop, line, cap, ...) GPU_CODE_PREFETCH_AT(#stop, line, cap, __VA_ARGS__)
#define GPU_CODE_STOP(stop) extern "C" __device__ __attribute__((visibility("hidden"), used, noinline, aligned(4))) void stop() {}
__device__ __forceinline__ unsigned gpu_code_line(unsigned long long pc, int ahead, unsigned line, unsigned cap) {
    const long long span = (long long)ahead + (long long)(pc & 63ull);
    const unsigned lines = span <= 0 ? 0u : span >= 64ll * cap ? cap : (unsigned)(span / 64);
    unsigned v = 0;
    if (line < lines) v = *(const volatile unsigned*)((pc & ~63ull) + 64ull * line);
    return v;
}
// Holds a prefetched word live in a register until here, so its load is not dropped.
__device__ __forceinline__ void code_keep(unsigned v) { asm volatile("" ::"v"(v)); }
// On gfx906, v once a word of each 64-byte line of the launch's arguments with a bit in Lines has come; elsewhere v as it is (docs/src/backends-gpu.md, Argument lines).
// Only for a kernel's own body, since a called function has no argument pointer; the asm is not volatile, as in GPU_CODE_PREFETCH_AT, and stays only while v, a uniform value the kernel uses, is used.
template <unsigned Lines, typename T> __device__ __forceinline__ T behind_args(T v) {
#if defined(__gfx906__)
    if constexpr (Lines != 0) {
        const GPU_CONSTANT_SPACE unsigned* a = (const GPU_CONSTANT_SPACE unsigned*)__builtin_amdgcn_kernarg_segment_ptr();
        unsigned w[8];
#pragma unroll
        for (unsigned q = 0; q < 8; ++q) w[q] = a[16 * (Lines >> q & 1u ? q : __builtin_ctz(Lines))];
        asm("" : "+s"(v) : "s"(w[0]), "s"(w[1]), "s"(w[2]), "s"(w[3]), "s"(w[4]), "s"(w[5]), "s"(w[6]), "s"(w[7]));
    }
#endif
    return v;
}
// A direct branch reaches 2^15 instruction words, so a kernel keeps long branches of its code in calls.
constexpr bool kShortBranches = true;
// The same pointer, its value hidden from the compiler, so a function called with it is not specialized for its one caller's address.
template <class T>
__device__ __forceinline__ T* pointer_hidden(T* p) {
    asm volatile("" : "+v"(p));
    return p;
}
// a + b with a as the first source, whose NaN the add returns when both are NaN, so a sum keeps the sign the source order gives whatever operand order the compiler picks.
__device__ __forceinline__ float add_ordered(float a, float b) {
    float r;
    asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

#elif defined(__CUDACC__)

#include <cuda_fp16.h>
#include <cstring>
#include <type_traits>
#define LLMX_PORT_MODEL __host__ __device__ __forceinline__ constexpr
#define LLMX_PORT_BITS __host__ __device__ __forceinline__

#elif defined(LLMX_PORT_HOST_MODEL)

// The host build of the mappings' arithmetic, which tests/gpu_port.cpp checks against models of the instructions.
#include <cstring>
#include <type_traits>
#define LLMX_PORT_MODEL inline constexpr
#define LLMX_PORT_BITS inline

#else
#error "port.h has wrappers for HIP and CUDA alone"
#endif

#if !defined(__HIP__)

// An AMD byte selector as a PTX prmt selector: bytes 0-7 as they are, 8-11 the sign of byte 1, 3, 5 or 7 (nibble bit 3), and the bytes that select 12 (zero) or 13 and more (0xFF) masked in after.
struct PortPrmt { unsigned nibbles, clear, ones; };
LLMX_PORT_MODEL PortPrmt port_prmt(unsigned sel) {
    PortPrmt r{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (8 * i)) & 0xffu;
        if (s < 8u) r.nibbles |= s << (4 * i);
        else if (s < 12u) r.nibbles |= (8u | (2u * (s - 8u) + 1u)) << (4 * i);
        else if (s == 12u) r.clear |= 0xffu << (8 * i);
        else r.ones |= 0xffu << (8 * i);
    }
    return r;
}
// Two signed 16-bit products summed in wrapping 32-bit arithmetic, as the AMD instruction without clamp.
LLMX_PORT_MODEL int port_dot2_i16(int a, int b, int s) {
    const unsigned lo = (unsigned)((int)(short)a * (int)(short)b), hi = (unsigned)((int)(short)(a >> 16) * (int)(short)(b >> 16));
    return (int)((unsigned)s + lo + hi);
}
// The lanes of a 32-lane warp in lane's segment of `width` lanes, width a power of two, the whole warp from 32 up.
LLMX_PORT_MODEL unsigned port_segment_mask(int width, unsigned lane) {
    return width >= 32 ? 0xffffffffu : ((1u << width) - 1u) << (lane & ~(unsigned)(width - 1));
}
// The word a scoped PTX load gives read as T, or a T as the word a store writes, bit for bit: a float travels as its bits, never as the integer value of them.
template <typename T, typename W> LLMX_PORT_BITS T port_word_as(W w) {
    static_assert(sizeof(T) == sizeof(W) && std::is_trivially_copyable_v<T>, "a word reads as a type of its own size");
    T t;
    memcpy(&t, &w, sizeof t);
    return t;
}

#endif

#if defined(__CUDACC__)

// Under CUDA a wave is a warp of 32 lanes; an exchange of a width names that width's lanes alone, since a kernel may run a loop whose trip count differs between the segments of one warp.
#define GPU_WAVE 32
#define GPU_WAVE64_TILE 0
#define GPU_DOT4 1
#define GPU_DOT4_TAKEN 1
#define GPU_SUDOT4 0
#define GPU_DELTA_STATE_LATE 0
#define GPU_REL_LANES_AHEAD 0
#define GPU_MERGE_EACH 1
#define GPU_MERGE_GROUPS 0
#define GPU_SPLITS_ACROSS 0
// The delta step kernels state loads and stores, plain under CUDA until nontemporal ones are measured there.
#define GPU_STATE_LOAD(p) (*(p))
#define GPU_STATE_STORE(v, p) (*(p) = (v))

#define LLMX_FULL_WARP 0xffffffffu
__device__ __forceinline__ unsigned lane_index() {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}
__device__ __forceinline__ unsigned segment_lanes(int width) { return port_segment_mask(width, lane_index()); }
template <typename T> __device__ __forceinline__ auto shuffle_xor(T v, int m) { return __shfl_xor_sync(LLMX_FULL_WARP, v, m); }
template <typename T> __device__ __forceinline__ auto shuffle_xor(T v, int m, int width) { return __shfl_xor_sync(segment_lanes(width), v, m, width); }
template <typename T> __device__ __forceinline__ auto shuffle_down(T v, int d) { return __shfl_down_sync(LLMX_FULL_WARP, v, d); }
template <typename T> __device__ __forceinline__ auto shuffle_down(T v, int d, int width) { return __shfl_down_sync(segment_lanes(width), v, d, width); }
template <typename T> __device__ __forceinline__ auto shuffle_up(T v, int d, int width) { return __shfl_up_sync(segment_lanes(width), v, d, width); }
template <typename T> __device__ __forceinline__ auto shuffle_lane(T v, int l) { return __shfl_sync(LLMX_FULL_WARP, v, l); }
// a + b: CUDA's adds give one canonical NaN, so the operand order cannot change a sum's bits.
__device__ __forceinline__ float add_ordered(float a, float b) { return a + b; }
// Before sm_80, which lacks redux.sync, a segment's sum is a shuffle tree, the same exact integer sum.
template <int W> __device__ __forceinline__ int segment_sum(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(segment_lanes(W), v);
#else
    for (int m = W / 2; m > 0; m /= 2) v += __shfl_xor_sync(segment_lanes(W), v, m, W);
    return v;
#endif
}
template <int M, typename T> __device__ __forceinline__ auto lane_xor_quad(T v) {
    static_assert(M == 1 || M == 2, "quad_perm exchanges cover xor 1 and 2");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    return __shfl_xor_sync(LLMX_FULL_WARP, v, M);
}
template <int M, typename T> __device__ __forceinline__ auto lane_xor_swizzle(T v) {
    static_assert(M == 4 || M == 8 || M == 16, "swizzle exchanges cover xor 4, 8 and 16");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    return __shfl_xor_sync(LLMX_FULL_WARP, v, M);
}
template <int M, typename T> __device__ __forceinline__ auto lane_xor_row(T v) {
    static_assert(M == 4 || M == 7 || M == 8, "row exchanges cover xor 4, 7 and 8");
    static_assert(__is_same(T, int) || __is_same(T, unsigned), "lane exchanges move a 32-bit integer's bits; a float goes through lane_xor");
    return __shfl_xor_sync(LLMX_FULL_WARP, v, M);
}
template <int M> __device__ __forceinline__ float add_lane_xor(float a, float b) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8, "row exchanges cover xor 1, 2, 4 and 8");
    return a + __shfl_xor_sync(LLMX_FULL_WARP, b, M);
}
template <int H> __device__ __forceinline__ float row_down(float v) { return __shfl_down_sync(segment_lanes(16), v, H, 16); }
// The pair's exchange names the pair alone: the 8-bit rows hand a block's scale to the odd lane in a loop whose trip count differs between pairs, and a full-warp mask there is undefined.
// It waits for every named lane, so lanes already past the loop met it from the wave sum's shuffles and both exchanged wrong values (docs/STATUS-2026-11.md, CUDA backend step 4).
template <typename T> __device__ __forceinline__ auto pair_lane(T v) { return __shfl_xor_sync(segment_lanes(2), v, 1); }
// A group's exchange names the group alone: the delta rule sums a token's eight lanes in a branch the other tokens' lanes of the warp skip (docs/STATUS-2026-11.md, CUDA backend step 5).
template <int W, typename T> __device__ __forceinline__ auto group_xor(T v, int m) { return __shfl_xor_sync(segment_lanes(W), v, m, W); }
template <typename T> __device__ __forceinline__ auto first_lane(T v) { return __shfl_sync(LLMX_FULL_WARP, v, 0); }
__device__ __forceinline__ unsigned lane_at(unsigned v, unsigned l) { return __shfl_sync(LLMX_FULL_WARP, v, l); }
__device__ __forceinline__ unsigned wave_umax(unsigned v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(LLMX_FULL_WARP, v);
#else
    for (int m = 16; m > 0; m /= 2) v = max(v, __shfl_xor_sync(LLMX_FULL_WARP, v, m));
    return v;
#endif
}
__device__ __forceinline__ float wave_fmax(float v) {
    for (int m = 16; m > 0; m /= 2) v = fmaxf(v, __shfl_xor_sync(LLMX_FULL_WARP, v, m));
    return v;
}
__device__ __forceinline__ unsigned long long wave_ballot(int p) { return __ballot_sync(LLMX_FULL_WARP, p); }
__device__ __forceinline__ bool wave_all(int p) { return __all_sync(LLMX_FULL_WARP, p); }

__device__ __forceinline__ unsigned byte_align(unsigned hi, unsigned lo, unsigned n) { return __funnelshift_r(lo, hi, (n & 3u) * 8u); }
__device__ __forceinline__ unsigned bit_align(unsigned hi, unsigned lo, unsigned s) { return __funnelshift_r(lo, hi, s); }
// prmt is written out because __byte_perm keeps three bits of each selector nibble, which drops the sign mode selectors 8 to 11 need.
__device__ __forceinline__ unsigned byte_perm(unsigned hi, unsigned lo, unsigned sel) {
    const PortPrmt p = port_prmt(sel);
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(p.nibbles));
    return (r & ~(p.clear | p.ones)) | p.ones;
}

__device__ __forceinline__ int dot4_i8(int a, int b, int s) { return __dp4a(a, b, s); }
__device__ __forceinline__ int dot2_i16(int a, int b, int s) { return port_dot2_i16(a, b, s); }
__device__ __forceinline__ float dot2_f16(unsigned a, unsigned b, float s) {
    const auto h = [](unsigned v, int i) { return __half2float(__ushort_as_half((unsigned short)(v >> (16 * i)))); };
    return fmaf(h(a, 1), h(b, 1), fmaf(h(a, 0), h(b, 0), s));
}
// Every CUDA target has the four-way dot (GPU_DOT4, above), and from sm_80 the 8-bit integer tensor cores, so the int8 class takes both in its one module.
// Before sm_80 the tensor-core products below are four-way dots over exchanged fragments: the same wrapping int32 sums, slower.
#define GPU_IMMA8 1
// From sm_80 the targets have TF32 and BF16 tensor cores: BF16 weights and binary16 activations both reach TF32 exactly, and BF16 weights are BF16 inputs as stored; older targets' modules lack the tiles.
#define GPU_FLOAT_MMA (__CUDA_ARCH__ >= 800)
#if GPU_FLOAT_MMA
// 16 bytes from global to shared memory without passing through registers, and the waits on them (cp.async, which every target with GPU_FLOAT_MMA has).
__device__ __forceinline__ void copy16_async(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
template <int N> __device__ __forceinline__ void copies_wait_but() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#endif
// d = the 16 by 8 product of a (16 rows by 8 TF32 values) and b (8 values by 8 columns), summed from zero in F32 (mma m16n8k8 tf32).
// Lane l holds a's rows l / 4 and l / 4 + 8 at columns l % 4 (a[0], a[1]) and l % 4 + 4 (a[2], a[3]), b's column l / 4 at rows l % 4 and l % 4 + 4, and d as mma_s8's.
__device__ __forceinline__ void mma_tf32(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f));
}
// d = the 16 by 8 product of a (16 rows by 16 BF16 values) and b (16 values by 8 columns), summed from zero in F32 (mma m16n8k16 bf16).
// Each register holds two values, the lower k in its low half, at mma_tf32's positions with a value pair in place of a value.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f));
}
// The dense int8 tiles' blocks an SM: two hold a tile to 128 registers, which the tensor-core fragments pass otherwise (docs/STATUS-2026-11.md, CUDA int8 tiles of every type on the tensor cores).
#define LLMX_TILE8_BOUNDS(blocks) __launch_bounds__(kThreads, blocks)
#define LLMX_WAVES_BOUNDS(threads, waves) __launch_bounds__(threads)
#define LLMX_WAVES(waves)
#define LLMX_UNROLL
#define LLMX_BLOCK_BOUNDS(threads, blocks) __launch_bounds__(threads, blocks)
// A kernel's by-value struct parameter read in place, since a kernel taking its address otherwise copies it to local memory (docs/STATUS-2026-11.md, CUDA prompt gap).
#define LLMX_GRID_CONST const __grid_constant__
// A device helper inlined into its caller, whose call frame and argument copies otherwise spill a register-bound kernel.
#define LLMX_FLAT __attribute__((always_inline))
// i + 4 on CUDA, where the helpers' partial-unit tails would keep an indexed array in local memory.
#define LLMX_UNIT_END(i, n) ((unsigned long long)(i) + 4)
// d += the 16 by 8 product of a (16 rows by 32 signed bytes) and b (32 signed bytes by 8 columns), exact in wrapping int32 (mma m16n8k32 s8).
// Lane l holds a's rows l / 4 and l / 4 + 8 at words l % 4 and l % 4 + 4, b's column l / 4 at the same words, and d's rows l / 4 and l / 4 + 8 at columns 2 * (l % 4) and the next.
__device__ __forceinline__ void mma_s8(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
#if __CUDA_ARCH__ < 800
    const int g = (int)lane_index() / 4, c = 2 * ((int)lane_index() % 4);
    for (int w = 0; w < 4; ++w) {
        const int r0 = __shfl_sync(LLMX_FULL_WARP, a[0], 4 * g + w), r0h = __shfl_sync(LLMX_FULL_WARP, a[2], 4 * g + w);
        const int r8 = __shfl_sync(LLMX_FULL_WARP, a[1], 4 * g + w), r8h = __shfl_sync(LLMX_FULL_WARP, a[3], 4 * g + w);
        const int c0 = __shfl_sync(LLMX_FULL_WARP, b[0], 4 * c + w), c0h = __shfl_sync(LLMX_FULL_WARP, b[1], 4 * c + w);
        const int c1 = __shfl_sync(LLMX_FULL_WARP, b[0], 4 * c + 4 + w), c1h = __shfl_sync(LLMX_FULL_WARP, b[1], 4 * c + 4 + w);
        d[0] = __dp4a(r0h, c0h, __dp4a(r0, c0, d[0]));
        d[1] = __dp4a(r0h, c1h, __dp4a(r0, c1, d[1]));
        d[2] = __dp4a(r8h, c0h, __dp4a(r8, c0, d[2]));
        d[3] = __dp4a(r8h, c1h, __dp4a(r8, c1, d[3]));
    }
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// d += the 16 by 8 product over 16 signed bytes (mma m16n8k16 s8): a0 holds a's row l / 4 and a1 its row l / 4 + 8 at word l % 4, b b's column l / 4 at that word, d as above.
__device__ __forceinline__ void mma_s8_k16(int (&d)[4], int a0, int a1, int b) {
#if __CUDA_ARCH__ < 800
    const int g = (int)lane_index() / 4, c = 2 * ((int)lane_index() % 4);
    for (int w = 0; w < 4; ++w) {
        const int r0 = __shfl_sync(LLMX_FULL_WARP, a0, 4 * g + w), r8 = __shfl_sync(LLMX_FULL_WARP, a1, 4 * g + w);
        const int c0 = __shfl_sync(LLMX_FULL_WARP, b, 4 * c + w), c1 = __shfl_sync(LLMX_FULL_WARP, b, 4 * c + 4 + w);
        d[0] = __dp4a(r0, c0, d[0]);
        d[1] = __dp4a(r0, c1, d[1]);
        d[2] = __dp4a(r8, c0, d[2]);
        d[3] = __dp4a(r8, c1, d[3]);
    }
#else
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
#endif
}
#if GPU_FLOAT_MMA
// d += the product of a's signed bytes and b's unsigned bytes at mma_s8's places (mma m16n8k32 s8.u8), which the 16-bit tile's low byte plane takes from sm_80 on.
__device__ __forceinline__ void mma_s8u8(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// The same over 16 bytes at mma_s8_k16's places (mma m16n8k16 s8.u8), for the K-quants whose scale changes every 16 values.
__device__ __forceinline__ void mma_s8u8_k16(int (&d)[4], int a0, int a1, int b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
}
#endif
// Four 8 by 16-byte matrices from shared memory, lane l giving row l % 8 of matrix l / 8; r[j] gets matrix j's row l / 4 at bytes 4 * (l % 4) on (ldmatrix x4).
// Before sm_75, which lacks ldmatrix, each lane takes matrix j's row l / 4 address from lane 8 j + l / 4 and loads its word, the same bytes.
__device__ __forceinline__ void ldsm_x4(int (&r)[4], const void* row) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(row)));
#else
    const unsigned l = lane_index();
    for (int j = 0; j < 4; ++j) {
        const char* p = (const char*)__shfl_sync(LLMX_FULL_WARP, (unsigned long long)row, 8 * j + l / 4);
        r[j] = *(const int*)(p + 4 * (l % 4));
    }
#endif
}

__device__ __forceinline__ void schedule_barrier() {}
__device__ __forceinline__ void spin_pause() { __nanosleep(64); }
// The global timer, in nanoseconds; the host reads its rate as 1 GHz.
__device__ __forceinline__ unsigned long long wall_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Scoped atomics as PTX loads and stores: cta is the block, gpu the device, sys every device and the host.
#define LLMX_PTX_LOAD(fn, op)                                                                                       \
    template <typename P> __device__ __forceinline__ auto fn(P p) {                                                 \
        using T = std::remove_cv_t<std::remove_pointer_t<P>>;                                                       \
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "atomics cover 32 and 64-bit words");                       \
        if constexpr (sizeof(T) == 4) { unsigned v; asm volatile(op ".b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return port_word_as<T>(v); } \
        else { unsigned long long v; asm volatile(op ".b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return port_word_as<T>(v); } \
    }
#define LLMX_PTX_STORE(fn, op)                                                                                      \
    template <typename P, typename V> __device__ __forceinline__ void fn(P p, V v) {                                \
        using T = std::remove_cv_t<std::remove_pointer_t<P>>;                                                       \
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "atomics cover 32 and 64-bit words");                       \
        if constexpr (sizeof(T) == 4) asm volatile(op ".b32 [%0], %1;" :: "l"(p), "r"(port_word_as<unsigned>((T)v)) : "memory");  \
        else asm volatile(op ".b64 [%0], %1;" :: "l"(p), "l"(port_word_as<unsigned long long>((T)v)) : "memory");                 \
    }
LLMX_PTX_LOAD(atomic_load_relaxed_block, "ld.relaxed.cta")
LLMX_PTX_LOAD(atomic_load_relaxed_device, "ld.relaxed.gpu")
LLMX_PTX_LOAD(atomic_load_acquire_device, "ld.acquire.gpu")
LLMX_PTX_LOAD(atomic_load_relaxed_system, "ld.relaxed.sys")
LLMX_PTX_LOAD(atomic_load_acquire_system, "ld.acquire.sys")
LLMX_PTX_STORE(atomic_store_relaxed_block, "st.relaxed.cta")
LLMX_PTX_STORE(atomic_store_relaxed_system, "st.relaxed.sys")
LLMX_PTX_STORE(atomic_store_release_system, "st.release.sys")
#undef LLMX_PTX_LOAD
#undef LLMX_PTX_STORE
__device__ __forceinline__ void sums_apart() {}
__device__ __forceinline__ void fence_acquire_device() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void fence_acquire_system() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_release_system() { fence_acquire_system(); }
// The grid barrier's steps (the HIP section has their contract).
__device__ __forceinline__ void lds_sync() { __syncthreads(); }
__device__ __forceinline__ void wave_sync() { __syncwarp(); }   // a barrier where one warp is left; exited warps are no part of __syncthreads' contract
__device__ __forceinline__ void lanes_sync() { __syncwarp(); }   // shared memory one lane of a warp wrote, visible to the warp's other lanes
__device__ __forceinline__ void stores_sync() { __threadfence(); __syncthreads(); }
__device__ __forceinline__ void grid_arrive(unsigned* bar) { if (threadIdx.x == 0) atomicAdd(bar, 1u); }
#define GPU_GRID_SCALAR 0
__device__ __forceinline__ void acquire_sync() { __syncthreads(); fence_acquire_device(); }
#define GPU_ROW_TWIN32 0
// CUDA reads no host array in device code, so each table read there is a device copy made from it at compile time.
template <typename T, unsigned N> struct gpu_table_of { T v[N]; };
template <typename T, unsigned N> constexpr gpu_table_of<T, N> gpu_table_copy(const T (&a)[N]) {
    gpu_table_of<T, N> t{};
    for (unsigned i = 0; i < N; ++i) t.v[i] = a[i];
    return t;
}
template <const auto& A> __device__ constexpr auto gpu_table_v = gpu_table_copy(A);
#define GPU_TABLE(a) (gpu_table_v<a>.v)

#define GPU_CONSTANT_SPACE
#define GPU_GLOBAL_SPACE
// The vector's lanes by index and, up to four, by name, laid out as N words at 4-byte alignment.
template <int N> struct gpu_words_of {
    unsigned w_[N];
    __device__ unsigned& operator[](int i) { return w_[i]; }
    __device__ unsigned operator[](int i) const { return w_[i]; }
};
template <> struct gpu_words_of<2> {
    union { unsigned w_[2]; struct { unsigned x, y; }; };
    __device__ unsigned& operator[](int i) { return w_[i]; }
    __device__ unsigned operator[](int i) const { return w_[i]; }
};
template <> struct gpu_words_of<3> {
    union { unsigned w_[3]; struct { unsigned x, y, z; }; };
    __device__ unsigned& operator[](int i) { return w_[i]; }
    __device__ unsigned operator[](int i) const { return w_[i]; }
};
template <> struct gpu_words_of<4> {
    union { unsigned w_[4]; struct { unsigned x, y, z, w; }; };
    __device__ unsigned& operator[](int i) { return w_[i]; }
    __device__ unsigned operator[](int i) const { return w_[i]; }
};
template <int N> using gpu_words = gpu_words_of<N>;
// The words' own type has the alignment.
#define GPU_PACKED(T) T
// Under CUDA the words are read back as before, and no kernel is known to be wrong there (docs/src/backends-gpu.md).
#define GPU_ALIAS_WORD unsigned
#define GPU_PRIVATE_WORD(T) unsigned
// Four words aligned to 16 bytes, the one width the kernels take whole, and its volatile load.
struct alignas(16) gpu_vector4 {
    union { unsigned w_[4]; struct { unsigned x, y, z, w; }; };
};
template <int N> using gpu_vector = std::enable_if_t<N == 4, gpu_vector4>;
__device__ __forceinline__ gpu_vector4 load_volatile(const gpu_vector4* p) {
    gpu_vector4 r;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
// The vector to p in one store: nvcc splits a plain store into four word stores where a loop stores one value to several places, and keeps st.global.wt whole.
// A system-scope strong store, so the staging words a peer spins on with system-scope volatile loads are a pair the PTX memory model orders (docs/src/backends-gpu.md).
__device__ __forceinline__ void store_vector(gpu_vector4* p, gpu_vector4 v) { __stwt((uint4*)p, make_uint4(v.x, v.y, v.z, v.w)); }
// No code prefetch: PTX has no read of the kernel's own code, so the word is 0 and neither a label nor a stop function is placed.
#define GPU_CODE_PREFETCH(end, line, cap, ...) 0u
#define GPU_CODE_END(end)
#define GPU_CODE_PREFETCH_TO(stop, line, cap, ...) 0u
#define GPU_CODE_STOP(stop)
__device__ __forceinline__ void code_keep(unsigned) {}
template <unsigned Lines, typename T> __device__ __forceinline__ T behind_args(T v) { return v; }
constexpr bool kShortBranches = false;
template <class T>
__device__ __forceinline__ T* pointer_hidden(T* p) { return p; }
// A copy of v the compiler cannot see through, so what is computed from it again is not held in registers since its first use.
__device__ __forceinline__ unsigned again(unsigned v) {
    asm volatile("" : "+r"(v));
    return v;
}
__device__ __forceinline__ unsigned again_block(unsigned v) { return again(v); }

// tanh as (1 - e) / (1 + e) of e = expf(-2|x|) with an IEEE divide, since CUDA's tanhf flushes subnormals in its reciprocal and the kernels keep them (tests/cuda_sass.py).
__device__ __forceinline__ float gpu_tanhf(float x) {
    const float e = expf(-2.0f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

#endif

#if defined(__HIP__) || defined(__CUDACC__)
// A grid barrier's deadline: fault is the host word a late wait sets, timeout the wall-clock ticks a wait may take, 0 for none (backend_core.hpp, grid_guards).
struct GridGuard {
    unsigned* fault;
    unsigned long long timeout;
};
extern "C" {
__device__ GridGuard llmx_grid_guard;
}
// A wait checks its deadline once every this many spins, milliseconds of spinning, since an armed check reads the backend's fault word in host memory and every 64 spins slowed decode by 2%.
constexpr unsigned kGridCountBits = 14, kGridSpinChecks = 1u << kGridCountBits;
// A wait's word: the low 14 bits count its spins, and from its first check bit 31 is set and bits 14 to 30 hold its start in units of 2^20 wall-clock ticks, so a deadline is at most 2^37 ticks, 1374 s at 100 MHz and 137 s at 1 GHz.
constexpr unsigned kGridStarted = 0x80000000u, kGridMark = 0x1FFFFu, kGridTickShift = 20;
// The guard, the clock and the fault word are the same for every lane, which the compiler cannot see; read into scalar registers, a wait's loop and bar stay on the scalar path.
#if defined(__HIP__)
__device__ __forceinline__ unsigned grid_uniform(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ unsigned long long grid_uniform(unsigned long long v) { return (unsigned long long)grid_uniform((unsigned)(v >> 32)) << 32 | grid_uniform((unsigned)v); }
#else
template <typename T> __device__ __forceinline__ T grid_uniform(T v) { return v; }
#endif
// The check a wait makes every kGridSpinChecks spins: it takes the wait's word and returns the word to go on with, 0 past the deadline or once an earlier wait failed the backend.
// It has no branch, so inlined in a wait under divergent control flow it leaves the wait's loop and bar in scalar registers; with no guard it reads the timeout's own low word as the fault word.
__device__ __forceinline__ unsigned grid_check(unsigned word) {
    // The timeout is taken in 32-bit halves: gfx9 has no scalar 64-bit less-than, and a vector compare would hold its constant in vector registers across the caller.
    const unsigned* const half = (const unsigned*)&llmx_grid_guard.timeout;
    const unsigned lo = grid_uniform(half[0]), hi = grid_uniform(half[1]);
    const bool timed = (lo | hi) != 0u;
    const unsigned* const fault = timed ? (const unsigned*)grid_uniform((unsigned long long)llmx_grid_guard.fault) : (const unsigned*)&llmx_grid_guard.timeout;
    const unsigned now = grid_uniform((unsigned)((unsigned long long)wall_clock() >> kGridTickShift) & kGridMark);
    const bool failed = grid_uniform(atomic_load_relaxed_system(fault)) != 0u;
    const unsigned ticks = lo >> kGridTickShift | hi << (32 - kGridTickShift);
    // The word came back kGridSpinChecks spins after the check that returned its start.
    const unsigned start = word - kGridSpinChecks, limit = hi >> kGridTickShift || ticks > kGridMark ? kGridMark : ticks;
    const bool late = failed || ((word & kGridStarted) && ((now - (start >> kGridCountBits)) & kGridMark) >= limit);
    return late ? 0u : !timed ? kGridSpinChecks : (word & kGridStarted) ? start : kGridStarted | now << kGridCountBits;
}
// A late wait's record: the backend's grid fault word, which fails it (submit_core.hpp, raise_failed).
__device__ __forceinline__ void grid_fault() { atomic_store_relaxed_system((unsigned*)grid_uniform((unsigned long long)llmx_grid_guard.fault), 1u); }
// Thread 0's wait until the counter reaches target, or until the deadline opens it for every block of the grid.
__device__ __forceinline__ void grid_spin(unsigned* bar, unsigned target) {
    unsigned word = 0;
    while (atomic_load_acquire_device(bar) < target) {
        spin_pause();
        if (++word % kGridSpinChecks == 0 && !(word = grid_check(word))) {
            atomicOr(bar, 0x80000000u);
            grid_fault();
            return;
        }
    }
}
#if GPU_GRID_SCALAR
__device__ __forceinline__ void grid_wait(unsigned* bar, unsigned target) {
    unsigned cur, word = 0;
    // Under a lane condition bar can land in vector registers, which the scalar loads cannot take.
    bar = (unsigned*)grid_uniform((unsigned long long)bar);
    for (;;) {
        asm volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(cur) : "s"(bar) : "memory");
        // An asm result counts as divergent to the compiler, which would then take the loop out of the scalar registers.
        if (__builtin_amdgcn_readfirstlane(cur) >= target) break;
        if (++word % kGridSpinChecks == 0 && !(word = grid_check(word))) {
            // The open is a scalar atomic too: a vector one would move bar to vector registers, which the scalar loads cannot take.
            unsigned top = 0x80000000u;
            asm volatile("s_atomic_or %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "+s"(top) : "s"(bar) : "memory");
            grid_fault();
            break;
        }
    }
}
#else
__device__ __forceinline__ void grid_wait(unsigned* bar, unsigned target) {
    if (threadIdx.x == 0) grid_spin(bar, target);
}
#endif
#endif

#if defined(__HIP__) || defined(__CUDACC__)
// N values of type T at a uniform base's uniform byte offset plus a lane's byte offset, both 32-bit, aligned to T alone.
// On gfx9 a buffer resource holds the base and one load of the bytes reads them, so the uniform offset stays scalar and a lane adds no 64-bit address (buffer_load offen); elsewhere a pointer.
#if defined(__HIP__) && defined(__GFX9__)
struct gpu_based { __amdgpu_buffer_rsrc_t r; };
__device__ __forceinline__ gpu_based gpu_base(const void* p) { return {__builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, -1, 0x00020000)}; }
template <typename T, int N> __device__ __forceinline__ void gpu_based_load(gpu_based b, unsigned uni, unsigned lane, T (&v)[N]) {
    constexpr int B = (int)sizeof(T) * N;
    struct V { T x[N]; } r;
    if constexpr (B == 1) r = __builtin_bit_cast(V, __builtin_amdgcn_raw_buffer_load_b8(b.r, (int)lane, (int)uni, 0));
    else if constexpr (B == 2) r = __builtin_bit_cast(V, __builtin_amdgcn_raw_buffer_load_b16(b.r, (int)lane, (int)uni, 0));
    else if constexpr (B == 4) r = __builtin_bit_cast(V, __builtin_amdgcn_raw_buffer_load_b32(b.r, (int)lane, (int)uni, 0));
    else if constexpr (B == 8) r = __builtin_bit_cast(V, __builtin_amdgcn_raw_buffer_load_b64(b.r, (int)lane, (int)uni, 0));
    else r = __builtin_bit_cast(V, __builtin_amdgcn_raw_buffer_load_b128(b.r, (int)lane, (int)uni, 0));
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = r.x[i];
}
#else
struct gpu_based { const unsigned char* p; };
__device__ __forceinline__ gpu_based gpu_base(const void* p) { return {(const unsigned char*)p}; }
template <typename T, int N> __device__ __forceinline__ void gpu_based_load(gpu_based b, unsigned uni, unsigned lane, T (&v)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = *(const T*)(b.p + uni + lane + i * sizeof(T));
}
#endif
#endif
