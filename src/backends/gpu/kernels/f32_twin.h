#pragma once
// A twin's value as f32.gpu's and route.gpu's kernels write it beside the float: where its block lies and the code at the class asked for.

namespace {

// Where a twin's blocks lie (the host's TwinMap, backend_core.hpp): its rows in regions, region g from row first[g] and its blocks from base[g], row after row where pad[g] is 0, else block k of the region's rows together, pad[g] rows a block.
struct TwinMap {
    unsigned regions, blocks, shift, magic_lo, magic_hi;   // fb / blocks = fb * magic >> shift for every fb below 2^31
    unsigned first[8], base[8], pad[8];
    unsigned total;
};

// The twin block of block k of row b.
__device__ inline unsigned long long twin_block(const TwinMap& m, unsigned b, unsigned k) {
    unsigned g = 0;
    for (unsigned i = 1; i < m.regions; ++i) g = b >= m.first[i] ? i : g;
    const unsigned r = b - m.first[g];
    return m.base[g] + (m.pad[g] ? k * m.pad[g] + r : r * m.blocks + k);
}

// The twin block of the block numbered fb = b * blocks + k as the floats lie; a null map lays every row row after row, as the map-free builds take it.
__device__ inline unsigned long long twin_block(const TwinMap& m, unsigned long long fb) {
    const unsigned b = (unsigned)((fb * ((unsigned long long)m.magic_hi << 32 | m.magic_lo)) >> m.shift);
    return twin_block(m, b, (unsigned)fb - b * m.blocks);
}
__device__ inline unsigned long long twin_block(const TwinMap* m, unsigned long long fb) {
    return m ? twin_block(*m, fb) : fb;
}

// Value v at element i of an output, its twin block b, at the class `level` names (1 block-int16, 2 block-int8); the 32 lanes of i's block call it together.
__device__ inline void twin_put(float v, unsigned long long i, unsigned long long b, void* q, float* d, void* s, int level) {
    const float amax = block_amax(v);
    if (level == 2) twin_sums<signed char, 32>(twin_value<signed char, 127>(v, amax, (signed char*)q + b * 32 + i % 32, d + b, (int)(i % 32)), (int)(i % 32), s, b);
    else twin_sums<short, 32>(twin_value<short, 32767>(v, amax, (short*)q + b * 32 + i % 32, d + b, (int)(i % 32)), (int)(i % 32), s, b);
}

// Value v at element i of an output whose twin a later product reads, at the class `level` names (0 none); the 32 lanes of i's block call it together.
__device__ inline void twin_at(float v, unsigned long long i, void* q, float* d, void* s, int level, const TwinMap* m) {
    if (level) twin_put(v, i, twin_block(m, i / 32), q, d, s, level);
}
// The same with the map read where `major` is set: a pointer chosen at run time between the map and null would put the map in scratch.
__device__ inline void twin_at(float v, unsigned long long i, void* q, float* d, void* s, int level, const TwinMap& m, int major) {
    if (level) twin_put(v, i, major ? twin_block(m, i / 32) : i / 32, q, d, s, level);
}

} // namespace
