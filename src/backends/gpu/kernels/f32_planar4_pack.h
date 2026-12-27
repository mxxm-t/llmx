#pragma once
// f32.gpu's pack of an MXFP4 expert stack in planar fours, in place.

// Rewrites each four rows of `kb` MXFP4 blocks in place, kb a multiple of four up to gpu_shape::kPlanar4MaxIn / 32.
// Every four blocks take 272 bytes: for each block its four rows' 16 nibble bytes, then each row's four scale bytes.
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads) llmx_pack_mxfp4_planar4(unsigned char* data, unsigned kb) {
    __shared__ __attribute__((aligned(16))) unsigned char tmp[4 * (gpu_shape::kPlanar4MaxIn / 32) * 17];
    const unsigned gbytes = 4u * kb * 17u;
    unsigned char* grp = data + (unsigned long long)blockIdx.x * gbytes;
    unsigned* dst_w = (unsigned*)tmp;
    const unsigned* src_w = (const unsigned*)grp;
    for (unsigned i = threadIdx.x; i < (gbytes >> 2); i += kThreads) dst_w[i] = src_w[i];
    __syncthreads();
    const unsigned total_blk = 4u * kb;
    const auto rd_u32 = [&](unsigned p) {
        return (unsigned)tmp[p] | ((unsigned)tmp[p + 1u] << 8) | ((unsigned)tmp[p + 2u] << 16) | ((unsigned)tmp[p + 3u] << 24);
    };
    for (unsigned idx = threadIdx.x; idx < total_blk; idx += kThreads) {
        const unsigned r = idx / kb, b = idx % kb;
        const unsigned l = b >> 2u, sub = b & 3u;
        const unsigned src_off = idx * 17u;
        const unsigned char sc = tmp[src_off];
        unsigned char* chunk = grp + (unsigned long long)l * 272ull;
        ((uint4*)(chunk + sub * 64u))[r] = make_uint4(rd_u32(src_off + 1u), rd_u32(src_off + 5u), rd_u32(src_off + 9u), rd_u32(src_off + 13u));
        chunk[256u + r * 4u + sub] = sc;
    }
}
#endif
