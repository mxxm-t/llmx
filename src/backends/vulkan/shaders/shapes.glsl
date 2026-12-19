// Numbers a shader fixes and the host must match, as #defines that GLSL and C++ both read (vulkan_kernels.hpp).
#ifndef LLMX_SHAPES_GLSL
#define LLMX_SHAPES_GLSL
#define LLMX_VK_Q8_PAIR_LANES 4u        // matmul_row_one.glsl, wide Q8_0: the lanes of a pair of blocks
#define LLMX_VK_KQUANT_LANES 8u         // matmul_row_one.glsl and matmul_row_two.glsl, Q4_K, Q5_K and Q6_K: the lanes of a block
#define LLMX_VK_NARROW_COLS 16u         // matmul_tile_q.comp and matmul_tile_narrow.glsl: the columns of a narrow build
#define LLMX_VK_NARROW_FLOAT_ROWS 256u  // matmul_tile_narrow.glsl: the rows of a workgroup of MXFP4's narrow float build
#define LLMX_VK_FULL_TILE_ROWS 64u      // attention_flash.comp: the query rows of one non-causal tile
#define LLMX_VK_ATTN_TILE_ROWS 32u      // attention_tile.comp: the query rows of one tile, a workgroup with one row a lane, as every LLMX_D256 one
#define LLMX_VK_ATTN_PAIRED_ROWS 64u    // attention_tile.comp: the query rows of a workgroup of the paired 128-wide build, two tiles
#endif
