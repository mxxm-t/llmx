# Kernel names

A kernel is the small program llmx starts on a graphics card for one piece of work, such as multiplying a weight matrix with a token's values.
llmx has about 1200 of them on ROCm and CUDA, and `bench --profile` prints the names of those that ran.
This page says how to read a name, then lists every kernel with when it is chosen.
How the choice is made in the code is in [the GPU backend's page](src/backends-gpu.md), Kernel selection.
The Vulkan backend's kernels are in [VULKAN](VULKAN.md), and the choices among them that are rows of the kernel plan in [its page](src/backends-vulkan.md), Kernel plan.
There the wide Q8_0 row `matmul_row_q8w`, taken by an even count of at least 8 blocks, is no row of the plan: it is the generic row kernel's own layout for that shape, so `--kernels generic` keeps it with the same bits.

A few words the tables use:

- A compute unit is one of the card's processors; an MI50 has 60.
- A wave is the group of threads a unit runs in step, 64 on these cards and 32 on newer ones, and each of its threads is a lane.
- A block is the group of waves that share the unit's fast shared memory; Q8_0 and the rounded activations also come in blocks, of 32 values.
- An expert is one of a mixture-of-experts layer's small networks, of which each token uses a few.

## Reading a name

Every name starts with `llmx_`, and the parts after it say what the kernel does and for what shape.
Take `llmx_q4_k_rows16_4`: Q4_K weights, generated rows, activations in 16-bit blocks, 4 input rows at once.

| Part | Meaning |
|---|---|
| `q4_k`, `q8_0`, `f32`, `bf16` | the type of the weights as the model file stores them |
| `matmul`, `gather` | a matrix product summed in F32; a token's row of the embedding table |
| `rows`, `half8` | a matrix product of rows being generated, one or a few at a time; `half8` gives two lanes to each Q8_0 block |
| `tile` | a product or an attention over many prompt rows at once, worked in tiles |
| `routed` | a product where each row goes through the expert it picked |
| `16` or `8` right after such a word | activations (the values flowing through the model) rounded to 16-bit or 8-bit integer blocks, as `--dtype f16` and `--dtype int8` ask |
| `_1`, `_2`, `_4`, `_8`, `_16` at the end | the input rows one launch computes, so the tokens or requests it serves together |
| `_g2`, `_g4`, `_g8` | in an expert product, rows that share an expert; in attention, query heads that share keys |
| `64`, `256` in an attention name | the width of a head; without a number it is 128 or any |
| `moe_step` | a mixture-of-experts layer fused into a few launches: `route` scores the experts, `up` widens, `down` narrows |
| `hc` | a hyper-connection, the mix of several residual streams around a block |
| `twin` | also writes the rounded copy of its result that the next product reads |

Some suffixes name a special build:

| Suffix | Meaning |
|---|---|
| `_gfx906` | handwritten assembly for the MI50 and Radeon VII |
| `_wide` | more threads or columns in one launch; on attention's lanes it also adds in another order, so it needs `--numerics relaxed` |
| `_coop` | several blocks work on one row together |
| `_staged` | loads the weights through the card's shared memory in stages |
| `_tall`, `_square` | a tile with more outputs, or with more outputs and more rows |
| `_h` | reads a cache kept in f16 |
| `_major` | writes its rounded copy in the order prompt tiles read |
| `_r4` | four output rows to each wave of threads |
| `_walk` with a number | goes over a wide row in that many passes |
| `_c2`, `_c4` | splits a row's sum in 2 or 4 |
| `_merge` | adds up the parts of work that was split |
| `q4_kt` | Q4_K weights rewritten at load into the lt8 layout |

## Exact and relaxed

An exact pick gives the same bits as the op's generic kernel, so only the speed changes.
Exact picks run by default, and `--kernels generic` turns them off, which is how to check one.
A relaxed pick adds in another order, so its last digits may differ; it runs only with `--numerics relaxed`.

## Cards

"All" is every card the ROCm and CUDA backends build for, "gfx906" the MI50 and Radeon VII, and "AMD gfx9" those and the MI300.
A card that lacks a kernel runs the generic one for that op.

<!-- The tables below are written by tools/kernel_guide.py from the kernel tables; change those, then run it. -->

## Faster kernels the plan picks

Each line is a pick of the kernel plan; `--kernels generic` turns every exact one off.
A pick with several boxes lists them all, and a call in none of them runs the op's generic kernel.

### Matrix product of one decode row (`rows_place`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q4_k_place8_1` | decodes the file's rows where they lie | Q4_K weights, matrix values up to 50331648 | exact | all |
| `llmx_q8_0_rows16_1_walk1` | four output rows a wave, each read in one pass | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), input width up to 512 | exact | gfx906 |
| `llmx_q8_0_rows16_1_single` | a whole wave for each output row | Q8_0 weights, not at --dtype int8, at most 8 outputs for each of the card's compute units, input width from 4096 | exact | gfx906 |
| `llmx_q8_0_rows16_1_walk2`<br>`llmx_q8_0_rows16_1_walk3`<br>`llmx_q8_0_rows16_1_walk5` | four or eight output rows a wave, each read in 2, 3 or 5 passes | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), input width 513 to 2560, a width the walk builds read in 2, 3 or 5 passes | exact | AMD gfx9 |
| `llmx_mxfp4_quad_rows8_1` | 16 lanes over two output rows, the input staged in shared memory | MXFP4 weights, at --dtype int8, input width 512 to 8192, at least 16 blocks, a multiple of four, and at most 8192 values | exact | AMD gfx9 |

### Matrix product of exact (unquantized) weights, several rows (`rows_staged`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_matmul_rows_staged_f32` | computes 8 input rows per block, with 8 outputs at width 2048 and 12 at width 2560 | F32 weights, input rows up to 512, input width 2048, outputs times rows up to 3072<br>or F32 weights, input width 2048, output width up to 256, outputs times rows from 65536<br>or F32 weights, input width 2048, output width from 257, outputs times rows from 81920 | exact | gfx906 |
| `llmx_matmul_rows_staged_bf16` | computes 12 outputs by 8 input rows per block and reduces the sums through shared memory | BF16 weights, input width from 256, output width from 12<br>or BF16 weights, input width 2048, output width up to 11 | exact | gfx906 |
| `llmx_matmul_rows_f32_12` | computes 8 input rows per block, with 8 outputs at width 2048 and 12 at width 2560 | F32 weights, input rows from 65, input width 2560, output width 512 | exact | gfx906 |

### Matrix product of prompt rows (`prompt_tile`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q4_k_tile8_gfx906` | handwritten gfx906 assembly for Q4_K prompts | Q4_K weights, at --dtype int8, input rows from 64, input width up to 2048, output width from 4096, matrices in the call 1<br>or Q4_K weights, at --dtype int8, input rows from 128, input width up to 2048, output width 1024 to 4095, matrices in the call 1<br>or Q4_K weights, at --dtype int8, input rows 128 to 1023, input width up to 2048, output width up to 1023, matrices in the call 1<br>or Q4_K weights, at --dtype int8, input rows 16 to 1024, input width 2049 to 5120, output width from 4096, matrices in the call 1, matrix values up to 33554432 | exact | gfx906 |
| `llmx_q4_kt_tile8_gfx906` | handwritten gfx906 assembly for Q4_K prompts | Q4_K weights, at --dtype int8, input rows 16 to 512, input width up to 2048, matrices in the call 1, weights in the lt8 layout<br>or Q4_K weights, at --dtype int8, input rows from 16, input width up to 2048, output width from 1024, matrices in the call 1, outputs times rows up to 8388607, weights in the lt8 layout | exact | gfx906 |
| `llmx_q4_k_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q4_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q8_0_tile8_gfx906` | handwritten gfx906 assembly for Q8_0 prompts over packed 64-row tiles | Q8_0 weights, at --dtype int8, input rows from 64, input width from 256, output width from 128, the weights have a Q8_0 tile copy | exact | gfx906 |
| `llmx_q8_0_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q8_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q8_0_tile16_mma`<br>`llmx_q8_0_tile16_mma_tall` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q8_0 weights, not at --dtype int8 | exact | NVIDIA from sm_80 |
| `llmx_q4_k_tile16_mma` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q4_K weights, not at --dtype int8 | exact | NVIDIA from sm_80 |
| `llmx_q6_k_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q6_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q6_k_tile16_mma` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q6_K weights, not at --dtype int8 | exact | NVIDIA from sm_80 |
| `llmx_q5_k_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q5_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q4_0_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q4_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q4_1_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q4_1 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q5_0_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q5_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q5_1_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q5_1 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq4_nl_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ4_NL weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q3_k_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q3_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q2_k_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q2_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq4_xs_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ4_XS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_xxs_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ2_XXS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_xs_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ2_XS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq3_s_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ3_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_s_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ2_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq3_xxs_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ3_XXS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq1_s_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ1_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq1_m_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | IQ1_M weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q1_0_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q1_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q2_0_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | Q2_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_nvfp4_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | NVFP4 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_mxfp4_tile16_mat` | a 16-bit prompt tile on the matrix units with the generic tile's bits: every integer type on gfx1200 and gfx1201, Q8_0, Q4_K and Q6_K as byte planes on CUDA | MXFP4 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |

### Rewriting weights when the model loads (`repack`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q4_k_tile8_pack`<br>`llmx_q4_k_tile8_rows`<br>`llmx_q4_kt_tile8`<br>`llmx_q4_kt_rows8_2`<br>`llmx_q4_kt_rows8_4`<br>`llmx_q4_kt_rows8_8`<br>`llmx_q4_kt_rows8_16`<br>`llmx_q4_kt_rows8_1` | rewrites Q4_K into the lt8 layout, 8 rows a record, with the kernels that read it | Q4_K weights, at --dtype int8, whole groups of 8 rows and a width that is a multiple of 1024 | exact | gfx906 |
| `llmx_pack_bf16_exact` | keeps an exact BF16 copy beside F32 router weights | F32 weights, at --dtype int8, matrix width 2048, a router of 256 experts or a one-row gate | exact | gfx906 |
| `llmx_pack_q8_0_tile8`<br>`llmx_q8_0_tile8_gfx906` | keeps a 64-row-interleaved Q8_0 tile copy beside marked Q8_0 weights | Q8_0 weights, at --dtype int8, matrix rows from 128, matrix width from 256, whole groups of 128 rows and a width that is a multiple of 32 from 256 | exact | gfx906 |
| `llmx_exp80_pack`<br>`llmx_exp80_stream`<br>`llmx_exp80_tile`<br>`llmx_exp80_glu`<br>`llmx_exp80_g2`<br>`llmx_exp80_g4`<br>`llmx_exp80_g8`<br>`llmx_exp80_up` | packs resident expert weights in place when all readers are available | Q8_0 weights, at --dtype int8, experts per stack 512, matrix width 2560, rows per expert 640, experts selected per token 10 | exact | gfx906 |
| `llmx_exp20_pack`<br>`llmx_exp20_row`<br>`llmx_exp20_g2`<br>`llmx_exp20_g4`<br>`llmx_exp20_g8`<br>`llmx_exp20_stream`<br>`llmx_exp20_tile`<br>`llmx_exp20_down` | packs resident expert weights in place when all readers are available | Q8_0 weights, at --dtype int8, experts per stack 512, matrix width 640, rows per expert 2560, experts selected per token 10 | exact | gfx906 |
| `llmx_q4pair_pack`<br>`llmx_q4pair_stream`<br>`llmx_q4pair_tile`<br>`llmx_q4pair_mid`<br>`llmx_q4pair_row`<br>`llmx_q4pair_g2`<br>`llmx_q4pair_g4`<br>`llmx_q4pair_g8`<br>`llmx_q4pair_up` | packs resident expert weights in place when all readers are available | Q4_K weights, at --dtype int8, experts per stack 512, matrix width 2560, rows per expert 640, experts selected per token 10 | exact | gfx906 |
| `llmx_pack_mxfp4_planar4`<br>`llmx_mxfp4p_routed_tile8`<br>`llmx_mxfp4p_routed_stream32_8`<br>`llmx_mxfp4p_routed_stream16_8`<br>`llmx_mxfp4p_routed_stream8`<br>`llmx_mxfp4p_quad_routed8`<br>`llmx_mxfp4p_quad_g2`<br>`llmx_mxfp4p_quad_g4` | in-place 4-row planar MXFP4 weight repack | MXFP4 weights, at --dtype int8, matrix rows from 2, matrix width 512 to 4096, rows per expert from 4, experts selected per token 0, a width a multiple of 128 from 512 up to 4096 and rows a multiple of 4 | exact | AMD gfx9 |
| `llmx_pack_bf16_exact`<br>`llmx_route_step_bf16` | keeps an exact BF16 copy beside F32 router weights | F32 weights, a router launched by itself, not in a fused step, matrix rows 257 to 512 | exact | all |

### MoE step: router scores and the shared expert's gate (`moe_route`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_step_route_j4_bf16` | reads the router's exact BF16 copies | F32 weights, input rows 1, input width 2048, experts 256, the weights have a BF16 copy | exact | gfx906 |
| `llmx_moe_step_route_j4` | one row over 256 experts without a row loop | F32 weights, input rows 1, experts 256 | exact | AMD gfx9 |

### MoE step: the experts' gate and up products (`moe_up`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_step_up_q8_0_n` | reads a row's 64 blocks in one load, two rows a wave | Q8_0 weights, at --dtype int8, input width 2048 | exact | gfx906 |
| `llmx_exp80_up` | reads packed expert weights | Q8_0 weights, at --dtype int8, input rows 1 to 51, input width 2560, feed-forward width 640, experts picked per row 10, paired experts in the exp80 layout | exact | gfx906 |
| `llmx_moe_step_up_q4_k_640` | ten Q4_K experts with 640 gate and up outputs | Q4_K and Q8_0 weights, at --dtype int8, not a shared expert using the routed low-bit kernels, input width 2560, feed-forward width 640, experts picked per row 10 | exact | gfx906 |
| `llmx_q4pair_up` | reads packed expert weights | Q4_K and Q8_0 weights, at --dtype int8, input rows 1 to 63, input width 2560, feed-forward width 640, experts picked per row 10, paired experts in the four-row Q4_K layout | exact | gfx906 |
| `llmx_moe_step_up_mxfp4` | gate and up of MXFP4 experts, 16 lanes over two rows, with their GLU, and the Q8_0 shared expert's | MXFP4 and Q8_0 weights, at --dtype int8, input rows 1, input width up to 5120, feed-forward width up to 2304, experts picked per row 1 to 6 | exact | gfx906 |
| `llmx_moe_step_up_q8_0_walk4` | 16-bit gate and up of Q8_0 experts, a wave a row, the input held as byte planes | Q8_0 weights, not at --dtype int8, input width 2048 | exact | gfx906 |
| `llmx_moe_step_up_iq2_xxs_q5_k` | gate and up of IQ2_XXS experts beside a Q5_K shared expert | IQ2_XXS and Q5_K weights, at --dtype int8, input rows 1, input width 2048, feed-forward width 512, experts picked per row 1 to 10 | exact | gfx906 |

### MoE step: the experts' down product and the weighted sum (`moe_down`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_step_down1_q4_k` | one lane group a row | Q4_K weights, at --dtype int8, a shared expert using the routed low-bit kernels, feed-forward width 256, experts picked a row up to 8, outputs in whole blocks of 64 | exact | gfx906 |
| `llmx_moe_step_down1_q6_k` | one lane group a row | Q6_K weights, at --dtype int8, a shared expert using the routed low-bit kernels, feed-forward width 256, experts picked a row up to 8, outputs in whole blocks of 64 | exact | gfx906 |
| `llmx_moe_step_down_q8_0_p16` | 16 lanes a picked expert | Q8_0 weights, at --dtype int8, not a shared expert using the routed low-bit kernels, feed-forward width up to 256, experts picked a row up to 8 | exact | gfx906 |
| `llmx_moe_step_down_q8_0_640` | four outputs a block with ten picks | Q8_0 weights, at --dtype int8, not a shared expert using the routed low-bit kernels, feed-forward width 640, output width 2560, experts picked a row 10 | exact | gfx906 |
| `llmx_exp20_down` | four outputs a block with ten picks | Q8_0 weights, at --dtype int8, not a shared expert using the routed low-bit kernels, feed-forward width 640, output width 2560, experts picked a row 10, expert down weights in the exp20 layout | exact | gfx906 |
| `llmx_moe_step_down_q5_1_640` | ten Q5_1 experts with 640 values a row | Q5_1 and Q8_0 weights, at --dtype int8, not a shared expert using the routed low-bit kernels, feed-forward width 640, output width 2560, experts picked a row 10 | exact | gfx906 |
| `llmx_moe_step_down_mxfp4` | the down of MXFP4 experts, 16 lanes over two rows, with the combine and the Q8_0 shared down | MXFP4 and Q8_0 weights, at --dtype int8, input rows 1, feed-forward width up to 2304, experts picked a row 1 to 6 | exact | gfx906 |
| `llmx_moe_step_down1_q4_k16` | one lane group a row | Q4_K weights, not at --dtype int8, a shared expert using the routed low-bit kernels, feed-forward width 256, outputs in whole blocks of 64 | exact | gfx906 |
| `llmx_moe_step_down1_q5_k16` | one lane group a row | Q5_K weights, not at --dtype int8, a shared expert using the routed low-bit kernels, feed-forward width 256, outputs in whole blocks of 64 | exact | gfx906 |
| `llmx_moe_step_down_q6_k16_512` | two Q6_K blocks a row with a Q6_K shared expert | Q6_K weights, not at --dtype int8, a shared expert using the routed low-bit kernels, feed-forward width 512, experts picked a row 1 to 10 | exact | gfx906 |
| `llmx_moe_step_down_q8_0_walk1_short` | 16-bit down of Q8_0 experts, a wave a picked expert | Q8_0 weights, not at --dtype int8, feed-forward width up to 256, experts picked a row 1 to 10 | exact | gfx906 |
| `llmx_moe_step_down_q8_0_walk1` | 16-bit down of Q8_0 experts, a wave a picked expert | Q8_0 weights, not at --dtype int8, feed-forward width 257 to 512, experts picked a row 1 to 10 | exact | gfx906 |
| `llmx_moe_step_down_iq2_s_q6_k` | the down of IQ2_S or IQ3_S experts with the combine and a Q6_K shared down | IQ2_S and Q6_K weights, at --dtype int8, input rows 1, feed-forward width 512, output width 2048, experts picked a row 1 to 10 | exact | gfx906 |
| `llmx_moe_step_down_iq3_s_q6_k` | the down of IQ2_S or IQ3_S experts with the combine and a Q6_K shared down | IQ3_S and Q6_K weights, at --dtype int8, input rows 1, feed-forward width 512, output width 2048, experts picked a row 1 to 10 | exact | gfx906 |

### MoE step of several rows, grouped by expert (`moe_grouped`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_step_route_g`<br>`llmx_moe_combine4_shared`<br>`llmx_moe_step_up_q8_0_g`<br>`llmx_moe_step_up_q8_0_g2`<br>`llmx_moe_step_down_q8_0_g`<br>`llmx_moe_step_route_g_bf16` | reads each expert's weights once for all rows that picked it | Q8_0 and F32 weights, at --dtype int8, input rows from 2, input width 2048, feed-forward width up to 256 | exact | gfx906 |

### Prompt attention (`attention_tile`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_attention_tile_mma`<br>`llmx_attention_tile256_mma` | prompt attention over f16 K and V on the matrix unit (Vulkan's cooperative-matrix product for heads 128 wide, gfx12's WMMA for 128 and 256), Q and the probabilities in two binary16 parts | head width 128 to 256 | relaxed, `--numerics relaxed` alone | gfx1200, gfx1201 |
| `llmx_attention_tile256_gfx906` | handwritten gfx906 assembly for 256-wide heads | head width 256 | exact | gfx906 |
| `llmx_attention_tile_h_few` | the same with 16 rows a block, for calls of few rows or of many short parts of prompts | head width 128, blocks of 16 rows a compute unit 1 to 3<br>or head width 128, blocks of 16 rows a compute unit 1 to 6<br>or blocks of 16 rows to 10 of 32 1 to 14, head width 128 | exact | AMD gfx9<br>or gfx1200, gfx1201<br>or AMD gfx9 |
| `llmx_attention_tile_h_mid` | the same with 32 rows a block, for calls between those of few rows and full passes or of many prompts of up to 32 rows | head width 128, blocks of 16 rows a compute unit 1 to 12<br>or head width 128, blocks of 32 rows to 10 of 64 1 to 16 | exact | gfx1200, gfx1201 |
| `llmx_attention_tile_h` | stages an f16 cache's keys and values as halves | head width 128 | exact | AMD gfx9 |
| `llmx_attention_tile256_h_mid` | the same for 256-wide heads with 32 rows a block, for prompts or parts of them of up to 32 rows | head width 256, blocks of 32 rows to 10 of 64 1 to 14 | exact | gfx1200, gfx1201 |
| `llmx_attention_tile256_h` | stages an f16 cache's keys and values as halves, 256-wide heads | head width 256 | exact | AMD gfx9 |

### Hyper-connection mix around a block (`hyper_mix`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_wide_prep`<br>`llmx_hc_wide_down`<br>`llmx_hc_wide_up_mix` | three launches, each over every row | Q8_0 weights, the mix has an inject matrix, at --dtype int8, streams 4, model width up to 2048, low rank up to 256, input rows in one launch 16 to 128, a low rank in whole blocks of 32, and the width's up blocks fit the grid of one column | exact | AMD gfx9 |
| `llmx_hc_mix_q8c` | one launch for the mix of 2 to 8 rows | Q8_0 weights, the mix has an inject matrix, at --dtype int8, streams 4, model width up to 2048, low rank up to 256, input rows in one launch 2 to 128, a low rank in whole blocks of 32, and the width's up blocks fit the grid of one column | exact | AMD gfx9 |
| `llmx_hc_mix_q8` | one launch for the whole mix of one row | Q8_0 weights, the mix has an inject matrix, at --dtype int8, streams 4, model width up to 2048, low rank up to 256, input rows in one launch 1, a low rank in whole blocks of 32, and the width's up blocks fit the grid of one column | exact | AMD gfx9 |
| `llmx_hc_mix` | one launch for the whole mix of one row, Q8_0 matrices | Q8_0 weights, at --dtype int8, input rows in one launch 1 | exact | AMD gfx9 |
| `llmx_hc_mix8` | one launch for the mix of 2 to 8 rows, Q8_0 matrices | Q8_0 weights, at --dtype int8, input rows in one launch 2 to 8 | exact | AMD gfx9 |
| `llmx_hc_mix_q4_k` | one launch for the whole mix of one row, Q4_K matrices | Q4_K weights, at --dtype int8, input rows in one launch 1 | exact | AMD gfx9 |
| `llmx_hc_mix8_q4_k` | one launch for the mix of 2 to 8 rows, Q4_K matrices | Q4_K weights, at --dtype int8, input rows in one launch 2 to 8 | exact | AMD gfx9 |

### Hyper-connection mix that also adds the block before it (`hyper_join`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_join_q8` | the mix with the pending add in its first blocks | Q8_0 weights, the mix has an inject matrix, at --dtype int8, streams 4, model width up to 2048, low rank up to 256, input rows in one launch 1, a low rank in whole blocks of 32, the width's up blocks fit the grid of one column and the width is a multiple of 256 | exact | AMD gfx9 |
| `llmx_hc_join_q4_k` | the mix with the pending add, and a pair's sum where one is pending, in its first blocks, Q4_K matrices | Q4_K weights, at --dtype int8, streams 4, input rows in one launch 1, a width of whole blocks of 256 threads, at most 8 values a thread | exact | AMD gfx9 |

### Hyper-connection step between two sublayers (`hyper_step`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_step` | the streams' expansion after a sublayer with the mixes, coefficients and collapsed row of the next, in one launch | F32 weights, streams 4, model width 5120, mixes 24, input rows in one launch 1 | exact | AMD gfx9 |

### Picking the best-scored key blocks for indexed attention (`select_kv`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_kv_index_select_coop` | several blocks share one row's selection | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, key groups from 257 | exact | gfx906 |
| `llmx_kv_index_select_wide` | five passes over slices of a long history | past the op's second bound in the device profile: at least select_wide_from key groups (5120 on an MI50) | exact | all |

### Scoring cached positions for indexed attention (`index_scores`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_indexer_scores_int` | scores 4-bit keys with the integer dot | keys stored in 4-bit floats, the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, key width 128 | exact | gfx906, NVIDIA |
| `llmx_indexer_scores_tile` | scores a tile of rows and positions together | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from | exact | all |
| `llmx_indexer_scores_int_row` | low-row integer-dot indexer over 32 heads and 128-wide FP4 power keys | keys stored in 4-bit floats, not the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, key width 128, heads 32 | exact | gfx906, NVIDIA |

### Q8_0 matrix product of many input rows (`dense_columns`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_16y`<br>`llmx_q8_0_half8_16y_r4` | every group of 16 input rows and a last group of 9 to 15 in one launch | Q8_0 weights, input rows one launch takes from 25 | exact | all |

### Several matrices that read the same input (`dense_group`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_matmul_group_bf16` | all the matrices in one launch | BF16 weights, input rows 1 | exact | all |
| `llmx_matmul_cols_few_f32`<br>`llmx_matmul_cols_many_f32` | each weight read once for every row, the few-row or the many-row build by the rows | F32 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647, matrices 1 to 3 | exact | all |
| `llmx_matmul_cols_few_bf16`<br>`llmx_matmul_cols_many_bf16` | each weight read once for every row, the few-row or the many-row build by the rows | BF16 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | all |
| `llmx_matmul_cols_few_f16`<br>`llmx_matmul_cols_many_f16` | each weight read once for every row, the few-row or the many-row build by the rows | F16 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | all |
| `llmx_matmul_group_f32` | each input row of every matrix in one launch, with the bits of its own one-row product | F32 weights, input rows 1 to 8, matrices 2 to 6 | exact | all |

### Decode attention with relative positions (`attention_lanes`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_attention_rel_lanes_g3_wide`<br>`llmx_attention_rel_lanes_g4_wide` | attention lanes over 512 threads, sums in another order | every call that reaches it | relaxed, `--numerics relaxed` alone | all |

### Prompt rows of BF16 weights (`prompt_stand_in`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_bf16_tile_wide` | the F32 prompt tile in place of a 16-bit tile | a prompt as long as the card's stand-in tile needs (32 rows on an MI50) | relaxed, `--numerics relaxed` alone | all |

### Expert product of generated rows (`routed_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_routed16_short`<br>`llmx_q8_0_routed16_short_g2`<br>`llmx_q8_0_routed16_short_g4`<br>`llmx_q8_0_routed16_short_g8` | each half of a wave gives one output row | Q8_0 weights, not at --dtype int8, not adding the entries' weighted sum in the launch, input width 256, output width 2048 | exact | gfx906 |
| `llmx_mxfp4_quad_routed8` | 16 lanes over two output rows, the input staged in shared memory | MXFP4 weights, at --dtype int8, input width 512 to 8192, at least 16 blocks, a multiple of four, and at most 8192 values | exact | AMD gfx9 |
| `llmx_q8_0_routed16_walk2`<br>`llmx_q8_0_routed16_walk3`<br>`llmx_q8_0_routed16_walk5` | four or eight output rows a wave, each read in 2, 3 or 5 passes | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), not adding the entries' weighted sum in the launch, input width 513 to 2560, a width the walk builds read in 2, 3 or 5 passes | exact | AMD gfx9 |
| `llmx_q8_0_routed_half8s1` | one output row a wave, a block at a time | Q8_0 weights, at --dtype int8, fewer blocks than a wave has lanes, not adding the entries' weighted sum in the launch, an even count of blocks, which the half-block builds take at --dtype int8 | exact | all |
| `llmx_q8_0_routed16_walk2_add`<br>`llmx_q8_0_routed16_walk3_add`<br>`llmx_q8_0_routed16_walk5_add` | the walk adds the entries' weighted sum in its launch | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), adding the entries' weighted sum in the launch, not a sum a ring convolution reads in its store, input width 513 to 2560, a width the walk builds read in 2, 3 or 5 passes | exact | AMD gfx9 |
| `llmx_q8_0_routed_half8_walk_add` | the walk adds the entries' weighted sum in its launch | Q8_0 weights, at --dtype int8, adding the entries' weighted sum in the launch, not a sum a ring convolution reads in its store, input width 64 to 1024, an even count of blocks, which the half-block builds take at --dtype int8 | exact | AMD gfx9 |
| `llmx_q8_0_routed16_walk2_add_conv`<br>`llmx_q8_0_routed16_walk3_add_conv`<br>`llmx_q8_0_routed16_walk5_add_conv` | the adding walk also runs the ring convolution in its store | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), adding the entries' weighted sum in the launch, a sum a ring convolution reads in its store, input width 513 to 2560, a width the walk builds read in 2, 3 or 5 passes | exact | AMD gfx9 |
| `llmx_q8_0_routed_half8_walk_add_conv` | the adding walk also runs the ring convolution in its store | Q8_0 weights, at --dtype int8, adding the entries' weighted sum in the launch, a sum a ring convolution reads in its store, input width 64 to 1024, an even count of blocks, which the half-block builds take at --dtype int8 | exact | AMD gfx9 |
| `llmx_q8_0_routed16_pair` | four gate or up rows share a pair of expert entries | Q8_0 weights, not at --dtype int8, not adding the entries' weighted sum in the launch, input width 2048, output width 512, projections 2 | exact | gfx906 |
| `llmx_exp80_g2`<br>`llmx_exp80_g4`<br>`llmx_exp80_g8` | reads packed expert weights | Q8_0 weights, at --dtype int8, input width 2560, output width 1280, projections 2, paired experts in the exp80 layout | exact | gfx906 |
| `llmx_exp20_row`<br>`llmx_exp20_g2`<br>`llmx_exp20_g4`<br>`llmx_exp20_g8` | reads packed expert weights | Q8_0 weights, at --dtype int8, input width 640, output width 2560, projections 1, expert down weights in the exp20 layout | exact | gfx906 |
| `llmx_q4pair_row`<br>`llmx_q4pair_g2`<br>`llmx_q4pair_g4`<br>`llmx_q4pair_g8` | reads packed expert weights | Q4_K weights, at --dtype int8, input width 2560, output width 1280, projections 2, paired experts in the four-row Q4_K layout | exact | gfx906 |
| `llmx_mxfp4p_quad_routed8`<br>`llmx_mxfp4p_quad_g2`<br>`llmx_mxfp4p_quad_g4` | 4-row planar MXFP4 routed tile, stream, and quad readers | MXFP4 weights, at --dtype int8, input width 512 to 4096, projections 1 to 2, at least 16 blocks, a multiple of four, and at most 8192 values, weights in planar fours | exact | AMD gfx9 |

### Scoring key groups for indexed attention's pick (`kv_scores`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_kv_index_scores_tile` | scores 32 rows by 32 key groups a block | input rows from 32, head width 1 to 128 | exact | all |

### Sparse attention with a sink, tiles of rows or a few rows' scores (`sparse_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_sparse_scores_tile32`<br>`llmx_sparse_values_tile32`<br>`llmx_sparse_scores_tile32_terms`<br>`llmx_sparse_values_tile32_terms` | tiles of 256 kept rows for up to 32 heads | input rows from 8, heads 1 to 32 | exact | all |
| `llmx_sparse_scores_few32`<br>`llmx_sparse_scores_few32_terms` | the scores of 32 heads a block in registers, over tiles twice as wide | input rows 1 to 7, heads a block 32 | exact | all |
| `llmx_sparse_scores_few16`<br>`llmx_sparse_scores_few16_terms` | the scores of 16 heads a block | input rows 1 to 7, heads a block 16 | exact | all |
| `llmx_sparse_scores_few8`<br>`llmx_sparse_scores_few8_terms` | the scores of 8 heads a block | input rows 1 to 7, heads a block 8 | exact | all |
| `llmx_sparse_scores_few4`<br>`llmx_sparse_scores_few4_terms` | the scores of 4 heads a block | input rows 1 to 7, heads a block 4 | exact | all |

### Sparse attention with a sink, a few rows' values (`sparse_values`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_sparse_values_few16x2`<br>`llmx_sparse_values_few16x2_terms` | the values of 16 heads, two columns a lane | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, input rows 1 to 7, heads a block 16 | exact | all |
| `llmx_sparse_values_few16`<br>`llmx_sparse_values_few16_terms` | the values of 16 heads a block | input rows 1 to 7, heads a block 16 | exact | all |
| `llmx_sparse_values_few8`<br>`llmx_sparse_values_few8_terms` | the values of 8 heads a block | input rows 1 to 7, heads a block 8 | exact | all |
| `llmx_sparse_values_few4`<br>`llmx_sparse_values_few4_terms` | the values of 4 heads a block | input rows 1 to 7, heads a block 4 | exact | all |

### Sparse decode attention, one row a block of heads (`sparse_vec`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_sparse_attention_vec256_g8_phased` | 8 heads a block that share keys, a thread a selected token | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, head width 256, selected tokens a split 1 to 256, heads a block 8 | exact | all |
| `llmx_sparse_attention_vec256_g4_phased` | 4 heads a block that share keys, a thread a selected token | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, head width 256, selected tokens a split 1 to 256, heads a block 4 | exact | all |
| `llmx_sparse_attention_vec256_g2_phased` | 2 heads a block that share keys, a thread a selected token | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, head width 256, selected tokens a split 1 to 256, heads a block 2 | exact | all |
| `llmx_sparse_attention_vec256_phased` | one head a block, a thread a selected token | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, head width 256, selected tokens a split 1 to 256, heads a block 1 | exact | all |
| `llmx_sparse_attention_vec_g4`<br>`llmx_sparse_attention_vec256_g4` | 4 heads a block that share keys | head width 128 to 256, heads a block 4 | exact | all |

### Q8_0 matrix product of one decode row at --dtype int8, builds by the row's spans of blocks (`rows_half`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_1h2`<br>`llmx_q8_0_half8_1h3`<br>`llmx_q8_0_half8_1h4`<br>`llmx_q8_0_half8_1h5`<br>`llmx_q8_0_half8_1h6`<br>`llmx_q8_0_half8_1h7`<br>`llmx_q8_0_half8_1h8`<br>`llmx_q8_0_half8_1h9` | one output row a wave, every load of its 2 to 9 spans of blocks issued at once | Q8_0 weights, at --dtype int8, input width 1025 to 9216 | exact | AMD gfx9 |
| `llmx_q8_0_half8_1h2`<br>`llmx_q8_0_half8_1h3`<br>`llmx_q8_0_half8_1h4`<br>`llmx_q8_0_half8_1h5` | one output row a wave, every load of its 2 to 9 spans of blocks issued at once | Q8_0 weights, at --dtype int8, input width 513 to 2560 | exact | all |
| `llmx_q8_0_half8_1p` | the two halves of a 64-lane wave each give one output row | Q8_0 weights, at --dtype int8, input width up to 512 | exact | AMD gfx9 |

### Q8_0 matrix product of one decode row at --dtype int8, builds by their steps (`rows_steps`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_1r2s1` | two output rows a wave, a block at a time | Q8_0 weights, at --dtype int8, at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50), input width up to 1023<br>or Q8_0 weights, at --dtype int8, at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50), input width up to 2047 | exact | all<br>or AMD gfx9 |
| `llmx_q8_0_half8_1r2s4` | two output rows a wave, four blocks ahead | Q8_0 weights, at --dtype int8, at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50), a row of at least the profile's q8_decode_four_steps_from blocks (256) | exact | all |
| `llmx_q8_0_half8_1r2` | two output rows a wave | Q8_0 weights, at --dtype int8, at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50) | exact | all |
| `llmx_q8_0_half8_1s1` | one output row a wave, a block at a time | Q8_0 weights, at --dtype int8, not at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50), input width up to 1023<br>or Q8_0 weights, at --dtype int8, not at least the profile's q8_decode_two_rows_from outputs (4096 on an MI50), input width up to 2047 | exact | all<br>or AMD gfx9 |

### Matrix product of up to 16 decode rows, builds by the rows and outputs (`rows_columns`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_11`<br>`llmx_q8_0_half8_12`<br>`llmx_q8_0_half8_13`<br>`llmx_q8_0_half8_14`<br>`llmx_q8_0_half8_15` | the narrowest build of 11 to 15 rows that holds the call | Q8_0 weights, at --dtype int8, input rows 9 to 15, an even count of blocks, which the half-block builds take at --dtype int8 | exact | all |
| `llmx_q8_0_half8_5_r4` | four output rows a wave, computing only the live columns with adjacent lanes writing adjacent output rows | Q8_0 weights, at --dtype int8, outputs that at four a wave give each compute unit the profile's row_four_waves_per_cu waves (row_four_waves_narrow at 2 to 4 half-block rows), input rows 5, 2560 inputs, or 6144 inputs and 2560 outputs | exact | gfx906 |
| `llmx_q8_0_half8_2_r4`<br>`llmx_q8_0_half8_4_r4`<br>`llmx_q8_0_half8_8_r4`<br>`llmx_q8_0_half8_16_r4` | four output rows a wave, each twin load serving all four | Q8_0 weights, at --dtype int8, outputs that at four a wave give each compute unit the profile's row_four_waves_per_cu waves (row_four_waves_narrow at 2 to 4 half-block rows), input rows from 2, an even count of blocks, which the half-block builds take at --dtype int8 | exact | all |
| `llmx_q8_0_rows8_2_r4`<br>`llmx_q8_0_rows8_4_r4`<br>`llmx_q8_0_rows8_8_r4` | four output rows a wave, each twin load serving all four | Q8_0 weights, at --dtype int8, outputs that at four a wave give each compute unit the profile's row_four_waves_per_cu waves (row_four_waves_narrow at 2 to 4 half-block rows), input rows 2 to 8, an odd count of blocks, which the 8-bit builds take at --dtype int8 | exact | all |
| `llmx_q8_0_rows16_2_r4`<br>`llmx_q8_0_rows16_4_r4`<br>`llmx_q8_0_rows16_8_r4` | four output rows a wave, each twin load serving all four | Q8_0 weights, not at --dtype int8, outputs that at four a wave give each compute unit the profile's row_four_waves_per_cu waves (row_four_waves_narrow at 2 to 4 half-block rows), input rows 2 to 8 | exact | all |
| `llmx_q8_0_rows16_16_r4` | four output rows a wave, each twin load serving all four | Q8_0 weights, not at --dtype int8, outputs that at four a wave give each compute unit the profile's row_four_waves_per_cu waves (row_four_waves_narrow at 2 to 4 half-block rows), input rows 9 to 16 | exact | AMD gfx9 |
| `llmx_q4_k_columns16_4`<br>`llmx_q4_k_columns16_8` | one activation column at a time with a fixed cluster of lanes per output row | Q4_K weights, not at --dtype int8, input width 768 to 5120, output width from 2048, input rows 3 to 8 | exact | gfx906 |
| `llmx_q6_k_columns16_4`<br>`llmx_q6_k_columns16_8` | one activation column at a time with a fixed cluster of lanes per output row | Q6_K weights, not at --dtype int8, input width 768 to 5120, output width from 512, input rows 3 to 8 | exact | gfx906 |

### Matrix product of exact (unquantized) weights, several rows that skip the prompt tile (`exact_columns`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_matmul_cols_few_f32`<br>`llmx_matmul_cols_many_f32` | each weight read once for every row, the few-row or the many-row build by the rows | F32 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | all |
| `llmx_matmul_cols_few_bf16`<br>`llmx_matmul_cols_many_bf16` | each weight read once for every row, the few-row or the many-row build by the rows | BF16 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | all |
| `llmx_matmul_cols_few_f16`<br>`llmx_matmul_cols_many_f16` | each weight read once for every row, the few-row or the many-row build by the rows | F16 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | all |
| `llmx_matmul_cols_few_f8_e4m3`<br>`llmx_matmul_cols_many_f8_e4m3` | each weight read once for every row, the few-row or the many-row build by the rows | F8_E4M3 weights, at most the profile's exact_cols_upto input rows (4 on an MI50), input rows from 2, input width up to 2147483647 | exact | NVIDIA |

### Expert product of prompt rows (`routed_tile`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q4_k_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q4_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_exp80_tile`<br>`llmx_exp80_stream` | reads packed expert weights | Q8_0 weights, at --dtype int8, input width 2560, output width 1280, projections 2, paired experts in the exp80 layout | exact | gfx906 |
| `llmx_exp20_tile`<br>`llmx_exp20_stream` | reads packed expert weights | Q8_0 weights, at --dtype int8, input width 640, output width 2560, projections 1, expert down weights in the exp20 layout | exact | gfx906 |
| `llmx_q4pair_tile`<br>`llmx_q4pair_mid`<br>`llmx_q4pair_stream` | reads packed expert weights | Q4_K weights, at --dtype int8, input width 2560, output width 1280, projections 2, paired experts in the four-row Q4_K layout | exact | gfx906 |
| `llmx_q5_1_routed_stream16` | the INT8 Q5_1 expert groups of up to sixteen prompt entries in one stream on gfx906 | Q5_1 weights, at --dtype int8 | exact | gfx906 |
| `llmx_mxfp4p_routed_tile8`<br>`llmx_mxfp4p_routed_stream32_8`<br>`llmx_mxfp4p_routed_stream16_8`<br>`llmx_mxfp4p_routed_stream8` | 4-row planar MXFP4 routed tile, stream, and quad readers | MXFP4 weights, at --dtype int8, input width 512 to 4096, projections 1 to 2, weights in planar fours | exact | AMD gfx9 |
| `llmx_q5_k_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q5_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q6_k_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q6_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q4_0_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q4_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q4_1_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q4_1 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q5_0_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q5_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q5_1_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q5_1 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq4_nl_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ4_NL weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q3_k_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q3_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q2_k_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q2_K weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq4_xs_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ4_XS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_xxs_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ2_XXS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_xs_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ2_XS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq3_s_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ3_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq2_s_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ2_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq3_xxs_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ3_XXS weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq1_s_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ1_S weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_iq1_m_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | IQ1_M weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q1_0_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q1_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q2_0_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q2_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_nvfp4_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | NVFP4 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_mxfp4_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | MXFP4 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |
| `llmx_q8_0_routed_tile16_mat` | the 16-bit expert groups of a prompt on the matrix unit of gfx1200 and gfx1201, every integer type | Q8_0 weights, not at --dtype int8 | exact | gfx1200, gfx1201 |

### Q8_0 matrix product of one decode row whose result a ring convolution reads (`conv_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_rows16_1_conv`<br>`llmx_q8_0_rows8_1_conv` | the row build runs the ring convolution in its store | Q8_0 weights, input rows 1 | exact | all |

### Expert gate and up products of generated rows with their activation in one launch (`routed_glu`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_routed_half8_walk3_glu` | gate and up walked together, the activation in the same launch | Q8_0 weights, at --dtype int8, input width 64 to 3072, an even count of blocks, which the half-block builds take at --dtype int8 | exact | AMD gfx9 |
| `llmx_q8_0_routed16_walk3_glu`<br>`llmx_q8_0_routed16_walk5_glu` | gate and up walked together, the activation in the same launch | Q8_0 weights, not at --dtype int8, enough outputs to fill the card (7680 on a 60-unit MI50), input width 1025 to 2560, a width the walk builds read in 2, 3 or 5 passes | exact | AMD gfx9 |
| `llmx_exp80_glu` | gate and up walked together, the activation in the same launch | Q8_0 weights, at --dtype int8, picked experts 1 to 512, input width 2560, combined output width 1280, projection pairs 1, paired experts in the exp80 layout | exact | gfx906 |

### MoE router of generated rows, its norm included (`route_step`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_route_step_f32` | scores, picks and weights in one launch, the norm included | F32 weights, not a softmax router, input rows 1, experts 1 to 512, experts picked a row 1 to 256 | exact | all |
| `llmx_route_step_bf16` | scores, picks and weights in one launch, the norm included | BF16 weights, not a softmax router, input rows 1, experts 1 to 512, experts picked a row 1 to 256<br>or F32 weights, not a softmax router, input rows 1, experts 1 to 512, experts picked a row 1 to 256, the weights have a BF16 copy | exact | all |
| `llmx_route_step_softmax_f32` | scores, picks and weights in one launch, the norm included | F32 weights, a softmax router, input rows 1, experts 64 to 512, experts picked a row 1 to 32, experts in whole groups of 64 | exact | AMD |
| `llmx_route_step_softmax_bf16` | scores, picks and weights in one launch, the norm included | BF16 weights, a softmax router, input rows 1, experts 64 to 512, experts picked a row 1 to 32, experts in whole groups of 64 | exact | AMD |

### Experts streamed from the host: a step that looks its picks up in their slots (`expert_slots`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_expert_look` | the picks' slots looked up in one launch, without the marks and rounds | every pick expected in a slot at least three times in four (kLookCover) | exact | AMD gfx9 |

### RMS norm that also writes the integer twin (`norm_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_rms_norm_row64_twin16`<br>`llmx_rms_norm_row64_twin8`<br>`llmx_rms_norm_row64_twin16_major`<br>`llmx_rms_norm_row64_twin8_major` | one 64-thread block a row | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, values a row up to 8192 | exact | all |

### Norm clipping of many short heads (`clip_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_l2_clip_lanes` | several heads share a block, a segment of lanes each | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, widest head rounded up to a power of two up to 128 | exact | all |

### Weighted sums of held rows, one item a launch (`query_mix_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_query_mix_rows1`<br>`llmx_query_mix_rows2`<br>`llmx_query_mix_rows3`<br>`llmx_query_mix_rows4`<br>`llmx_query_mix_rows5` | loads a row once for all its queries | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, values a row up to 2304, rows the item holds 1 to 5 | exact | all |

### Weighted sums of held rows for the items the row form leaves (`query_mix_few`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_query_mix4` | the build for at most four rows an item, four waves a SIMD | most rows an item holds up to 4 | exact | all |

### Gated delta rule of linear attention (`delta_rule`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_gated_delta_rule_short`<br>`llmx_gated_delta_product_short` | the build for at most 8 rows a view | most rows a view holds up to 8 | exact | all |

### The whole linear-attention step in one launch (`delta_step`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_delta_step_row` | one row each of many views, its four waves splitting the step | not more blocks, views times V heads, than the card has compute units (60 on an MI50), views times K heads up to 2048, K head width 128, V head width 128, most rows a view holds 1 | exact | AMD gfx9 |
| `llmx_delta_step_split` | several rows of few views, each V head in blocks of 32 columns | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, V head width 64 to 128, most rows a view holds 2 to 8, V heads of whole blocks of 32 columns | exact | all |
| `llmx_delta_step_row_occ2` | the row build at two blocks a compute unit, for views whose whole heads pass the compute units | more blocks, views times V heads, than the card has compute units (60 on an MI50), views times K heads up to 2048, K head width 128, V head width 128, most rows a view holds 1 | exact | AMD gfx9 |

### Adding the picked experts' results to each row (`moe_combine`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_combine4` | four outputs a thread with 16-byte loads and stores | entries times outputs up to 4294967295, outputs in whole groups of 4 | exact | all |

### Hyper-connection mix under the entry rule, a width of whole 1280-wide groups (`hyper_entry`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_entry` | the mix of one row with the held inject, and a tensor group's sum where one is held, in one launch | Q8_0 weights, at --dtype int8, input rows in one launch 1 | exact | AMD gfx9 |
| `llmx_hc_entry_rows` | one launch for the mix of 2 to 8 rows | Q8_0 weights, at --dtype int8, input rows in one launch 2 to 8 | exact | AMD gfx9 |

### Gate mix items with their down steps at one generated row (`gate_mix`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_normed_gate_mix`<br>`llmx_normed_gate_mix_twin16`<br>`llmx_normed_gate_mix_twin8` | the downs, the gate products and the mix of 1 to 3 items in one launch, a build for a plain out and each twin class | F32 weights, items 1 to 3, down rank 64, 1 1 | exact | AMD gfx9 |

### A normed query mix of one held row (`query_norm`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_query_mix_norm` | the mix and a norm a query in one launch, a block a part of a query's row, writing the twin a product reads next | width 1 to 2304, the item's held rows 1 to 6 | exact | all |

### Grouped norms each into an F32 product (`normed_product`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_matmul_normed_f32` | up to three items' norms and products in one launch, every block forming its item's normed row in shared memory | F32 weights, rows 1 to 8, width 1 to 8192, items in one launch 1 to 3 | exact | all |

### q's and k's norms and rotary positions with the KV write (`rope_kv`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_norm_rope_kv` | the norm-ropes and the KV write in one launch, a block a row's head, k's block writing its head and v's into the cache | head width 1 to 256 | exact | all |

### The partial form with strided q, indexer heads and auxiliary rows (`rope_kv_aux`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_norm_rope_kv_aux` | the same for the partial form, q read through its strides, with the indexer heads and k's first block copying the auxiliary row | head width 1 to 256, indexer head width or 0 up to 256, auxiliary width up to 256 | exact | all |

### A ring convolution with its pending sum, the mix after it or a long view (`conv_ring`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_conv_ring_sum` | the blocks push their channels of the pending whole sum to every peer and take the peers' into the input before the convolution reads it | the convolution's input is a pending whole sum of its collective, mix queries 0 | exact | all |
| `llmx_conv_ring_mix4` | a one-row convolution of whole 256-channel blocks, then the query mix of the rows it wrote after a grid barrier, in one launch | longest view 1, mix queries from 1, views 1 | exact | all |
| `llmx_conv_ring_parts` | a thread a channel over parts of 8 rows of a view, a part's lags the input rows before it | not the convolution's input is a pending whole sum of its collective, longest view from 128, mix queries 0 | exact | all |

### A tensor group's striped sum with the next entry norm (`group_sum`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_group_sum_norm16`<br>`llmx_group_sum_norm8` | member k adds its stripe of every member's partials into its residual, norms it with its twin and sends the twin stripe to every peer, in one launch | members from 2 | exact | all |

### A gate mix whose wide F32 forget and gain products form the mix as the prompt tile writes them (`tile_mix`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_f32_tile_mix` | one F32 prompt tile launch an item sums both products in one block and writes the mix in place of f and g | F32 weights, rank from 32, item width from 1, items from 1 | exact | all |

### One column's Q8_0 calls of a group in one launch, a call up to three projections of one input (`rows_pair`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_1h2_pair`<br>`llmx_q8_0_half8_1h3_pair`<br>`llmx_q8_0_half8_1h4_pair`<br>`llmx_q8_0_half8_1h5_pair`<br>`llmx_q8_0_half8_1h6_pair`<br>`llmx_q8_0_half8_1h7_pair`<br>`llmx_q8_0_half8_1h8_pair`<br>`llmx_q8_0_half8_1h9_pair` | two calls of a held build in one launch, the grid's y the call | Q8_0 weights, at --dtype int8, input width 1025 to 9216, calls 2, an even count of blocks, which the half-block builds take at --dtype int8 | exact | AMD gfx9 |
| `llmx_q8_0_half8_1h2_pair`<br>`llmx_q8_0_half8_1h3_pair`<br>`llmx_q8_0_half8_1h4_pair`<br>`llmx_q8_0_half8_1h5_pair` | two calls of a held build in one launch, the grid's y the call | Q8_0 weights, at --dtype int8, input width 513 to 2560, calls 2, an even count of blocks, which the half-block builds take at --dtype int8 | exact | all |
| `llmx_q8_0_half8_1h2_list`<br>`llmx_q8_0_half8_1h3_list`<br>`llmx_q8_0_half8_1h4_list`<br>`llmx_q8_0_half8_1h5_list`<br>`llmx_q8_0_half8_1h6_list`<br>`llmx_q8_0_half8_1h7_list`<br>`llmx_q8_0_half8_1h8_list`<br>`llmx_q8_0_half8_1h9_list` | three or four calls of a held build in one launch, each call's blocks one after another | Q8_0 weights, at --dtype int8, input width 1025 to 9216, calls 3 to 4, an even count of blocks, which the half-block builds take at --dtype int8 | exact | AMD gfx9 |
| `llmx_q8_0_half8_1h2_list`<br>`llmx_q8_0_half8_1h3_list`<br>`llmx_q8_0_half8_1h4_list`<br>`llmx_q8_0_half8_1h5_list` | three or four calls of a held build in one launch, each call's blocks one after another | Q8_0 weights, at --dtype int8, input width 513 to 2560, calls 3 to 4, an even count of blocks, which the half-block builds take at --dtype int8 | exact | all |
| `llmx_q8_0_rows16_1_pair`<br>`llmx_q8_0_rows16_1_walk2_pair`<br>`llmx_q8_0_rows16_1_walk3_pair`<br>`llmx_q8_0_rows16_1_walk5_pair` | two calls of the 16-bit one-row build or its walk in one launch, the grid's y the call | Q8_0 weights, not at --dtype int8, calls 2 | exact | AMD gfx9 |
| `llmx_q8_0_rows16_1_pair` | two calls of the 16-bit one-row build or its walk in one launch, the grid's y the call | Q8_0 weights, not at --dtype int8, calls 2 | exact | all |

### BF16 decode rows at --dtype bf16 on the tensor cores, with the BF16 tile's bits (`bf16_columns`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_bf16_cols1_half` | one 8-row tile on F32 activations, half-width blocks | BF16 weights, one 8-row tile over more than 3 and up to 6 16-output blocks a compute unit, input rows 1 to 8 | exact | NVIDIA from sm_80 |
| `llmx_bf16_cols1` | one 8-row tile on F32 activations, one launch for all projections | BF16 weights, input rows 1 to 8 | exact | NVIDIA from sm_80 |
| `llmx_bf16_cols2_wide` | two or four 8-row tiles over the BF16 twin, one launch for all projections | BF16 weights, two or four tiles under one 16-output block a compute unit, or two tiles at 3 to 4 a compute unit (3 to 5 for a group), input rows 9 to 16 | exact | NVIDIA from sm_80 |
| `llmx_bf16_cols4_wide` | two or four 8-row tiles over the BF16 twin, one launch for all projections | BF16 weights, two or four tiles under one 16-output block a compute unit, or two tiles at 3 to 4 a compute unit (3 to 5 for a group), input rows 17 to 32 | exact | NVIDIA from sm_80 |
| `llmx_bf16_cols2` | two or four 8-row tiles over the BF16 twin, a launch a projection | BF16 weights, input rows 9 to 16 | exact | NVIDIA from sm_80 |
| `llmx_bf16_cols4` | two or four 8-row tiles over the BF16 twin, a launch a projection | BF16 weights, input rows 17 to 32 | exact | NVIDIA from sm_80 |

### MoE step of generated rows, whole (`moe_step`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_step_route`<br>`llmx_moe_step_down_q8_0`<br>`llmx_moe_step_down_q6_k_c2` | the fused step: the route, gate and up with their GLU, and down with the combine, or the expert-grouped kernels | input rows from 1, input width 256 to 2560, feed-forward width 32 to 640, experts picked a row 1 to 10, a width in whole blocks of 256 and a feed-forward width in whole blocks of 32 | exact | gfx906 |
| `llmx_moe_step_up_mxfp4`<br>`llmx_moe_step_down_mxfp4` | the fused step of a layer without a row gate: gate and up with their GLU, and down with the combine, behind the router's launch | MXFP4 and Q8_0 weights, at --dtype int8, input rows 1, input width 2561 to 5120, feed-forward width 512 to 2304, experts picked a row 1 to 6 | exact | gfx906 |

### A tensor group's one-shot sum of exactly the rows a held Q8_0 row launch wrote last (`rows_push`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_q8_0_half8_1h2w`<br>`llmx_q8_0_half8_1h3w`<br>`llmx_q8_0_half8_1h4w`<br>`llmx_q8_0_half8_1h5w`<br>`llmx_q8_0_half8_1h6w`<br>`llmx_q8_0_half8_1h7w`<br>`llmx_q8_0_half8_1h8w`<br>`llmx_q8_0_half8_1h9w` | the held build that pushes its rows to the other cards of a tensor group and takes their sum too | Q8_0 weights, at --dtype int8, input width 1025 to 9216, members from 2 | exact | AMD gfx9 |

### Prompt attention with relative positions (`rel_tile`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_attention_rel_tile_g3` | a block takes the three query heads of a kv head and reads each staged key once for them | query heads a kv head serves 3 | exact | all |

### Grouped RMS norm over prompt rows (`group_norm`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_group_rms_norm_cached` | stages a single-slice wide group into shared memory with float4 loads and writes float4 output and twin | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, rows from 8, group width 1024 to 2048, keys in whole groups of 4 values | exact | all |

### Hyper-connection stream mix over prompt rows (`stream_mix`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_mix_streams_four` | mixes four stream elements per thread on 16-byte operands | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, rows 8 to 65535, stream width from 4, keys in whole groups of 4 values | exact | all |

### Hyper-connection stream injection over prompt rows (`stream_inject`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_inject_streams_four` | reads each block vector once as float4 and updates every stream | the work fills the card by the op's own measure, for select_kv, index_scores and sparse_vec its first bound in the device profile, which turns sparse_vec's phased builds on; for attention_tile paired workgroups that give every compute unit one, and for attention_group a history reaching the profile's attention_group_from, rows 8 to 65535, stream width from 4, keys in whole groups of 4 values | exact | all |

### Expert routing of score rows (`route_rows`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_moe_route_keys` | a wave a row, a pick the largest key of probability bits over the id's complement, a 32-lane wave's lane holding two lanes of the 64-lane tree | experts 64 to 512, experts picked a row 1 to 32, experts in whole groups of 64 | exact | AMD |

### Hyper-connection stream expansion (`hyper_expand`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_expand3` | a thread a channel holds its three streams in registers | rows 1 to 65535, streams 3 | exact | all |

### Hyper-connection collapse and norm over prompt rows (`hyper_norm`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_hc_collapse_norm` | a row a block of 256 threads, four rows to a compute unit | rows from 8, stream width 1 to 3840 | exact | all |

### Delta product from its conv to its gated norm (`delta_product_step`)

| Kernel | What it does | When it is chosen | Result | Cards |
|---|---|---|---|---|
| `llmx_delta_product_step` | conv, delta steps and gated norm in one launch, a block a view and head | K head width 128, V head width 64, rows a view 1 to 8 | exact | AMD gfx9 |

## Kernels each weight type has

`<t>` stands for the weight type in lower case, as `q4_k`; `{a,b}` stands for either.
The integer types are those with 16-bit and 8-bit activation kernels: Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, Q4_0, Q4_1, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_K, Q3_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q1_0, Q2_0.

### Matrix product, exact

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_matmul_<t>` | one input row, the weights decoded exactly and summed in F32 | every type | all |
| `llmx_matmul_rows_<t>` | several input rows, the same sums | every type | all |
| `llmx_matmul_cols_{few,many}_<t>` | a few or many input rows of unquantized weights, a column a row | F32, BF16, F16, F8_E4M3 | all; NVIDIA |
| `llmx_<t>_tile` | prompt rows of unquantized weights | F32, BF16, F16, F8_E4M3 | all; NVIDIA from sm_80 |
| `llmx_<t>_tile_tall` | the same with 128 outputs a block, on large F16 matrices | F16 | all |
| `llmx_<t>_tile_wide` | BF16 prompt rows on an F32 tile, where the plan's stand-in row allows it | BF16 | all |
| `llmx_<t>_tile_bf16` | BF16 prompt rows at --dtype bf16 | BF16 | NVIDIA from sm_80 |

### Token embedding

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_gather` | a token's row of an F32 table | - | all |
| `llmx_gather_<t>` | a token's row of a table in the type | every type but F32 | all |

### Expert product, exact

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_routed_<t>` | each input row through its own expert, summed in F32 | every type | all |

### Matrix product of generated rows

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_<t>_rows16_{1,2,4,8,16}` | 1, 2, 4, 8 or 16 input rows, activations in 16-bit integer blocks | every integer type | all |
| `llmx_<t>_rows8_{1,2,4,8,16}` | 1, 2, 4, 8 or 16 input rows, activations in 8-bit integer blocks | every integer type | all |
| `llmx_<t>_half8_{1,2,4,8,16}` | 8-bit Q8_0 rows with an even number of blocks, two lanes a block | Q8_0 | all |
| `llmx_<t>_rows{16,8}_{2,4,8}_r4`<br>`llmx_<t>_rows16_16_r4`<br>`llmx_<t>_half8_{2,4,8,16}_r4` | calls with enough output rows to give a wave four of them (_r4) | Q8_0 | all; AMD gfx9 |
| `llmx_<t>_quarter_rows16_{1,2,4,8,16}` | 16-bit rows of 32-value types, four lanes a block where that fills the wave better | Q5_0, Q4_0, Q4_1, Q5_1 | all |

### Matrix product of prompt rows

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_<t>_tile{16,8}` | prompts from about 32 rows on, activations in 16-bit or 8-bit integer blocks | every integer type | all |
| `llmx_<t>_tile{16,8}_tall` | the same with 128 outputs a block, on large matrices | Q8_0, Q4_K, Q5_K, Q6_K | all; NVIDIA |
| `llmx_<t>_tile8_square` | 128 outputs by 128 rows, calls of more than 64 rows | Q4_K, Q5_K, Q6_K | NVIDIA |

### Expert product, generated rows

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_<t>_routed{16,8}`<br>`llmx_<t>_routed_half8`<br>`llmx_<t>_quarter_routed16` | each input row through its own expert, one entry at a time | every integer type | all |
| `llmx_<t>_routed{16,8}_g{2,4,8}`<br>`llmx_<t>_routed_half8_g{2,4,8}`<br>`llmx_<t>_quarter_routed16_g{2,4,8}` | 2, 4 or 8 input rows that picked the same expert read its weights once | every integer type | all |

### Expert product, prompt rows

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_<t>_routed_tile{16,8}` | experts picked by more than 32 rows | every integer type | all |
| `llmx_<t>_routed_mid{16,8}`<br>`llmx_<t>_routed_stream32_8` | experts picked by 17 to 32 rows | every integer type | all |
| `llmx_<t>_routed_narrow16`<br>`llmx_<t>_routed_stream16_8` | experts picked by 9 to 16 rows | every integer type but Q8_0 | all |
| `llmx_<t>_routed_thin16`<br>`llmx_<t>_routed_stream8`<br>`llmx_<t>_routed_stream16` | experts picked by only a few rows | every integer type | all |

### MoE step in three launches

| Kernel | When it is chosen | Types | Cards |
|---|---|---|---|
| `llmx_moe_step_route`<br>`llmx_moe_step_route_{f32,f16,bf16}_{f16,bf16}`<br>`llmx_moe_step_route_{f16,bf16}_f32` | router scores and the shared expert's gate, a build for each pair of F32, F16 and BF16, launched only where the plan row moe_step:0 takes the step and never under --kernels generic | - | all |
| `llmx_moe_step_up_<t>{,_c2,_c4}{,_w}` | the experts' gate and up products; _c2 and _c4 split a wider row in 2 or 4 sums, _w runs wider blocks on a large launch, launched only where the plan row moe_step:0 takes the step and never under --kernels generic | Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, Q4_0, Q4_1, Q5_1 | gfx906 |
| `llmx_moe_step_down_<t>{,_c2,_c4}` | the experts' down product and the weighted sum, launched only where the plan row moe_step:0 takes the step and never under --kernels generic | Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, Q4_0, Q4_1, Q5_1 | gfx906 |
| `llmx_moe_step_up_<t>16{,_c2,_c4}{,_w}`<br>`llmx_moe_step_down_<t>16{,_c2,_c4}` | the same two at 16-bit activations, launched only where the plan row moe_step:0 takes the step and never under --kernels generic | Q4_K, Q5_K, Q6_K | gfx906 |
| `llmx_moe_step_up_q8_0_walk4`<br>`llmx_moe_step_down_q8_0_walk1` | the same two of Q8_0 experts at 16-bit activations, a wave a row, launched only where the plan row moe_step:0 takes the step and never under --kernels generic | - | gfx906 |

## Every other kernel

An op's own kernel is the one it cannot do without, and a shape the only kernel for the calls it takes; another build gives the same result and is picked by shape or by the card's numbers, whatever `--kernels` says, until a row of the kernel plan takes it.

### Adding, copying and scaling values

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_add`<br>`llmx_copy`<br>`llmx_copy_beside`<br>`llmx_copy_host`<br>`llmx_copy_rows`<br>`llmx_add_bias` | own | adds one buffer to another, copies bytes, copies or adds rows, adds a bias | all |

### Activation functions and gates

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_silu_mul`<br>`llmx_gelu`<br>`llmx_sigmoid_mul`<br>`llmx_silu_scaled`<br>`llmx_softcap`<br>`llmx_clamped_relu_sq`<br>`llmx_tanh_gate_mix`<br>`llmx_tanh_gate_add`<br>`llmx_sigmoid_gate_rows`<br>`llmx_column_softplus` | own | SiLU product, GELU, sigmoid product, scaled SiLU, soft cap, clamped squared ReLU, tanh gates and the join of rows of logits | all |

### Norms

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_rms_norm_rows`<br>`llmx_layer_norm_rows`<br>`llmx_unit_rows`<br>`llmx_l2_clip`<br>`llmx_group_rms_norm`<br>`llmx_gated_rms_norm` | own | RMS norm, layer norm, unit length and norm clipping, for any width | all |
| `llmx_gated_rms_norm_first` | shape | the gate before the norm, with a weight a head | all |
| `llmx_layer_norm_rows_wave`<br>`llmx_gated_rms_norm_first_wave` | shape | rows of at most 256 values, on one wave | all |
| `llmx_rms_norm_{16,32}`<br>`llmx_tanh_norm_16` | shape | widths of 16 or 32 values a thread | all |

### Rounding activations to integer blocks

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_twin{16,8}{,_major}` | own | a row's values to 16-bit or 8-bit blocks (its twin), which the quantized products read; _major writes them in the prompt tile's order | all |
| `llmx_silu_mul_twin{16,8}{,_major}`<br>`llmx_rms_norm_{16,32}_twin{16,8}{,_major}`<br>`llmx_tanh_norm_16_twin{16,8}`<br>`llmx_clamped_relu_sq_twin{16,8}` | shape | the op's own build; it also writes the rounded copy the next product reads, with the bits of `llmx_twin` | all |

### Matrix products

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_tile_reduce` | own | adds the parts of a prompt product that was split along its width | all |
| `llmx_matmul_at_ids` | own | scores given token ids against the output matrix | all |

### Rotary positions

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_norm_rope`<br>`llmx_norm_rope_streams`<br>`llmx_norm_rope_form` | own | norm and rotary position of heads, with the variants a model's rope needs | all |

### KV cache

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_kv_write`<br>`llmx_pool_write`<br>`llmx_compress_pool`<br>`llmx_model_format_qdq` | own | writes keys and values into the cache in its type; pools and packs the index rows beside them | all |

### Attention

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_attention_chunk`<br>`llmx_attention_merge` | own | prompt attention for any head width, and the sum of a long history's parts | all |
| `llmx_attention_tile{,256}`<br>`llmx_attention_tile64` | shape | prompt rows in tiles, 128-wide or 256-wide heads, 64 is a vision encoder's | all |
| `llmx_attention_vec{,256}{,_major}`<br>`llmx_attention_vec_merge{,256}{,_major}` | shape | one decode row a head, 128-wide or 256-wide heads; _major also writes the next product's integer blocks | all |
| `llmx_attention_chunk_window`<br>`llmx_attention_vec{,256}_window` | shape | caches whose model keeps only a window of positions | all |
| `llmx_attention_gated256`<br>`llmx_attention_gated_merge256` | shape | a gated layer's decode row in one launch | all |
| `llmx_attention_gated_shared256` | build | the gated decode row that reads the keys once for several heads on a long history | AMD |

### Attention with relative positions

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_attention_rel_sink`<br>`llmx_rel_sink_store` | own | a row over a part of the keys, and the write of its results | all |
| `llmx_attention_rel_lanes_g{3,4}` | shape | decode rows, several parts of the keys a block; _g3 and _g4 by the query heads that share keys | all |
| `llmx_attention_rel_tile` | shape | prompt rows in tiles | all |
| `llmx_attention_terms_g1`<br>`llmx_attention_terms_g3`<br>`llmx_attention_terms256_g1` | shape | decode rows with extra score terms, by query heads that share keys and head width | all |

### Sparse attention

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_sparse_attention_chunk`<br>`llmx_sparse_attention_merge` | own | attention over the key blocks a row selected, and the sum of its parts | all |
| `llmx_sparse_attention_vec{,256}`<br>`llmx_sparse_attention_vec_merge{,256}{,_gated}` | shape | one decode row a head; _gated applies the output gate | all |
| `llmx_sparse_scores_few2{,_terms}`<br>`llmx_sparse_values_few2{,_terms}` | shape | a few rows, scores then values in two launches, two heads a block; _terms where the model adds score terms | all |
| `llmx_sparse_{scores,values}_tile{,_terms}` | shape | 8 rows or more in tiles; _terms where the model adds score terms | all |

### Indexed attention: choosing positions

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_kv_index_pool`<br>`llmx_kv_index_scores`<br>`llmx_kv_index_select`<br>`llmx_kv_index_all`<br>`llmx_indexer_scores`<br>`llmx_raw_index_scores`<br>`llmx_topk_rows` | own | pools the index, scores its groups for a row and picks the best ones | all |

### Linear attention (gated delta)

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_gated_delta_rule` | own | the recurrent state's update and read | all |
| `llmx_gated_delta_product` | shape | several steps a token or a decay floor | all |
| `llmx_delta_step` | shape | the whole step, norms and gates included, in one launch | all |

### Convolutions over past rows

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_causal_conv_silu`<br>`llmx_dilated_conv_silu_add`<br>`llmx_conv_ring` | own | causal convolutions with SiLU, dilated ones and the ring that holds past rows | all |

### MoE: routing and combining

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_moe_route`<br>`llmx_moe_places`<br>`llmx_moe_group`<br>`llmx_moe_combine`<br>`llmx_route_biased` | own | picks each row's experts, groups rows by expert and adds the picked experts' results | all |
| `llmx_route_biased_logit` | shape | a selection bias added to the logits rather than the scores | all |

### Experts streamed from the host

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_expert_mark`<br>`llmx_expert_wave`<br>`llmx_expert_pull`<br>`llmx_expert_round`<br>`llmx_expert_seated`<br>`llmx_expert_lend`<br>`llmx_expert_keep` | own | marks the experts a step needs, gives them slots, copies them in, opens each round, reads the slots alone for a second run, lends pool slots from one layer to another and keeps a closing layer's most needed experts | all |
| `llmx_expert_gather` | shape | a frame's part of a stack in runs or off a 16-byte unit, a tensor group member's | all |

### Experts a reply is expected to pick

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_expert_seen`<br>`llmx_expert_hidden`<br>`llmx_expert_answer`<br>`llmx_expert_expect` | own | counts a prompt's own picks at a layer and, as the prompt ends, adds a small net's answer over them to the counts the layer's experts stay by | all |

### Experts guessed ahead

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_expert_guess_bf16` | own | a coming layer's router over a row of the pass it has not reached, from BF16 weights and in fixed point, naming the experts whose copies its step will want | all |
| `llmx_expert_guess_mix` | own | the mix parts of a guess whose grid is not resident at once, before `llmx_expert_guess_bf16` | all |

### Hyper-connections

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_mix_streams`<br>`llmx_inject_streams`<br>`llmx_hc_coeffs_collapse`<br>`llmx_hc_expand` | own | the streams' sum, inject, expand and coefficient steps on their own | all |
| `llmx_hc_entry_row` | shape | the entry rule's own build, one row a launch, for Q8_0 mixes at int8 on a 64-lane wave whose width is whole 1280-wide groups | AMD gfx9 |

### Mixing rows by weights

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_mix_rows`<br>`llmx_query_mix`<br>`llmx_tap_weighted_rows`<br>`llmx_signed_sqrt_gate` | own | weighted sums of table rows or of a layer's earlier outputs, and a gate by signed root | all |

### Choosing the next token on the card

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_argmax_slices`<br>`llmx_argmax_merge`<br>`llmx_argmax_part`<br>`llmx_argmax_pick`<br>`llmx_chain_pick` | own | the largest value of each row, in slices or across a tensor group, and a drafter's walk | all |

### Sums across a tensor group's cards

| Kernel | Kind | What it does, or when it is chosen | Cards |
|---|---|---|---|
| `llmx_group_sum`<br>`llmx_group_push`<br>`llmx_group_take`<br>`llmx_group_chain`<br>`llmx_group_shares`<br>`llmx_group_copies` | own | each card sends its part to the others and adds theirs; the form with the best timing for the size is chosen at start | all |
| `llmx_group_arm`<br>`llmx_group_add_check` | own | prepares the buffers and checks how the card adds | all |
