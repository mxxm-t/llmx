# Kernel source study (2026-11-29)

Can each GPU op family have one kernel source that builds both the GPU core (HIP for ROCm, CUDA) and Vulkan SPIR-V, without losing speed on any backend?
This page is the study's record: an inventory of the families on main at f92898f77, four candidate designs, microbenchmarks of the chosen form on an MI50 under ROCm and RADV, and a migration order.
It moves no product code.
The backends' own designs stay in [ROCM](ROCM.md), [VULKAN](VULKAN.md), [CUDA](CUDA.md) and [DEVICE-TUNING](DEVICE-TUNING.md).

## Answer

Not for whole kernels, and not without a speed risk the measurements here can already see; yes for the arithmetic, at no cost the measurements can see.
A kernel is two parts.
The body is the arithmetic on values in registers: a block's decode and dot, a scale, an online-softmax step, a merge, a norm's scale, a route compare.
The skeleton is everything around it: addressing (64-bit pointers against descriptor indices), loads, lane exchange (DPP and `ds_swizzle` by hand against `subgroupShuffleXor`), scalar registers (`readfirstlane` against the driver's uniformity analysis), shared memory, barriers, occupancy hints, code prefetch and the grid barriers of the held and pushing builds.
The body is where the numerics, the batch invariance and the per-quant multiplication live; the skeleton is where each backend and each device is tuned, and DeviceProfile already shapes it per device.
The recommendation is one body header per family, compiled as HIP or CUDA and included into the GLSL shaders, with the skeletons kept per backend and held together by cross-backend bit tests and an ISA witness.
That removes the drift that costs most, two copies of every quant's decode and every reduction order that must agree bit for bit, and makes a new quant one body; a skeleton improvement is still written per backend, as it is tuned per backend today.

## Inventory (2026-11-29)

Line counts are approximate (function start lines in `f32.gpu` and `int16.gpu`, `wc -l` of the shaders); the GPU core's macro-generated kernels make its exported kernel count much larger than its source functions.
Vulkan builds about 470 SPIR-V modules from about 113 shaders and 359 define variants (`matmul_row` 94, `matmul_tile` 62, `attention_vec` 59, `matmul_tile_q` 35, `moe_step_down` 28).
No header is shared between GLSL and the GPU core today; the coupling is by comment, about 17 places in `f32.gpu` and `int16.gpu` saying a kernel follows Vulkan's order or design.

| Family | GPU core (lines) | Vulkan (lines) | Divergence | GPU core features | Vulkan features |
|---|---|---|---|---|---|
| Decode rows, Q8_0 | `q8_0_rows`, `q8_0_rows_half`, walk builds, `llmx_q8_0_half8_*`, held and pushing builds (about 1100) | `matmul_vec_q8`, `matmul_row*` (about 2000 with the other quants) | Close: the int8 class uses Vulkan's half-block order; the GPU core adds walk builds that hold the twin in registers, held and pushing builds and 2 to 16 column builds | `readfirstlane`, DPP and `ds_swizzle` trees, `sdot4`/`sdot2`, a second gfx906 module (`LLMX_DOT16`), waves per EU, code prefetch, grid barriers | subgroup add and shuffle, `dotPacked4x8EXT`, specialization constants (columns, rows, steps, tree, span) |
| Decode rows, other quants (Q4/Q5, K, IQ, TQ, MXFP4, NVFP4, F8, F16/BF16/F32) | `k_rows` with per-type decoders, `quant.h`, `rows.h` (about 1700) | `matmul_row.glsl`, `qdecode.glsl`, `xquant.glsl`, `q.glsl`, per-type includes (about 2300) | Same lane layout and sub-block order; the GPU core follows Vulkan's row layout | word select in place of local arrays, `GPU_WORD_ALIGN` | define per type, float controls by `spirv_intrinsics` |
| Prompt tiles | `q8_0_tile*`, `f16_tile`, `f32_tile`, `bf16_tile`, `k_tile`, `llmx_tile_reduce` (about 2400) | `matmul_tile`, `matmul_tile_q`, `matmul_tile_wide`, `matmul_reduce` (about 1950) | Same design (256 threads, 64 by 64, 4 by 4 a thread, k-major shared) and the same split-reduce order; the GPU core adds CUDA tensor-core tiles | CUDA IMMA and TF32/BF16 MMA, 2 to 4 shared arrays | specialization constants, `dotPacked4x8EXT`, no cooperative matrix |
| Attention | chunk, vec, merge, sparse, relative sink, KV write, indexer (about 2700) | `attention*`, `sparse_softmax`, `kv_*`, `indexer_scores*` (about 2400) | Mirrored by design, merge in Vulkan's split-merge order | shuffle trees, shared staging | subgroup ops, shared accumulators, defines for KV type, head size, groups, window |
| MoE routed | route, group, combine, routed rows and tiles, step up and down, expert cache (about 1800) | `moe_*`, `route_biased`, `expert_*` (about 900) | Mirrored: route, combine and grouping in Vulkan's order, expert cache in the same layout | atomics, waves per EU | atomics, memory scopes, specialization constants |
| Delta rule and recurrent | `delta_step`, `causal_conv_silu`, ring convolution builds (about 800) | `delta_rule`, `causal_conv_silu`, `depthwise_ring`, `dilated_conv_silu_add` (about 335) | Same order; the GPU core adds ring, parts and fused builds with a grid barrier | grid barrier, code prefetch | subgroup ops, `coherent` |
| Norms and rope | rms, group, gated and layer norms, `norm_rope*`, `l2_clip` (about 400) | the same set (about 450) | Same op boundaries and order | shared reduction, shuffle trees | subgroup add, `tree_sum.glsl` |
| Sums and collectives | group sums, push and take, held push (about 450 kernels, 1352 host) | `flag_push`, `flag_recv`, `double_sum.glsl` (about 190 shaders, 917 host) | Different mechanisms, matched reduction order | peer stores, device-scope fences, spin waits | flag words in coherent buffers, memory scopes |
| Misc elementwise | silu, gelu, softcap, sigmoid, add, copy, gather, argmax, top-k, quantize (each 10 to 60) | the same set (each 10 to 120) | Same results; top-k gives Vulkan's ids | none | trivial subgroup use |

DeviceProfile (`src/backends/device_profile.hpp`) is runtime values the host reads to choose a build and its launch shape; it is never compiled in, so neither design below changes how it plugs in.

## Designs weighed (2026-11-29)

Each was weighed with Fable before any prototype was written.

| Design | Speed risk | Build and dependency cost | Debugging | Numerics | Verdict |
|---|---|---|---|---|---|
| (a) Portable dialect for whole kernels | High, in the skeleton: the lowest common form of addressing, lane exchange and scalar registers | None: `GL_GOOGLE_include_directive` is in use | Native on each side | A `KPRECISE` macro (`precise` in GLSL, nothing under `-ffp-contract=off`) | Only for the bodies |
| (b) Generator from one description | Low in principle | A third language and a tool on both build paths, `build.bat` included | Through generated text | Good | Rejected: the skeletons are not regular (walk, held, push builds) |
| (c) Existing HIP to SPIR-V toolchain | High | An LLVM-sized dependency | Poor | Poor control | Rejected: `clang -target spirv64` and chipStar emit OpenCL-kernel SPIR-V Vulkan cannot consume; clspv takes OpenCL C, not the templated HIP core, and has no DPP, `readfirstlane` or `sdot4`; Slang has no AMDGPU target |
| (d) Two sources, a reference spec, bit and speed tests | None | None | Native | Tests detect a mismatch, nothing prevents it | Kept for the skeletons |

The chosen form is (a) limited to bodies plus (d) for skeletons.
A body takes values and returns values: no pointers, no buffers, no lane operations, no shared memory.
`float(x)`, `int(x)`, structs, fixed arrays and the preprocessor are common to C++ and GLSL; the header maps the rest (`uvec4` and `uint4`, `fma` and `fmaf`, `inout T a[n]` and `T (&a)[n]`, `unpackHalf2x16` and a bit cast, `dotPacked4x8EXT` and `__builtin_amdgcn_sdot4`).
A body reproduces each family's current contraction exactly; [VULKAN](VULKAN.md) records that the driver will not contract a half multiply and add on its own, so the body writes every fused step as an explicit `fma` and every unfused product under `KPRECISE`.
Wave width stays a skeleton parameter, and matrix units (MFMA, WMMA, IMMA, cooperative matrices) stay leaf skeletons that call the same pre- and post-scale bodies.

## Microbenchmarks (2026-11-29)

The prototype is outside the tree, on the rig in `/opt/claude-work/ksrc1`: one value-only body header, a HIP skeleton file and a GLSL skeleton file.
Arm A writes the arithmetic inline in each skeleton; arm B calls the shared header; nothing else differs between the arms of a backend.
The kernels are simplified stand-ins with production shapes, not the tuned kernels: Q8_0 rows (5120 rows of 17408, two lanes a block, int8 twin, a 64-lane xor tree, 100.3 MB read), an int8 prompt tile (64 by 64, 4 by 4 a thread, k-major shared, M 5120, N 512, K 5120) and attention decode (8 heads, 16384 tokens of F16 K and V, head size 128, online softmax and an in-wave merge, 67.1 MB read).
One MI50 (renderD130), ROCm 7.2.1 `hipcc -O3 -ffp-contract=off` for gfx906, RADV Mesa 25.0.7 with subgroup 64 and `glslc --target-env=vulkan1.2 -O`; each figure is the median of 30 launches, three interleaved A/B rounds in one timing-lock hold.
Ceilings: 889 GB/s for a read stream and 53.6 TOPS for `sdot4` ([DEVICE-TUNING](DEVICE-TUNING.md)).
The R9700 was not run: its box takes a Windows build of the harness, left for a later round.

| Kernel | Backend | Arm A median us | Arm B median us | B against A | Of ceiling | A and B bits | ISA |
|---|---|---|---|---|---|---|---|
| Q8_0 rows | HIP | 132.6 to 135.2 | 133.1 to 141.9 | 0 (one noisy B round) | 85% (755 GB/s) | identical | identical after label names, 36 VGPRs |
| Q8_0 rows | RADV | 182.9 to 184.2 | 183.2 to 183.8 | 0 | 62% (547 GB/s) | identical | not compared |
| Prompt tile | HIP | 1260.0 to 1262.2 | 1262.7 to 1263.4 | +0.1% | 40% (21.3 TOPS) | identical | identical, 50 VGPRs |
| Prompt tile | RADV | 1509.6 to 1520.3 | 1506.9 to 1522.2 | 0 | 33% (17.8 TOPS) | identical | not compared |
| Attention decode | HIP | 161.9 to 162.9 | 155.8 to 168.3 | inside noise | 46% (412 GB/s) | identical | same length and instruction mix, one more `s_waitcnt`, scheduled differently, 103 VGPRs |
| Attention decode | RADV | 127.7 to 133.6 | 127.8 to 128.2 | 0 | 59% (525 GB/s) | identical | not compared |

The shared body costs nothing measurable on either backend: equal bits in all six pairs, identical HIP ISA for rows and tile, and timings inside run-to-run noise.
For scale, production's held Q8_0 floor fit gives 3.3 us + bytes / 889 GB/s, about 116 us at this size, against the stand-in's 133 us; the stand-in's skeletons are not tuned, which is the point of keeping skeletons per backend.

Across backends the same body did not give the same bits, and Fable was asked before concluding.
The integer tile matched exactly (2621440 of 2621440 words).
Q8_0 rows differed in 1014 of 5120 outputs by at most 2 ULP, and attention in most outputs.
RADV's ISA for the six pipelines holds 1424 `v_mad_f32`/`v_mac_f32` and no `v_fma_f32`: on gfx9 RADV lowers GLSL `fma()` to an unfused multiply-add, while `fmaf` under HIP is a true fused `v_fma_f32`.
Attention adds a second cause: HIP's `exp2f` is `v_exp_f32` with range scaling (`v_ldexp_f32`), GLSL `exp2` is `v_exp_f32` alone.
This is a property of the arithmetic, not of sharing it, and two sources have the same hazard; production already keeps separate products and additions where the MI50 failed identity ([VULKAN](VULKAN.md)).
It adds one requirement to the design: a body is written in the form every target computes identically, a rounded product then a rounded add wherever a driver may split `fma`, `fma` only where every target's ISA shows it fused, no library transcendentals, and a cross-backend float hash as a gate beside the integer one.
Not measured yet: the HIP cost of the unfused form on Q8_0 rows, the separating arm Fable proposed; if it exceeds the layout band it goes to the owner before a form is chosen.

## Migration order

Each step moves one family's bodies into one header (planned `src/backends/kernel_math/`, included by the GPU core and, through `glslc -I`, by the shaders), proves bit identity against main on every backend it reaches, runs one timing round, and deletes the old copies in the same step, so no step leaves a second path.
The gates per step: bit identity on gfx906 HIP, RADV on an MI50, the Radeon VII under the Windows driver, the card-free CUDA CTest and CUDA bits where a card is rented; a timing round against main; and a new static ISA witness that holds each touched kernel's VGPR count and instruction histogram to main's.

| Step | Family | Moves | Effort | Risk |
|---|---|---|---|---|
| 1 | Block decode values, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 | `quant.h` value bodies, `q.glsl`, `qdecode.glsl` parts | 2 to 3 days | Low: pure, every code covered by the raw-block tests, hot enough to be a real proof |
| 2 | Reduction orders | `tree_sum.glsl`, `double_sum.glsl`, the transposed tree's order and the half-block combine as functions of the lane index; the exchange stays in the skeleton | 2 days | Medium: the order is the bits |
| 3 | Elementwise and norm inner bodies | silu, sigmoid, tanh, gelu, softcap, the rms scale, the rope rotation | 3 days | Low |
| 4 | Attention and delta rule bodies | score, online-softmax step, merge, the delta rule's per-element step; one `exp2` definition for both sides | 3 to 4 days | Medium: the exponential's implementation must match |
| 5 | Route compares | MoE route compare and tie rule, top-k compare, one shared compare | 2 days | Low to medium |
| 6 | K, IQ, TQ, MXFP4, NVFP4 and F8 decoders and dots | the per-type decoders and their tables | 5 to 8 days | Medium: the largest code; Vulkan's shared-memory tables and the GPU core's word select stay skeleton |
| 7 | Elementwise skeletons, measured | accessor macros over buffers for the kernels with no lane exchange | 3 days | Low: memory bound, one load and one store an element |

Stay split, as backend leaves: every skeleton above step 7, the walk builds, the held and pushing builds, the collectives, IMMA and tensor-core tiles, code prefetch and the expert cache's management.
Total for steps 1 to 6 is about 17 to 22 days of work, each step landing on its own with its gates.
