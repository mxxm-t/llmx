# `src/backends/vulkan/` - the Vulkan backend

The collective makes one timeline semaphore per source, exports it once to each peer as an opaque descriptor and has the peer import it for good, so a sum exports and imports nothing. Release and acquire barriers remain unchanged; a peer's wait is at the producer's exchange count.

The backend caches the greatest ticket confirmed by a successful Vulkan timeline wait. Waiting for or querying that ticket or an older one returns through an atomic completion value, including when another host thread waited; a timeout or Vulkan error does not advance it. Unconfirmed tickets retain the existing Vulkan wait and failure behavior.

Q1_0 uses the shared float tile and embedding families and a compile-time float row variant. `shaders/low_bits.glsl` owns its contiguous sign fields, signed-zero-preserving reconstruction and packed signed16 pairs. Four 32-value integer groups share a block's scale. One halfword supplies four packed pairs, staying inside its block; the multi-row builds read a group's 32 sign bits as two halfwords and decode each nibble as 0/1 mask pairs (`q1_group_signs`, `q1_mask_pairs`); tiles use the existing four-byte buffer padding for their masked word accesses.

Q2_0 shares uncached format decoding and signed-pair centering in `shaders/low_bits.glsl`. Its integer row and tile consumers share the 256-entry table in `shaders/low_bits_cache.glsl`, initialized before any early return. Integer rows cache unsigned code pairs; integer tiles cache signed pairs. Embedding, conversion and float tiles use only the uncached decoder. The Q2_0 integer row build uses a 64-invocation workgroup. `matmul_row.glsl` sets `LLMX_ROW_THREADS`, `matmul_row.comp` uses it in both row-index mappings, and `VulkanBackend::row_dispatch` uses the same width for workgroup counts. Keep these sites paired; other row builds retain their selected width. Qualification and performance evidence are tracked in [STATUS](../STATUS.md).

For Q1_0 and Q2_0, integer-dot profiles use block-int16 rows and eligible prompt tiles for F16 and int8 requests. Explicit F32 and unsupported profiles retain float paths; BF16 uses the existing input-rounding float path. The shared planner restores value-based work for float fallbacks. The float row rounds products before pairwise addition to preserve cancellation behavior. Integer kernels reuse twin preparation, grouped/routed dispatch and scale/range repair.

The integer row planner caps the low-bit reduction group at 32 lanes. `kLowBitsRows` selects variant 7 for one-column integer calls with at least two total output rows, including grouped projections: two rows for Q1 and four for Q2. Each projection retains its row bounds and buffer; odd tails clamp unused reads and suppress stores. The rows share activation pairs and consume their weights in turn. Q2 uses `kQ2TreeRows` when `row_decode_tree` is enabled and the runtime cluster matches the 32-lane transposed reduction. This uses the existing reduction body and shared repair flags; narrower clusters keep variant 7. The native `low-bits` check compares grouped and standalone calls and batch columns bitwise, with exact kernel witnesses and Q2 width-boundary checks. Narrow routed integer tiles are classified as tall so their row count matches the dispatch plan. [Q1](../Q1.md) and [STATUS](../STATUS.md) record qualification.

NVFP4 float tiles use `float_tile_rows_for` for ordinary and routed calls. It selects 64 rows for the small tile and 128 rows for the tall tile; NVFP4 does not use the 32-row dense fallback. Performance evidence is summarized in [STATUS](../STATUS.md).

TQ1_0 and TQ2_0 share scalar code, scale and value decoding in `tq.glsl`; `tq_packed.glsl` owns four codes packed into signed16 pairs. The packed decoder shares address and plane work across four values and centers both fields without carrying between lanes. The packed module's `tq_bytes4` helper assembles four bytes from two word accesses at even offsets; row and integer-tile callers supply `TQ_WORD` through their existing weight-buffer accessor. TQ1_0 uses byte-wrapped radix expansion across its 160/80/16-value regions; TQ2_0 uses two-bit planes, including the raw code 3 value of +2. Scalar decoding uses byte offsets; packed reads handle the alternating half-word alignment of 54/66-byte blocks without requiring full word alignment. Embedding preserves the sign of a zero product explicitly.

`tq_dot.glsl` includes the packed module only for integer matrix consumers and adapts each 32-value group to the existing signed16 pair contract, with its original block scale and codes from -1 through +2. Even 32 products at activation magnitude 32768 fit int32. The row and tile kernels reuse `lookup_dot.glsl` repair against the same reconstructed activation twin. TQ requires no dictionary buffer or lookup cache. Its weight descriptors follow the existing lookup-dot row profiles and integer-tile preferences; explicit F32/BF16 retain float paths. Grouped, routed and additive calls use the shared dispatch owners. `tq_layout.glsl` holds the paired compile selectors for matrix shaders only; generic embedding and copy consumers see no format build flags. Paired shader variants and the TQ includes are listed in `CMakeLists.txt`. Implementation and qualification progress are tracked in [STATUS](../STATUS.md); this source description does not establish a completed numerical or performance gate.

IQ2_XXS and IQ2_XS have published read-only CPU/Vulkan inference support. `iq2_small.glsl` owns their two packed layouts and parity signs. XXS has one scale nibble per 32 values and four byte dictionary indices beside a packed sign word. XS has nine-bit indices beside seven-bit sign codes and one scale nibble per 16 values. Rows read their aligned packed fields through the existing halfword view, while the other callers assemble them from bytes. Their separate dictionaries occupy 512 and 1024 words in `lookup_cache.glsl`. Embedding and integer rows read the dictionary directly. Float rows and tiles stage it in shared memory. Both layouts adapt to `iq2_dot.glsl`, sharing IQ2_S's odd-scaled int16 weights, d/8 group scale, integer accumulation bound and range repair. Explicit F32 and BF16 retain float paths. F16/int8 reuse the existing lookup profile choices. Qualification is tracked in [STATUS](../STATUS.md).

`iq2_layout.glsl` selects the packed size, type and dictionary size for the matrix shader builds. These build definitions stay out of `q.glsl`, whose constants and runtime block sizing are also used by unrelated shaders. Both IQ2 includes are explicit shader build dependencies.

IQ1_S and IQ1_M support read-only inference. `iq1_layout.glsl` owns their compile-time type and block selectors and is included only by the row, float-tile and integer-tile matrix owners. `iq1.glsl` owns their shared ternary lookup and separate field layouts; `iq1_dot.glsl` adapts both formats to the existing 16-bit lookup dot and range repair. Each format's immutable dictionary pointer and byte count live in its `WeightKernels` descriptor. The generic `lookup_grid` path lazily adopts a per-format buffer in `lookup_grids_`, shared with other lookup formats; IQ1 has no separate dictionary-buffer owner. Embedding reads the dictionary buffer directly. Float and integer row/tile variants stage it through `lookup_cache.glsl` in shared memory before early returns. IQ1_S keeps its 50-byte block stride, and IQ1_M reads its distributed half scale through `iq1_scale`. Explicit F32/BF16 keep float paths; F16/int8 requests reuse lookup-dot profile selection with signed int16 codes of magnitude at most 135 and common d/8 scale. The 32-value integer sum is bounded by 141553440 for activation magnitude 32767, within int32. CPU/Vulkan qualification is complete, with numerical, integration, timing and hosted evidence in [STATUS](../STATUS.md).

IQ3_XXS has read-only CPU/Vulkan inference support. Its `iq3_xxs.glsl` owns the unaligned block layout, four-value dictionary indices, parity signs and odd subscales. The backend uploads the 256-word dictionary once. Embedding and integer rows read it directly, while float rows and tiles reuse the shared lookup cache. `iq3_xxs_dot.glsl` adapts 32-value groups to the existing packed-dot and range-repair owner. Folding the odd subscale into signed weights leaves an exact d/4 scale and magnitudes at most 1922. Even 32 products with activation magnitude 32768 fit int32. Explicit F32 and BF16 retain float paths, while F16/int8 reuse the existing profile preferences. No model, loader or server dispatch is added. Qualification is recorded in STATUS.

IQ3_S uploads the canonical `quant::IQ3_S_GRID` once per backend. `iq3_s.glsl` owns byte-based index, scale and sign decoding through a caller-supplied dictionary accessor; generic `qdecode.glsl` has no IQ3_S branch. Matrix builds include `lookup_cache.glsl`, which copies the 512 words into shared memory and barriers before any early return; embedding reads the dictionary directly. The float row aliases unused twin binding 6, the integer row aliases unused F32 weight binding 3, and the integer tile adds dictionary binding 5 while retaining its routed grouping. `iq3_dot.glsl` and `iq4_dot.glsl` adapt their format groups to the shared `lookup_dot.glsl` range repair over the same reconstructed int16 inputs. F16 and int8 select block-int16 rows on lookup-dot profiles and eligible integer tiles; other profiles retain wider F32. Explicit F32 and BF16 retain their float paths. IQ3_S has read-only CPU/Vulkan inference support; the recorded scope and evidence are in [STATUS](../STATUS.md).

IQ2_S read-only Vulkan inference is supported. Its `iq2_s.glsl` decoder reads canonical eight-byte vectors as two words from a backend-owned dictionary buffer. Embedding and integer rows read that buffer directly; float rows and tile kernels use `lookup_cache.glsl` with 2048 words. Explicit F32 and BF16 retain the existing float row/tile variants. F16 and int8 select block-int16 rows on lookup-dot profiles and eligible integer tiles, with wider F32 elsewhere. `iq2_dot.glsl` folds the two per-16 odd subscales into signed weights up to 43 * 31 = 1333, leaving an exact d/8 group scale. The 32-value sum is bounded by 1397709152, within int32. The shared lookup contract supplies four weights as two signed 16-bit pairs; IQ3/IQ4 widen their original signed bytes through that same contract. The dot loop and range repair remain shared; repair decodes exact IQ2 weights and reconstructs the same activation twin. The packed path, independent HF/depth/split and integration qualification are recorded in STATUS, alongside the retained prefill/decode performance tradeoff. Explicit F32/BF16 behavior and numerical limits are unchanged.

`dtype_path` describes possible matrix families for the placement record. F16 names packed quantized rows and, where the device profile prefers integer dots, eligible integer tiles; the other products and routers retain F32 inputs. Each weight descriptor owns its row profile preference and kernel choices; integer tiles use the device's existing `prefer_integer_dot` preference, with F32 tiles otherwise. BF16 names rounded matrix inputs and retained F32 routers. The catalog neither changes native capabilities nor records a dispatch. MXFP4 range repair retains the same reconstructed integer inputs, so its wider accumulation remains part of the packed activation class.

Dense and routed tile dispatches and the shared row-dispatch owner record their actual activation forms. The row witness uses the selected kernel's twin, not merely the requested dtype. The BF16 float tile records BF16 after rounding its inputs; the ordinary float tile records F32. The shared `MatrixPaths` evidence is retained by each model stage and consumed through `Model::take_matrix_paths`, without enabling timestamps or shader diagnostics.

The matrix-call dtype is forwarded through dense, grouped, routed, additive and recursive projection dispatch. `native_dtypes` prefers F16, then F32; the F16 policy uses the packed, capability-gated native F16-input or wider F32 families described here. An explicit F32 request uses the shared row shader with F32 inputs for narrow batches and the float tile for wide batches, bypassing quantized activation twins. A BF16 request takes the float tile's `LLMX_BF16` build, rounding each input once as it enters shared memory with ties to even and NaNs preserved. Weights are unchanged; ordinary products accumulate in F32, while MXFP4 retains its double range repair and split partials; no conversion buffer or extra dispatch is needed. Dense and routed calls choose that build through `float_tile_kernel`, with the existing tile heights and optional float preservation. `emulates_dtype` reports BF16 only when the device preserves F32 denormals, signed zero, infinities and NaNs; placement otherwise selects and reports F32 fallback for that device. BF16 emulation does not add an auto preference.

Q2_K uses `q2_k_code` and `q2_k_at` for its sixteen affine groups, with explicit zero-sign preservation in reconstruction. On profiles that prefer integer dots, its descriptor selects `matmul_row_q2_dot` and eligible prompt products use `matmul_tile_q2`. F16 and int8 requests use the existing int16 activation twin, summing each 16-value half independently and subtracting its minimum times that half's activation sum. Each column's sums are reused across the tile thread's weight rows. Other profiles retain F32; explicit F32/BF16 retain their existing paths. The native test checks independent products, range boundaries, dispatch crossovers and row-class identity; remaining qualification is recorded in STATUS. No model, loader or server-specific dispatch is added.

Q2_K/Q3_K float rows use dedicated compile-time variants of `matmul_row.comp`, selected by their existing weight descriptors. Their 256-value blocks use a whole subgroup; the block's iterations are unrolled to expose repeated metadata loads to the compiler. The row mapping uses that fixed subgroup geometry, and the XOR butterfly is unrolled in its original order. The shared decoder, lane mapping, reconstruction, FMA order and subgroup reduction remain the generic float row's. The descriptor's float-row member also determines original-input binding and F32 execution reporting. Performance and identity qualification of these changes is tracked in STATUS.

Q3_K uses `q3_k_code` and `q3_k_at` for its signed three-bit codes and per-group scales. Integer-dot profiles select `matmul_row_q3_dot` and eligible `matmul_tile_q3` products, with two independently scaled 16-value sums from the existing int16 activation twin. Other profiles retain F32; explicit F32/BF16 retain their existing paths. The shared decoder handles the 110-byte blocks without assuming four-byte alignment. No writer or model-specific dispatch is added.

Q2_K and Q3_K row and tile kernels share packed codes, scaled half-sums and range repair in `shaders/k23_dot.glsl`. `k23_word` reads four codes at a logical index divisible by four, so they share one code plane. `k23_bytes` always reads two adjacent aligned words and masks the second word's contribution when the code group is aligned. This avoids an alignment branch for Q3_K's alternating word/half-word blocks. The loads may include bytes from the preceding block or the following scales but remain inside the tensor for every current caller. Q2_K masks its two-bit planes directly. Q3_K combines the low two bits with byte-local high-mask reconstruction to produce the same signed codes in -4..3, without changing dot or F32 accumulation order. Rows use eight lanes per 256-value storage block through the existing row planner. Extreme activation scales or nonfinite sums trigger ordered F32 recomputation from exact decoded weights and the same reconstructed int16 inputs; row repair follows the subgroup reduction. This retains F32 range limits, including possible overflow during cancellation. Independent native checks cover the reconstructed inputs, cancellation, activation-scale repair boundaries and actual dispatches. HF and performance qualification is complete; landing evidence is recorded in STATUS.

IQ4_XS reuses the IQ4 lookup and arithmetic owners. Its 256-value storage block contains eight 32-value lookup groups with signed six-bit subscales; `iq4_group` resolves each group for the shared float, row and tile readers. Separate `LLMX_IQ4_XS` builds select its layout without a per-value format branch in the integer dot. The native `iq4-nl-vulkan` test covers both formats; CPU, Radeon VII and MI50 operators and local policy, split, released-file and depth checks are qualified. The exact split-MoE F32 fixture exception is limited to its approved identity and all-F32 witnesses; other limits remain unchanged. IQ4_XS is published read-only on CPU and Vulkan. Matched timing is recorded in STATUS and does not establish performance on other devices or workloads.

IQ4_NL uses `iq4_nl_at` in `shaders/qdecode.glsl` for its signed lookup and binary16 scale, keeping signed zero explicitly. Its shared codebook helper selects one of four packed words and extracts a signed byte, preserving all 16 values without a dynamically indexed constant array. The embedding and float tile use that decoder. The weight descriptor selects `LLMX_IQ4` builds of the row family under `lookup_integer_dot` and signed-byte Q8 tiles under the existing `prefer_integer_dot` tile policy: signed lookup bytes are widened through `dot16.glsl` and dotted with the block-int16 activation twin. One block sums at most 32 * 127 * 32767 = 133165088 in magnitude, within int32; conversion and scaling accumulate in F32. F16 and int8 use these 16-bit row and tile paths, with a `block-int16` witness; int8 has no narrower IQ4 build. F32 retains original inputs, BF16 its input-rounding tile, and other row or tile profiles use wider F32. Radeon VII retains faster F32 tiles after the integer-tile screen. The row kernel decodes a group through a 256-entry shared table of two codes' values as one 16-bit pair word (`iq4_pairs` in `shaders/iq4_pairs.glsl`, filled before any early return), its 16 code bytes loaded as four words and a halfword (`lookup_pairs8`), so a group's eight pair words take 16 table reads; the words are those `lookup_pairs` gives, which the tile keeps. Unsafe combined scales and nonfinite row sums or tile partials trigger ordered F32 recomputation from exact weights and the same reconstructed int16 inputs, shared in `shaders/lookup_dot.glsl` through the IQ4 format adapter. Split parts retain their F32 reduction. The tile specializes lookup staging and range checks; its widened signed-byte storage, dot loop, heights, grouping and split dispatch remain the Q8 family's. At lookup checkpoint `0f1a08a52`, before XS integration, the shader-module audit found 11 of 175 generated SPIR-V initializer modules changed and 164 byte-identical: the dedicated `matmul_vec_q8*.inc`, `matmul_row_q8w*.inc` and `matmul_tile_q8*.inc` Q8 modules are unchanged, while shared embedding, float and IQ4 modules include the new lookup and changed. This retains F32 range limits: cancellation with overflowing individual F32 terms is not rescued by double arithmetic. The native `iq4-nl-vulkan` checks independent storage, activation/product and cancellation oracles, actual row/grouped/head/small/short/tall tile witnesses, split and tail cases, and shared row-class identity. IQ4_NL row and tile functional checks pass on MI50 and Radeon VII. Full-model MI50 timings include IQ4_NL prefill and decode, but no isolated MI50 tile benchmark; remaining speed followups are recorded in STATUS.

MXFP4 uses exact packed-weight decoding in the embedding and float tile. Separate shader builds keep other quantized types on their existing modules. The type requires F64 arithmetic, F32 denormal and signed-zero/infinity/NaN preservation, and F64 signed-zero/infinity/NaN preservation before adoption; other types keep their existing device requirements. Unsafe products are recomputed from decoded weights in double, and split partials stay double through reduction. BF16 rounds inputs through the same `matrix_input` function in the tile and recomputation. F32 short calls use the dedicated packed-weight row build. F16 calls use block-int16 rows; on integer-tile profiles, dense prompts take `matmul_tile_mxfp4_dot`, the integer tile whose load of a block turns each word's eight codes straight into 16-bit pairs (`mxfp4_pairs`) and its scale byte into an exact F32 scale, so no pass writes a copy of the weights. A call's matrices take it in order while their blocks, at 36 bytes each, stay within `kMxTileBytes` (256 MiB); those beyond it and routed prompts take the F32 tile. The bound holds no memory: it is the size of the weight copy the tile once read, kept as a rule of choice because lifting it changes the arithmetic of those matrices (issue 3452). A routed call whose entries average 16 or fewer an expert takes the tile's narrow build (`matmul_tile_mxfp4_narrow`, in bf16 `matmul_tile_mxfp4_narrow_bf16`, `LLMX_TILE_NARROW`, its `main` in `matmul_tile_narrow.glsl`) over runs of `kNarrowCols` entries: a workgroup holds `kNarrowFloatRows` rows, a thread one row and every column of the run, decoding its row's block once a 32-value stage and reading the stage's inputs from shared memory four columns at a time, so a run of few entries costs only its own products and no thread decodes a value another also decodes. Each output keeps the 64-column build's ascending fma over the same values. In every MXFP4 float tile, the BF16 one too, an output is flagged when its own row holds a scale byte outside 65 to 188 or its own column a nonzero input that can leave the normal floats beside the least or greatest of that row's scales. One that can overflow is summed in double; one whose products can only fall below the normal floats keeps its F32 sum where that is 2^-80 or more in magnitude, since a step can lose at most its product and a running sum, each below 2^-126, so 2^16 steps lose under 2^-109, 2^-29 of it, and is summed in double below that. The rule judges the sum a tile holds, so a dense product split over its inputs is judged part by part, and a flagged output follows the split as every other output does. Weights of dead neurons give such inputs: squared by the activation they lie near 2^-120, and one of them asked the double sum of every output of its entry. A block whose codes are all zero adds exactly nothing, so its scale byte, which writers set to 0, asks for no double sum in a tile, a row kernel (where the block's integer sum is zero) or the integer tile (which reads the staged codes of a block only where its scale lies outside the safe range, and takes scale 0 where they are all zero); the tile's other rows do not count, so its bits follow neither the tile's height nor the build, which the layer's list of slots and the call's entries choose. Both builds decode codes through the doubled E2M1 table times the block's power-of-two scale, exact for every scale byte the float sum takes, read the next stage's words and inputs while the current stage computes, and gather during the stages the least and greatest of each thread's row's scales and its inputs' least and greatest exponent (the 64-column build keeps the row's scales outside 65 to 188 apart, as a flag of their kinds, since a thread there sees a part of a block's codes), merged once after the last stage into a record of each row and of each column, so the scales are not read in a pass of their own before the stages. Both row and tile range repair read exact weights and the same reconstructed int16 inputs as their normal paths; integer split partials remain double through reduction. MXFP4 row dot selection has its own measured profile preference.

F16/BF16 weights keep their 16-bit storage through adoption. Their separate builds of the existing embedding, row and float tile shaders use the conversion helpers in `shaders/f16.glsl`; no new model or loader representation is needed. F16 row vector loads widen pairs with branchless bit selection. Subnormal magnitudes use an exact F32 subtraction with normal F32 intermediates; zero signs and nonfinite encodings use integer selection. Embedding, scalar rows and tile widening retain the scalar integer helper. Host-ID and device-ID embedding share these conversions, and an invalid device ID writes a zero row before reading any weight. The float row kernels share F32's loads-in-fours, accumulation order, row layout and dispatch thresholds. Their plain row modules inherit F32's float controls; tiles use the existing optional preservation modules. Exact storage widening does not add a stronger guarantee for subnormal products than the corresponding F32 path. Explicit BF16 activation requests use the same tile input-rounding owner as F32 weights. Dense, grouped, routed, residual and output-head products select these modules through the weight descriptor. Half rows remain compact; power-of-two padding is a separate measured decision.

The `Backend` of `backend.hpp` over a Vulkan 1.2 compute queue, in one
translation unit (`vulkan_backend.cpp`, built only with
`LLMX_HAS_BACKEND_VULKAN=ON`) and the GLSL kernels under `shaders/`, which
`glslc` compiles at build time into arrays the kernel table includes. The loader is
opened at run time, so a build carries no link dependency; the design,
kernel notes and measurements are `docs/VULKAN.md`.

The unit holds the `VulkanBackend` class: every declaration with its comment, the data members and nested types, the constructor and destructor, the one-line members, the ops it implements (`implements`), two static helpers (`kernel_variant_name`, `state_table`) and the rows of the kernel plan, and it includes a header per concern.
Its construction opens the device (`Device::open`) with the plan a test forces, the class's private `forced_queue_plan` that only the tests' `VulkanLifetimeTest` reaches (docs/VULKAN.md, Queue plan), then makes its own command pools, rings and timelines; under matched barriers `barrier` only marks one owed and `settle` records it before the next command, `settle_all` before a command buffer ends and before an ownership barrier.
The first five come before the class; the others define members the class declares, and the unit includes them after it.

- `vulkan_device.hpp`: the loader, the entry points fetched through it, `Device`, and what the kernels need of a device (`missing_device_need`, `attention_head_fits`, `float_control_support`) and what the fused routed step needs beyond that (`missing_counter_need`).
  `Device` declares `open`, which loads the instance, picks the physical device, reads its properties, features and extensions, chooses its queue plan and creates the device and its queues.
- `vulkan_kernels.hpp`: the kernel table (`LLMX_VULKAN_KERNELS`) and the embedded modules, the arrays `kSpv` and each module's name in camel case that `cmake/vulkan_shaders.cmake` generates from its list `LLMX_VK_MODULES` into `vulkan_modules.inc`, each weight format's kernels (`weight_kernels`), the numbers the shaders fix, from `shaders/shapes.glsl`, which the shaders and this header both include, the row and Q8_0 decode builds, the bindings and the write sets (`kernel_writes`). Each module declares its required float controls here; `kernel_module` verifies device properties and existing modes, then supplies missing widths and capabilities before creation. `glslc` can retain only one width for a repeated execution-mode id, so GLSL declares a consistent subset. Complete embedded modules are passed through directly; only modules needing added controls get a patched word copy. `lanes_module` tables the prompt tile's modules from `attention_tile_lanes.comp`, which the packed build always is, and `run_tests_module` those of `attention_tile.comp` with `LLMX_RUN_TESTS`; `tile_module` picks from them by the profile (`attention_tile_lanes`, `attention_tile_row_tests`), and `kernel_module` passes the pick in place of the kernel's own words.
- `vulkan_queue.hpp`: the queue plan (docs/VULKAN.md, Queue plan): its types and rule (`QueuePlan`, `QueueCell`, `kQueueMargin`, `queue_candidates`, `choose_queue_plan`), `submit_signal`, the queue's call for one command buffer that signals one timeline value, which the probe, a held queue and a group's receivers use, its probe (`QueueProbe`), the process's table of probed plans (`queue_plans`) and `plan_queue`, which `Device::open` calls once its device create info is whole, then the definition of `Device::open` itself.
  `Device::open` is defined here, out of the class, rather than in `vulkan_device.hpp`: it calls `kernel_storage_buffers` and `plan_queue`, which read the kernel table, and `vulkan_kernels.hpp` includes `vulkan_device.hpp`, so the body compiles only after both; `vulkan_device.hpp` declares `QueuePlan` alone ahead of it, and no function signature is written twice.
- `vulkan_buffer.hpp`: `VulkanBuffer`, the padded F32 rule (`pads_f32`), one buffer or run of host words of a dispatch (`Binding`), the parts of a width whose kernel takes its first workgroup (`each_part`), a table's storage views (`table_views`) and `VulkanKVStorage`.
- `vulkan_submitter.hpp`: `VulkanSubmitter`, the thread that makes a tensor group's queue calls in the order recorded.
- `vulkan_commands.hpp`: the open command buffer (`open`) and the barriers owed between its commands (`barrier`, `full_barrier`, `compute_barrier`, `settle`, `settle_all`).
- `vulkan_memory.hpp`: allocation and adoption, reads, writes and copies through staging, stream-ordered scratch (`grow`), padded F32 copies, the argument arena (`place_words`), into which each dispatch copies the host words of its bindings (`args`, a `Binding`) in the slot recording it, so nothing can submit between the words and the launch that reads them, on the device's storage offset alignment and on 16 bytes at least, lookup grids (`lookup_grid`), and `WeightView` scale validation and descriptor binding (including the unit-scale fallback).
- `vulkan_dispatch.hpp`: storage bindings (`bind`), pipelines made on first use (`kernel`), which reads the module's push constant bytes from its SPIR-V (`spirv_push_bytes` in `vulkan_kernels.hpp`), and one recorded `dispatch`, which refuses a push block of any other size (`check_push`), so a host layout that drifts from its shader fails at its first launch. A launch with a buffer off the device's `minStorageBufferOffsetAlignment` takes the kernel's shifted pipeline, which a device coarser than a float makes beside the kernel's own, and `bind_kernel`, the one place that binds a kernel's buffers, gives it each buffer from the alignment below and the floats in between (`docs/VULKAN.md`, Storage offset alignment).
  `launch` is the one place that holds a dispatch to the device's `maxComputeWorkGroupCount`, and the one that takes the shifted pipeline for a buffer off the alignment, for `dispatch` and for the receivers of another queue.
  Counts that fit are one `vkCmdDispatch`; larger ones are recorded in pieces with no barrier between them, since they are the workgroups of one dispatch.
  Four callers cut a wide dispatch by the first workgroup in their push constants, through `each_part`, before `launch` sees it: the attention tile (`wide_attention`), the index's pooling (`pool_view`) and its scores by tile (`score_rows`), and the routed matrix tile's half copy (`routed_call`).
  They keep the push constant because a part then needs no pipeline of its own, which `launch` would build in the middle of a pass.
  A later piece runs a pipeline of its own whose module (`based_module` in `vulkan_kernels.hpp`) adds the piece's first workgroup to every load of `gl_WorkGroupID` and `gl_GlobalInvocationID`; `vkCmdDispatchBase` would not do, as its base plus its count stays under the same limit.
  These pipelines are kept in `beside_`, by kernel, variant, first workgroup and whether they are shifted too, and are made on first use, so the first pass long enough to be cut also waits for their compiling.
  A shader that reads `gl_NumWorkGroups` along a dimension cannot be cut along it and is refused there; its callers stay within the device's count, by striding (`striding_groups`, index scores by row, the grouped norm's slices) or by folding (sparse attention, the MXFP4 copy), and `vulkan-dispatch-modules` holds the list of these kernels.
  A kernel whose count follows from its data takes the whole's count from its push constants instead, as the wide float tile does for its fold slots, so it can be cut.
- `vulkan_submissions.hpp`: a submission prepared, its queue call made here or handed to the group's thread, and its ticket (`submit`, `prepare`, `queued`, `flush`, `submit_through`, `submit_alone`), the hold between two submissions (`hold_between_submissions`, `hold_queue`, `hold_let_go`, `hold_release`), the waits for a ticket (`wait_timeline`, `wait_for`, `sync`, `done`) and what a failed queue call gives up and raises (`give_up`, `made`, `lost`, `raise`).
- `vulkan_copies.hpp`: copies on a queue of their own beside the passes (`copy_beside`), from their recording to the wait for them.
- `vulkan_records.hpp`: what the backend tells of its kernels: their statistics, layouts and times, the paths and launches taken, the kernel plan's live rows (`plan_rows`) and a rule's row (`rule_row`).
- `vulkan_placed.hpp`: `place_module`, which rewrites a kernel's SPIR-V for such a launch: it adds the push constant words, reads each buffer's floats once at the start of `main`, or where it is used for an array of buffers, adds them to every index, takes them off every length, and reads and writes vectors by their components. `PlacedBindings` says which bindings it shifts and where each buffer's bits lie, and `place_buffers` moves a launch's buffers to match, an exact range keeping its end. An access of a form it does not know, a pointer handed to the matrix cores and a second function are refused; `vulkan-float-controls` runs it over every module.
- `vulkan_twins.hpp`: the activation twins (`twin`, `take_twin`, `keep_twin`) and what a write drops (`forget_written`).
- A call of more than three projections (`matmul_group_impl`) gives each integer tile projection its own call's split, so a row keeps the bits of its own matmul, and projections of one split share a dispatch while the parts they keep together fit the buffer `reserve_scratch` made; past that the last ones take a dispatch of their own, with the same bits, so no pass grows the buffer (`shared_parts_checks`, docs/TESTS.md).
- While unordered (`Backend::unordered`) barriers are left out, but `order_step`, called by `dispatch` and `copy`, still puts one before a step that follows another of its op call (`OpSteps`, held by the matmuls, the routed products, attention and the routed step) and before a step that uses scratch written, or writes scratch used, since the last barrier (`is_scratch`: twins, partial sums, groupings, split states); a caller's own buffers across calls are its promise. A single-dispatch op that touches no scratch, such as the rerun's conv and delta rule, takes none, and `vulkan-lifetime --queue` holds both (docs/TESTS.md).
- `vulkan_matmul.hpp`: the products: the row build or tile a call takes (`row_plan`, whose rule for a row reading F32 activations is `row_reads_float`, `column_builds`), column chunks, row and tile dispatch, and routed expert calls using each operand's scale binding.
- `vulkan_moe.hpp`: the fused routed step (`moe_step`, `moe_build`), below.
- `vulkan_attention.hpp`: the KV cache and attention: storage, view tables, the KV write, attention, sparse attention and index selection.
  It also holds the relative attention with its sink (`attention_rel_sink`) and the norm that rotates part of each head (`norm_rope_partial`).
- `vulkan_row_ops.hpp`: the ops on rows of activations: sums, gates, activations, norms and mixes.
- `vulkan_streams.hpp`: the residual streams and the hyper-connections (`mix_streams`, `inject_streams`, `hc_coeffs`, `hc_collapse_norm`, `hc_expand`).
- `vulkan_formats.hpp`: the packed model formats, a row rounded in place (`model_format_qdq`) and a row packed (`model_format_pack`).
- `vulkan_index.hpp`: rows by index: embeddings, gathered and selected rows, a pooled group's rows (`compress_pool`), top picks, argmax and a drafter's candidates, and the rows of a code message: scaled to one size each (`unit_rows`) and gated by rows an index names (`sigmoid_gate_rows`).
- `vulkan_recurrent.hpp`: the recurrent layers: the convolutions over kept rows, the gated delta rule and the state table both read.
- `vulkan_collective.hpp`: a tensor group's `VulkanCollective` and each member's part in it (`sum_rows`, `external_ownership`, `tagged_push`, `record_receiver`).
  Its tagged route takes sums in place and into a residual of at most `tagged_crossover(members)` floats, 8192 at widths 2 to 4: each member records `flag_push` mode 16 | 8 at lag 1 and a lag-0 gate on its own stream, the sum joins the open batch, the collective is listed on the group's `VulkanSubmitter` (`open_batches`), and the next submission of any member (`flush`, `exchange`, `wait`, the destructor) closes every listed batch together (`VulkanCollective::close_open`), since collectives sharing a member share its stream: each member of any of them is prepared once, its commands submitted and then each member's persistent receivers (`flag_recv` keep 8, one dispatch a run of one n) on the device's receive queue, the other compute family among `queue_candidates`. What a close keeps is made before the batches leave the list, so host memory refused for it leaves them to the next close, or given up where the caller cannot throw (`close_or_drop`). A receive queue takes the open collectives' receivers one collective after another, so a sum of a collective that an open collective sharing a member follows in `open_batches` closes the batch first. No semaphore joins the queues; every buffer of a device with a receive queue is concurrent over both families (`Device::share`). A sum into a residual is summed in place by the receivers, and after the gate each member adds its partial rows to the residual with `sum_rows` of one source, which adds as the fenced route does (t = p0 + p1 + ..., then residual += t), so both routes give the same bits. An abort read in the receivers' copied control words, by `wait` or by `gave_up`, turns the route off, and every later sum goes by fences.
  A member without a receive queue (on the dma-buf route), a device clock, uncached memory or timestamps keeps the group on the fences from the start, and one note names it and what it lacks.
  `tagged_push` places its own three barriers, ordered or unordered, with `bare_` keeping its two dispatches from settling or recording any. Its weak barriers are RADV behaviour, not the Vulkan memory model, which gives a coherent binding no effect on barriers and makes writes visible only by a memory dependency, so they apply where `Device::radv` is set and every other driver takes `barrier()` before the sender and between sender and gate, each settled where it is placed: under matched barriers `barrier()` only owes one, and the bare gate would settle nothing. On RADV both passes read only through coherent bindings, which load from L2, so after rows written by compute dispatches only (`since_` is compute alone) the sender follows them by an execution-only barrier, and what `barrier()` owes waits until after the gate; after a copy, whose data need not be in L2, it takes the full barrier, and under full barriers the writer's own barrier already stands. Between the sender and the gate a write-back barrier (`compute_barrier` with shader writes to no access) is the one the gate needs: the sender's stores into the peers' imported inboxes stay in its L2 until a write-back, so with an execution-only or invalidating barrier there the gate spun at the cap. After the gate `barrier()` records the full barrier, or owes it, since what follows reads the rows the receiver wrote. On four MI50s the write-back barrier saved 0.5 to 1.0 us a sum in the probe (docs/STATUS-2026-11.md, Vulkan tagged sums' barriers).
  With a host exchange (`Device::exchange_host`, on Windows) the route takes sums in place and sums into a residual of at most `kHostTagged` floats (8192) and uses no receive queue (`inline_`): each member's tagged rows and control words (`tags_`, `ctl_`) are uncached host-visible memory of its own device, each sender writes its peers' rows through its import of their mapping (`tagged_in_`), and `tagged_push` records the member's `flag_recv` keep 8 in its own stream after the push and its barrier, which polls the member's own rows for the epoch and adds the sum in member order, into `residual` as `sum_rows` adds it where the sum has one.
  The spin bound there is half a second of the device clock, a second elsewhere, and a timeout's abort is read from the member's own control word at the wait; larger sums and the lanes of a cut pass go by fences.
  `abort_tagged`, which the test hook `vulkan_abort_tagged` reaches, stores that abort while no batch is open, and `report()` gives the counts of tagged and fenced sums, with `, no gate` where the receivers do not run in the members' streams.
  `gave_up` is true from the first aborted batch on, and no sum throws it: for each member it finds the newest batch whose ticket a wait or a poll has found done (`closed_`, `VulkanBackend::settled`), waits for that batch's receivers, whose report lands after the ticket, and reads the abort word (`abort_word`), so it never waits for a later batch.
  It polls the driver for no ticket, and a batch read whole is not read again (`whole_`), since a pass's first row and each scheduler round ask.


- `weight_kernels(type)` is the private descriptor of each implemented storage type: host-ID and device-ID embedding modules, row layout and modules, ordinary and BF16 float tiles, integer tiles, row profile preferences, and its dense and routed crossover families. An absent type has no descriptor. `supports_type(type)` reads this owner, with MXFP4 additionally requiring optional double arithmetic and float preservation;
  the model's pre-adoption check and the backend's matrix checks use this
  same query, so they cannot disagree about a weight type.
  `implements` is an allow-list, as the GPU core's is, so an op it does not name, a new one included, is refused: it supports the qwen35 layer ops, the vision encoder's six (`docs/VISION.md`, section 3) DeepSeek-V4.1's ten and three modes and `Op::raw_index_scores` and the Inkling-2 ops below but refuses `Op::mixed_experts`, and the DSpine block's `unit_rows`, `sigmoid_gate_rows` and `matmul_at_ids` on a device without `shaderFloat64`, which their double sums need; an `attention` call whose views are not all causal or all non-causal, and a non-causal one without a window over a cache that is not f32, are refused by name. A grouped gate/up pair with differing storage types is therefore refused at model load; an otherwise eligible streamed layer stays on its capable host. Its separate down projection may use another type.

- `LLMX_VULKAN_KERNELS` is the single ordered list of kernel IDs, diagnostic names and source bindings, including optional preservation modules. It generates `KernelId`, `kKernelNames` and `kKernels`; cache variants depend on the adjacent IDs it preserves. The source dead-code check reads this list and holds its reachability with planted missing-module, orphan-ID and missing-name faults.
  `backend-vulkan` checks dense and routed dispatches through the existing timestamp diagnostics, with expected kernel names independent of the descriptor, at each crossover's two sides under F16, F32 and BF16. It also pins unsupported-type refusal text; the existing numerical and row-class checks remain separate. A device without timestamps reports that dispatch-name coverage is unavailable.

- `make_vulkan_backend(index, diagnostics)`, `vulkan_device_name`: open
  the loader, pick the device, require what the kernels need (Vulkan 1.2,
  a compute queue, subgroups of 32 lanes or more whose size divides 256,
  subgroup arithmetic and shuffles, 8- and 16-bit integers, 8- and 16-bit storage buffer access, timeline semaphores, dynamically
  indexed storage buffer arrays, push descriptors); anything missing throws `VulkanUnavailable`, which
  the test skips on and the CLI reports, as does a loader with no driver
  behind it.
  `missing_device_need` holds the features and subgroup properties of that list in one place, with the storage buffers a stage binds against the most a kernel binds (`kernel_storage_buffers` over the kernel table, the sum kernel's 18 among them), and names the first one missing.
  `attention_head_fits` takes a head 128 or 256 wide, which the tiled and vector kernels read on any subgroup the device check accepts, and a head of another width up to four elements per subgroup lane and 256 in all (`attention_row_width`), which the per-row kernel reads; `kv_alloc` and `attention` check it, so a 32-lane device refuses a head of another width above 128. The device's `DeviceCaps` choose its `DeviceProfile`
  (`backends/device_profile.hpp`), which `vulkan_device_profile` returns so
  the test predicts the kernel the backend picks.
  `vulkan_prefer_integer_dot` has a test's backend take the integer-dot kernels where the device has the integer dot and its profile does not prefer it, so the test reaches the Q8_0 decode kernel's builds on such a device too.
  `vulkan_plain_prompt_tile` has a test's backend run `attention_tile.comp` where its profile runs the lanes tile, so the test reads the scratch of that shader's builds under the same driver.
  `vulkan_row_reads_float` gives the row plan's rule for whether a type's row reads F32 activations or their rounded twin, so `backend-vulkan` feeds its reference what that row reads (a TQ or lookup row reads floats on a profile without `lookup_integer_dot`).
  `vulkan_may_flush_float32` says a device lacks guaranteed 32-bit denormal preservation, where the range checks accept a zero in place of an exact result below the smallest normal float (docs/TESTS.md).
- `kernel_statistics` (`Backend::kernel_statistics`) returns the driver's
  per-kernel registers, shared memory and scratch when the device serves them,
  which the test prints after its checks. With `diagnostics` the backend also captures
  the driver's disassembly of each kernel, which
  `vulkan_kernel_representations` returns and `backend-vulkan --isa DIR`
  writes one file per kernel, then holds each row kernel build to its
  one-column build's counts of float multiplies and adds, each Q8_0
  decode build to the counts its shape and forms give, and a kernel's
  two-row builds to whole copies of one row and column's products apart,
  and of one row's weight operations where their rows differ and no row repair is declared,
  as the first line of each build's representation states its shape (docs/TESTS.md). On a queue that
  timestamps it the backend also times the
  dispatches: `kernel_times` (`Backend::kernel_times`) returns device milliseconds per kernel
  since the last reading, waiting for the queue, and how many dispatches that reading covered, every
  one since the reading before, in as many query pools as the interval needs
  (`bench --profile`, `serve --timing`).
  Its buffer copies and its writes' copies out of staging are timed beside the kernels, as `copy` and `write`, and the reading's gaps give the device time between each timed op's end and the next one's start, which `bench --profile` sums into the device's idle time.
  `matmul_logits` is `matmul`; on a backend that times its dispatches it names that call's apart, under the kernel's name with ` head` after it, so a profile shows the output head's read on its own, and without timestamps it calls `matmul` and keeps nothing.
  `wait(t)` of a returned ticket may come from another thread while the
  owning one records: the last ticket and the confirmed-completion ticket are
  atomic, and the wait times it adds are under a lock.
  `done(t)` returns through the completion cache for a confirmed ticket and otherwise reads the timeline semaphore with a wait of no time, so it never blocks, and `VulkanCollective::wait(back)` waits each member's ticket of the last sum or of the one before it, which the collective keeps as it submits them.
  Such a backend also times where it holds its caller (`host_times`): its
  ticket waits, its wait for a free ring slot in `open`, its wait for a
  half of staging in `upload`, and its writes apart from those waits;
  and `device_ms` sums the kernel times since the last reading, which
  `serve --timing` reads each stage's device time from. All of these are
  read-only reporting: nothing in the runtime path depends on them, and a
  backend not opened for diagnostics times nothing.
  `busy_ms` is the exception and runs on every backend whose queue keeps timestamps (`stamp_mask`, the queue's valid timestamp bits): `open` resets its ticket's pair in a 512-query pool (`kBusy`, 256 tickets) and writes the start after the work queued before and the submission's semaphore waits, `prepare` writes the end, and `busy_ms` reads the pairs without waiting, -1 for one not yet written; hold submissions take no ticket and are never counted.
- Buffers are `VulkanBuffer`, device-local or host-visible, sized in whole
  32-bit words. Its ordinary allocation constructor throws `AllocationError` on OOM, a `AllocationRefused` (a `std::bad_alloc`, on the device where a device-local type ran out)
  with the device, Vulkan result, allocation bytes and memory type in a fixed
  message buffer, so reporting it requires no further allocation and existing
  retry catches still work. Before it throws, an out-of-memory result notes the heap's ceiling (`Device::note_full`, `memory_available` below), and the error's text ends with the heap's bytes in use and the budget the driver states at that moment, where the device reports one.
  `sync` drops the buffers every retired ring slot kept for its work, rather than when the slot is next opened, so a model given up after a failed build frees its memory before the device is read again. Every op is
  recorded into a ring of 16 command buffers and submitted in chunks of 64
  dispatches, the first after 8 where no submitted dispatch is still running,
  so the device starts a pass while the host records the rest,
  and a host recording several stages ahead onto a busy device waits for a
  free slot only once 16 submissions are in flight.
  A backend asked to hold between submissions (a device of a placement over
  several), while any request to hold remains, follows each `submit()` with a
  submission of the hold kernel (`shaders/hold.comp`), one invocation that
  spins until the release counter reaches its sequence or 100 ms of the
  device's clock have passed, so the card stays busy, and its clock up,
  while another device runs its stage, an idle card still idles, and a
  process killed mid-hold leaves a job that ends by itself rather than one
  the driver resets every ring for at its job timeout. The release counter
  is one word of host memory, of a type the device reads past its caches
  where it offers one (VK_AMD_device_coherent_memory's device-uncached host
  memory, `Device::uncached_memory`); the next submission's `prepare` writes
  the last hold's sequence there before it submits, and the hold, reading it
  with a volatile load or an atomic, ends within a fraction of a millisecond;
  where the device offers no such type, host memory the CPU does not cache
  serves. Each read misses the host's write on some
  driver (`shaders/hold.comp`), so setup probes the load first and the
  atomic where the load misses (`hold_seen`), and the device keeps the read
  that saw its release (`hold_.load`). The hold given
  back is followed by a submission, at whose start the release is seen at
  once, where the atomic alone took up to 3 ms on an MI50. The
  backend's own flushes (a chunk, an upload, a read, `sync`) release a pending
  hold and add none, and neither does a tensor group's sum, whose
  submission the member's next work follows at once: a group's member is
  held once a stage, after the stage's own `submit()`. A device whose
  shaders read no device clock (`Device::device_clock`, VK_KHR_shader_clock's
  `shaderDeviceClock`) keeps no hold and says so, and so does one whose
  holds, released while spinning with no submission after them, do not each
  end by the release (`hold_seen`, checked once at setup). The queue's
  earlier work is waited for and the release comes 10 ms after the hold's
  submission; a hold its bound ends writes its sequence to the word after
  the counter and refuses at once, and a hold its release ends writes to the
  next word the ticks it had spun before its last read. A hold that had spun
  less than a millisecond saw a release made before it started, which proves
  nothing, and is tried again with twice the lead, up to 50 ms; three that
  had spun longer must each have seen the release, or the device keeps no
  hold. A hold its bound ends says nothing of the device either where the host
  released it more than 75 ms after queueing it, as a thread that lost its CPU
  does, and is tried again too. No hold starts later than 2 s into the probe
  (`kHoldProbeMs`); a probe that ends so found nothing out, and the device
  keeps no hold and no expert cache for the backend's life, with a line that
  says so (`cache_undecided`); a busy machine is one cause, a driver that
  starts every hold after its release another. A server started at boot on a
  busy machine so keeps its experts on the CPU until it is started again. The hold reads the counter once
  more after its bound, since its wave may have left the hardware between its
  last read and its look at the clock. On the AMD Windows driver a spinning hold often ran
  to its bound although released, and a single hold passed when it started
  after its release, so a placement over two R9700 cards kept holds by
  chance and decoded 8B Q8_0 at 11-14 tokens/s rather than 67 (docs/STATUS.md,
  Hold probe trials). Three holds still passed there by chance in about one
  probe of twelve, so `hold_queue` also reads the bound word before each
  hold: a hold that ran to its bound although its release came within 10 ms
  of its queueing (`hold_released` remembers the last 16 such holds) missed
  a release a working device sees within a few milliseconds: a device on the
  load turns to the atomic, the holds already queued with the load not
  counting against it (at most the 4 slots' holds are in flight, so those
  within 4 of the last load hold are passed over), and one on the atomic
  keeps no more holds; each says so once. A probe that throws leaves the
  device refusing holds. A wrong pass then costs one bounded wait on the
  atomic and up to two on the load; a hold its bound ends while the host is idle was released late and
  counts for nothing. The 100 ms are counted in
  the clock's ticks at the timestamp period, the drivers feeding both from
  one reference clock. The hold's command buffers, timeline, release counter
  and kernel are made at the first request; a failure part way destroys what
  it made, so a later request starts again.
  Small per-call inputs go through a host-visible arena per ring slot,
  written by the dispatch that reads them as it is recorded; a
  scratch outgrown mid-pass retires with the slot rather than being freed
  while recorded commands still name it. Buffer construction cleans up handles
  on failed memory selection, allocation, binding or mapping. Arena overflow
  retains the old buffer before replacing it and leaves its offset reset if
  the replacement allocation fails.
  Padded-cache invalidation reserves retirement capacity before moving entries,
  preserving the cache if allocation fails. Kernel construction owns only
  successful outputs and cleans partial resources before retry; its cached
  entry is published after completion. Diagnostic query pools are destroyed
  after device idle. The [backend audit](../benchmarks/backend-audit-20260925/README.md)
  retains the original failures and probe scope.
The real-device `vulkan-lifetime` check uses its existing private test friend to require one shared IQ1 dictionary buffer in S-to-M and M-to-S order, stable repeat lookups, distinct IQ2_XXS storage and exact uploaded IQ1 bytes. It adds no runtime diagnostics or configuration.

- `adopt` copies weights through two staging halves and returns after consuming
  the source, with device copies still ordered on the queue. If a later upload
  chunk fails, it drains the queue before releasing the local destination.
  Its storage is `alloc_weight`'s: device-local, not zero-filled, and marked
  adopted, so a weight a loader allocates that way and writes in pieces keeps
  its eligibility for padded F32 copies as an adopted one does.
  `prepare_matrix` makes a product matrix's padded copy as the runtime places it, before the loader writes its bytes; each write or copy into an adopted buffer then copies the rows it reached into that buffer's padded copies (`refresh_padded`), and a product of fewer rows binds a copy made for more, so no pass makes one.
  An upload carries on from the staging half the last one left, so consecutive
  writes of one weight overlap host and device copies as one long upload does.
- `join(members, rows, width)` and `VulkanCollective`: a tensor group's sum over Vulkan devices of one kind, each opened once, on a platform that shares device memory as dma-buf and timeline semaphores as opaque descriptors (`VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_KHR_external_semaphore_fd`, and `VK_EXT_queue_family_foreign`, enabled where all four are offered, Linux only), or on Windows host memory every member imports (`VK_EXT_external_memory_host`) and timelines as D3D12 fences shared across adapters (`VK_KHR_external_semaphore_win32`, the adapter named by its LUID, `Device::luid`), null without either ([TENSOR-SPLIT](../TENSOR-SPLIT.md), section 4.3). Members may sit under different PCI root complexes, whose writes into a peer's memory cost the same on the machines measured; a group whose memory or semaphores cannot be shared is refused, naming each device and its root, and `pci_root()` gives a device's root for the startup report.
  Each member owns an inbox for each peer in each of two parities, exported as a dma-buf and imported into that peer alone (`VulkanBuffer`'s shared constructor, `export_fd`): the kernel orders an importer's submissions behind the other importers' that listed the same dma-buf, so an inbox two peers imported ran those peers in turn at widths of three and more.
  For each exchange, the producer releases the copied inbox range to `VK_QUEUE_FAMILY_FOREIGN_EXT` before signaling; after its semaphore wait, the consumer acquires the matching range before reading. The semaphore orders submissions but does not itself transfer ownership between separate Vulkan instances on different physical devices (TENSOR-SPLIT, section 4.3).
  Adjacent inbox acquires share one pipeline-barrier command per member in a one-shot sum and the first exchange of a two-shot sum. Their buffer barriers keep peer order, exact ranges and masks, using recording-thread storage sized once with the collective; all spans are checked before recording the batch. Releases and the final gather acquires remain separate commands. The [six-arm timing record](../benchmarks/vulkan-ownership-sixarm-20261018.json) retains the matched original and alignment-control results; the accepted modest cost and its limits are recorded in STATUS.
  A sum copies each member's partial rows into its slot of every peer's inbox, submits each member's work signalling its timeline at the exchange's count, whose peers' next submissions wait on their imports of it at that count, so no member's work toward a sum waits for another's (`wait_on` with the value, consumed by the next submission), and adds the slots into every member's residual in member order in one `sum_rows` dispatch, `x + (((p0 + p1) + p2) + ... + p(W-1))` with add's float operations in the CPU's order, which in two shots also writes the summed share the gather copies (`shaders/sum_rows.comp`, whose sources are one array binding of `backend::kMaxTensorWidth` buffers, `kSumRowsCounts`, the ones past the group filled with source 0, so a group of more than 16 devices is refused); `sum_in_place` is the same sum with each member's partial rows as its residual, which `sum_rows` overwrites rather than adds to, and in two shots the gathered shares are copied rather than added; a parity is written again two sums later, behind the chain of waits.
  A pass cut in two parts sums through `send` and `finish`, each part on a lane of its own with two more inbox parities, so one lane's copies never overwrite rows the other's finish has yet to read, with every sum made in one call on lane 0's; a lane's send takes the next exchange count and keeps the residual it is given, and its finish waits for the peers' timelines at that count and adds the sum into that residual.
  Where every member has a copy queue (`Device::copy_queue`, taken at device creation: a transfer-only family's queue where the device offers one, `Device::copy_family`, as RADV does under `RADV_PERFTEST=transfer_queue` (docs/VULKAN.md, The copy queue and `RADV_PERFTEST`), else a second queue of the family the queue plan chose, which an MI50's graphics family does not have), `copies_beside(floats)` is true below `two_shot_crossover` floats, a lane sending its whole part to every peer, so the group cuts its prompt passes whose larger part's sum is that small, and `send` ends each member's submission and records its copies into its peers' inboxes, with each range's release, on that queue (`copy_beside`), in a command buffer of a ring of its own that waits the main queue's timeline value of the submission it copies from and signals the member's exchange timeline at the send's count and a copy timeline (`copy_prepare`), in place of the main queue's submission; the work recorded next runs on the main queue beside the copies, and `finish` makes the next submission wait for the peers' semaphores and the member's own copy timeline (`wait_copies`) before it acquires and sums, so the summed rows are written only once the copies have read them.
  The finish waits only for its own lane's copies, never for the other part's sent just before it, which start only once that part's work has run.
  A copy queue of another family reads the partial rows only once the main queue has released their range to it, and its copies give the range back, which `wait_copies` acquires for the copies it waits for.
  Elsewhere `send` copies on the main queue and exchanges as a sum in one call does.
  A copy whose queue call fails moves the copy timeline past itself once the copies before it have run, so no wait on it is left unsignalled, and `sync` waits for every copy queued.
  A group's queue calls are made on one queue thread, `VulkanSubmitter`, which the group's first collective makes and its members keep, so the recording thread hands a submission over and records on and never waits on a queue call, which kept the devices of a group idle while the calls were made (the measurement is in STATUS).
  Every call to a member's queue goes there in the order recorded: a backend's `flush` ends its command buffer and takes its ticket (`prepare`, `queued`) and hands the queue call over, a hold's slot wait, recording and call go there too, and a sum's exchange hands over one job that makes every member's queue call; from three calls on the job makes them side by side on the submitter's `helpers`, a `core::JobThreads` of one thread a call but the first, made on the queue thread and grown to the most calls a job has made, so a close of several groups' open batches runs its union of members side by side too.
  A hold's queueing and its release are timed on that thread too, the release after its write (`hold_let_go`), so a thread that stopped before either does not count as a prompt release the device missed.
  Every wait on a timeline without a limit of its own, a member's receives included, goes through `wait_timeline`, which asks the driver in slices of a second and tells of a wait past the limit between them ([long_waits](backends-long_waits.md)).
  A ticket handed out before its call is made is waited for on the queue thread first (`wait_for`), so nothing waits on a timeline value that is never submitted; the holds have a command pool of their own, since the queue thread records them while the recording thread records the ring.
  A call that fails settles its own tickets and every later job's without a call, and only once the failure is recorded, so every waiter wakes, waits only for the work queued before it and finds the failure at its next hand-over;
  the queue thread settles tickets, in the order they were taken, also those handed over after the failure and those of a sum whose submissions could not all be prepared, so a settled ticket never becomes unsettled and none counts as settled before an earlier one;
  a job is made before its first ticket is taken, and one the queue has no memory for is settled by the recording thread once every job before it is, a submission takes its ticket, on the main or the copy queue, after its last allocation, and a queue call without memory for its arrays fails as a refused one, so running out of memory leaves no ticket unsettled either;
  the next hand-over on the group runs each collective's recovery (the members' queued work waited for, the waits never imported dropped, the semaphores made again) and throws the failure once, and the work handed over after it runs; `read` and `raise` of a given-up ticket throw it too, so no result of a failed submission is read.
  A ring slot is reused only once its ticket's call has been made and its work has finished; each member counts the live collectives that routed it, and the last of them drains the queue thread and gives that member its own queue calls back (`submit_alone`); a group takes the queue thread a member of a live group brings, and one over members of two groups' queue threads is refused, routing nobody.
  A constructor that throws undoes what it made through `dismantle`, which the destructor also calls: pools, receive timelines, the queue-thread owner and each member routed.
  A collective's wait and its teardown close an open tagged batch without giving out a queue-thread failure, so the group's next hand-over throws it; a teardown with one pending gives its members up first, since its recovery goes with it, and prints it when no collective is left to; a sum that fails part way closes the group's whole open batch, whose pushes share its members' streams, rather than dropping its own.
  A queue call that fails marks only its own ticket lost, and a close whose call threw gives up, by a host signal, only the receivers that never reached their receive queue (`rsent_`), since a host signal beside a pending one is invalid, and waits for the member's last batch on that queue first, which ends by its spin bound; the route-off flags a give-up sets on the queue thread are atomics.
  The kernel must take a close's senders before its receivers: the rows' imports are implicitly synchronized, so a sender that comes later waits for its peers' receivers to end, and these give up at their bound.
  The close makes the queue calls in that order on one thread, which holds while Mesa submits inside `vkQueueSubmit`; once a queue has been given a wait for a timeline value that no submission signals yet, Mesa submits that queue's later work from a thread of its own.
  The backend makes no such wait, since each value it waits for is signalled by a call made before the one that waits; a test that does (`VulkanSumTest::gate`) opens its devices for itself.
  With `MESA_VK_ENABLE_SUBMIT_THREAD` set Mesa gives every queue such a thread, so a device opened then (`Device::submit_threads`) keeps its groups' sums on fences, whose timeline waits need no order of the calls, and a note says why; a host exchange has no receive queue and keeps the tagged route.
  It refuses a member that is not Vulkan, a device twice and devices of different kinds, and drains the queue thread and stops its threads, then drains every member, before it frees its semaphores and buffers; a context holds its collectives and goes before the model's backends.
- `collective_bytes_per_row(members, width)`: where the device has the exchange, a member's partial and scratch rows and its inbox for each peer in each of two parities of each of two lanes (`kInboxes`), `2 + 4 * (members - 1)` rows of `width` floats, and two rows more among three members or more, its gather rows, or with a host exchange, whose inboxes and gather shares are host memory, the 2 rows alone; a peer's import of an inbox takes none of the importer's memory.
- Two shots, whose shares are the equal ones rounded up to the members' storage-buffer offset alignment (`share_begin`, `share_size`), since each share is bound at its own offset: among three members or more a sum of `two_shot_crossover` floats or more (327680, 1.25 MB, where the exchange timed on MI50s first beats broadcast) sends member k only share k of each partial, which k sums in member order and copies into its gather rows on every member, each gather buffer with one importer as an inbox has; every float is the same sum in the same order as broadcast gives, and a smaller sum, a decode step's among them, is broadcast.
- `wrap_host` imports the caller's host memory as device memory
  (`VK_EXT_external_memory_host`, enabled where the device offers it with an
  import alignment) into a buffer that copies and `copy_rows` read. Memory whose
  address or size is off that alignment, an import the driver refuses and one
  it offers no host-coherent type for give null, so the caller writes through
  staging instead; nothing flushes or invalidates an import. The Radeon VII
  and the MI50s take it at 4096 bytes, one page, so a streamed load's ring
  slots import as they are.
  The same import with `storage` set also makes a buffer kernels bind, as a tensor group's host-memory inbox is bound by its sum.
  Padded copies enter their owning cache before their copy command is recorded;
  a replaced copy is retained by the command-buffer slot first.
  A buffer `alloc` zero-fills or `adopt` copies into is held by each command-buffer slot that names it until the slot retires, so a caller may drop it before anything is submitted.
- `table_views(base, rows, row_bytes, max_range, align)` and `gather_views`: a table `embed` and `embed_ids` read, as views of whole rows each within the device's storage-buffer range and 32-bit byte indices, each beginning on the storage-buffer offset alignment with its first row `skew` bytes in.
  `gather_views` records one dispatch a view with the view's rows and skew as push constants (`shaders/embed.comp`), a workgroup writing its row only where its view holds it and the last view the zero rows of device ids past the table; a table that fits one binding is one view and one dispatch.
- `check_matrix(type, data, nin, rows, what)`: the one check of a weight operand, made by `check_group` for a matmul and by the routed products and `embed` before they record a dispatch.
  `check_group` checks a matmul call whole, weights, outputs and X, before `matmul_runs` records any of the calls its runs split it into, so a call it refuses records and writes nothing.
  `supports_type`, through the weight descriptor, decides which types have kernels, and a type without one is refused with the unsupported-type error that `tests/common.py` matches, naming the operand as `what`, a matrix or an embedding.
  The operand must then hold `rows` rows sized by `quant::row_bytes`, which refuses a row that ends inside a block.
- `matmul` and `matmul_group` (up to three projections a dispatch, the
  kernels' limit, a wider group taken as dispatches of three, with a type's block sizes from `quant::Registry`): narrow
  batches take the row kernel, one
  module per family of types, reading quantized rows against an integer
  twin of the activations (`shaders/xquant.glsl`) that the producing
  kernel, the norm, the SiLU or the attention, writes beside its output
  and keeps in the twin table (below). Under the F16 policy every quantized row and the integer-dot tile read the same
  16-bit twin; explicit F32 rows read the original floats. Each row kernel but the
  Q8_0 decode kernel is built for eight columns and for one
  (specialization constant 0), the one-column build taken when a chunk is
  one wide, except the wide Q8_0 kernel, the Q4 and K-quant families also
  for two rows (below), and a third pipeline is the
  eight-column build grouped by expert (specialization constant 8,
  Mixture of experts below), which the two-row kernels also take in
  their two-row builds of 4, 8 and 16 columns (Decode builds, below). Integer-dot devices take the Q4 and K-quant
  families' `LLMX_DOT` builds over the same 16-bit twin.
  Q6_K centers its weights with a 16-bit offset so the dot operands stay 16-bit.
  Q4_K and Q5_K rows take at most `k45_row_lanes`. There Q8_0 rows
  take `shaders/matmul_vec_q8.comp`, two-wide 16-bit dots of the weights widened to signed 16-bit pairs against the 16-bit twin (`shaders/dot16.glsl`, which the integer-dot tile shares),
  and F32 rows the plain build.
  The Q8_0 decode kernel is built for 1, 2, 4, 8, 16 and 32 columns (`kVecBuilds`), its one column in three builds, two rows and one step for rows narrower than the profile's `q8_decode_narrow_below`, else one row and four steps ahead below the knee of the activations' width in output rows of a call (`q8_decode_two_rows_from` for 8-bit activations, `q8_decode_one_row_below_16bit` for 16-bit) and from it two rows and two steps for 8-bit activations and two rows and one step for 16-bit, by the width, rows and activations `for_each_column_chunk` is given (`one_column_build`), with the rows a subgroup takes, the steps of weights a lane loads ahead, its two forms and its column groups as specialization constants 9 to 13; `sg_rows` gives the rows a subgroup takes in any row kernel build, which a dispatch's rows per workgroup follow.
  The 32-column build is two 16-column groups over the same rows, and a dispatch gives each workgroup's rows two adjacent workgroups.
  A build takes the transposed reduction where it asks for it and the profile's `q8_decode_forms` allows it, and the half-block order (`kQ8Half`) wherever the profile allows it, in every build alike, since that order sums a column's products in another order than the quarter layout (`vec_forms`); `kernel_representations` starts each build's text with its shape and forms for `backend-vulkan`.
  `for_each_column_chunk` splits a pass's columns: every whole chunk of the widest build the kernel has on the device (the profile's `q8_decode_cols` for this kernel) once the columns fill two, all in one dispatch whose workgroups in y each take one chunk (`gl_WorkGroupID.y` in `matmul_row.comp` and `matmul_vec_q8.comp`), then any rest in the narrowest build that holds it; a matrix of few rows, such as a router, so fills the device with its columns rather than running one chunk after another.
  `row_dispatch` gives a plain dispatch's columns to its chunks as evenly as can be: each takes the `ncols` push constant's columns and the first `longer` of them one more, so the shaders cut a dispatch without dividing (RADV lowers an integer division to float operations, which the `--isa` screen would count); F32, F16 and BF16 rows take the whole call in one such dispatch, cut into the chunks `for_each_column_chunk` gives.
  Each Q8_0 decode build holds twice the next narrower's columns, so a chunk fills more than half its build, and a build of one column group checks the column count only before the groups of columns past its first half, while the 32-column build's second group, which gets 1 to 16 columns, checks it before each, and the grouped build, whose runs hold any count, checks it before each group; a build of up to 8 columns also skips the products of the columns past the count in a group the pass fills in part.
  Every build computes a column as the one-column build does, so the split changes only the time; `backend-vulkan` checks each column against the same column alone.
  The two-row kernels (`row_kernel_builds_two_rows`), the Q4 and K-quant families, the F32, F16 and BF16 rows and, on the integer dot, the lookup types (IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, TQ1_0, TQ2_0, Q1_0), Q2_K, Q3_K and MXFP4, also have two-row builds of 2, 4, 8 and 16 columns (`kRowBuilds`, specialization constants 0 and 9, the latter `build_rows`), which a device takes in place of the eight-column build up to its profile's `row_decode_cols` (16 on the MI50 under RADV, none by default): a cluster takes two adjacent rows, four in the 16-column build, and computes every column the build holds, so its chunks too fill more than half a build, and `sg_rows` counts the rows a subgroup's clusters take while the push constant keeps the clusters.
  Where the profile sets `row_decode_tree` (the MI50 under RADV) these builds reduce through the transposed reduction (`row_tree_cluster`, specialization constant 17), and `column_builds` gives them only rows of its cluster width, the rest taking the one-row builds.
  There a one-column chunk takes the one-column build (`one_column_variant`) of the rows a cluster that `rows_a_cluster` (`backends/device_profile.hpp`) gives its kernel's cap and class (`cluster_rows`) at the call's rows, which are a group's summed projections and a routed call's rows times its entries: two (`kRowOneColumnTwoRows`) or four (`kRowOneColumnFourRows`), whose rows then share each block's activation loads, MXFP4 rows always two, as a cluster's one block a step leaves a one-row cluster short of work (docs/VULKAN.md, Kernels); each row's sum is the one-row build's.
  `kernel_representations` starts such a build's text with `; row_build cols=C rows=R tree=W repair=B`. The kernel declaration supplies `repair`, which identifies a whole-row recomputation path whose loop the compiler may keep rolled.
  The lanes that share a wide Q8_0 block pair (four) and a K-quant block (eight) are fixed by `matmul_row.comp`, and the host mirrors them in constants beside the tile heights rather than in the profile.
- Wide batches take a tile kernel. Where the profile sets
  `prefer_integer_dot`, every quantized type goes through the
  integer-dot tile (`shaders/matmul_tile_q.comp`, Q6_K in its own module
  `matmul_tile_q6` and Q8_0 in `matmul_tile_q8`) over the row kernels'
  16-bit twin, its quants widened to signed 16-bit pairs (`shaders/dot16.glsl`). When one tile call reads a whole batch next (`tile_reads`),
  the norm, the SiLU or the wide attention that wrote the batch writes
  the twin four values a lane (`xquant_word` in `shaders/xquant.glsl`);
  otherwise `tile_twin` makes it with
  `shaders/quantize_xw.comp` before the call. A layer's projections of one type share one
  dispatch, and a call too small to fill the device splits its inner
  dimension into parts that `shaders/matmul_reduce.comp` adds in order.
  F32 weights, explicit F32 requests, BF16 round/widen requests, and every type on other devices take the float tile
  (`shaders/matmul_tile.comp`), except when the unsplit wide-tile rule below applies.
  At `--dtype bf16` a split call of at most 16 columns takes the few-column tile of its weight type where a `rows_columns` row holds it (`kFewColumnRows`, `shaders/matmul_tile_cols.comp`), with the float tile's bits.
  An unsplit call of F32, F16 or BF16 weights with at least 128 rows and 128 columns, whose 128 by 128 tiles give every compute unit one at least (`wide_tile_fits`), takes the wide float tile instead, the build its `rows_staged` row names (`kStagedRows`, `shaders/matmul_tile_wide.comp`), whose outputs are the float tile's bits.
  Where the profile sets `prefer_matrix` and the device has the f16 matrix product (`DeviceCaps::matrix_f16`), an f16 prompt product of a type whose descriptor names a `matrix_tile`, Q8_0 and Q4_K, takes the cooperative-matrix tile instead (`VulkanBackend::matrix_tile`; `shaders/matmul_tile_m.comp` and `shaders/matmul_tile_m4.comp`), witnessed as `f16-mma`, from `tile_from_matrix` rows (docs/VULKAN.md).
  Under `--numerics relaxed` (`relaxed_numerics`) a routed f16 prompt product takes the tile where the descriptor names a `matrix_routed_tile`, Q4_K and Q6_K (the plan's `routed_tile:0` and `routed_tile:1`, Kernel plan, below), from the same routed crossover as the float tile (`moe_from`), its X copied by `shaders/x_half_at.comp`; the fit prices the f16 copy of the forms the mode runs (`scratch_sizes`), and `identity` names the mode, since its bits differ.
  Q4_K's tile, and Q8_0's from `kMatrixHalfFrom` (4096) inputs at 128 columns or more, load their B matrices from an f16 copy of X made once for the group (`shaders/x_half.comp`); `kernel_builds` builds none of these where the device lacks the matrix product.
  Under `--numerics relaxed`, where the profile sets `attention_matrix`, prompt attention of 128-wide heads over f16 K and V that no integer-dot tile reads takes `shaders/attention_tile_mma.comp` in place of `attention_tile.comp` (`attention_tile:0`, Kernel plan, below).
  Under `--dtype int8` every row of a quantized type but MXFP4 takes the 8-bit build of the kernel f16 gives it (`LLMX_I8`, `WeightKernels::int8_row`, `int8_tile` and `int8_tall_tile`): the row kernels `matmul_row_q4_i8`, `matmul_row_k4_i8`, `matmul_row_k5_i8` and `matmul_row_k_i8`, the Q8_0 decode kernel `matmul_vec_q8_i8` (`is_vec_kernel`, which shares `kVecBuilds`), and the tiles `matmul_tile_qi8`, `matmul_tile_q6i8` and `matmul_tile_q8i8`, each with a preserving variant but the Q8_0 tile, in the same lanes, blocks and order as the 16-bit build, its quants as signed bytes through the four-wide 8-bit dot.
  They read the 8-bit twin (`reads_x8`), which lives after the 16-bit twin in the same scratch at `x8_base_bytes`; `row_twin` and `tile_twin` bind it there, quantizing the input themselves where no kept twin of it holds the 8-bit one (`Twin::has8`).
  Where the tile reads a producer's output next in a pass of 32 rows or more, the 8-bit twin lies block-major (`x8_major`, `Twin::major`), which the tile reads through its `xpad` constant and `row_twin` has made again column after column.
  `twin` reuses a block-major 8-bit copy only when its blocks per input row match the next reader's layout; changing the row width repacks it. A column-major copy remains reusable at any compatible row width, and a 16-bit reader does not depend on the 8-bit layout.
  The first such read sets `want_x8_`, after which every producer and quantizer is dispatched in its second build (`twin_variant`, specialization constant 7), which writes both twins; this changes which copies exist, never a result.
  MXFP4 and F32 weights keep their f16 kernels, and `native_dtypes` lists int8 where the profile prefers the integer dot.
- The twin table (`twins_`, `kTwins` slots, each with its own stream-ordered scratch) keeps a few activations' twins alive at once, such as a layer's input beside its sublayers' outputs.
  A producer takes a slot (`take_twin`) for the twin it writes and records it with its output's binding once its dispatch is recorded (`keep_twin`); `twin` binds the slot whose input, length and 8-bit layout the reader needs, or quantizes the input into a slot: the one already holding that input's twin, else an empty one, else the least recently used.
  `dispatch` drops only the twins whose input a written binding reaches: `kernel_writes` derives each kernel's written bindings once from its SPIR-V (`spirv_writes`, a storage buffer being read only where its variable or every member of its block is `NonWritable`, GLSL's `readonly`), and a call gives `extents`, the floats each written buffer's writes reach, for the matmul outputs, the routing's ids and weights, `moe_combine`, the producers, `add` and `inject_streams`; any other written binding is taken to reach from its offset to the end of its buffer.
  `copy` and `write` drop the twins their destination range overlaps, and a new buffer drops them all (`drop_tags`), since it can take over a freed buffer's handle; the routed grouping (`GroupTag`) is cleared by every routing and by a new buffer, and by any write, copy or dispatch reaching its ids.
  A kept twin is the bytes `quantize_x` or `quantize_xw` would write in the same build (`twin_variant`), so the products are the same bits whichever wrote it.
  Dense BF16 caps the 32-value stages per K part at `ceil(stages / 4)`, retaining a finer occupancy split, so its F32 sums remain shorter. The float tile's partial buffer has a `kFloatPartBytes` target of 256 MiB: `matmul_group_impl` slices columns into aligned spans, keeping full 64-column tiles where the target holds them, and runs each span's reduction before reusing the buffer. A minimum aligned span can exceed the target. Each output keeps its K parts, order and tile height, and MXFP4 partials stay double. This is a bound on these float partials, not on every temporary buffer or total device memory.
  The row count where the tile starts winning is one of four measured thresholds in `backends/device_profile.hpp` (8-bit or other types, narrower or at least 4096 wide), which `tile_from` takes once per call from the types of the projections that have rows, Q8_0 grouped with F32 and the width split at the profile's `tile_narrow_nin` (4096).
  A mixed-type group on the row kernel becomes a dispatch per type, each kept on the row kernel.
  `tile_rows_for` picks a height of 128, 64 or 32 rows from the workgroups each height gives, the output rows over the height times the column groups, against the profile's workgroups per compute unit and the device's compute units, by the projection's width; the integer tile passes it the profile's row width for the activations it reads (`qtile_tall_from`, `qtile_tall_from_8bit`), below which the tallest height is not taken.
  An integer tile's variants are its id's own height (variant 0), the small height of 32 rows for the short ids (variant 1) and the narrow build (variant 2, `_narrow`), whose workgroup takes 16 columns rather than 64 (specialization constant 8, `NARROW`, in `shaders/matmul_tile_q.comp`) with each thread still on its rows by 4 columns in the same order, so a column gives the 64-column build's bits; there each 64 threads take one quad of the 16 columns over every row, rotated by workgroup, and a quad holding no entry of the run skips its dots.
  `routed_call` takes the narrow build at the tall height, or the short one for a type with one integer module, where a call's entries average at most the profile's count over the experts it can touch (`qtile_narrow_per_expert`, `qtile_narrow_per_expert_8bit` over 8-bit activations), and groups the entries in runs of `kNarrowCols` (16) to match.
- Batch invariance: with row runs (`backend.hpp` `RowRuns`) a row's
  matmul kernel and split follow its prompt's extent rather than the
  call's width. Attention uses that extent for tiled versus row dispatch
  and each row's length for its history splits. Grouped-head variants
  also depend on the dispatch's longest history while preserving each
  row's arithmetic, so batching must not change a sequence's output.
  `matmul_runs` and `expert_runs` read the runs through `for_each_run`, keyed by kernel and split and by kernel alone. BF16 forces a tile even below the ordinary crossover, so `matmul_runs` also gives those rows the split of their logical extent; collecting more than 64 decode rows cannot change their reduction.
- `rms_norm_rows` spreads a row over several workgroups when the output
  does not overlap the input, with the same tree reduction as one, up to
  four workgroups per compute unit over the pass: each reads the whole row
  for its sum, so a decode row takes one workgroup per 256 values of its width, sixteen at 4096, and a pass of many rows one.
- Mixture of experts: `shaders/moe_route.comp` routes a row per workgroup
  through subgroup reductions. The row kernels and both tile kernels take a
  routed mode (push constant `per`): a row kernel runs one entry per
  workgroup row with its expert's offset on the weight rows, and a tile
  runs one tile of up to 64 entries of one expert from the grouping
  `shaders/moe_group.comp` writes, a workgroup per expert in a stable
  order, from the places one workgroup of `shaders/moe_places.comp` counted; a pooled cache layer's entries group by their own experts (`Routing::own`), whatever slots of the pool hold them, and over more than 1024 experts `routed_call` refuses a prompt and runs reply rows ungrouped with the same bits, counted as `expert_group`. Generated tokens with at least twice as many entries as experts
  take the row kernels' grouped pipeline over the same grouping, a run of
  up to eight entries of one expert per workgroup row, so the expert's rows
  are read once per run. A row's entries take the tile when its prompt's extent reaches the
  weight descriptor's selected crossover in `DeviceProfile`; a routed tile is never split, so an entry
  computes the same whatever else is routed beside it. The down
  projection's slots land in scratch and `shaders/moe_combine.comp` adds
  their weighted sum to the residual, a slot without an expert (`kNoExpert`, which the routed row kernels leave unwritten and `moe_group` counts in no tile) adding nothing; it reuses the grouping made for gate and up and reads the twin the SiLU writes for its input, while the router and gate and up share their input's twin.
- The fused routed step (`vulkan_moe.hpp`, `Backend::moe_step`): a decode pass's routed layer in four dispatches where every slot fuses and the unfused calls take eleven or more, every output bit for bit the unfused calls' (backend-vulkan holds them to it).
  It is the plan row `moe_step:0` (Kernel plan, below), so `--kernels generic` runs every step, and an expert cache's routing, on the unfused calls.
  - **D1** (`shaders/moe_step_route.comp`): the router's and the shared expert's row gate's F32 rows, matmul_row.comp's one-row body as the plain matmul runs them, compiled for the F32 family alone since the plan fuses the route only for the softmax rule with an F32 router and row gate (any other router, rule or row gate runs `moe_router` and the row gate's matmul, as the base does), then the workgroup that finishes last routes every row, four at a time, through moe_route.comp's function (`shaders/moe_route.glsl`).
    The last one is found through a device-scope atomic counter in `moe_count_`, after each workgroup's scores are made visible through coherent stores and a buffer barrier; it reads them back the same way and sets the counter to zero, so it is zero between calls and no workgroup waits on another.
  - **D2** (`shaders/moe_step_up.comp`): workgroup row y below `rows * k` is routed entry y, its expert's gate and up rows in the routed row kernel's one-column arithmetic, and each further row a token's shared expert, through the same family's body or the Q8_0 decode kernel's; the shared rows land after the routed ones in the slots.
    A layer without a shared expert runs the routed row kernel and `silu_mul` instead, as the unfused step does; where the routed and the shared kernels have no up build together (`kMoeUpBuilds`), the routed call and the shared expert's group call run as the base makes them, before D2b.
  - **D2b** (`shaders/moe_step_act.comp`): every routed value's `silu_mul_value` and every shared one's scaled by `sigmoid_scale` of its row gate, the functions silu_mul.comp and sigmoid_mul.comp call, with one 16-bit twin of them all, whose blocks hold the values either kernel's twin holds.
  - **D3** (`shaders/moe_step_down.comp`): a workgroup takes a block of a token's output rows, each routed entry's down rows against its twin column joined in slot order through moe_combine.comp's function (`shaders/moe_combine.glsl`), then the shared expert's rows, added as `(y + s) + d`, the order the unfused kernels add them in; with a zero row the step reads it in place of y, as the unfused copy then add gives. A build also runs its routed rows alone (push `sh_rows` 0, no `+ 0` that would turn -0 into +0), and a shared down of another kernel than the build holds then joins y through `matmul_add` after it, the base's order.
  - `moe_build` gives the step's plan (`MoePlan`): the fused path only for decode rows alone (every run of extent 1, at most 64 rows) with `rows * k` under twice the experts, the silu GLU without a clamp, f16 or int8 on a profile that prefers the integer dot, a gated shared expert as wide as the routed ones whose rows follow theirs in the slots, and a down build (`kMoeDownBuilds`) for the routed down's kernel below its routed tile crossover; everything else takes the base, and a step the row `moe_step:0` holds that takes the base is counted in the record's fallbacks (`StepFall`) by its reason: `step_glu`, `step_unordered`, `step_dtype`, `step_runs`, `step_experts`, `step_types`, `step_windows`, `step_shared`, `step_down`, `step_layout` and `step_route`, the last two for a shared expert whose rows do not follow the routed ones and for an expert cache's step without the fused route.
    Each slot is matched by the kernel `row_plan` picks for its type, never by the type, since a build compiles one family's decoder and branches on the type only within it: the routed and shared up kernels against `kMoeUpBuilds`, the shared down against the down build's shared slot where its plain call takes a row kernel, else that slot runs unfused as above.
  - The fused kernels take the builds of the kernels whose bodies they hold: D2 and D3 the one-column builds, a Q8_0 role the build `one_column_build` gives the unfused call, and the `_preserve` modules where the row kernels have them; D1 and D2b stay ordinary like their kernels. Their kernel names carry the build (`_1col`, `_1row`, `_2step`).
  - `missing_counter_need`: the routing's quarters of 64 lanes must each be one subgroup or two, so a device whose subgroups are not 32 or 64 lanes takes the base, the need named.
  - The combine is written out in `moe_combine.glsl` (slot 0's product is the sum, each later product rounded before it is added) and moe_combine.comp has a `_preserve` module, so the combine runs in the row kernels' float mode on a preserving device and the fused down kernel holds the same arithmetic; on normal inputs both modules give the bits the ordinary module gave (vulkan-quantization).
- The device expert cache (`VulkanBackend::cached_step` in `vulkan_moe.hpp`, `ExpertSlots`): after the routing the step without slots takes, the fused route where `moe_build` holds and the base's otherwise, `shaders/expert_mark.comp` counts the picks for the host's tier (`ExpertSlots::picks`, its third binding) and marks them, an expert a reply's row picked with the reply bit (`ExpertRing::Adds`: one word in its push constants where all rows add alike, else a word a row at its fourth binding), then waves of `shaders/expert_wave.comp` over the layer's list of pool slots, which writes each pull's slot and expert and, in the word after it, 1 where the expert has the reply bit and 0 otherwise, the least picked first in a step that leaves its slots to a reply, the pulls of `shaders/expert_pull.comp`, a workgroup per 64 KiB chunk of each pulled expert's three stacks, and rounds of `shaders/expert_round.comp`, the last of which orders such a step's slots by their picks, run in `ExpertRing::run`'s order ([expert_ring](backends-expert_ring.md)); a pull is behind `shaders/hold.comp` spinning on its half's ticket for at most `kRingWaitMs`, and `routed_parts` and `combine_parts` keep each round's down products apart until one combine in entry order.
  The ring's exchange and entries are uncached host memory (`Memory::host_coherent`), so `caches_experts()` asks for the device clock, uncached memory, a storage offset alignment of at most 64 bytes and, by the probe below, a running shader that sees the host's write.
  The cache's state (clock, expert to slot map, owners, ages, the hit and pull counts, the flags) is one buffer a layer, laid out by `ExpertSlots`' offsets (`owner_at` to `words`), which the host pushes to the kernels.
  `expert_lend` writes a lend (`ExpertLend`) into a pool's state with one dispatch of `shaders/expert_lend.comp`, the twin of the GPU core's `llmx_expert_lend`, binding the pool from its first layer's state, whose end holds the lend's words (`ExpertSlots::lend_at`).
  With `need`, a close's, the slots keep their experts, whose ages become their ranks by need, and the lists change; `expert_wave.comp` and `expert_keep.comp` bind the pool the same way, as they clear the map's word of any of its layers whose expert loses its slot.
  A close that keeps a layer's most needed experts (`ExpertLend::need`) first runs waves of `shaders/expert_keep.comp`, the twin of `llmx_expert_keep` (`keep_experts`), which finds a workgroup's least key as `expert_wave.comp` does, through `shaders/least_key.glsl`, whose pulls `expert_pull.comp` copies from slot to slot; `ring_pull` records these waves' holds and pulls and a step's.
  The end net's `ask_net` runs `shaders/expert_seen.comp` for each run of a prompt with a set and, at a prompt's half and end, `shaders/expert_hidden.comp`, `shaders/expert_answer.comp` and `shaders/expert_expect.comp` in turn, which share `shaders/expert_net.glsl`. They are the twins of `llmx_expert_seen`, `llmx_expert_hidden`, `llmx_expert_answer` and `llmx_expert_expect` ([backends-gpu](backends-gpu.md)), and run before the step's first wave; the most an answer adds is `gpu_shape::kExpectMost`, handed over as a push constant; the answer's words and the count of whole answers behind them are kept in order by a buffer barrier.
  The pull's hold reads its ticket the way `hold_reads` found to see the host's write, one probe for it and for the holds between submissions, since the atomic misses it on the R9700 under Windows and every cached request failed there; a device where neither read sees it, as a Radeon VII under Windows, keeps no cache, so a load refuses `--expert-cache` there.
  A read the reader has not finished within `kRingWaitMs` (2 s) faults the pull, and the step throws `ExpertRing::of`'s refusal, which names a wave's error or a wait that ended first (`ExpertRing::cause`; the cache starts empty), where ROCm and CUDA wait on the ticket without a bound; the model's report on stderr (`expert cache: ...`) gives the hits, pulls and waits.
- The KV cache is `VulkanKVStorage`, blocks of 64 tokens in f32 or f16, written and read through view tables, so every view of a batch goes through one dispatch of each cache kernel.
  It derives from `BlockKVStorage` (`backends-kv_storage.md`), which grows it, keeps its accounting and checks each view as the table is built; its `retire` hands the buffers a growth copied from to `keep_until_retired`, and `kv_alloc` refuses a head `attention_head_fits` does not take.
  Attention can dispatch tiled and row kernels plus a history-split merge in one layer.
  It gives views of 128- or 256-wide heads whose prompt reaches the profile's `attention_tile_rows` to the tiled kernel (`shaders/attention_tile.comp`, or `shaders/attention_tile_lanes.comp` where the profile sets `attention_tile_lanes`, 32 query rows a tile as the shader fixes them, two tiles a workgroup in the 128-wide builds once the call has a paired workgroup for every compute unit, in the lanes module with `DeviceProfile::attention_tile_per_thread` rows a lane (2 at 256 threads or 4 at 128 threads) and `attention_tile_kv16_packed` where `packed_tile_staging` (`attention_tile_packed_lds` under exact forms) stages f16 K and V as packed `uvec2` half pairs in 8 KiB of shared memory, every part of a split call counted and one tile otherwise and in the `_d256` builds, which stage 8 keys a tile where the 128-wide ones stage 16) and the rest to the per-row kernel, which splits a row's history into parts from the row's own length and merges them (`shaders/attention_merge.comp`); once a view's own history reaches the profile's `attention_group_from` (2048 tokens), its rows take a dispatch and merge of their own in which a workgroup takes the largest of four, three or two query heads that divides a KV head's group (the `_g4`, `_g3` and `_g2` builds, `vec_attention_kernel`), loading the history once for them with each head's arithmetic unchanged, so a row's grouping follows its own history and not the batch's longest. The dense builds of `attention_vec.comp` and `attention.comp` write each product and its sum as `fma()` and keep the score precise, so a driver lowers the one-head and grouped builds alike and a row keeps its bits across the switch; the sparse builds keep precise sums.
  `wide_attention` runs the tiled kernel whole while every row's history and position fit one part of the profile's `attention_tile_part` tokens; past that a workgroup takes one part of a tile's history and attention_merge merges the parts, the call cut over whole tiles where the parts' scratch would pass `attention_scratch_cap_` (64 MiB), which changes no bit. Parts start at absolute positions, so a row's parts follow its own history, and a row within one part keeps the unsplit bytes, its one part weighing exactly 1 in the merge. The pairing changes no bit either, and with the split each 32-row tile of a paired workgroup stops at its own last token of the part.
  The merge reads each part's maximum and sum once into shared memory, forms its weight once, and loads eight parts' column values before summing them in part order. The profile keeps the number of parts at most 256, the merge's workgroup width.
  Heads 128 wide take `shaders/attention_vec.comp`, which reads a token's row in 16 lanes, one 16-byte load a lane for an f16 side and two for f32, and several tokens a subgroup, and heads 256 wide its `_d256` builds, 32 lanes a token; other widths keep `attention.comp`.
- `kv_variant` picks the shader module for a storage's K and V types; `vec_attention_kernel` and `sparse_attention_kernel` pick the per-row build of a group size, the second for 256-wide sparse heads.
- `norm_rope_partial`: one workgroup per (row, head) (`shaders/norm_rope_partial.comp`), the head's sum of squares the tree of `tree_sum.glsl`, reading the heads at their strides and writing them contiguously; Qwen3 does not reach it on this backend, whose fused `norm_rope_kv` has the same arithmetic per head at the full width.
  Several position streams a row, or no norm, take its `norm_rope_partial_streams` build, the streams table (`RopeStreams::of`) and the positions going up through the argument arena; one stream with a norm keeps the plain build.
- The vision encoder's ops (docs/VISION.md, section 3): `add_bias` (`shaders/add_bias.comp`, with its optional scale the bias bound in its place when absent), `gelu` in both forms (`shaders/gelu.comp`) and `mix_rows` (`shaders/mix_rows.comp`, its taps' ids and weights through the argument arena) stride over their elements from at most a full x dimension of workgroups, and `layer_norm_rows` (`shaders/layer_norm_rows.comp`) takes one workgroup a row.
  `attention` through non-causal views without a window, every row reading its view's whole history, takes the flash kernel's `attention_full_tile_d64` and `attention_full_tile_d72` builds (`shaders/attention_flash.comp`) at heads 64 and 72 wide, a vision encoder's, and `attention.comp`'s `attention_full` build at any other width the per-row kernel takes.
  Those builds read f32 sides alone; over f16 sides, as a DFlash drafter's full layer has, the same views take the window builds below under a window of 2^32 - 1 positions, past every row's history. The window builds are not cut into dispatches, so a call there above `kFullRowProducts` (2^33 products) is refused, naming f32 sides.
  Both full builds start at a workgroup offset (`wg0`), so the host cuts a call into near-equal pieces of at most `kFullTileProducts` or `kFullRowProducts` multiply-adds (`attention_pieces`), each submitted alone (`isolate`), and an image's attention stays well inside the GPU's job timeout: one 16384-patch dispatch outran it on an MI50.
- The qwen35 layers' ops (docs/QWEN35.md), each checked against the CPU and for its own bit-for-bit rules by `backend-vulkan`:
  - `sigmoid_mul` (`shaders/sigmoid_mul.comp`), `gated_rms_norm` (`shaders/gated_rms_norm.comp`, plus `gated_rms_norm_first` built with `LLMX_GATE_FIRST` for `NormGate::silu_first` with per-head weights `[heads, dim]`, one workgroup per (row, head)) and `clamped_relu_sq` (`shaders/clamped_relu_sq.comp`, with its float-preserving twin for NaN-preserving `relu(cap * tanh(x / cap))^2`) write the copy of their output that the matmul reading it next takes, as `silu_mul` and `rms_norm_rows` do: the 16-bit twin, four values a lane where `tile_reads` says one tile call reads the batch.
    So the output gate replaces the copy attention wrote of the ungated output, whose twin its write over that output drops.
  - `causal_conv_silu` (`shaders/causal_conv_silu.comp`): one dispatch, an invocation per (chunk of `kConvChunk` rows of a view, channel) walking its rows through a window of the last three raw values; a view's first chunk alone reads the rows it carries in and writes the rows it leaves, after reading them, so no other invocation touches them.
    Each output is the CPU's multiply-add chain in tap order, so it is the same however the view is cut into chunks.
  - `gated_delta_rule` (`shaders/delta_rule.comp`): one dispatch, a workgroup per (view, V head, 32 V columns), eight lanes a column, each holding 16 of its rows in registers.
    For each block of 16 of its view's tokens, or of 4 in its short build (`delta_rule_short`), which a call whose views hold at most 8 rows each takes through the plan row `delta_rule:0` (Kernel plan, below) so that more workgroups fit a compute unit, the workgroup stages the L2-normed q and k of the V head's K head, each V head's beta and decay, 0 below 2^-126, and its columns' v into shared memory, then every column runs the block's tokens.
    Multi-step delta products (`StateShape::steps > 1`) and log-decay floors (`Op::delta_product`) take dedicated `delta_product` and `delta_product_short` builds (`LLMX_PRODUCT`, sharing `delta_rule:0` on substeps per view) that apply the floored decay on substep 0, stage `q` and emit `o` on the final substep of each token, and leave the plain `delta_rule` builds unchanged.
    Every sum is a lane's multiply-adds in row order, then one butterfly over eight lanes, the same for every token whatever else is in the call, so a sequence gives the same bits alone, beside others and cut into passes; o of a token and m of the next share their butterfly.
    Rows past the K head's width stage as zeros, so the recurrence tests no row.
    It refuses K heads wider than 128.
  - `state_table` lays a call's state views out for the kernels, the conv appending its chunks, and refuses views of two storages in one call; the addressed slot count uses the active layer's full stride, including an optional F32 tail, and must fit 32-bit shader indexing. The conv and delta shaders index only the common GDN prefix and leave such a tail unchanged.
  - `state_alloc` is `Backend`'s own, built on this backend's `alloc`; it allocates each layer at its own stride and zeroes every slot, including any tail.
  - `implements` answers true for these state and gating ops and the drafter's two below; mixed routed projection types remain unsupported as described above.
- `depthwise_conv`'s PLE subset (a tail, SiLU, a given residual, divisor 1; any other form is refused as `Op::depthwise_conv_ring`) runs `shaders/dilated_conv_silu_add.comp`, which dispatches one invocation per channel and view chunk. The first chunk reads and updates the layer's `(taps - 1) * dilation` raw-row F32 tail after the common prefix; later chunks use rows produced earlier in the same call. It applies the causal convolution, SiLU and residual add in tap order, and checks shader-index and alias limits before dispatch.
- The Inkling-2 ops (docs/INKLING2.md, section 5), each checked against the CPU op by `llmx-backend-vulkan-test --inkling2`:
  - `copy_rows` (`shaders/copy_rows.comp`) copies or adds strided rows, a lane a float; it has its own shader because the `add` pipeline is shared with the collective helper, whose push range is two words.
  - `softcap` (`shaders/softcap.comp`) caps in place, and `silu_mul` takes the softcap GLU as its form 2 with `up_limit`; both and `tanh_gate_mix` (`shaders/tanh_gate_mix.comp`) take tanh from `shaders/tanh.glsl`, an odd series below 1/8 and exp(-2|v|) above; `tanh_gate_mix`'s `lerp` push constant gives the sigmoid interpolation `m + sigmoid(f) * (h - m)` with its difference, product and sum rounded apart (`MixForm::sigmoid_lerp`).
  - `l2_clip` (`shaders/l2_clip.comp`) a workgroup a (head, row), and `query_mix` (`shaders/query_mix.comp`) a workgroup a (row, query) in one pass over the items, a normed item's `rms_norm_rows` after the mixes.
  - `depthwise_conv` over a ring (`shaders/depthwise_ring.comp`) an invocation a (channel, view) walking the view's rows in order through a register window, which it reads before it stores the view's last ring rows, so out may be x.
  - Expert row windows (`Projection::first`, `pitch`) run the whole pitch matrix of a routed call into `moe_out_`, which the fit prices at a routed slot's widest output row (`PassWidths::expert_out`, the stack's pitch where it is wider than the down's rows), and copy each window out with `copy_rows`, so the routed kernels keep one expert stride.
  - `attention_rel_sink` (`shaders/attention_rel_sink.comp`) a workgroup a (key-value head, row) over its query heads four at a time, each key and value read once for them: keys in chunks of 1024 with an online max and sum that start from the sink, each dot and each key's bias (the CPU's fma chain over R, with the head's R values in shared memory) one lane's in the CPU's order, and the values summed by 256 / dim lane groups merged in group order. A call of fewer than 240 (row, key-value head) workgroups, a decode step, splits each row into parts of 64 keys, the sink in part 0, and attention_merge sums the parts in part order. A view whose prompt's extent (its `RowRuns` run, else a pooled view's extent, else its rows) reaches `attention_tile_rows`, with 128-wide heads and at most 16 relative values, takes the LLMX_TILE build, one dispatch a view, and the narrow views between tiled ones take the row build in stretches (`shaders/attention_rel_sink_tile.glsl`, kernel `attention_rel_sink_tile`): a workgroup a (query head, 64 rows), four lanes a row holding 32 dims each, keys and values staged 32 at a time and the table's columns for the tile's distances in shared memory, each row's window, causal mask and sink kept as in the per-row build; a call of several views stays on the per-row build. In the tile build a row leaves out the values of keys after it or before its window, whose weight of 0 on a cached inf or NaN would be NaN.
    A pooled layer's workgroups store their row's [k|v] at its position, which no workgroup of the call reads from the pool; a ring's new rows follow in `shaders/ring_store.comp`, an invocation a (float, view) over the view's last new rows that fit the ring, since other rows of the call read the ring rows a new row replaces; a call with a forking view first copies those views' whole rings in the same shader's copy form.
    It refuses heads wider than 256 and more than 32 relative rows; its shared memory, 25 KB, fits the 32 KB a compute workgroup may take on every supported driver.
- `select_kv` uses `kv_index_pool`, `kv_index_scores_tile` and `kv_index_select`. It pools the groups a view's rows complete (`pool_view`, as `pool_kv` does for a caller's rows) from raw auxiliary F32 keys into their pooled rows of the same blocks (`pooled_row` in `views.glsl`), applying the stored GGUF RMSNorm multiplier and first-position split-half RoPE, and scores at most 16 query rows at once against every group's kept row. Eight radix passes locate the score cutoff; the chronological scan selects earlier groups first on exact ties, emits selected token IDs in ascending order, appends a visible partial group and pads with `UINT32_MAX`; every index shader counts a view's groups from its `skip` push constant, `KVView::first`, a group's pooled row in the slot of its last position (`pooled_groups`, `pooled_slot`).
  The scoring (`score_rows`) takes `kScoreTile` (64) groups and `kScoreRows` (4) query rows a workgroup, four lanes a group: a group's pooled key stays in registers over the rows, and the rows' queries go through shared memory eight heads at a time, laid out so a lane reads four of its slots at once, more heads taking turns. Each (group, head) dot sums 256 slots, +0 past the head's width, as a tree: lane s holds slots s + 4m and adds its own slots for the steps 128 to 4 and its neighbours' for 2 and 1 by shuffle, every product formed apart through the width select and every add `precise`, so no product fuses into an add; a head no wider than 128 adds +0 for step 128's upper slots without forming their products. The heads' rectified dots are summed in order and scaled, so a score has the bits of the reference at any row count or head count.
  From the device profile's `select_wide_from` groups (4096 by default, measured on the MI50; 5120 on the Radeon VII), where the two cross, `select_rows` takes the wide selection instead (`kv_index_select_wide`, the plan row `select_kv:0`, Kernel plan, below): five dispatches over slices of 1024 groups, three histograms of 11, 11 and 10 bits of the raw score bits that each take the digits found before them from the histograms before, a count of each slice's greater and equal scores with the row's tail and padding, and the emission, each slice placed after the slices before it; the same ids, the histograms in a state buffer zeroed once and cleared by each emission. The selector accepts index dimensions through 256 and preflights geometry, views, storage, spans and aliases before dispatch. At the released geometry (262144 positions, index width 128, compression 4) its pooled-key and score buffers, 32 MiB and 4 MiB, fit within the 256 MiB base scratch reserve. It computes in F32 throughout.
- `sparse_attention` reuses `attention.comp` and `attention_vec.comp` built with `LLMX_SPARSE`, selecting the F16/F32 K/V variant for each cache side (with dedicated `LLMX_SPARSE_FIRST` `_first` builds when any view has `KVView::first != 0`, splitting mixed calls so plain views stay on the unchanged builds). It reads the supplied IDs, as id groups and blocks through `shaders/sparse_slots.glsl`, masking tokens before `view_first(v)` in the `_first` builds, and performs online softmax directly over selected original KV rows in one unsplit pass, without the dense path's history split/merge or tiled prompt. The 128-wide vector path and 256-wide `LLMX_D256` vector path are available. Each stream takes four selected tokens at a time, their ids and rows loaded before the first is absorbed, in the order it would take them one at a time. A selection longer than `sparse_one_part` (260 slots on each stream: 2080 at 256 wide, 4160 at 128, 260 in all for the generic kernel, whose streams are its subgroups) runs the build with parts (`kSparseParts`, kernel names ending in `_parts`), in which a stream sums `PART_SLOTS` (specialization constant 18, 256) slots from zero, the last time with a tail of up to 4 more, after which the streams merge and join the row's totals ([PRECISION](../PRECISION.md), Attention value sums). A shorter one runs the build without them, `PART_SLOTS` 0, whose bits the build with parts gives as well (`vulkan_all_sparse_parts` has a test's backend run it there). The length is the call's stride, a constant of the loaded model, so a server's warm-up makes the build a model runs. At width 256 the `_g2`, `_g3` and `_g4` builds take two, three or four query heads of one KV head a workgroup (the largest that divides the heads a KV head, a constant of each build), each head's arithmetic and token order that of the one-head build and every sum and product of the sparse builds `precise`, so no driver contracts the two builds apart, when the call's rows times heads over that count still give every compute unit a workgroup; fewer rows, a lone decode row among them, keep one head a workgroup, and so does `--kernels generic`, the plain and `_first` grouped builds, with parts and without, being the plan's `sparse_vec` rows (Kernel plan, below). That crossover was measured on a 60-compute-unit MI50 only, where 12 query heads of one KV head ran grouped at 24 rows (1.2 grouped workgroups a compute unit) 5% faster after a 16384-token history and 3% slower after 131072, faster from 32 rows on, and 15% slower at 16 (0.8). Empty selections write zero. `tests/sparse_attention.cpp` holds it to the same double-precision oracle as the CPU's.
- The embedded drafter's ops (docs/SPECULATIVE.md, section 7), held to the CPU id for id and bit for bit by `backend-vulkan`:
  - `argmax_rows` (`shaders/argmax_rows.comp`): each lane its first largest over its strided ids, then a tree to the lowest id of the largest, with a NaN anywhere, a largest that is not finite or an invalid prior id giving the row the invalid id. A row of more than `kVulkanArgmaxSlice` (4096) ids is reduced in two dispatches: a workgroup a slice of ids writes a partial (the value, the id, whether a NaN was seen) into a scratch of the call's, then a workgroup a row reduces the row's partials in slice order by the same comparison and applies the row's rules once, so the id is the one a single workgroup gives; a shorter row, or a call recorded without barriers, whose second dispatch could not follow its first, takes one workgroup a row. `argmax_part` is the same reduction with `cand` set, writing the row's candidate at its slot of a row of zeros in place of the id, and `argmax_pick` is mode 3, a workgroup a row over its candidates in slot order.
  - `embed_ids` (`shaders/embed.comp` built with `LLMX_DEVICE_IDS` and the weight-format define selected through the weight descriptor): `embed` reading its ids from a device buffer, a zero row for an id past the table.
- A DSpine or DFlash2 drafter's windowed attention and block ops (`docs/src/model-arch-qwen35.md`, A DSpine block and A DFlash2 block), held to the CPU by `backend-vulkan` (`tests/dspine_checks.hpp`, `--dspine` alone):
  - A view whose `KVView::window` starts one of its rows past position 0, every non-causal view with a window and every view with `KVView::first` set takes the window builds of `attention_vec.comp` (heads 128 and 256 wide) or `attention.comp` (other widths), built with `LLMX_WINDOW`: one head a workgroup, a dispatch for each window and `first`, the window read in the slot of `wg0`, each row's splits over its span and its tokens from its first position, the later of its window's start and the push constant `first`; such views never take the tile, flash or grouped builds, and every other build's module is unchanged.
    The push constant `open`, 1 for a non-causal call, has each row read from its own position minus the window through the block's last row (`hist + nq`), over caches of any side type, as a DFlash2 block's rows read their context and the whole block; at 2 (`KVView::tail_window`) every row reads from the view's end minus the window, as a DSpark block does, and a call does not mix the two.
  - `unit_rows`, `sigmoid_gate_rows`, `matmul_at_ids` (`shaders/unit_rows.comp`, `sigmoid_gate_rows.comp`, `matmul_at_ids.comp`): the GPU core's arithmetic, the sums in double over the fixed tree of `double_sum.glsl`, and the root, the quotients and the exponential formed in double and rounded once, since a driver's float ones are not correctly rounded; `matmul_at_ids` first gathers its head rows with `embed_ids` into a scratch buffer grown as calls need, reads a weight row a group at `w_stride` and adds a candidate's `add` entry to its double sum where `has_add` is set. They need `shaderFloat64`, which the device enables where it has it, and are refused without it. The head rows `matmul_at_ids` gathers lie in priced scratch and take turns there as on the GPU core.
  - `chain_pick` (`shaders/chain_pick.comp`): an invocation a chain, the CPU's walk, ties to the lower index.
  - `tap_weighted_rows` (`shaders/tap_weighted_rows.comp`): an invocation a (channel, row), the CPU's float steps in its tap order, its rows' tap lists bound as arguments; it needs no `shaderFloat64`.
- DeepSeek-V4.1's ops (docs/DEEPSEEK4.md, section 4.2), held to the CPU by `backend-vulkan` (`tests/deepseek4_checks.hpp`), first forms whose speed is step 10's:
  - The mHC ops: `hc_coeffs` (`shaders/hc_coeffs.comp`) and `hc_collapse_norm` (`shaders/hc_collapse_norm.comp`) one workgroup a row, each sum of squares a tree, the coefficients and the collapse in the CPU's order, the collapse writing its output's twin beside it where the row is whole blocks, as `rms_norm_rows` does; `hc_expand` (`shaders/hc_expand.comp`) one lane a (row, channel), every old stream read before a new one is written, so the output may be the stream.
  - `topk_rows` and `candidate_blocks` are one kernel (`shaders/topk_rows.comp`, mode 0 and 1), one workgroup a row: the k-th best key found four bits a round from the top by a radix select over counts of the row, so its workspace is the workgroup's at any row length, then the keys above it and the lowest-indexed ties at it, ascending, each placed by subgroup ballot ranks; both zeros are one key. In mode 0 an item is a score, a pick at or past the row's length is `UINT32_MAX` and the others are offset; in mode 1 an item is a block of `block_size` scores scored by its best, the block of the row's newest position pinned first, picks scoring -inf dropped and the rest padded with `UINT32_MAX`.
  - `compress_pool` (`shaders/compress_pool.comp`) one workgroup a group; `pool_write` (`shaders/pool_write.comp`) one lane a float into a view's pooled rows; `indexer_scores`' raw form (`shaders/raw_index_scores.comp`) one workgroup 16 rows by 4 heads and one block, the block's positions taken 128 at a time and their auxiliary rows and the queries staged 32 floats deep, each lane 4 queries by 8 positions in the CPU's d order (unfused under RADV, as the other dots), each lane's maxima in position order and the 16 lanes of a query merged by the CPU's rule (the first NaN, else the largest, the earliest position among equals); `indexer_scores` (`shaders/indexer_scores.comp`) one workgroup runs of max(1, 256 / heads) positions of a row, a lane a (position, head) dot and the head sum one lane's chain over shared memory, -inf at a position at or past the groups the row's position completes or outside its candidate blocks where they are given (and before `ceil(view_first(v) / tokens)` in the dedicated `LLMX_INDEX_FIRST` builds `indexer_scores_first` and `indexer_scores_tile_first` used when any view sets `KVView::first != 0`, leaving plain `indexer_scores` and `indexer_scores_tile` unchanged), a row's candidate ids spread over the lanes, each marking its block's positions in the run into the mask that then takes the row's reach in place, with no marking barriers where no candidate blocks are given; a call of at least 4 rows a view with keys a multiple of 4 and at most 128 wide whose work fills the device (`tile_fills_twice`) takes `shaders/indexer_scores_tile.comp`, one workgroup 16 rows by 32 positions of 128 invocations, each 2 rows by 2 positions, a run of the tile's rows reading one view decoding its 32 keys once into shared memory and staging each head's queries in turn, every dot the same chain in d order and the head sum in h order, so its scores are `indexer_scores.comp`'s bits; `sparse_attention_sink` as two kernels over the backend's scratch, a chunk of rows of at most 32 MiB at a time: `shaders/sparse_softmax.comp`, one workgroup a (row, head), keeps the named rows that name something in name order, each score one lane's multiply-add chain over the row read four blocks of words at a time with its codes through a shared table of the E4M3 and E2M1 values, and writes p by kept row and head, the denominator with exp(sink - max) and from head 0 the kept rows' first words and their counts; `shaders/sparse_columns.comp`, one workgroup eight columns of a row for every head, decodes those columns of the kept rows once into shared memory and gives a lane a head and two columns, or two lanes a head and a column each where the heads divide 32, each channel's weighted sum in name order. An id of `UINT32_MAX`, a kv id past the kv rows or an entry id at or past the groups the row's position completes names nothing; both kernels decode a row through `shaders/sparse_rows.glsl`, so the result is the one-kernel form's bit for bit. The pooled-row ops read their views through `views.glsl` in the device's 64-token blocks (`vulkan_attention.hpp`).
  - `model_format_qdq` and `model_format_pack` (`shaders/model_format_qdq.comp`, its code and scale rules in `shaders/model_formats.glsl`) one lane a value in workgroups of 256, each block's amax over shared memory in the CPU's order, a pack taking runs of four blocks, whose bytes are whole words, gathered in shared memory, a NaN coded as the CPU codes it (0x7F under FP8, a signed zero under FP4) and E4M3's 0x7F and 0xFF read back as NaN, the quotients by the scale correctly rounded by an integer division and the codes by exact comparisons, so the device stores the CPU's bytes; it needs subnormals kept and declares that control through the kernel table, and `implements` reports the two ops only on a device that keeps them, so a device without is refused at load by the op's name.
  - The sparse attention kernels and `indexer_scores` read packed rows through uint views of their kv and pooled bindings, a value its code times its block's scale (`FORMAT_VALUE`), their dots four blocks of words at a time through the shared code table (`FORMAT_DOT`, both in `shaders/model_formats.glsl`), and F32 rows as before when a source's format is f32.
  `sparse_softmax.comp` takes `views` 2 for entries without ids, the entry id then its index past the kv rows.
  `SinkTerms` ride the same two kernels: the softmax keeps a tail row's first word with the top bit set and dots it as F32, and adds `place_bias` after the scale where `biased` is set; the columns read a tail row's values as F32 and, where `gated` is set, add the gate, or its tanh where `gated` is 2 (`GateForm::tanh`, the argument clamped to 10 as `gelu.comp` clamps it), times the divided read into out with one fma, the CPU's order.
  With a tail the host refuses kv or tail rows of 2^31 words or more before it reads an operand, as the top bit is the tail's mark.
  - `route_experts` under `RouteRule::sqrt_softplus` or `RouteRule::sigmoid` takes `shaders/route_biased.comp`, the score form and its eps push constants (a nonzero `bias_stride` gives row r its own bias, r * bias_stride floats in), a workgroup of 64 lanes a row whose picks are exact argmax reductions over (score, id) by subgroup shuffles and whose sum runs in pick order on one lane, so its bits are the one-lane kernel's; `silu_mul` with a limit takes its `LLMX_CLAMP` build, and `norm_rope_partial` in another form its `norm_rope_partial_form` build (`LLMX_STREAMS` with `LLMX_FORM`). `moe_step` runs the base's ops for another rule or a clamp, the fused step having neither.
  - Only the format codes and the selections are the CPU's bits: RADV lowers `fma` unfused (docs/VULKAN.md), so the rest is held to 1e-5 or 1e-6.
- `memory_available()`: the device-local heap's budget less its usage from `VK_EXT_memory_budget`, enabled where the device offers it, or the heap's size without it; the budget is capped by the heap's ceiling (`Device::ceiling`), the budget it stated when this process last filled it, noted where a reading finds usage within `memory_kept()` of the budget and where an allocation fails (`Device::note_full`), and kept for the device's life. Under Windows the AMD driver states 95% of the heap as the budget whatever other processes hold, and the real figure only once this process nears it: on a Radeon VII (16.90 GB heap) with a browser holding part of the card, the budget read 16.04 GB until usage passed 12.9 GB, then 13.30 GB, where allocation stopped, and 16.04 GB again once the memory was freed. The ceiling keeps the figure that freeing hides, so after such a build the reading falls by what the card lacks, by which an automatic KV budget is cut and built again (`build_fitted`, [place](model-place.md)); without it the reading would return to 16.04 GB and show no fall. RADV and HIP on Linux state other processes' memory in every reading, so there the ceiling is noted only when the heap is really full. the small host-mappable device window is skipped. `resident_bytes` adds the padded copy an F32 product matrix whose rows are a multiple of 256 floats gets once a float tile reads it (`padded_f32`), both reading the shape from one rule, `pads_f32`; routed stacks and gathered tables are bound as they are. `probe_units` reads the units from the rise of this process's own `heapUsage` around fresh buffers, not from the fall of free memory: on an MI50 under RADV 25.0.7 the usage rose by whole 4 KiB pages in all 264 readings, 4 B to 64 MiB in any order, while free memory, which there is the kernel's count of the card, also fell by 8 KiB of page tables with the first buffers and still missed up to 21 pages of 64 dropped buffers 50 us after the drop and 3 at 945 us, so units read from it changed from start to start between 1 KiB and 2 MiB (issue 2904). The usage is read on the heap the buffers' memory type names, and a rise that is not whole pages of 4 KiB a buffer, as a count that lags gives, counts as no reading, which prices at 2 MiB. HIP states no use of the process's own, and its free memory moves in steps of 2 MiB with no lag at the start, so the ROCm backend reads that (24 of 24 readings alike on an MI50); no NVIDIA driver was measured. The usage of AMD's Windows driver and of NVIDIA's is open too: where it falls late after a free, or moves in steps, the units can still change from start to start, always to a price at or above the pages. `allocation_bytes` counts a buffer at the units `probe_memory` read, as `resident_bytes` and `scratch_bytes` do, so a fit counts each KV plane and state buffer as the heap takes it. `host_resident()`: the upload staging buffer and the ring of host-visible arenas, which live in host memory. `memory_is_host()`: true for an integrated GPU or a CPU device by its type (`host_memory_device`), whose device-local heap is the host's memory, so a server's automatic KV budget keeps the model's context there; a discrete GPU's memory is its own, whatever window the host can map. `scratch_bytes(w)`: the scratch passes of widths `w` grow, each buffer by its grow site's formula at the widest call (attention splits and the tiled kernel's parts within `attention_scratch_cap_`, the indexer's scores, the sink's rows, the selection state, split tile parts by `split_scratch_bytes`, an embedded drafter's widest product at its own rows among them, or the folding wide tile's totals for the widest float product or a float head's logits rows (`wide_fold_bytes`), routed slots and groups, the argmax slices, four twin slots at the 8-bit form), with the bounded MXFP4 copy on profiles that prefer integer dots, each at the units `probe_memory` read from the heap budget around fresh buffers; `reserve_scratch` makes and zeroes them in stream order before the first pass. `memory_kept()` is none: the `vulkan-scratch` check reads the heap's usage through a fitted model's passes and RADV grew it by nothing beside the buffers on an MI50 (0 bytes on the synthetic Qwen3 and on the deepseek4 fixture, against 35 MiB for a model whose scratch was made for one row), so the ceiling is noted only when a reading finds usage at the budget itself, a heap exactly full, or an allocation fails. That extra reserve is profile-based even when the model has no MXFP4 weights; float partials and attention merge state use the existing base reserve.
- `memory_total()`: the size of the largest device-local heap, whatever its budget says now.
- `allocation_limit()`: `Device::allocation_limit`, the device's `maxMemoryAllocationSize` (`VkPhysicalDeviceMaintenance3Properties`), and the smaller `maxBufferSize` where `VK_KHR_maintenance4` states it, so the KV fit never sizes one buffer the driver refuses.
- `memory_kept()`: the device profile's `driver_memory_kept`, for the device memory the driver takes beside the backend's own allocations: 96 MiB by default and 230 MiB on an R9700 under the AMD proprietary driver, each the figure measured on that driver plus half. On two R9700s at tensor width 2 under Windows, Qwen4-35B-A3B Q8_0's device-local usage passed the backend's allocations by 146 to 153 MiB in every run, past the default, which a fit with 113 MiB to spare took and ran out of memory on; a device and driver where nothing was measured keeps the default. The part of it that is code is the driver uploading to device memory when a kernel's pipeline is first made, which happens in a pass; the Radeon VII's Windows driver took 64 KiB for one pipeline and 256 KiB for another in a fitted Qwen3's first pass, and its code pool grows in steps of 16 MiB and more rather than by each pipeline's code: 15.94 MiB for the first builds of all 378 kernels and 48.00 MiB for 1100 other builds, 63.94 MiB for every pipeline the backend can make, where 375 kernels and 1094 other builds took 31.94 MiB, two steps less (RADV 15.75 MiB at 319 kernels), so the fit leaves the kept memory free beside the priced scratch and the `vulkan-scratch` roster check fails if the first and other builds together outgrow it.
- `decode_columns()`: the narrower of the Q8_0 decode kernel's widest build (`DeviceProfile::q8_decode_cols`) and the other row kernels' (`row_decode_cols`, else the eight-column build), each reading a weight once for its columns.
- `identity()`: the vendor and device ids and name, and the driver's name, information and version, which compiles the kernels, and `; relaxed numerics` under `--numerics relaxed`.
- `generic_kernels(on)`: turns every row of the plan off or back on through `plan_rows` (Kernel plan, below).
- `relaxed_numerics(on)`: sets `relaxed_` and resolves the plan's rows again (`plan_rows`), whose rows of another order `matrix_tile` and the routed tile read; on a device whose profile does not set `prefer_matrix` it changes nothing, and the first time it is turned on there it writes one note on stderr.
- `row_class(extent)`: a generated token is a class of its own; a longer extent's class is which of the profile's crossovers it has reached (the matmul tile of both type families at both row widths, the routed tile of every family and the attention tile) and, once it can take the tile, its split (`split_tiles_of`), so every extent from 449 on is one class.

## Dropped buffers

Ops bind a buffer's raw handle and keep no reference to it, so a buffer dropped while work recorded before the drop is still queued, such as the arena of a context dropped before its pass was read, cannot be freed at once (issue 1160).
`VulkanBuffer`'s destructor hands its objects to its `Device` (`bury`), which holds them until the ticket covering that work has retired: the last ticket taken, or the next one while a command buffer is open (`Device::recording`).
Each buffer makes its place in that list as it is made, so a drop takes no host memory and cannot fail into an early free.
The backend frees the retired ones (`free_graves`) when it reopens a ring slot, in `sync` and `memory_available`, and all of them at teardown, after which a drop frees at once, as it does before the constructor ends.
A tagged batch's close holds every free on its members from the first main submission to the last receivers' (`hold_frees`), so a drop there is kept and `free_graves` leaves what it has for the next call.
The hold is the card's and not the `Device`'s: every `Device` of the process on one card (by `deviceUUID`) shares its `FreeGate`, since the driver keeps one address space a card and process, and a second model or a drafter that freed there would hold the group's sum the same way (issue 2500).
Pools, pipelines and the device itself wait out a hold too (`FreeGate::give_back`), and so does the queue plan's probe of a backend opening on the card, before it resets its command buffer for each chain and as it goes; a close that begins meanwhile waits for them, which a card meets only as a backend opens or goes.
A backend that dropped a buffer in a hold and then stays idle frees nothing itself, so `memory_available`, and `make_buffer` where the device is out of memory, free what every `Device` on the card holds and no work reads (`free_card_graves`).
They ask the driver how far each such `Device`'s work has come (`Device::reached`), since an idle backend's ledger knows only what its own last wait saw; they do not wait for another backend's work, and what was dropped behind a command buffer still open stays.
A submission needs such an update where its own call maps memory, as the first on a queue does: RADV makes that queue's preamble command buffers inside it.
A buffer whose construction fails has no work to wait for, so it goes at once, but only after a hold's end where one stands (`free_unheld`).
The hold covers command buffer resets too (`Device::reset`): RADV's reset unmaps the stream and upload buffers that the slot's last recording outgrew.
Only the command buffers of the hold kernel (`shaders/hold.comp`) are reset outside it: each recording is the same one dispatch, so none outgrows its buffer and the reset frees nothing.
Before a close hands its submissions over, each member resets the coming slots of its rings whose work has retired (`reset_ahead`), so the slot opened right after it, mostly while the hold stands, needs no reset.
Two resets can still wait for the end of a hold, a few queue calls long: a slot that retired only after that, when the recording thread is a whole ring ahead of the device, and the next batch's receivers, whose queue calls the same thread makes after the ones held for.
Neither keeps a device waiting, and a reset let through there would hold the sum up for its whole bound.
amdgpu unmaps memory only after every submission of the process made before the unmap, and a later submission that needs a page table update waits behind it: a receiver submitted after such an unmap waited for the main stream that waited for it, until the sum gave up (issue 2487).
A close also makes every main submission, joined, before the first receivers': amdgpu runs a submission that lists another card's memory only after every earlier one that uses it there, so receivers queued ahead of a peer's main submission would wait for rows it could not start to send.
The hold covers a batch only if no sender is submitted before its close, so `tagged_sum` lists its collective as open before the first member's senders, and keeps the chunk flush off until the members' adds into the residual, the sum's last dispatches, are recorded.
A call that throws in between turns the chunk flush on again and leaves the batch open: the next submission closes it, the receivers of a member whose peer recorded no sender give up at their bound, and the collective tells it (`gave_up`).
An add that ended an idle device's short first chunk before that submitted the senders and their gates alone, and a free up to the next close then held its receivers behind those gates.
Where the device is out of memory, `alloc` and `alloc_weight` wait for the last submitted ticket and try once more if that freed any (`make_buffer`).
This is the GPU backend's `Graves` (`backends-gpu.md`) without a thread of its own, since the Vulkan backend reaches each freeing point on its recording thread.

## Kernel plan

The backend chooses its specialized kernels by the kernel plan (`docs/src/backends-kernel_plan.md`), with its tables beside `plan_rows` in the class and listed once in `tables`.
`rows_place:0` and `rows_place:1` take the paired Q8_0 decode build (variant 9, Decode builds, below) for a one-column chunk of Q8_0 rows of an even count of 2 to 16 blocks (`q8_half_blocks`), `rows_place:0` of `matmul_vec_q8` at f16 and `rows_place:1` of `matmul_vec_q8_i8` under int8 (`kInt8`); they need 64-lane subgroups and a profile whose Q8_0 decode builds take the reduction tree and the half-block order (`kQ8PairForms`), so of the tuned profiles only the MI50's under RADV has them live.
`select_kv:0` takes `kv_index_select_wide` for a selection of at most 16 rows whose key groups reach the profile's `select_wide_from` (`kLong`), and `delta_rule:0` takes `delta_rule_short` for a delta rule call whose views hold at most 8 rows each (`kShortRows`); every row gives the generic kernel's bits.
`rows_staged:0` to `rows_staged:2` take the wide float tile (`matmul_tile_wide`, `_wf16` and `_wbf16`) for an unsplit product of F32, F16 or BF16 weights of at least `kWideTile` input rows and outputs whose 128-square tiles give every compute unit one (`wide_tile_fits`, `kFills`), and never at `--dtype bf16` (`kBF16`), where the float tile splits every sum longer than 32 and the wide tile has no build; under `--kernels generic` such a product runs on the float tile, whose bits the wide tile's outputs are.

`rows_columns:0` to `rows_columns:4` take the few-column float tile (`matmul_tile_cols_q8`, `_k4`, `_k5`, `_k6` and `_wbf16`, a build named by its columns, `_1col`, `_2col`, `_4col` or `_8col`) for a split product at `--dtype bf16` of at most 16 columns, 8 with BF16 weights, on a device with 64-lane subgroups; the row and its K parts must be whole stages of 64 inputs (`gpu_plan::whole_stages`).
A K part of an odd count of 32-input steps, as at 640 or 1152 inputs, would begin inside a stage, so such a width keeps the float tile.
The narrowest build that holds the call's columns runs, and 9 to 16 columns run two tiles of 8; every reply token is such a call, and under `--kernels generic` it runs on the float tile, whose bits these outputs are.
`moe_step:0` takes the fused routed step (`vulkan_moe.hpp`, above) for a decode step of 1 to 64 rows (`kMoeStepRows`), at most 256 picks a row and input and feed-forward widths of whole 32-value blocks (`step_blocks32`) that `moe_build` fuses, which leaves to the row the conditions its call carries and keeps the expert count, the types and the GLU form, with the base's unfused ops (`Backend::moe_step`) as its twin, the pick `step_four`; it needs a device that routes by its last workgroup under a profile preferring the integer dot (`kStepRoute`), `prefer_integer_dot` resolves the rows again, and its launches are counted for 4 of the step's 24 builds, the route build of at most 64 experts at one row and at more and the Q4_K up and Q6_K down builds, the ones the plan twin's steps launch; `check_moe_step` holds every build, these four and the other 20, to the bits of the base's unfused ops at each type combination.
`index_scores:0` takes `indexer_scores_tile` for index scores of keys of 4 to 128 values in whole groups of four (`key_quads`) whose rows of a view in runs of 16 fill the device twice (`tile_fills_twice`, `kFills`), with the pick `index_tile` of the ROCm and CUDA row; the generic kernel scores a row a workgroup.
`attention_tile:1` to `attention_tile:5` take the paired build of the 128-wide prompt tile (`kAttentionPaired`, and `kAttentionPairedTwin` where it writes the int8 twin; specialization constant 18 of `shaders/attention_tile.comp`, or rows a lane in constant 9 of `shaders/attention_tile_lanes.comp`, whose module `lanes_module` gives in place of the kernel's own where the profile sets `attention_tile_lanes`) for a call whose paired workgroups of every part give every compute unit one (`kFills`), a row a cache's K and V sides in `kv_variant`'s order, the pick `tile_paired`, two f16 sides taking `attention_tile:4` under the need `kUnpackedTile` and `attention_tile:5`, the packed build, under `kPackedTile`, as `packed_tile_staging` says; under `--kernels generic` every prompt tile runs one 32-row tile a workgroup, with the same bits.
`attention_group:0` to `attention_group:11` take the grouped decode builds, 2 to 4 query heads of a KV head a workgroup, for a view whose history reaches the profile's `attention_group_from` (`kFills`), by head width (128 and 256 `attention_vec*_g2`, `_g3` and `_g4`, any other `attention_g4`) and cache sides, the pick `heads_grouped`; each names its builds without and with the int8 twin, and under `--kernels generic` every view takes one head a workgroup.
`sparse_vec:0` to `sparse_vec:3` take the plain and `_first` grouped builds of sparse decode attention over 256-wide heads (`sparse_attention_vec_d256_g2`, `_g3`, `_g4` and their `_first` twins), 2 to 4 query heads of a KV head a workgroup where those workgroups give every compute unit one, a row a cache's sides, the op and the call's numbers of the ROCm and CUDA rows (`docs/src/backends-gpu.md`, Kernel selection) with the pick `heads_grouped`: the call's columns are the heads a workgroup that fill the device, one where none do, and its outputs the tokens a row's head selects; under `--kernels generic` every row takes one head a workgroup, with the same bits.
`sparse_vec:0` to `sparse_vec:3` take a selection of one part, at most 2080 tokens, and `sparse_vec:4` to `sparse_vec:7` the same sides over a longer one, in the builds with parts.
A call of these three ops names its cache sides as its first two types (`side_type`).
`prompt_tile:0` takes the Q6_K cooperative-matrix tile (`matmul_tile_m6`, both heights) for a Q6_K f16 prompt product, and `routed_tile:0` and `routed_tile:1` the routed builds (`matmul_tile_m4_routed`, `matmul_tile_m6_routed`) for a routed Q4_K or Q6_K f16 prompt product, with the picks `coop_tile` and `routed_coop_tile` of their own, since the ROCm matrix rows' picks are exact Q4_K tiles; they need a profile preferring the matrix tile (`kMatrixTile`).
They are rows of another order (`Tier::order`), since the tile rounds X to binary16 where the float tile they replace reads it in F32, live under `--numerics relaxed` alone, by default and under `--kernels generic`, each naming its build's frozen F16 budget (`Budget::mma_q4k`, `mma_q6k`; `docs/PRECISION.md`, section 9b); the plan twin passes over them.
`attention_tile:0` takes the matrix prompt tile `attention_tile_mma` for a 128-wide prompt over f16 K and V that no integer-dot tile reads next (`kInt8` unset), at any size, the pick `coop_attention`; it needs a device with the matrix product whose profile sets `attention_matrix` (`kMatrixAttention`).
It is a row of another order, since it rounds Q and the probabilities to split f16 parts and never splits a history, live under `--numerics relaxed` alone and measured by hand against HF (`Budget::by_hand`; `docs/PRECISION.md`, Split-f16 prompt attention on the Vulkan matrix unit), so by default and under `--kernels generic` those prompts take the split tile, paired by `attention_tile:4` where it fills the device.
The select and delta rule rows reuse the op, the pick and the call's numbers of the ROCm and CUDA rows: a delta rule call's rows are its views, its width the V head's and its outputs the most rows a view holds.
A row names the build it launches, the kernel's id times `kVariants` plus the variant, plus one (`planned`), since the paired build is a variant of the kernel the generic path launches.
`plan_rows` resolves each table's live rows when the backend is built and when `generic_kernels` or `relaxed_numerics` changes: a row of the generic kernels' bits is live unless `--kernels generic`, and one of another order under `--numerics relaxed` alone, and a row that needs a wave size, Q8_0 decode forms, step routing or a profile preferring the matrix tile or setting `attention_matrix` the device lacks, is never live there.
A call site asks its table (`took`), which counts the row, and holds its rule id (`Ruled`) over the dispatches the row launches, so `dispatch` counts each launch of a row's own build under that row; `take_kernel_paths` gives the live rows, the calls and the launches by build name (`kernel_variant_name`, as `rows_place:0 matmul_vec_q8_1col_paired`), as the ROCm and CUDA backends do.
`dispatch` also counts every build's launches, which `vulkan_take_launches` hands the plan twin by build name with the launches off the storage offset alignment as a count of their own, and `vulkan_row_at` and `vulkan_kernel_name` give it the rows and their builds' names.
The wide Q8_0 row kernel `matmul_row_q8w`, which `row_plan` gives an even count of at least 8 blocks, is no plan row: it is the generic row kernel's own layout for that shape, chosen from the shape alone as Q4_0's paired lanes are, and it serves the same rows under `--kernels generic` with the same bits, which `backend-vulkan` holds (docs/KERNELS.md).
The routed narrow tiles are no plan rows either: the integer tile's 16-column build and the MXFP4 float tile's narrow build are the generic tile shaders' own column blocking with the 64-column builds' bits (`docs/src/backends-kernel_plan.md`), as the ROCm and CUDA backends' narrow routed builds are, and they run under `--kernels generic` too.

## Decode builds

NVFP4 row products use a dedicated module with the shared decoder and weight-scale operands. Grouped and routed calls retain the existing row maps and reduction. Numerical and performance evidence is summarized in [STATUS](../STATUS.md).

The Q8_0 row module describes each pipeline with `VecBuild`: columns per
subgroup, rows, load steps, reduction forms and adjacent column groups.
Variants 0, 1 and 2 are the wide, one-column and grouped builds; variants
3 through 6 hold 2, 4, 16 and 32 columns respectively, the last using two
groups of 16. Variant 1 takes two rows and one load step; variants 7 and 8
are the other one-column builds, one row and four steps and two rows and
two steps. `one_column_build` gives a one-column chunk variant 1 for rows
narrower than the profile's `q8_decode_narrow_below`, else variant 7 when
the call computes fewer output rows than the knee of its activations' width,
its projections' rows together and, routed, times its entries, else variant
8 over 8-bit activations and variant 1 over 16-bit ones; the knees are the
profile's `q8_decode_two_rows_from` and `q8_decode_one_row_below_16bit`.
Variant 9 is the paired one-column build: two rows a subgroup half, each
32-lane half taking its own rows, which a plain call (`matmul_group_impl`, not
a routed one) takes in place of the one-column build `one_column_build` gives
where the plan's `rows_place` rows take the chunk (Kernel plan, above): the
half-block order and the transposed reduction on 64-lane subgroups, and an
even block count of at most 16, so a half's 32 lanes cover the row. Lane l works as lane l % 32 does in the other builds, so
a row's lanes, blocks, products and accumulation order are theirs, and the
reduction's first five levels pair lanes inside a half as theirs do; their
sixth level adds the other half's +0, since those lanes have no block, so the
paired build skips it and keeps every bit (a lane's partial starts at +0 and
is never -0, so no sum is -0 either).
Variants 10, 11 and 12 (`kVecFewerRows`) hold 8 columns with fewer rows a
workgroup: 8 columns and 2 rows; 4 columns and 2 rows in two column groups on
adjacent workgroups; 4 columns and 1 row in two groups. `filling_build` gives
a chunk of 2 to 8 columns the first of its own build and these three whose
workgroups holding columns number at least two a compute unit over 8-bit
activations and one over 16-bit ones, else variant 12; a column group past
the chunk's columns returns at once and is not counted. The factors and the
fallback live in that one function, and the measurement that chose them is in
[STATUS](../STATUS.md).
An F32, F16 or BF16 decode call (`is_values_row`) goes in one dispatch
(`for_each_column_chunk`): as few chunks of at most the widest build's columns
as give two busy workgroups a compute unit, each chunk in the narrowest build
holding it, or in the one-row wide build where only its rows a workgroup give
that, else a chunk a column in the one-column build; the chunks need not
hold the same count, the first ones holding a column more, and each column
keeps the one-column build's bits in every build. A call that fills the device
in one chunk keeps its widest build, so a router of 512 rows does.
No other kernel has a variant 7 to 12 pipeline but the two-row kernels' builds (below); other slots stay empty, since
a pipeline is built on its first dispatch. Specialization constants 0, 9, 10, 11, 13 and 16 carry these
properties, 16 being the halves (`HALVES`). Constant 12 selects half-block order, fixed by the device profile
for every build; the transposed reduction is allowed only where the subgroup
uses its expected reduction pairs. These choices preserve a column's bits
across build widths.

The two-row kernels use constants 0 and 9 for columns per lane
and rows per cluster. Their first three variants are the one-row wide,
one-column and grouped builds, followed by the two-row builds: two rows with
2, 4 and 8 columns and four rows with 16 (`kRowBuilds`). Variant 7 is the
two-row one-column build, which Q1_0's and MXFP4's one-column calls take and the other one-column calls where `cluster_rows` gives two (named `_1col_2row`), variant 11 the four-row one-column build (named `_1col_4row`, and `_1col_4row_tree` for Q1_0, which takes it where `cluster_rows` and the transposed reduction allow), and variants 8, 9 and 10 (`kRowGroupedByWidth`) the
grouped two-row builds, the plain builds of 4, 8 and 16 columns reading their
columns through a grouped routed call's runs. Constant 8 marks grouped
execution (`grouped_build`). `grouped_variant` gives a grouped call the
narrowest of them holding its entries an expert on average, within the
profile's `row_decode_cols` and, for the K-quant formats, 8 columns,
wherever `column_builds` gives the kernel's plain calls the two-row builds,
and the one-row grouped build elsewhere. A plain chunk computes every column
its build holds, so its column loop has no branch, while a grouped run, often
narrower than its build, stops at its entries. Constant 17 (`TREE_CLUSTER`, `row_tree_cluster`) is the
cluster width whose reduction those builds transpose where the profile sets
`row_decode_tree`: the cluster width a long row of the kernel takes on the
device, so `column_builds` gives them only rows of that width and a row of
another width takes the one-row builds. All pipelines receive the
shared specialization entries; a module ignores those it does not declare.

`for_each_column_chunk` takes every whole chunk of the widest supported build in
one dispatch once the columns fill two, then chooses the narrowest build that holds any remainder,
each Q8_0 chunk of 2 to 8 columns passing through `filling_build`; an F32,
F16 or BF16 call is one dispatch cut as above.
Successive Q8_0 capacities double, so a final chunk fills more than half its
build. A single-group build checks columns beyond that first half; a
two-group build checks each group's count. Two-row builds of the other
kernels compute every column they hold and use the same half-fill rule.

## Instruction-count checks

`tests/backend_vulkan.cpp` checks the driver disassembly when `--isa DIR`
is requested. It counts ordinary multiplies, rounded multiply-adds, fused
products, ordinary adds and shuffled adds. RADV's integer address division
uses a reciprocal scaled by `0x4f7ffffe`; its recognized normalization and
restore multiplies are excluded from matrix product counts. Planted
instruction sequences hold this exclusion to the matching register chain.
An instruction the driver schedules inside the sequence is passed over when it names none of the sequence's registers and breaks it when it names one.

The Q8_0 expected counts follow each build's recorded shape. Products repeat
for its load steps, the single-step tail after paired steps, partially filled
column groups, and the half-block-order path for even block counts. Each
copy retains the one-column build's ratio of fused to unfused products.
Without transposed reduction, each row and column uses the baseline
reduction and one residual add. With it, R rows and C columns use
`R * C - 1` pairwise adds and one add for each reduction level above
the base-two logarithm of `R * C`, plus one residual add per 64 values; the driver may express
those reduction adds as shuffled or ordinary instructions. The paired build
takes five reduction levels, so one add fewer for each row than a one-column
build of its rows with all six.

Other row builds must retain the baseline counts or whole additional copies
of one column's products, depending on whether the compiler unrolls the
column loop. A compiler that copies the loop's body fewer times than the
build has columns and keeps the loop leaves fewer copies, the most equal copies its excess divides
into, each no more than the one-column build, the same copy in every such build of a kernel,
the grouped build's included. A kernel listed in `cross_row_exceptions`, `matmul_row_k`
on an R9700, passes only at its listed one-column and copy counts and is printed with them,
its cross-row arithmetic held by decode-column identity (docs/TESTS.md, backend-vulkan).
Dumps of AMD's own Windows compiler are held to the ranges docs/TESTS.md gives where its unrolling leaves no whole copies.
Builds of the same row count keep whole copies and the baseline
fusion ratio. Across different row counts, the weight-operation equation applies
only when the kernel declares no whole-row repair. A repair loop may remain
rolled in one build and be copied in another, so static counts cannot establish
its dynamic work. Those comparisons require the same operation kinds and an
established per-column increment from equal-row builds, and are reported as a
separate tally. The declaration comes from the kernel source metadata, never
from a checker whitelist of kernel or driver names.

Focused Q2_K and Q3_K numerical tests cover flagged-scale repair and nonfinite
reduction repair with five distinct weight rows, exact and partial column
batches, per-row reconstructed-input bounds, output guards and bitwise equality
to the signed one-column results. Where available, timed kernel names establish
which builds ran. Without timestamps, the test reports numerical coverage only.
The tree-overflow fixture proves its input conditions on the host; it does not
count hardware branches. These checks detect count changes, not every
reassociation: the separate
decode-column identity checks hold results across widths and tails, as
described in docs/TESTS.md.

## Finite activation range repair

`xquant.glsl` keeps the activation packing and its scale arithmetic together.
`xquant.glsl` normalizes extreme finite blocks before division, uses a representable scale and restores the scale and scaled sums as bits so gradual underflow does not depend on the producer shader's floating-point mode.
The scale and the reciprocal take correctly rounded multiplies and adds alone, never a division or an fma (`xq_div`, the peak times the correctly rounded 1 / levels; `xq_rdiv`, levels times four Newton steps from a seed of the significand's bits, then the exponent), so a twin is one function of its floats in every module, preserving or ordinary, on any conforming driver; the CTest `twin-quotients` bounds them against the IEEE quotients. A twin the K3 table drops is requantized by `quantize_x`, which must then give the producer's words. A table's values and the word-wise input share one ordinary-block check before their vector overload calls the scalar bit-shift routine; the scalar range arithmetic has one implementation.
The packed-twin probe passes on the MI50. `shaders/float_controls.glsl` gives the Q8 row and integer-dot consumer modules 32-bit denormal and signed-zero/infinity/NaN preservation. Device creation queries both properties; only devices reporting both select these modules, and other devices keep their existing modules. The selection changes no kernel layout, column build or decode-order specialization. The preserved Q8 row variants request their fused products explicitly into a precise accumulator, since enabling the modes can disable the driver's implicit contraction and change ordinary logits. The preserved Q8 integer-dot vector variant keeps a precise accumulator and separate scale product, integer-dot product and addition; explicitly fusing those operations failed ordinary-input identity on the MI50. The native packed-activation test also holds these consumers to the ordinary modules' bits on normal inputs across row and column tails; any disagreement fails the gate on a tested driver. Under `exact_forms` it holds both to a double reference instead. The integrated native regression passes on Radeon, including fallback execution with unsupported modes explicitly refused. Radeon and MI50 whole-model identity pass on the pinned four small quants in both cache types, and STATUS records the timing gate. Preserving the packed producer does not imply that every consumer on every device preserves tiny results.
Native tests pass on Windows and Linux, and identity against main holds on the CPU, the Radeon VII and the MI50s for the four small quants and for 8B Q8_0 in both cache types, and for 30B-A3B Q4_K_M once F32 rows kept the ordinary module; STATUS records the gates and the cost.

### Dtype range checks

The F16 implementation is held to binary16's finite input range, including subnormal and normal boundaries and the largest finite input, following PRECISION section 9. Its row and tile kernels carry no branches, extra integer sums or scale-order choices solely for preserving original F32 input range. Q4_0's scaled dot and offset subtraction use an explicit rounding order so zero weights cancel and decode batch widths agree. Q6_K still centers integer weights before its dot. The 16-bit twin holds two bytes per activation and eight bytes per block of 32 for its scale and whole scaled sum, 2.25 bytes per activation in total.

Explicit F32 retains the original extreme-input checks on both rows and prompts, independent unit-weight and zero-row fixtures, all six matrix calls, negative scales and cancelling minima, three half weight scales and dispatch witnesses. The optional float-preservation modules remain selected through the existing owner; unsupported devices take their ordinary modules. Tests of the activation representation itself still cover its wider input range. These unit checks complement the independent HF comparisons and matched performance gates described in [PRECISION](../PRECISION.md).

## Shader notes

The design notes the shaders' own comments held before they were cut to a sentence or two, kept as the kernels' authors wrote them; each shader's comment names the part that matters at the code and points here.
The kernels' measurements are in `docs/VULKAN.md`.

### `src/backends/vulkan/shaders/attention.comp`

From the comment at line 2:

- Causal GQA over every view of a batch: one workgroup per (batch row, block of heads, split), a split being a range of the row's history and a block up to four query heads that read one KV head.
- The workgroup loads each token's key and value once for its block, since a long history's cache outweighs the weights a decode step reads.
- Each head's arithmetic is what it would be alone: the split's tokens go round robin to the subgroups with an online softmax per head, and the subgroups merge through shared memory one head at a time; with several splits each state goes to scratch for attention_merge.
- Row b of a view attends through its hist + b.

### `src/backends/vulkan/shaders/attention_merge.comp`

From the comment at line 2:

- Merge the split attention states of one (row, head): the maximum and sum across splits, then the accumulation rescaled to them; a split with no tokens carries -inf and zero.
- Each split's maximum and sum are read once into shared memory and its weight formed once, so a lane's column sum reads only independent loads; the sums run in split order, as one lane reading every split would take them.
- The row is found through the view table, since a dispatch's rows need not be a prefix of the batch.
- With `quant` set the output's 16-bit twin is written beside it, laid out for the call's rows (`xrows`), since one call's narrow rows may take a dispatch and merge for each grouping, and its 8-bit twin in the integer-dot tile's block-major layout when `major` is set, as the tiled kernel writes it.
- A lane takes splits lid, lid + 256 and so on, in chunks of 1024 weighed one after another in split order, so any number of the tiled kernel's parts merges with the bits of one pass over them.

### `src/backends/vulkan/shaders/attention_flash.comp`

From the comment at line 2:

- Non-causal attention of a vision encoder, heads 64 or 72 wide over f32 caches: one workgroup per (tile of 64 query rows of one view, head), in FlashAttention-2's shape.
- A group of eight lanes takes rows r and r + 32 and holds their queries, scaled, and their outputs in registers, lane c owning dimensions 4c + 32k (and 64 + c of a 72-wide head).
- Keys and values pass through shared memory 16 at a time.
- Scores go eight keys at a time: each lane's partial dot over its dimensions, then a butterfly over the eight lanes that leaves key 8g + c's score in lane c; the online softmax is F32, and each key's weight reaches the weighted sum by shuffle from the lane that scored it.
- Each tile's weighted sum and weight total start from zero and join a block total, itself started from zero every 16 tiles (256 keys) and folded into the running total at the block's end (docs/PRECISION.md, Attention value sums).
- Every loop has a constant count and is unrolled, so no private array is indexed at run time and no driver spills one to scratch.
- A row's arithmetic is the same in any tile and any dispatch, so a call cut into pieces gives the bits of the uncut call.

### `src/backends/vulkan/shaders/attention_tile.comp`

From the comment at line 2:

- Causal GQA for a wide pass over every view of a batch: one workgroup per (tile of 32 query rows of one view, head), or in the paired 128-wide build (specialization constant 18, `PAIR`, the kernel plan's `attention_tile` rows) per two tiles, the head's K and V streamed through shared memory in tiles of TK tokens.
- Row b of a view attends through its hist + b; tokens past that are masked and later tiles are not read.
- Where the first row of a 32-row tile ends within a tile of tokens or before it, a second copy of phase two has each row add the tokens before its end alone, since its weight of 0 on a cached inf or NaN would make the row NaN (issue 2266); every other tile takes the copy without the test.
- That copy asks once a run of 32 dimensions with one row a lane, and once a row and token around the runs in the paired build, which is the faster there on an MI50 (issue 3467, docs/DEVICE-TUNING.md); the sums and their order are the same.
- Compiled with `LLMX_RUN_TESTS` the paired build asks once a run too: the modules `attention_tile_run_tests` and its cache-type variants, which every 128-wide build takes under AMD's and NVIDIA's own drivers, where the profile clears `attention_tile_row_tests`; `tile_module` in `vulkan_kernels.hpp` is the one place that chooses a module in place of a kernel's own.
- The head width is fixed at 128, or at 256 in the LLMX_D256 build, whose K and V tiles hold 8 tokens so both fit 16 KiB of shared memory; other widths take the per-row kernel.
- Workgroups are laid out view by view, so a tile never straddles two views.
- Eight lanes share a query row, lane l owning dimensions 32k + 4l .. 32k + 4l + 3, so a row reads a staged token as contiguous 128-byte runs.
- The paired 128-wide build gives each lane two query rows of one tile, rows i and i + 16, so each K and V value read from shared memory serves both; each row keeps a lane's own operations in the same order and stops at its own tile's end, so its bits do not depend on the pairing.
- A workgroup whose second tile holds no row, a view of 32 rows or fewer or a view's last 32, takes one row a lane, so all its subgroups work; the workgroup's rows are the function of `attention_tile_rows.glsl`, included once for each layout.
- In the paired build the eight lanes of two rows skip phase one and two in the tiles past those rows' last token, or with `LLMX_RUN_TESTS` past their 32-row tile's, but still take the subgroup barrier between them, which the AMD proprietary compiler emits as a workgroup barrier; a row the view does not have sees no token.
- The butterfly over a row's partial dots is written out step by step (`ATTN_BFLY`), every index a constant: the AMD proprietary compiler left its inner loop rolled and kept the partial dots in scratch memory.
- A staged token is DIM / 4 words and lane l's word of run k is 8k + l; with the lane taken by a mask the driver folds each word's address into its read.
- TK sets where the online softmax rescales, so it is a constant of the head width, never of the batch.
- Per K tile: partial dots eight tokens at a time, a butterfly that finishes the sums and deals one to each lane, then one online-softmax step per tile, and the probabilities through shared memory for the weighted sum of V.
- With nsplit above 1 the history is cut into parts of `chunk` tokens from position 0 (the profile's `attention_tile_part`), a workgroup per (tile, head, part), each writing its rows' maximum, sum and unscaled accumulation for attention_merge; parts start at multiples of TK, so a row whose tokens lie in one part walks exactly the unsplit steps.

### `src/backends/vulkan/shaders/attention_tile_lanes.comp`

From the comment at line 2:

- attention_tile.comp's tile in another form, which a profile setting `attention_tile_lanes` (the R9700) takes in place of attention_tile.comp's builds, and the only source of the packed build `attention_tile_kv16_packed`; devices whose profile leaves it unset, the MI50 and the Radeon VII, run attention_tile.comp's modules and specialization constants. Its rows are `attention_tile_lanes_rows.glsl`.
- Causal GQA for a wide pass over every view of a batch: one workgroup per (tile of 32 query rows of one view, head), or in the paired 128-wide build (the kernel plan's `attention_tile` rows) per two tiles, the head's K and V streamed through shared memory in tiles of TK tokens.
- Row b of a view attends through its hist + b; tokens past that are masked and later tiles are not read.
- Where the first row of a 32-row tile ends within a tile of tokens or before it, a second copy of phase two has each row add the tokens before its end alone, since its weight of 0 on a cached inf or NaN would make the row NaN (issue 2266); every other tile takes the copy without the test.
- The head width is fixed at 128, or at 256 in the LLMX_D256 build, whose K and V tiles hold 8 tokens so both fit 16 KiB of shared memory; other widths take the per-row kernel.
- Workgroups are laid out view by view, with `(KV head, part)` outer and `(tile, query head of the group)` inner, so a tile never straddles two views and the tiles and query heads that run together read one KV slice from L2.
- Eight lanes share a query row, lane l owning dimensions 32k + 4l .. 32k + 4l + 3, so a row reads a staged token as contiguous 128-byte runs; Q and O are read and written as `vec4`.
- The paired 128-wide build gives each lane `SPEC_ROWS` query rows of one tile (specialization constant 9: 2 at 256 lanes, or 4 at 128 lanes where the profile's `attention_tile_per_thread` is 4; constant 10 is the lanes), so each K and V value read from shared memory serves all of them; each row keeps a lane's own operations in the same order and stops at its own tile's end, so its bits do not depend on the pairing.
- f16 K and V are staged as `vec4` floats (16 KiB) or, in the paired `attention_tile_kv16_packed` build that the plan row `attention_tile:5` takes where `packed_tile_staging` holds, as packed `uvec2` half pairs (8 KiB), so `--kernels generic` never stages packed; a row's bits are the same either way under exact forms, which the staging requires, since without them a driver may contract the packed build apart.
- Phase one's partial dots and phase two's weighted sums are attention_tile.comp's expressions, or explicit `fma()` where the profile asks for exact forms (specialization constant 18, `FMA_FORMS`), whose `NoContraction` would otherwise split each multiply-add into two roundings; a profile without exact forms keeps attention_tile.comp's bits.
- A workgroup whose second tile holds no row, a view of 32 rows or fewer or a view's last 32, takes one row a lane, so all its subgroups work; the workgroup's rows are the function of `attention_tile_lanes_rows.glsl`, included once for each layout.
- A tile's subgroups past their own last token skip phase one and two; the probabilities move by subgroup operations, so no barrier stands between the phases.
- The butterfly over a row's partial dots (`attn_bfly`, `subgroupShuffleXor`) is unrolled, every index a constant: the AMD proprietary compiler left a rolled loop's partial dots in scratch memory.
- A staged token is DIM / 4 words and lane l's word of run k is 8k + l; with the lane taken by a mask the driver folds each word's address into its read.
- TK sets where the online softmax rescales, so it is a constant of the head width, never of the batch.
- Per K tile: partial dots eight tokens at a time, a butterfly that finishes the sums and deals one to each lane, then one online-softmax step per tile, and each probability reaches the lanes of its row by `subgroupQuadBroadcast` for the weighted sum of V.
- With nsplit above 1 the history is cut into parts of `chunk` tokens from position 0 (the profile's `attention_tile_part`), a workgroup per (tile, head, part), each writing its rows' maximum, sum and unscaled accumulation for attention_merge; parts start at multiples of TK, so a row whose tokens lie in one part walks exactly the unsplit steps.

### `src/backends/vulkan/shaders/attention_vec.comp`

From the comment at line 2:

- Causal GQA for rows that attend one at a time (decode and short prompts), as attention.comp computes it, for heads 128 wide, or 256 wide in the LLMX_D256 build.
- One workgroup per (batch row, block of heads, split), a block being the HG query heads of one build (LLMX_G2, LLMX_G3, LLMX_G4) or one head, all reading one KV head.
- A token's key and value are read by 16 lanes, or 32 at width 256, eight values each in one load, so a subgroup reads several tokens at once; each such group of lanes keeps its own online softmax over the tokens it takes, and the groups merge in a fixed order at the end.
- The parts a row's history splits into follow from its length alone, as in attention.comp, so a row computes the same whatever else is in the dispatch.

### `src/backends/vulkan/shaders/causal_conv_silu.comp`

From the comment at line 2:

- The linear attention's causal conv of four taps, then SiLU, over every view of a batch (backend.hpp, causal_conv_silu), in one dispatch.
- An invocation takes one channel of a chunk of up to `chunk` rows of one view, the workgroups' second index naming the chunk, and walks the rows through a window of the last three raw values: out[row][c] = silu(sum over tap j of w[c][j] raw[t - 3 + j][c]).
- A view's first chunk reads the rows before it from slot src's carried rows, rows before the sequence's start being zero, and leaves the view's last three raw rows in slot dst once it has read them, so no other invocation touches a view's carried rows.
- The sum is one fused multiply-add chain in tap order, the CPU's, so a row computes the same however its view is cut into chunks and whatever else is in the call.
- The table (vulkan_backend.cpp, state_table) holds the view count, then per view its first batch row, rows, history length, source slot and destination slot, then per chunk its view and first row within it.

### `src/backends/vulkan/shaders/clamped_relu_sq.comp`

- `dst[i] = relu(cap * tanh(src[i] / cap))^2` (`Op::clamped_relu_sq`), preserving NaN as `std::max(y, 0.0f)` does on the CPU, with its `LLMX_PRESERVE_F32` twin and flat 16-bit activation twin when `n % 32 == 0` (`xquant.glsl`).

### `src/backends/vulkan/shaders/delta_rule.comp`

From the comment at line 2:

- The gated delta rule (backend.hpp, gated_delta_rule; docs/QWEN35.md, Linear attention): the L2 norms of q and k, the gates, and the per-token recurrence.
- One workgroup per (view, V head j, block of 32 V columns): eight consecutive lanes hold one column, each of them rows part, part + 8, ... of the head's k_dim x v_dim matrix in registers, read from slot src (zero at length 0) and written to slot dst.
- The view's tokens go in blocks of TB: the whole workgroup reads a block's q and k rows of K head j mod k_heads, norms them, and makes each token's beta and decay and stages its v values into shared memory, then every column runs the block's tokens.
- Per token, in HF's order: the matrix decayed, m from the decayed matrix, d = beta (v - m), the rank-1 write, then o from the updated matrix; o of a token and m of the next are both sums over the matrix after the token, so their butterflies run together, each the sum it would be alone.
- Every sum is a lane's fused multiply-adds in row order, then one butterfly over eight lanes, the same arithmetic for every row whatever else is in the call, so a sequence gives the same bits alone, batched or cut into passes; the decay is 0 below 2^-126, so no driver's denormal handling decides it.
- The view table (vulkan_backend.cpp, state_table) holds the view count, then per view its first batch row, rows, history length, source slot and destination slot.

### `src/backends/vulkan/shaders/gated_rms_norm.comp`

From the comment at line 2:

- One workgroup per (row, head): dst = x * rsqrt(mean(x^2) + eps) * w * gate(z) over the head's dim values, w shared by every head. The uniform `NormGate` selector chooses SiLU (default) or sigmoid in the same dispatch and activation-copy path.
- The sum of squares is a lane's fused multiply-adds, then the fixed-order tree of `tree_sum.glsl`, so a head computes the same in every build and beside any other rows.
- With `quant` 1, dim is a multiple of 32 and the output's 16-bit twin is written beside it (xquant.glsl); with `quant` 2 the integer-dot tile reads the rows next, and a lane writes four values of the twin at a time.
- dst may be x: every value is read for the sum before the barrier, and after it each lane reads and writes only its own values.

### `src/backends/vulkan/shaders/hold.comp`

A held queue's wait between submissions: one invocation reads the release
counter, with a volatile load where the push constant's bit 1 is set and
with `atomicAdd(released, 0)` otherwise, each in a loop of its own and the
load through a second, volatile declaration of the same binding, until it reaches the hold's sequence
(compared as a signed difference, so the counter may wrap), or until the
low word of `clockRealtime2x32EXT` has advanced the push constant's ticks
from the first read. Neither read does everywhere: on the Radeon VII under the
AMD Windows driver the load never sees the host's write even in
device-uncached memory, so setup takes the atomic, which `--hold` times at
p50 0.15 ms and p99 0.49 ms per release; on two R9700 cards under the same
driver the atomic missed the release, the hold was refused and decode ran
at the idle clock, while the load sees it at p50 0.15 to 0.16 ms and p99
0.30 to 0.34 ms; on two MI50s under RADV in the image of `docker/Dockerfile`,
with device-uncached memory, setup takes the load, at p50 0.06 ms and p99
0.12 to 0.17 ms.
Where the third push constant's bit 0 is set, as for the backend's own holds but not the expert ring's, which keeps the atomic, a hold its release ends writes the ticks it had spun to the word after `bounded`, which `hold_seen` reads.

### `src/backends/vulkan/shaders/flag_push.comp`

The sender side of a tensor group's flagged sum (docs/TENSOR-SPLIT.md), in the kernel table as `K_FLAG_PUSH` with one array binding of 16 peer inboxes (`kFlagPushCounts`), which the tagged regions alias, so it and `K_FLAG_RECV` stay within the 32 push descriptors every device guarantees; no product call dispatches it yet, and `vulkan-sum` holds it to the oracle on one device.
A workgroup handles group g of 256 floats: mode 1 stores the member's rows into each peer's inbox row `epoch & 7`, mode 2 writes the epoch into group g's flag word of each peer and the member's own-rows word, and the host records the two as separate dispatches with the write-back barrier between them, so no flag is seen before its rows.
Mode 4 sends group g only to the member owning its share (`g / Gc`), and mode 8 first waits for the own receiver's ack of `epoch - lag`.
Mode 16 is the tagged mesh sum for small sums: group g's C slots, each three floats and the epoch, go in one 16-byte store each into every peer's tagged row `epoch & 7` (16 regions on the inboxes' binding, which the caller binds to the tagged regions for this mode, a fixed stride of `slots` slots whatever n is, so a tag word under one n is never payload under another), floats past n as zeros, then the own rows' epoch; it writes no flag word and needs no second dispatch or barrier, as a slot carries its own epoch.
Control word 0 holds the generation of the last batch that aborted: a dispatch of batch `gen` that finds it stores nothing, and a wait that passes its cap (device-clock ticks, bounded with `clockRealtime2x32EXT`) writes `gen` there, so one timeout stops every later store and flag of the batch while a later batch, of another generation, runs unaffected.
Epochs compare by signed difference, so they may wrap.

### `src/backends/vulkan/shaders/flag_recv.comp`

The receiver side, `K_FLAG_RECV` (`kFlagRecvCounts`: residual, kept rows, own rows, control words, gathered share and 16 inboxes, or with keep 8 the 16 tagged regions bound there instead), for epochs `base + 1` to `base + E` of batch `gen`.
Each group first sets its ack to `base`, which releases the own sender's first epochs whatever an earlier, aborted batch left; then per epoch it waits for the own-rows word and every peer's flag, rereading the abort word every 16 spins, sums `((p0 + p1) + ...) + p(W-1)` exactly as `sum_rows.comp`, adds it to the residual or writes it over it, optionally keeps it, and acks the epoch.
Groups in `[own_lo, own_hi)` sum all members' rows and with keep 4 write the sum to the gathered share for the all-gather; the others take the owning member's share, so mesh and two-shot sums are the same kernel.
A timeout writes the batch's generation to the abort word and returns without writing the residual or the ack.
Keep 8 receives the tagged mesh sum, groups of at most 256 slots, one a lane: each lane polls its slot of every member in member order, the own rows from `own` once the own rows' word reaches the epoch, accepts a slot holding its epoch, spins on an earlier one and aborts at once on a later one, whose row was overwritten.
The sum is taken from the accepted polls, never a second read; a lane that times out or finds an overwritten row writes the abort word, the workgroup agrees through two barriers before anything is written, counts one receiver fault in control word 2, and writes nothing past n.
The caller owns the tagged route's contract: mesh only (no mode 4 or keep 4), n at most 3 `slots`, the region 16-byte aligned so no slot straddles a line, every batch after an abort based above any epoch an aborted sender may have stored, and the region refilled before the epoch counter moves 2^31 past its last fill, since a slot idle that long reads as ahead and one idle 2^32 epochs as current.
Exactness relies on the 16-byte store and load being indivisible, which the probe observed on RADV over about 1e7 sums an arm and nothing in the build pins.

### `src/backends/vulkan/shaders/matmul_row.comp`

The kernel's own part is `main`: a workgroup's projection, its rows, its columns and routed or grouped entries, and its stores, around the bodies of `matmul_row_one.glsl` and `matmul_row_two.glsl`, each included where it stood, with the declarations and helpers of `matmul_row.glsl`.
Each body hands a sum to a store macro the kernel defines (`ROW_STORE`, `ROW_STORE2`), so the stores stay with the kernel; the split leaves every build's SPIR-V byte for byte as it was.
Its `LLMX_ROW_F32` build (`matmul_row_f32_only`) compiles the F32 family alone; only a diagnostic backend makes it, beside each fused route build, and backend-vulkan `--isa` holds D1's rows to it.

### `src/backends/vulkan/shaders/matmul_row.glsl`

The row kernel's bindings, push constants, specialization constants and per-family helpers, shared by `matmul_row.comp` and by any kernel that fuses a row product with other work.
Such a kernel may widen the projection arrays (`LLMX_ROW_PROJ`), qualify the outputs (`LLMX_ROW_Y`) and add push constants (`LLMX_ROW_PUSH`); the activations are read from the bindings.
The dictionary formats' float rows read their lookup table through the spare twin view.

From the comment at line 14:

- Y[b*nout + o] = dot(row o, X column b), the decode kernel, for up to three projections of one X in one dispatch (a layer's q, k and v, or gate and up).
- Workgroups go to projections in order, so a workgroup's projection and buffers are uniform.
- A subgroup takes `rows_per_sg` clusters of `cluster` lanes, each a row (ROWS rows in a two-row build) whose work units its lanes stride over, reducing with xor shuffles; a lane keeps up to MAX_COLS batch columns in registers.
- Quantized rows meet the activations as a signed 16-bit twin in blocks of 32 (xquant.glsl) with the block's scale and scaled sums; Q4 offsets and K-quant minima use the block sum; Q6_K's -32 is applied before its integer dot. F32 rows keep float activations. LLMX_FLOAT_X also reads quantized weights against the original F32 activations, using the shared qdecode.glsl values and this kernel's reduction.
- The 8-bit builds (LLMX_I8, with LLMX_DOT), --dtype int8 of docs/PRECISION.md, read the 8-bit twin instead (xquant8_block) through the four-wide 8-bit dot, Q6_K's -32 taken into each weight byte; blocks, lanes, terms and reduction are the 16-bit builds'.
- One module per family of types, since one module for all of them raised every path's registers: as is for F32 and narrow Q8_0, LLMX_Q8W wide Q8_0, LLMX_Q4 Q4_0 and Q4_1, LLMX_Q4+LLMX_Q5 Q5_1, LLMX_Q4+LLMX_Q5+LLMX_Q50 Q5_0, LLMX_K4 Q4_K, LLMX_K5 Q5_K, LLMX_KQUANT Q6_K.
- Wide Q8_0: four lanes share a 68-byte block pair, lane t loading words t, t + 4, t + 8, t + 12 and lane 0 word 16; block 0's quants start two bytes into its words, so each lane shifts them by a half word with the next lane's word.
- Q4_0 with an even block count: two lanes share a 36-byte pair.
- Q4_1/Q5_1: one lane per 20/24-byte affine block; Q5_1 adds a contiguous high-bit plane.
- Q6_K: 210-byte blocks, eight lanes a block, every other block two bytes off word alignment.
- Measurements behind these layouts are in docs/VULKAN.md.

From the comment at line 118:

- A grouped routed call, the wide build's third pipeline (GROUPED, specialization constant 8), runs one chunk of the grouping (moe_group.comp) per workgroup row y: up to MAX_COLS entries of one expert, whose rows are then read once for all of them.
- As a specialization it costs the plain and routed pipelines nothing.

From the comment at line 122:

- Rows a cluster takes, specialization constant 9: the two-row kernels' decode builds (the backend's kRowBuilds) give a lane two rows' weights, four in the 16-column build, so each column's activation loads serve both, and compute every column they hold, one past the pass's count on its last column and never stored.
- A row's lanes, blocks, products and reduction are those of the one-row builds, and each block's weights and float terms come from the same macros below, so a column gets the one-column build's bits (docs/VULKAN.md, batch invariance).

From the comment at line 364:

- The sub-scales and sub-mins of groups 2c and 2c + 1 from the twelve packed bytes in three words (quant/k_quants.hpp): groups 0..3 are the low six bits of bytes 0..3 (scales) and 4..7 (mins), groups 4..7 the nibbles of bytes 8..11 with the earlier bytes' top two bits above.
- Branch-free, since the lanes of a block hold different c.

### `src/backends/vulkan/shaders/matmul_row_one.glsl`

The one-row builds' body: a cluster's dot of one weight row with up to MAX_COLS columns, every family's block loop in turn under its define, then the reduction across the cluster, each column's sum handed to `ROW_STORE(c, s)`.
The including function supplies the row, its weight row, the type, the column count and the `XCOL` and `OCOL` column maps, so a kernel that includes it in a function of its own computes a row with the same bits as the row kernel.

### `src/backends/vulkan/shaders/matmul_row_two.glsl`

The two-row kernels' builds share this body (`ROWS` above 1): a cluster computes adjacent rows, hands each sum to `ROW_STORE2(c, r, s)`, then returns from the including function. Each family keeps its one-column build's per-block dot, scale, add and contraction: the lookup types read every 32-value group through `lookup_group`, whatever block holds it (256 values in IQ4_XS and the TQ types, 128 in Q1_0), so a type plugs in by its group decode alone; Q2_K and Q3_K keep eight lanes a block and `k23_term`; MXFP4 its integer dot and combined-scale range check; the F32, F16 and BF16 rows (`LLMX_VALUES`) their vec4 steps and `acc += dot(w, x)`, or the scalar loop where a row is not a multiple of four; and a build with `LLMX_PRESERVE_F32` keeps its sums `precise`. A product the one-column build repairs is flagged per row and column; a cluster holding one reduces by the butterfly, which carries the flags, and recomputes those rows as the one-column build does (`lookup_float_twin`, `k23_float_twin`, `mxfp4_wide`), as every build does a sum that is not finite.
In a build whose `TREE_CLUSTER` is set, the cluster reduces through the butterfly's pairs l ^ W/2 .. l ^ 1 in that order, transposed so each level halves the values a lane holds, and every lane stores the sums it is left with; float adds commute, so each sum has the butterfly's bits.

### `src/backends/vulkan/shaders/matmul_tile.comp`

Q2_K and Q3_K prepare their scale metadata once per thread's aligned run of 4, 8 or 16 weights, which stays inside one 16-value scale group. The shared decoder owns preparation and scalar reconstruction; embeddings and float row kernels use its per-value wrapper. Packed row and tile products instead share code reconstruction and range repair in `k23_dot.glsl`. Weight arithmetic, signed-zero repair, shared-memory layout and accumulation order are unchanged. Performance qualification is recorded in STATUS.

From the comment at line 2:

- Y[b*nout + o] = dot(row o, X column b) for wide batches: a workgroup computes a TILE_ROWS x TILE_COLS output tile, walking the inner dimension one stage at a time.
- F16 weights widen two at a time through `f16_pair_to_f32`, the same exact values as `f16_to_f32` without its branches, which cost F16 weights 6 to 16 times BF16 weights (docs/VULKAN.md, Kernel notes).
- Each step stages the dequantized W tile and the X tile in shared memory, and every thread accumulates a MROWS x 4 micro-tile in registers.
- For float weights outside the BF16-input builds (the F32, F16 and BF16 weight builds, `LLMX_WEIGHT_F32` giving F32 its own module), each output sums its products in `TILE_FOLD_K` (256) input blocks aligned on k, one chain a block, and adds each block into its total from -0 at the block's end or the part's, so no sum is one chain over all of K; FP8 scales its blocks into the total the same way (docs/VULKAN.md, Kernel notes).
- The quantized weights the plain module decodes keep one chain and no fold, as do the IQ, TQ, NVFP4 and MXFP4 builds; FP8 folds its scaled 128-input blocks.
- An output whose folded total is infinite or NaN, found by its exponent bits, is left out of the tile's stores and summed again after them by `tile_replay` (`tile_replay.glsl`) over the call's or the part's k range.
- TILE_ROWS is a specialization constant: a taller tile reads less shared memory per product but yields fewer workgroups, so the backend picks it per call.
- Rows past nout and columns past nbatch read as zero and are not stored.
- A call of few workgroups splits the inner dimension: workgroup row y is part y / ctiles of column tile y % ctiles, summing `kper` values from the part's start into its own slice of Y, which matmul_reduce.comp then adds in part order, adding the total to Y last when accumulating; for float weights its `LLMX_FLOAT_REPLAY` build (`matmul_reduce_float`) sums an output whose total is infinite or NaN again from each part's `tile_replay_scaled` fold, since a part can leave f32 where the sum does not.

From the comment at line 32:

- A routed call (per != 0, backend.hpp matmul_experts) runs workgroup row y as tile y of the grouping (moe_group.comp): up to TILE_COLS entries of one expert, column c being entry tab[order0 + first + c], which reads X column entry / per through the expert's rows and writes output row entry.
- A routed call is never split.

### `src/backends/vulkan/shaders/matmul_tile_cols.comp`

- The float tile's split product at `--dtype bf16` for calls of few columns, in builds of 1, 2, 4 and 8 columns (specialization constant 0, `kTileCols`): a workgroup of 64 lanes takes 64 output rows, and each lane sums its own row for every column of the build, where the 64-column tile computes 64 columns whatever the call asks.
- Weights are Q8_0, Q4_K, Q5_K, Q6_K or BF16, a module each. A stage is 64 inputs of a row; its words are read as whole words while the stage before it computes.
- X is read once a subgroup: lane l holds inputs l and l + 32 of the stage, rounded to BF16, and every lane takes them by `subgroupShuffle`, whose lane number may be a loop variable where a broadcast's needs a constant or a device feature.
- Each output is one chain of fused multiply and adds in ascending input over the same exact values as the float tile's, in the same K parts, so its bits are that tile's; `matmul_reduce.comp` adds the parts.
- A stage's X is rounded into its array before the next stage is read into `next`: RADV 25.0.7 folds a plain copy of the array into its source, and the stage would take the next one's X (`docs/DEVICE-TUNING.md`, Few-column tiles at bf16 on Vulkan).

### `src/backends/vulkan/shaders/matmul_tile_wide.comp`

From the comment at line 2:

- Products of float weights (F32, F16 or BF16) over a wide batch: a workgroup computes a 128 by 128 output tile, eight rows by eight columns a thread.
- Each output sums its products in ascending k with the float tile's operation, a multiply and add or, in the preserving build, a fused one, and folds them in the float tile's `TILE_FOLD_K` blocks, so the two tiles give the same bits and a call may take either.
- A block sums in registers from 0 and folds into a running total in fold scratch at binding 4, 16384 floats a workgroup, element e of thread t at e * 256 + t; a thread reads only its own slots, so the fold needs no barrier, and the last block folds in registers. The backend lends the split call's partials (`parts_`), idle on an unsplit call, in column slices that keep the totals within `kFloatPartBytes` (`VulkanBackend::wide_tile`, `wide_fold_columns`).
- Stages of 16 k values pass through shared memory twice buffered, one barrier a stage, the next stage's weights and inputs loading as vectors while the current one is summed; a stage that ends past the matrix, or rows that are not whole vectors, load one value at a time.
- An output whose folded total is infinite or NaN is summed again by `tile_replay` after the tile's stores, as in the float tile.

### `src/backends/vulkan/shaders/tile_replay.glsl`

From the comment at line 1:

- The range repair of the float tiles' `TILE_FOLD_K` block fold, which it defines (256 inputs, a multiple of both tiles' stages), included by `matmul_tile.comp` and `matmul_tile_wide.comp` where they fold, each defining `TILE_REPLAY_WEIGHT(row, k)` and `TILE_REPLAY_INPUT(col, k)`.
- `tile_nonfinite` tests the exponent bits rather than calling `isinf` or `isnan`, which a module without signed-zero, infinity and NaN preservation may fold away.
- `tile_replay` sums one output's products again over [kbeg, kend) in the same blocks, the larger operand of each product scaled by 2^-32 and the total by 2^32: a power of two commutes with rounding outside the subnormal range, so this is the fold's own value where no partial left f32, and finite where the exact sum is; an infinite or NaN operand still gives a nonfinite result.
- A block fold can leave f32 where one chain did not (-H, +H, +H at k 0, 256 and 257 with H = 2^127), and the replay gives the exact sum's rounding there (docs/VULKAN.md, Kernel notes).

### `src/backends/vulkan/shaders/matmul_tile_m.comp`

From the comment at line 2:

- Y[b*nout + o] = dot(row o, X column b) for wide batches of Q8_0 rows through the 16x16x16 cooperative matrix product: exact codes and X rounded to f16, each block of 32 summed from zero into F32 and added times its scale in block order.
- It takes `matmul_tile_q.comp`'s bindings and push constants, with X bound as floats in place of the twin; 256 threads as four subgroups of 64, two along the rows and two along the columns, a workgroup 128 columns.
- Codes go to shared memory two to a word as exact f16 (`0x6400 | (c ^ 0x80)` less 1152), the next block's codes and scale fetched into registers a block ahead; a whole column tile loads B straight from the f16 copy of X, a partial one stages X.
- A block's first product starts from a zero the compiler cannot see, since AMD's 26.11.2 Windows driver faults compiling a product into a constant zero (docs/VULKAN.md, Kernel notes).
- A whole tile stores directly; a partial one, an accumulating call or a part of a split call goes through the subgroup's scratch, element by element. A split takes its height from the prompt's tiles, so a prompt's tail sums its blocks in the parts of the whole prompt.

### `src/backends/vulkan/shaders/matmul_tile_m4.comp`

From the comment at line 2:

- The Q4_K build of the cooperative-matrix tile: each code times its 6-bit sub-block scale as an exact f16 integer, X rounded to f16, each superblock's 256 products summed from zero into F32 in 16-wide steps, then times d less 32*dmin times the mins' product with X's sub-block means (docs/PRECISION.md, Q4_K superblocks of the Vulkan matrix tile).
- It takes `matmul_tile_m.comp`'s bindings and push constants, always runs 64 rows by 128 columns and loads B straight from the f16 copy of X.
- A thread stages a quarter of its row's superblock (16 products and a quarter of its mins) a barrier and holds the next superblock's words a superblock ahead.
- Each column's eight sub-block sums over 32 are summed in order in F32 from the f16 copy, divided by 32 and held as three f16 parts, so the mins' product on the matrix unit keeps their F32 value.
- The `LLMX_ROUTED` build (`matmul_tile_m4_routed`) takes a chunk of up to 128 entries of one expert (`shaders/moe_group.comp`) in place of 128 columns, its rows the expert's and its outputs the entries', with the same sums a column, so an entry's bits do not depend on its chunk.
  A chunk's 16-column blocks go to the two column halves in turn, so a short chunk keeps both busy, and a block past the chunk's entries is not computed.
  The macros that name the two builds' columns, rows and loop order keep the dense build's module what it is without the routed one.
- The `LLMX_Q6K` builds (`matmul_tile_m6`, and `matmul_tile_m6_routed` with `LLMX_ROUTED`) take Q6_K: half a superblock (128 codes) is staged a barrier, each code less 32 as an exact f16 and each sub-block's d times its scale as an F32, and a 16-wide sub-block's matrix product from zero is multiplied by that F32 and added to the sum (docs/PRECISION.md, Q4_K superblocks of the Vulkan matrix tile).
  A thread stages two sub-blocks of a half of its row and holds the next half's 13 words a half ahead; blocks are 210 bytes, so every other one starts at the upper half of a word.
  `VulkanBackend::matrix_tile` takes them only where the plan's row `prompt_tile:0` is live, under `relaxed_numerics`, so by default Q6_K keeps the float tile.

### `src/backends/vulkan/shaders/x_half.comp`

From the comment at line 2:

- The f16 copy of a matmul input that the cooperative-matrix tiles load their B matrices from, each value rounded as the tile rounds what it stages.

### `src/backends/vulkan/shaders/x_half_at.comp`

From the comment at line 2:

- The f16 copy of a routed call's input, a column an entry in expert order, so that the columns an expert's chunk loads as B matrices lie side by side.

### `src/backends/vulkan/shaders/attention_tile_mma.comp`

From the comment at line 2:

- Causal GQA for a wide pass on the cooperative-matrix product, the build a profile with `attention_matrix` takes for f16 K and V of 128-wide heads under `--numerics relaxed` (`attention_tile:0`).
- Q and the probabilities enter the products as two f16 parts each (a high part and the f16 rounding of its remainder, zero below the smallest normal half) against the cache's exact halves, summed in F32, so they keep about 22 of their 24 bits (docs/PRECISION.md, Split-f16 prompt attention on the Vulkan matrix unit).
- Each Q row is scaled by the power of two that puts its largest magnitude in [2^14, 2^15), and P is taken as 2^14 P, so neither part is lost to the halves' range; the division by l removes the scale.
- A workgroup takes a tile's whole history, never a part of it, so a row's sums do not depend on the other rows and heads of its call.
- Scores past a row's end are masked by selection, and the tail tile's values are staged with zeros past the view, so whatever the cache holds there never reaches the sums; a row with nothing unmasked keeps m at -inf with zero weights.
- A row of it still changes with an inf or NaN of a later token in its tile of 16, whose weight of 0 makes NaN in the matrix product; the tiles of the default numerics keep it out (issue 2266).
- Rows whose maximum did not move keep their sums bit for bit, so the rescale is skipped when no row of a subgroup moved.

### `src/backends/vulkan/shaders/matmul_tile_q.comp`

From the comment at line 2:

- Y[b*nout + o] = dot(row o, X column b) for wide batches through the two-wide 16-bit integer dot, on devices where the integer dot is native, against the activations' 16-bit twin (xquant.glsl), which the row kernels read too.
- A workgroup computes a TILE_ROWS x 64 tile, walking the inner dimension one quant block of 32 at a time, over all of it or over one part when the call is split; matmul_reduce.comp adds the parts in order.
- Each step stages, per row, the block's quants widened to the twin's signed 16-bit pairs with its scale and minimum, and per column the twin's 16 words of the block with its scale and scaled sum.
- A thread forms (TILE_ROWS / 16) x 4 dots of 32 products, as two of 16 since Q6_K scales the halves apart.
- Types: Q4_0, Q4_1, Q4_K and Q5_K share a build; Q5_1 (LLMX_Q5), Q5_0 (LLMX_Q5+LLMX_Q50), Q6_K (LLMX_Q6) and Q8_0 (LLMX_Q8) have separate builds of the same tile algorithm.
- The 8-bit builds (LLMX_I8), --dtype int8 of docs/PRECISION.md, read the activations' 8-bit twin (xquant8_word) instead, its words four signed bytes in position order, against the quants as signed bytes through the four-wide 8-bit dot; the Q8_0 8-bit build stages four blocks a step in the shared memory the 16-bit build's two take.
- The Q8_0 build stages one float scale per row and per column, since Q8_0 has one scale per block and no minimum, and takes no type branch.
- Rows past nout and columns past nbatch read as zero and are not stored.

From the comment at line 43:

- Up to three projections of one X and one type per dispatch; workgroups start0, start1 and start2 on begin each projection's row tiles. kper is the quant blocks a workgroup sums, a multiple of two when the call is split; blocks of a step past its part read as zero.
- Up to three projections share the split of their summed row tiles; a group of more than three is taken in threes in the order given, and there each projection takes the split of its own call, projections of one split sharing a dispatch, so a row keeps the bits of its own `matmul`, as on ROCm (`tests/stream_ops.cpp`, `check_matmul_group_six`).
- When the call is split, projection q's part z goes to y at parts * nbatch * (rows of the projections before q) + z * nbatch * nout_q, all projections sharing one scratch buffer.
- xcols is the columns of X the twin holds, which a routed call's entries read by entry / per; the scale table follows their pairs.

From the comment at line 60:

- A routed call (per != 0, backend.hpp matmul_experts) runs workgroup row y as tile y of the grouping (moe_group.comp): up to 64 entries of one expert, column c being entry tab[order0 + first + c], which reads X column entry / per through the expert's rows and writes output row entry.
- A routed call is never split.

From the comment at line 364:

- Q4_0, 18-byte blocks: a half scale, then 16 bytes whose low nibbles are values 0 to 15 and high nibbles 16 to 31; the offset of 8 goes into each byte, and the words are funnelled when they straddle.
- Q4_1, 20-byte blocks, always word aligned: a half scale and a half minimum, then Q4_0's nibbles without the offset; the minimum is stored negated since it is added.
- Staged words w and w + 4 are the low and high nibbles of one source word, so a thread staging two or more takes source words whole and stages both halves.
- A Q4_0 word that does not straddle loads itself twice, so no load leaves the matrix.

### `src/backends/vulkan/shaders/matmul_vec_q8.comp`

From the comment at line 2:

- Y[b*nout + o] = dot(row o, X column b) for Q8_0 rows through two-wide 16-bit integer dots over 16-bit activations, a weight word widened once for every column: the Q8_0 decode kernel on integer-dot devices, with the row kernel's bindings and push constants (matmul_row.comp).
- A subgroup takes ROWS rows; lane l covers quarter l % 4 of blocks l / 4, l / 4 + S / 4 and on, so a step reads S / 4 consecutive blocks of a row, or with HALF half l % 2 of blocks l / 2, l / 2 + 32 and on.
- A lane keeps MAX_COLS columns and loads each column's eight 16-bit activation values, sixteen with HALF, once for all the subgroup's rows.
- Every other block's quants start two bytes into a word, so a lane loads the words its bytes touch and shifts.
- The lanes' sums meet in one subgroup reduction per row and column, or with TREE in the same reduction's pairs taken for every row and column at once.
- A build changes only how many columns and rows share a weight read and how the same operations are scheduled: a column's lanes, their block order, its products and sums and its reduction's pairs are the same in every build, so it computes the same bits in all of them (docs/VULKAN.md).
- The 8-bit builds (LLMX_I8), --dtype int8 of docs/PRECISION.md, read the 8-bit twin (xquant8_block) against the raw weight words through the four-wide 8-bit dot, in the same lanes, blocks and order.

From the comment at line 46:

- A grouped routed call, the wide build's third pipeline (GROUPED, specialization constant 8), runs one chunk of the grouping (moe_group.comp) per workgroup row y: up to MAX_COLS entries of one expert, whose rows are then read once for all of them.
- As a specialization it costs the plain and routed pipelines nothing.

The kernel's own part is its bindings and `main`, a workgroup's projection, rows and columns and its stores (`VEC_STORE`, `VEC_TREE_STORE`), around the body of `matmul_vec_q8_one.glsl` with the helpers of `matmul_vec_q8.glsl`; the split leaves every build's SPIR-V byte for byte as it was.

### `src/backends/vulkan/shaders/matmul_vec_q8.glsl`

The Q8_0 decode kernel's helpers: the weight word's form and its dot, the column groups and the TREE reduction's pairs.

From the comment at line 13:

- Columns whose activations a lane loads together: their loads issue back to back, and a group past the pushed count is skipped whole.
- A plain pass gives a build more than half the columns it holds (for_each_column_chunk), so in a build of one column group only a group past the first half can be past the count; the second group of a two-group build gets 1 to MAX_COLS columns and a grouped build any count, so those check before every group.
- No other group ends a block before its loads.

### `src/backends/vulkan/shaders/matmul_vec_q8_one.glsl`

The Q8_0 decode kernel's body: a subgroup's dots of its rows with up to MAX_COLS columns, in the half-block or the quarter layout, then the subgroup or TREE reduction, each row and column's sum handed to the kernel's store macros.

From the comment at line 17:

- Each row's first word, a multiple of 17 words since the row's first block is even; per lane its four quant words, a fifth where the bytes straddle (the fourth again where they do not), its scale word and its activation offsets, which a step moves by 272 words, 64 runs of 16 bytes and 32 blocks.

### `src/backends/vulkan/shaders/moe_route.glsl`, `moe_combine.glsl`, `silu_mul.glsl`, `sigmoid_mul.glsl`

The functions the unfused kernels and the fused routed step's kernels share, one owner each: a row's routing (`route_row`, a quarter of 64 lanes of the workgroup, `ROUTE_QUARTERS` of them), the combine's slot (`combine_add`), `silu_mul_value`, `quick_gelu_value` and `sigmoid_scale`.
`silu_mul.comp`'s clamped build (`silu_mul_clamp`) takes the GLU form beside the limit, so `silu_mul` runs MiniMax-M3.1's quick_gelu there with or without a limit, and the plain build keeps silu alone; the fused routed step keeps silu and runs another form through the base's ops.

### `src/backends/vulkan/shaders/moe_step_route.comp`, `moe_step_up.comp`, `moe_step_act.comp`, `moe_step_down.comp`

The fused routed step's four kernels (`vulkan_moe.hpp`), each including the bodies of the kernels whose rows it computes (`matmul_row_one.glsl`, `matmul_vec_q8_one.glsl`) in a function of its own, with its own store macros.
moe_step_up.comp and moe_step_down.comp are built per type family: the routed family's defines, then `LLMX_SHARED_Q8` or `LLMX_SHARED_ROW` for the shared expert and `LLMX_ROUTED_Q8` (with `LLMX_Q8_I8`) for Q8_0 routed rows.

### `src/backends/vulkan/shaders/moe_route.comp`

From the comment at line 2:

- Expert routing (backend.hpp route_experts): a workgroup per row takes the k experts of highest softmax probability, the most probable first and ties to the lower id, with their probabilities, divided by the k probabilities' sum when `normalize`; a row with a NaN score or an infinite largest score picks the invalid id with weight 0 and marks nothing, and a -inf score below a finite largest is probability 0; both are found by bit tests on the scores (`moe_route.glsl`), since the modules declare no SignedZeroInfNanPreserve and a driver may fold NaN and infinity arithmetic.
- 64 invocations, one subgroup on a 64-wide device and two on a 32-wide one; the reductions are subgroup operations, joined through shared memory when there are two.
- Invocation t holds experts t + 64 q in registers, q under the build's slot count: `moe_route_s1`, `_s2`, `_s4` and `_s8` hold 1, 2, 4 and 8 (up to 64, 128, 256 and 512 experts) and `moe_route` 16 (up to 1024), and `route_experts` takes the build of the fewest slots that hold the row.
- Every score is loaded at once; each probability is divided by the sum as before and written as 0 below FLT_MIN, explicitly, so the picks are the CPU's under any float mode; a pick scans the invocation's registers for its largest untaken probability, the first in expert order with a strict `>` against -2, takes the subgroup maximum and the lowest id holding it, and marks the taken expert -1, the same comparisons in the same order whatever the build.
- Every invocation adds the picks to their sum in pick order, and the invocations write the ids and weights a pick each after one barrier, each weight divided as before, so the outputs are the bits a serial pass gives.

### `src/backends/vulkan/shaders/norm_rope_kv.comp`

From the comment at line 2:

- A layer's attention inputs in one dispatch for every view of a batch: one workgroup per (batch row, head) over the q, then k, then v heads. q is normed and rotated in place, k normed and rotated into its KV block at position hist + b, v copied into its block; the arithmetic per head is norm_rope_partial's at the full width exactly.

### `src/backends/vulkan/shaders/add_bias.comp`

- dst row r += bias over rows of `width` floats, the dispatch's invocations striding over the elements.

### `src/backends/vulkan/shaders/gelu.comp`

- dst[i] = gelu(src[i]) in F32, the erf form as 0.5 x erfc(-x / sqrt 2) through a Chebyshev fit of erfc (fractional error below 1.2e-7, since GLSL has no erf; 1 + erf would cancel for negative x) and the tanh form with its argument clamped where tanh is 1; dst may be src.
- The fit is `erfc_of` in `shaders/erfc.glsl`, which `expert_expect.comp` shares.

### `src/backends/vulkan/shaders/layer_norm_rows.comp`

- One workgroup a row: the mean, then the biased variance about it, each the fixed-order tree sum of `tree_sum.glsl`, then (x - mean) / sqrt(var + eps) * w + b; dst may be src.

### `src/backends/vulkan/shaders/mix_rows.comp`

- dst row r += the sum over k of weight[r * taps + k] times table row idx[r * taps + k], the taps multiply-added in the CPU's order before the one add; Vulkan does not require the fma fused, and on an MI50 under RADV the last bits differ from the CPU's fused chain.

### `src/backends/vulkan/shaders/rms_norm_rows.comp`

From the comment at line 2:

- dst[i] = src[i] * rsqrt(mean(src^2) + eps) * w[i], per row, over `chunks` workgroups a row.
- The sum of squares is the fixed tree of `tree_sum.glsl`; a subgroup reduction adds in another order and moved an HF gate result (docs/STATUS-2026-09.md, Vulkan backend, sub-step 1), so the tree stays.
- With `quant` set the rows are dense and a multiple of 32 wide and the output's twin is written beside it (xquant.glsl); with `quant` 2 the integer-dot tile reads the rows next, and a lane writes four values of the twin at a time.
- With one chunk dst and src may be the same buffer: every element is read before the barrier and written after it by its own lane.

### `src/backends/vulkan/shaders/sigmoid_mul.comp`

From the comment at line 2:

- dst[i] = x[i] * sigmoid(g), sigmoid(g) = 1 / (1 + exp(-g)), g being element d of head h of row r's gate at r * gate_stride + h * gate_head_stride + d, where i = (r * heads + h) * dim + d.
- With `quant` 1, a row is a multiple of 32 wide and the output's 16-bit twin is written beside it (xquant.glsl).
- With `quant` 2 the integer-dot tile reads dst next, and a lane takes four values and writes the same twin a word at a time (xquant_word).
- dst may be x: each element is read and written by one lane.

### `src/backends/vulkan/shaders/sparse_slots.glsl`

- A sparse row's selection slots for `attention.comp` and `attention_vec.comp` built with `LLMX_SPARSE` (Op::sparse_attention_blocks): slot t is position t mod 2^id_shift of the block its id names, a row's ids group-major by KV head, and a padding id names no position.
- An id past the row's visible blocks names no position, checked before the shift, so an id at or above 2^(32 - id_shift) does not wrap into the history as a 32-bit shift would; the CPU's ids widen to size_t instead.
- At id_shift 0 and one group a slot is its id, the chain qwen4exp and DeepSeek run; MiniMax-M3.1 runs 4 groups of blocks of 128 (docs/MINIMAX.md). The host refuses a block size that is not a power of two.

### `src/backends/vulkan/shaders/double_sum.glsl`

- The double sum of a 256-lane workgroup's values in the caller's shared `red2`, halving from 128, the tree of the GPU core's `block_sum_double`, for `unit_rows` and `matmul_at_ids`.

### `src/backends/vulkan/shaders/tree_sum.glsl`

- The one sum tree of a 256-lane workgroup's partials in `red`, which the norm shaders and the other single-row sums (`signed_sqrt_gate`, `compress_pool`, `kv_index_pool`, `hc_coeffs`, `hc_collapse_norm`) take: the halving levels red[i] + red[i + k] for k from 128 down to 1, every lane of every subgroup returning lane 0's total.
- Each subgroup reads its lane's 256 / width partials and adds the levels at or above its width in registers, then the levels below by xor shuffles, each step the pair a shared-memory level would add; the caller's barrier after it writes `red` is the tree's only one, and on a 64-lane subgroup a sum that took a barrier at each of eight levels, or at two down to the subgroup width, takes none of its own.
- The caller declares `red` and requires the subgroup basic and shuffle extensions, and puts a barrier between a sum and its next write to `red`; the device check refuses subgroups narrower than 32 lanes, the eight partials `u` holds.

### `src/backends/vulkan/shaders/views.glsl`

From the comment at line 1:

- The view table a batched cache kernel reads (vulkan_attention.hpp, view_table): tab[0] holds the count, six words per view follow, then all block ids.
- Each view stores batch row, dispatch-local row, row count, history length, block-table offset and first visible position; a workgroup walks the few entries.

### `src/backends/vulkan/shaders/xquant.glsl`

From the comment at line 1:

- The 16-bit twin of a float activation row for the row kernels (matmul_row.comp) and the integer-dot tile (matmul_tile_q.comp): blocks of 32 scaled so the largest magnitude is 32767, as position pairs (4m, 4m + 2) and (4m + 1, 4m + 3), then per block the scale and scaled sum.
- A subgroup writes it: every lane calls with its value at flat position i, and positions i..i+31 aligned to 32 must lie in 32 consecutive lanes.
- With specialization constant 7 a producer also writes the 8-bit twin, which --dtype int8's kernels read, after the 16-bit one (xquant8_base).
- The caller declares `xq` as a writable uint buffer.

From the comment at line 164:

- The 8-bit twin as xquant16_word writes the 16-bit one, a lane per four consecutive values; the same bits as xquant8_block.
- With `major` zero the blocks lie as xquant8_block lays them, column after column.
- Otherwise `major` is the blocks of a column and the twin is block-major, as the integer-dot tile reads a block of every column together: block k of column c at k * xquant8_columns(columns) + c, the table after the padded blocks in the same order.


Q5_1 uses the Q4 affine row and tile families with a separate fifth-bit plane. Its type descriptor selects compile-time Q5 row and tile builds for F16 and int8, and the existing decoded-weight float kernels for F32/BF16. `qdecode.glsl` owns the per-value decode used by embeddings and float products.

Q5_0 reuses those families through `LLMX_Q50` builds, with a 22-byte block and no minimum. Half-word loads handle its alternating word alignment. Five-bit codes are centered at 16 before every dot, including the shared signed-byte staging used by rows and tiles. Centering after the float dot lost small residuals beside a large activation: the centered 16-bit dot instead stays below `32 * 16 * 32767 < 2^24`. Embeddings preserve the sign of zero; F32 products use the decoded weights, and BF16 products round inputs through the existing owner. F16/int8 select existing device capabilities and wider fallbacks, reported by matrix witnesses. Focused Radeon tests cover these wider paths, and MI50 operator tests cover actual integer16/int8 row and tile execution against independently rounded inputs. The original-seed native MI50 int8 tiny consumer passes. MI50 split-int8 and converted-file checks and a released mixed-sidecar output-identity check pass; this does not qualify all-expert execution, sidecar HF quality or performance. One matched P512/G128 MI50 model-benchmark screen is recorded in [STATUS](../STATUS.md) and its evidence record. It contains one pair per cell; the small differences are not attributed, and repetition/layout controls are appropriate if claiming a regression or speedup. This is not MTP or server-throughput qualification.

### `src/backends/vulkan/shaders/group_rms_norm.comp`

Each row's group is normalized with that group's weight slice by one or more workgroups, the slices of the dispatch's second axis; slice s of S writes the group's 1024-value chunks s, s + S, ..., a lane four consecutive values.
Every slice computes the group's whole sum of squares itself, each of 256 lanes summing its values lid, lid + 256, ... in order, eight loaded at a time, then the same 256-lane tree (`tree_sum.glsl`), so every slice takes the same rms bits and the output is the single-workgroup kernel's, bit for bit.
The host gives a group as many slices as fill four workgroups a compute unit, at most one per chunk, as `rms_norm_rows` does, and one slice when the call is exactly in place, where a slice's writes would meet another's reads; on Qwen3.8-Flash-Next's stream norm (4 groups of 2560) decode takes three slices a group.
Each slice's first chunk is loaded before the reduction so its latency overlaps it.
Groups aligned to 32 values also produce the activation twin for a later matrix consumer through the word writer (`xquant_word`), in the tile's layout where the tile reads it next and otherwise in the lane writer's; other widths leave packing to the consumer.

### `src/backends/vulkan/shaders/stream_gate.glsl`

Scaled SiLU, stream mixing and injection divide by one plus the exponential of the negated input.
An MI50 can return zero for the reciprocal of a large denominator even when the result is normal.
The scalar and vector forms multiply both operands by 2^-64 before dividing.
SiLU skips this scaling for a numerator smaller than one in magnitude so the multiplication cannot underflow.
The sigmoid numerator is one, so its scale is constant.

### `src/backends/vulkan/shaders/silu_scaled.comp`

Elementwise SiLU after a scalar multiplier, with exact in-place output allowed.
Aligned rows also produce the activation twin.
It, `mix_streams.comp` and `inject_streams.comp` have float-preserving builds (`_preserve`, `shaders/float_controls.glsl`), selected where the device reports both preservation properties, so the steps between preserving row products keep subnormal results as the CPU does.

### `src/backends/vulkan/shaders/mix_streams.comp`

Elementwise sigmoid gates weight the streams, averaged into one output row.
Each stream and element has its own gate.
Aligned output rows also produce the activation twin.

### `src/backends/vulkan/shaders/inject_streams.comp`

Adds one block output into each residual stream using twice the sigmoid of the raw stream gate divided by the stream count.
The residual is updated in place; the block and gate inputs must be disjoint from it and each other.

### `src/backends/vulkan/shaders/signed_sqrt_gate.comp`

One workgroup reduces each normalized key/query group's dot, scales by the inverse square root of its width, and applies the signed square-root sigmoid gate to the shared value row.
A zero dot takes the sign 0 before sigmoid, or with the `kept` push constant (`ZeroSign::kept`) its own sign bit.
Aligned groups also produce the activation twin, with every lane participating in the packing rounds even when a final round has inactive elements.

Optional F32 scalar/per-expert weight scales travel in the shared `WeightView`, validated before dispatch and consumed by the existing embedding and matrix owners. Grouped and routed calls preserve each operand's scale association, including mixed scaled/unscaled groups. The fused `moe_step` validates routed and shared weight views before dispatch; NVFP4 is not a current fused-build type, so those calls use the base step and its ordinary matrix owners. Radeon VII controls cover signed-zero scales, exhaustive embedding values, all six matrix entry points, F32/F16/BF16 requests, overflow and grouped-invalid refusal before writes. Released-file/HF/performance qualification is separate from these operator controls.

NVFP4 row calls select the dedicated `LLMX_NVFP4` body, which applies the operand scale before each FMA. The generic float-row body serves the other registered weight types, omits unreachable NVFP4 decoder branches and does not calculate an NVFP4 scale index. Embedding and tile builds retain the shared decoder's NVFP4 cases.

NVFP4 tiles use dedicated normal, BF16 and capability-gated F16-input modules under the existing normal/tall pipeline IDs and retain 256 invocations. Paired-K shared arrays use output-major rows and a 17-pair pitch for the 32-value stage; weights and activations use F32 `vec2` pairs. Each invocation owns interleaved output columns `tc + j * THREAD_COLS`, and the store uses the same mapping. Eligible F16 requests round each activation pair through `f16vec2` before widening it for shared storage. Invalid columns stage zeros; full 64-value rows and aligned 32-value stages guarantee the K extent. The loader applies block and operand scales before staging weights. Each output accumulator consumes adjacent K values through two scalar FMAs in ascending K order. Lane assignment, FMA order and subgroup reduction are shared across tile variants. Fused routed-role specialization remains constant 14; NVFP4 row and tile weight-type specialization uses constant 15. The NVFP4 tile-height selector chooses 64-row small and 128-row tall tiles. Packed weights and decoding remain shared with the ordinary NVFP4 consumers.

The NV paired arrays reserve one extra pair per shared row. Eligible F16 requests round through `f16vec2` in one preservation-enabled module, then widen those values into the shared F32 `vec2` pairs. The device must support native half conversion, 16-bit denorm/signed-zero-Inf-NaN preservation and RTE, plus the corresponding 32-bit preservation and RTE controls; otherwise the existing F32 tile is selected. These inputs round to binary16 with ties to even, including subnormal, zero and infinity results, then widen for F32 accumulation. Weights retain their exact decoded F32 values. Dense and routed calls report the F16 matrix path when this tile runs; row kernels retain their wider F32 path. Explicit F32 and BF16 tiles keep `vec2` activation storage. This is a storage layout choice, not a measured bank-conflict or occupancy claim. The generic scalar shared layout remains unchanged.

The shared kernel table declares the F16 tile's float controls, and `kernel_module` supplies the SPIR-V modes and capabilities before module creation. Runtime selection checks those properties and uses F32 tile inputs when they are unavailable. Current model and performance qualification is summarized in [STATUS](../STATUS.md).

The shared NVFP4 decoder reads doubled E2M1 magnitudes from a packed constant. It applies the block scale before attaching the sign, keeping zero codes positive and negative nonzero codes negative even when the scale is zero. Embedding, row and tile consumers use this one helper; MXFP4 keeps its existing decoder.

F8_E4M3 weights (one E4M3 code a byte, under an F32 scale grid, [weight_scales](format-weight_scales.md)) take one row module and one tile source, as Q8_0-class 16-bit weights.
`e4m3_four` in `qdecode.glsl` decodes a word's four codes exactly: each code's sign, exponent and mantissa are placed in a binary16 of 1/256 its value, the two NaN codes (low seven bits all ones) are given an all-ones exponent first, and the widened halves are multiplied by 256, which is exact over normals, subnormals and 448.
The grid binds at the spare F32 view NVFP4's scales use (`weight_floats`), with its exact count checked by `check_weight_scales` against `gguf::fp8_grid_count`, as the CPU checks it; every kernel reads `grid[(expert * ceil(rows / 2^shift) + (row >> shift)) * (nin / 128) + k / 128]`.
`matmul_row_fp8` gives each lane runs of 16 codes, which lie in one 128-input block: the run's sum of code times input is taken in F32 by FMA in input order, then scaled into the column's sum by one FMA, the same lanes and order at every column count, so a row has the same bits however many columns its call holds.
The grid's row shift rides in the projection's `wide` slot, which value rows do not otherwise read, so a group of a block grid and a channel grid keeps each projection's shift.
`matmul_tile` with `LLMX_FP8` stages exact codes as weights and sums each 32-input stage into `block_sum`, which the end of every 128-input block, or of a split's part, scales into the output accumulator by FMA; the shift is the tile's eleventh push constant.
Under `f16`, and under `int8`, which has no form for these weights, `matmul_row_fp8_f16` and the `matmul_tile_fp8_f16` build round each activation to binary16 with ties to even, as the CPU does, on a device with the half conversion controls NVFP4's F16 tile needs; elsewhere the F32-input builds run, the wider path, and `dtype_path` names which.
The embedding scales each decoded code by its grid entry in one F32 product, the CPU's arithmetic, with the shift in its push constants.
`weight-scales-vulkan` (`llmx-weight-scales-test --vulkan`) holds these to the CPU (docs/TESTS.md).

The native NVFP4 check also exercises scaled and unscaled tall tiles with F32, F16 and BF16 requests. One-hot inputs cover both scale groups in each 32-value stage, an extra output row checks the tail, and timestamp witnesses require the normal and BF16 tall kernels on a timed device. Performance experiments and their disposition are recorded in docs/STATUS.md.

`attention_rel_sink.comp` writes the pooled rows of a call's own positions itself, part 0 of a row holds the sink, and `attention_merge` counts rows from `row0`.
`route_biased.comp` normalizes by `s / (sum + eps)` for more than one pick under `sqrt_softplus`; `route_biased_logit` (`LLMX_LOGIT_BIAS`) adds the selection bias to raw logits for `Op::logit_bias_routing` while keeping the same sigmoid weights.
