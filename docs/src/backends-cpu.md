# `src/backends/cpu/cpu_backend.hpp` - CPU backend (AVX2)

`dtype_path` describes possible matrix families for the placement record. F16 names packed Q4/Q5/Q6/MXFP4 decode, K-quant dense prompts at widths of at least 4096 and routed Q4/Q5/Q6 prompts, and F8_E4M3 products, with other products retaining F32 inputs. BF16 names rounded matrix inputs and retained F32 routers. This catalog neither advertises a native policy nor records execution; the dispatch witnesses below remain the evidence for numerical bounds. MXFP4 range repair keeps the reconstructed packed inputs, so wider accumulation does not turn its activation class into F32.

Matrix dispatch records the activation form where it enters float or packed dots. Every packed CPU dot now reads the shared 16-bit activation rows, so the dispatch records `block-int16` directly without another type catalog. Dense, grouped and routed paths all contribute to the shared `MatrixPaths` evidence, which the model retains per stage.

Matrix calls consume their activation dtype in the existing dispatch owner. `native_dtypes` prefers F16, then F32. On AVX2, the F16 policy uses block-int16 activations in eligible Q4/Q5/Q6/MXFP4 products and wider F32 inputs elsewhere; the weights retain their stored interpretation. Explicit F32 bypasses the block-integer dots. BF16 inputs are rounded once per dense or routed call by `dtype_input`, then widened for the same F32 dot kernels. Grouped fallbacks forward the policy to each projection. BF16 is reported as emulated by `emulates_dtype` and is selected only by an explicit request; it is not an auto preference.

Q4_K/Q5_K decode reduces each group of 32 integer products exactly before converting to F32, using the same `sum8` reduction as the prompt dots. It accumulates one float lane per group across blocks, with separate weight and minimum terms; the minimum meets its activation scale before its integer sum. Scale/minimum metadata is unpacked into the eight lanes together.

Dense Q4_K/Q5_K packed prompts at widths of at least 4096 and eight or more columns use `PromptPairs` in the existing CPU dot owner. It repacks the already quantized 16-bit activations, pairing adjacent features across eight columns. The dot takes two such groups across two output rows, reusing each weight broadcast for sixteen columns; a final group uses four output rows. A compiler-guarded loop hint keeps GCC-compatible builds from expanding the inner pair loop eightfold. Complete tiles transpose eight-by-eight 32-bit lanes with AVX2, each lane holding two adjacent 16-bit features; a partial tile keeps the scalar copy and zero padding. Each integer lane sums one group of 32 products; its magnitude is bounded by 32 * 31 * 32767, so the reassociation is exact in int32. Integer group sums, the order of the per-group float FMAs and the final reduction are unchanged. Smaller prompts, routed products and decode keep their existing dots. The reusable packing scratch retains about two bytes per input value plus eight bytes per group of 32 values, with columns rounded up to eight, alongside the original activation rows; packing is included in measured matmul time.

The backend lies by concern in files this one includes: [storage](backends-cpu-storage.md) before the class, and after it [worker_pool](backends-cpu-worker_pool.md), [products](backends-cpu-products.md), [row_dots](backends-cpu-row_dots.md), [row_ops](backends-cpu-row_ops.md), [streams](backends-cpu-streams.md), [attention](backends-cpu-attention.md), [index](backends-cpu-index.md), [delta](backends-cpu-delta.md) and [experts](backends-cpu-experts.md).
The class keeps every declaration, field, nested type and short member, and what this page says of a member holds wherever its body lies.

CPU implementation of the `Backend` interface, in namespace `backend`.
`supports_type` reads the quant registry, including its F32, F16 and BF16 entries, and `implements(op)` is true for every `Op`.
F16 and BF16 weight storage is read-only. Embedding and prompt products widen through the registry; decode uses the shared `dot_float` below. The weights always retain their stored values, independently of activation dtype. F16 execution retains F32 activation inputs for these float-storage products; BF16 execution rounds inputs before the same float math. Model roles that require F32 vectors keep that requirement.
The build requires x86-64 AVX2, FMA and F16C (`docs/BUILD.md`), and the kernels use them with no runtime check and no scalar fallback; their scalar loops cover the tails of lengths that are not a multiple of 8.
Every multiply-add in those tails is an explicit FMA (`std::fma`), never `a * b + c`: a compiler that contracts fuses such an expression in one inlined copy and not in another by the code around it, which gave a prompt row different bits by its place in the batch (`tests/backend_group.cpp`, docs/STATUS-2026-09.md).
The build turns contraction off (`-ffp-contract=off`, docs/BUILD.md), so a product written apart, such as `matmul_experts_add`'s weighted sum or the K-quant dots' `d * sum - m * sum`, rounds alone in every build, as `weight-scales` holds for the routed add.
A compile without them stops at one `#error` at the top of the header.

- Persistent worker pool. The decode row dots and attention both run through it; previously each created and joined `std::thread`s per call, which on Qwen3-8B was thousands of thread creations per token.
- The pool starts on the first dispatch that needs it (`run_parallel`), at the thread count in force then, and runs until the count changes.
  Construction and `set_threads` start no threads, so a loader that sets its count before any work starts one pool of the size it uses, and a one-thread backend never starts one.
  The first parallel pass after a load therefore includes the pool's start, once; the synthetic `bench` runs one untimed matmul first so that its timed loop leaves the start out.
  A count changed after work stops the running workers, and the next dispatch starts a pool of the new size.
  `workers_started()` counts the threads started over the backend's life; `tests/backend_errors.cpp` and `tests/model_validation.cpp` pin it.
- Dispatch catches exceptions from callers and workers, waits for all
  participants, clears the borrowed job and rethrows on the caller. Failure
  leaves outputs potentially partial but the pool reusable.
  A failed start joins the threads it created and fails the dispatch that asked for it before any participant runs; the count stays and the next dispatch retries, so a lasting failure fails every dispatch rather than leaving the backend serial.
  A count change allocates its scratch before stopping anything, so a failed change keeps the previous count and pool.
  Concurrent or recursive submissions remain unsupported.
- `tasks`, the dispatch of shared tasks that `moe_step` and the expert products use, runs through `run_entrants`: the caller takes tasks until none are left, closes the job's gate and waits only for the workers that entered, so a worker still in the run queue of a busy host does not hold the step; a worker that wakes after the gate closed leaves the job alone.
  The gate word holds the dispatch's epoch beside the open bit and the entrant count, so a worker late by a whole dispatch cannot enter a later one with the earlier job.
- `run_parallel` hands out one part a thread through `tasks`, since its callers split work by that count: whichever thread comes next takes the next part, and the caller runs what no worker has begun.
  A worker that has no CPU yet therefore holds nothing up; a part a worker has begun does, until that worker gets its CPU back.
  The parts and their bounds do not depend on who runs them, so the results are the same bits.
  A part that throws ends its thread's loop, so other parts of that failed dispatch may not run.
  No part may wait for another one, since one thread may run several in a row; the barriers of the tests take as many threads as there are parts, so each thread runs one.
- `run_on_workers` runs part w on worker w's own thread and waits for every worker; `run_prefill` sets and restores the threads' CPUs through it.
- `set_threads(0)` leaves the current pool unchanged, including inside a prefill scope.
- `submit` counts tickets, the ops having run at issue, and keeps the time each submission held the CPU, from its first dispatch, `write` or `copy` to the submit, in a ring of 256 for `busy_ms`; the host's waits on other devices come before that first op and stay outside it. The ticket and the ring's slots are atomic, since the prefill's completion lane and the server's service record ask `busy_ms` from their own threads.
  `busy_ms(a, b)` reads the running totals at tickets `a` and `b` and answers only while `a` is at most 254 tickets behind the last: the next submit writes the slot 255 behind before its ticket shows, so a pair that far back could read a rewritten total with both ticket checks passing.
  `submit` releases each slot and `busy_ms` reads both with acquire, so a reader that took a rewritten total sees that the ticket before it was published, and its second check refuses the pair.
  The constructor takes the initial automatic count from `core::automatic_threads()` ([cpus](core-cpus.md)).
  The CLI resolves its automatic thread flags before requesting a change.
- `alloc` owns its bytes as `core::HostPages` ([host_memory](core-host_memory.md)), the operating system's zero pages, so a buffer costs memory only where it is written: the KV cache every placement backs whole at load takes address space, not time or resident memory, until passes fill it.
- `read`, `write` and `copy` accept valid zero-byte ranges, including empty
  buffers and an offset exactly at the end. Range checks still reject offsets
  past the end, and a nonempty write still requires a non-null source.
- `row_dot`: one weight row against one activation row in float, the one float decode row dot.
  F32, F16, BF16, IQ4_NL and IQ4_XS take `dot_float`, Q8_0 takes `dot_row_impl`, and Q4_K, Q5_K and Q6_K take their fused dequant+FMA dots, falling back to `dot_row_dequant` when a fused sum overflows.
  `dot_float` has one accumulation body with compile-time weight loaders: direct F32 vectors, eight unaligned F16 words widened through F16C, BF16 words shifted into binary32, or IQ4 signed lookup values scaled into F32. All loaders use the same four accumulators, FMA order and final reduction (`hsum256`, which `dot_row_impl` and the K-quant float dots share), and the float types the same scalar tail; IQ4 rows are whole 32-value blocks, so they have none. `dot_f32` is its F32 entry point. Dense, grouped, routed and output-head decode share this owner.
  A decode run of those types calls it in one pooled loop over weight rows, walking all activation columns against each row before moving on; a routed decode entry calls it for every type.
  Q8_0, IQ4_NL and IQ4_XS always take this float path. Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, Q6_K and MXFP4 take `q8_dots.hpp` under F16, Q5_1 for generated rows only; Q5_0 keeps the dequantized products. An explicit F32 request selects the original float path, and BF16 rounds its inputs before the float dots.
  IQ4_NL looks up the signed nibble values and multiplies each weight by its binary16 scale before the activation FMA, preserving the four accumulators and final reduction of `dot_f32`. It does not form a potentially overflowing unscaled dot. Prompts keep the existing registry dequantization and F32 batch kernels; grouped, routed, head and embedding calls reuse those owners. `iq4-nl` holds each path to independently widened F32 weights, across row runs, threads, dtype policies, output guards and unaligned storage. The separate Python `iq4-nl` component checks tiny dense/MoE models against independent HF. The pinned 0.6B file also passes its file-exact CPU check. Original-weight quality approval remains pending.
  Other types, routed Q4_0 and Q4_1 decode among them, take `dot_row_dequant`, which dequantizes and sums in double, while a dense Q4_0 or Q4_1 decode keeps the batched float path, so the two differ in rounding.
  `row_dots` gives the routed decode entries (`expert_products`, `moe_step`) these sums for a stretch of rows sharing one activation row: `widen_rows`, which `float_rows` also takes, widens eight rows at a time into the thread's scratch, and `dot_widened` sums them four rows a vector, one lane a row in index order from zero, so each row keeps the one-row sum's bits; `dot_row_dequant` is its one-row case.
  A NaN result's payload may differ, since which of two NaN operands an add returns follows the compiler's operand order; `backend-group` holds the values and NaN-ness against the registry decoder's floats summed in double.
  On Qwen3.8-Flash-Next UD-Q4_K_XL's routed shapes (Q5_1 downs) this took the decode step from 15.4 to 3.0 ms at four workers (docs/STATUS-2026-11.md, CPU widened row dots eight at a time).
  The Q6_K dot rounds each scaled group sum before accumulating it, through separate intrinsics, because compilers fused the two into one FMA or not by the code around them and by their contraction rules.
  GCC and MSVC builds round this dot as they did before the intrinsics, and a Clang build, which fused the plain expression at its default contraction, now rounds as they do; a Clang build with `-ffp-contract=fast` would still fuse the intrinsics.
  `dot_row_impl` streams weight blocks with no software prefetch, which the hardware prefetcher makes unnecessary on these sequential streams; native sampled instruction locations alone do not establish DRAM bandwidth saturation or memory-stall causes.
- `matmul`: type-generic batched matmul. Dequantizes `DOT_ROWS` weight rows
  through the registry, then walks the batch. `dot_f32_x4` loads each
  activation vector once and reuses it across those 4 rows, because the naive
  kernel needs 2 loads per FMA while Zen3 sustains only ~2 loads/cycle against
  2 FMAs/cycle, so it was load bound at half of FMA peak. `dot_f32` uses four
  independent accumulators; with one, every FMA depends on the previous and the
  loop runs at FMA latency rather than throughput.
  Its paths, `embed` and the expert products all size a row by `quant::row_bytes`, so a row that ends inside a block is refused rather than truncated.
- `dot_f32_x4x3` reuses four weight rows across three activation columns in
  batched prefill; remaining columns/rows use the smaller kernels.
  A prompt row takes the three-, two- or one-column dot by its place in the batch, so the three give a column the same bits: FMAs per lane within each `DOT_SEGMENT` of 512 values, each segment's lanes added to that lane's total in order, the eight totals added in order, then the tail's FMAs in order, which `backend-group` holds each column of all three to.
  The segments bound a lane's chain: one chain of 8 lanes over a whole row was, in an emulation over uniform positive products, up to 5.5 units of the exact sum (2^-24 of the sum of the products' magnitudes) at 5120 and 12.6 at 20480, and the segments bring both to 2.1 and 2.6, where `dot_float`'s four accumulators give 2.5 and 2.6 (issue 1518, `dtype` holds 4 units).
  A row of at most 512 values is one segment and keeps the bits of a single chain.
  Every segment but the last is added to the totals in memory, outside the FMA loop; the last one is added to its totals in registers and `total_then_tail` reads the lanes with shuffles, so no accumulator is stored and read back; adding the last segment through memory as well left the Qwen3-8B F32 prompt 6.0% below the single chain on Windows, and this order is level with it (PR 1576).
- F32 matrices use those same float dot kernels directly on resident host
  weights, without a dequantization buffer or row copy. Quantized inputs retain
  the existing row staging and fused decode paths.
  F32/F16/BF16 weight decode goes through `row_dot`, using `dot_float` one row at a time for contiguous weight access; this has a different reduction order from the fused four-row dot.
- `DOT_ROWS` is the fused kernel's width, not a tuning constant. A cache-byte
  budget was measured instead and was worse at every size (see
  `docs/STATUS.md`).
- `matmul_group`: shares quantized activations across multiple Q4_0,
  Q4_1, Q5_1, Q4_K, Q5_K or Q6_K decode projections in one pool dispatch. `RowRuns`
  also admits batches of generated rows. F32, Q8_0, prompt rows, single projections
  and unsupported integer-dot configurations fall back to separate matmul
  calls; small grouped jobs run on the caller (`split_rows`, below).
  Whether every row is a generated token's is read through `for_each_run`, so malformed runs are refused here as in `matmul`.
- `dot_row_impl`: AVX2 fused dequant + FMA accumulation over int8 blocks.
  The stored half scale is broadcast directly from memory before F16C
  conversion; signed byte groups load directly into the widening operations.
  Float activations and per-lane accumulation order are unchanged.
- **Order of operations decides whether a kernel can overflow, and the two
  families differ.** `dot_row_impl` folds the scale into each weight before it
  meets the activation, `(q*d)*x`, avoiding the demonstrated scale-after-sum
  overflow. This does not prevent accumulation overflow under cancellation.
  The fused K-quant dots accumulate
  `sum(q*x)` and apply the scale afterwards, which is what makes them fast and
  what lets a large activation reach infinity before a small scale could bound
  it. Those rows fall back to dequantizing first when the fused result is not
  finite. Do not "simplify" the Q8_0 kernel into the same shape: measured at
  q=127 and x=2^123 the accumulate-first form reaches 4.3e40 where the exact
  answer is finite. `tests/fused_dot_overflow.cpp` pins both families.
- The `rms_norm_raw` helper under `rms_norm_rows`, `gated_rms_norm` and `norm_rope_raw`, and
  `rope_raw` under `norm_rope_raw`: AVX2 vectorized with scalar tails for
  non-multiples of 8.
  The tails' multiply-adds are explicit FMAs, `rope_raw`'s the same ones as its vector body, so a build that contracts expressions and one that does not give the same bits (docs/QWEN35.md, Row classes), and `rms_norm_raw`'s tail scales by the row's factor times the weight, as its body does.
  `dot_raw<Accs>` is its sum of squares, a row's dot with itself, and the dot of `signed_sqrt_gate`: Accs accumulators of 8 lanes over steps of 8 * Accs values, the last whole vectors one to each in turn, a pairwise tree of the accumulators, two hadds and the tail's FMAs; `rms_norm_raw` takes one by default, which every model's RMSNorm keeps.
  The mHC ops take 8, which sum DeepSeek-V4.1's 20480 squares a row within about an F32 tree sum's error, as the reference's `square().mean()` does; on the 1214 file's streams one accumulator over them was up to 4.5e-5 off in relative terms against the reference's 1.8e-7, 8 at most 1.9e-7, and one accumulator put `hc_coeffs` over the 1214 gate's Part A bound in every layer (issue 1495).
  `norm_rope_raw` norms each head and rotates its first dims from heads read at a stride of their own into contiguous heads, the one norm and rope of `norm_rope_partial`, which Qwen3 reaches in place at the full rotary width through `Backend::norm_rope_kv`.
- `silu_of`, `softplus_of` and `decay_of`, with `sigmoid_of` from `backend.hpp`: the elementwise ops' transcendental steps, each computed in one place with `std::exp` per element.
  `softplus_of` takes its argument as it is above 20, and its `exp` in float and its log in double, rounded once, so its value does not follow how the C library rounds the float `log1p`, and `decay_of` gives 0 for a decay factor below 2^-126, as every backend does, so the factor does not depend on the host's denormal handling, though a state value it scales below 2^-126 does.
- The qwen35 layers' ops (`backends-backend.md`), each on the pool with every value computed by one routine whatever the thread count, so the thread count and the grouping of rows into calls change no bit.
  - `causal_conv_silu`: one task per (view, channel), which reads the channel's carried rows from slot `src`, zero before the sequence's start, walks the view's rows through a window of the last raw values and leaves that window in slot `dst`; on the calling thread below 32K row values.
  - `gated_delta_rule`: a prologue over the rows writes the L2-normed q and k of every K head and each V head's beta and decay into scratch, then one task per (view, V head) copies its matrix from slot `src` into slot `dst`, or zeroes it at length 0, and runs the recurrence there token by token (`delta_rule_head`), a token of several steps as that many sub-tokens, the j-th reading the key, value and beta j steps on, that decay by 1 past the first and store their output at the last.
    One step with no decay floor runs `delta_rows<false>` and `delta_rule_head<false>`, where the step count is a compile-time 1, so qwen35's rule compiles to the one-step loop with no steps division, decay select, conditional store or floor; several steps or a floor run the `<true>` instances.
    Each V column's arithmetic is its own, with every multiply-add an explicit FMA and the sums over K in row order, so the columns run 32, 8 or 1 at a time with the same bits, and a block of 32 columns of a 128-row matrix stays in the first-level cache over a whole view's tokens.
  - `argmax_rows`, `argmax_part`, `argmax_pick` and `embed_ids`, the embedded drafter's (`backends-backend.md`): on the calling thread, a row at a time, `embed_ids` through `embed` for each valid id.
  - `gated_rms_norm`, `norm_rope_partial` and `sigmoid_mul`: row by row through `spread`; `gated_rms_norm` and `sigmoid_mul` do not read their row runs, since the CPU keeps no activation copies. The gated norm selects the existing `silu_of` or `sigmoid_of` helper through `NormGate`, and under `silu_first` gates the head before `rms_norm_raw` norms it in place against the head's own dim of the `heads x dim` weight.
    `clamped_relu_sq` keeps `std::tanh` per element, as `softcap` does.
  - `tanh_gate_add`: x + tanh(gate) * y a head, with `tanh_exact` (`core/tanh.hpp`) and no contraction, the order `llmx_tanh_gate_add` keeps.
  - `l2_clip`, `query_mix` and `tanh_gate_mix`: row by row through `spread`, the norms, dots and softmax sums in double, each product rounded to float in HF's order; they read no row runs. A normed mix is `rms_norm_rows` of each query of it in place.
  - `state_slot` resolves a slot using that layer's full `StateStorage::slot_floats(layer)` stride and refuses storage of another backend. The conv and delta recurrence address only the common `StateShape` prefix, leaving any per-layer F32 tail unchanged; both resolve every view's slots before they write anything.
- `depthwise_conv` runs one task per view and block of 64 channels, each row naming its taps' sample rows (the current row, a window row or zeros) once for the block: a ring is copied to `dst` first, the `(taps - 1) * dilation` history rows are loaded from the tail or the ring into a local window before any write, then the rows go in order, rows outer so a row's channels are contiguous, and each sample enters the window after its own taps are read, so `out` may be `x`. Each tap is a multiply for the oldest and a fused multiply-add toward the current one, zero samples included, then the activation, the residual and the divisor (skipped at 1); a tail is rewritten from the window, a ring gets a pass's last `ring_rows` rows.
- DeepSeek-V4.1's mHC ops compute one row on one worker in a fixed order with explicit `fma`, so a row gives the same bits alone, beside others and at any thread count: `hc_coeffs` sums the squares with `dot_raw<8>` and normalizes comb in F32, `hc_collapse_norm` collapses into its output row and normalizes it there with `rms_norm_raw<8>`, and `hc_expand` builds each row in a per-thread buffer, so it runs in place over the stream.
- `CpuKVStorage::pooled_row` is the one address of a group's pooled row in its block, which `pool_view`, `select_kv`, `pool_write`, `indexer_scores` and `sparse_attention_sink` all take; `CpuKVStorage::auxiliary_row` is a token's auxiliary row, which `pool_view` and `raw_index_scores` take.
- `indexer_scores` scores -inf at a pooled row whose positions start before the view's `first`, as a drafter's view from position 1 reads (`ModelPlan::draft_first`).
- `raw_index_scores`, `indexer_scores` in `IndexForm::raw_blocks`, is a loop body of its own beside deepseek41's: a task a row and block reads each key of the block once for every head, each dot an `fma` chain in d order and the block's maximum in position order, a NaN dot holding its block at NaN so `candidate_blocks` refuses it, so a row's scores have the same bits alone and at any thread count.
- Its selection ops keep a heap of k picks a row, so a row of any length needs O(k) workspace, and `sparse_attention_sink` decodes a packed row's named rows once a row, a chunk of rows of about 16 MiB at a time, then runs one (row, head) pair a worker, so these too give a row's bits alone and at any thread count.
- The Qwen4Exp stream ops: `group_rms_norm` applies the shared RMSNorm routine to each group's own gamma slice, and `silu_scaled` applies SiLU after its scale. `mix_streams` takes the per-element sigmoid gate, multiplies the normalized stream values, and averages over streams. `inject_streams` adds the block result to each residual stream with `2 * sigmoid(raw_gate / streams)`. `signed_sqrt_gate` reduces each key/query group with `dot_raw<8>`, which keeps Engram's 5120-wide dots within about an F32 tree sum's error (issue 1572), divides by `sqrt(dim)`, clamps the absolute score to `1e-6` before its signed square root, a zero score's sign 0 or, under `ZeroSign::kept`, its own sign bit, and gates the shared value. Row-wise work uses `spread`; `silu_scaled` uses `chunk`. `tests/stream_ops.cpp` holds their F32 equations, thread invariance, guards and alias contracts.
- `select_kv` pools the complete compression groups its rows complete (`pool_view`, as `pool_kv` does for a caller's rows) into their pooled rows of the auxiliary blocks: raw auxiliary F32 keys averaged, F32 RMSNorm with the stored GGUF multiplier and split-half RoPE at the first token position; every earlier group's kept row is read as it is. The caller supplies queries already normalized and RoPE-rotated. It scores each causal query in F32 by summing the rectified per-head dot divided by the square root of its width across heads, selects the highest-scoring complete groups with earlier groups winning exact ties, sorts selected token IDs chronologically, appends the causal partial tail, and pads to `budget + compression - 1` IDs with `UINT32_MAX`. Preflight checks cover geometry, views, CPU storage, spans and output/input overlap before the ID buffer is changed. This all-F32 operator does not reproduce mixed-precision HF casts or perform sparse attention; HF `topk` leaves tied-index order unspecified.
- `sparse_attention` reads the original K/V rows named by each query's chronological U32 ID row. It ignores `UINT32_MAX`, future IDs and positions before the view's `first` before cache access, maps query heads to KV heads by the GQA ratio, computes a max-subtracted softmax over selected keys, and accumulates values in F32. K and V independently support F32 or F16 cache storage; an empty selection writes zeros. It preflights every view, operand span and output alias before writing. Over id groups and blocks (`Backend::sparse_attention`, the mode `sparse_attention_blocks`) a slot is position o of the block its id names, taken in slot order, entry by entry, so the softmax chain at groups 1 and block 1 is the one-position call's. `tests/sparse_attention.cpp` holds it to an independent double-precision oracle across widths 8, 128 and 256 and all four K/V type pairs, with batched and per-row bit equality, refusal guards and the selector-to-attention chain.
- The vision encoder's ops (`backends-backend.md`), every value computed by one routine whatever the thread count: `layer_norm_rows` row by row through `spread`, its mean and variance in double in element order and each output rounded once from double; `gelu` through `chunk`, `gelu_of` evaluating either form in double and rounding once; `add_bias` row by row; `mix_rows` row by row, each output's taps an explicit FMA in tap order and then one add to the row.
  `attention` through a non-causal view takes every position of the view for each row, the same loop as the causal path's, from the row's own position minus `KVView::window` where the view has one.
  `tap_weighted_rows` runs a task a row, each channel's taps summed in tap order in float before the sum is stored or added to the row.
  `norm_rope_partial` with several streams, without a weight or in a form other than the plain one gathers each row's angles from its streams' table rows into `kRopeHalfMax` floats on the stack, refusing a wider rope, then norms where a weight is given and rotates with the same `rope_raw`, or `rope_form_raw` pair by pair with its multiply-adds for the other forms; one stream with a weight is the path it was, at any width.
  `tests/vision_ops.cpp` holds them to double-precision references, the thread counts 1 to 16 and a row or an image alone against beside others.
- `rms_norm_rows`, `silu_mul`, `add`: the batched forms the model calls.
  Private helpers decide dispatch.
  `spread` keeps a stage on the calling thread below two rows per worker; `chunk` keeps elementwise spans under 32K elements there; `split_rows` hands the row dots of a decode matmul, `matvec_q8x`, `matmul_group` and the routed decode entries to the pool in one contiguous range per worker, and keeps them on the caller below eight rows per worker, except an F32/F16/BF16 weight decode matmul, which splits as the batched float path does, from `DOT_ROWS` rows per worker in whole `DOT_ROWS` chunks.
  The thresholds are properties of a host thread pool - waking it costs more than the work - and a device backend must not inherit them.
  `silu_mul` and the decode step's GLU take `swiglu`, the clamps then the form's GLU (the softcap form clamping nothing), and keep `std::exp` per element, as `softcap` keeps `std::tanh`: a vectorized approximation would shift logits and needs its own correctness gate.
  With a limit it clamps the up value on both sides and the gate value from above, in the reference's order, a NaN passing through.
- `parallel_for` stays public here but is deliberately off the `Backend`
  interface; the batched ops above are how the model gets parallelism.
- `CpuKVStorage`, `kv_layout`, `kv_alloc`, `kv_write`: the physical half of the paged KV cache.
  Per layer, block `b` of K or V holds `[kv_head][token][head_dim]`, so a head's history is contiguous inside a block.
  The storage derives from `BlockKVStorage` (`backends-kv_storage.md`), which backs blocks in doubling steps as ids are first written, up to the budget, copies the history into exact-size buffers for every layer before publishing any, and checks the views.
  Its copies are eager, so its `retire` keeps nothing, and its `after_growth` resolves each layer's host pointers once per growth, which `kraw`, `k`, `kh` and their V forms read.
  `KV_BLOCK_TOKENS` is 128, fixed by the screening in `docs/KV-CACHE.md`; it is a property of this backend, not a knob.
- `attention`: causal GQA over a `KVView`. Heads use the persistent worker
  pool and separate score rows, reused across queries. Blocks are walked in
  table order with one global softmax and token-ordered value accumulation
  across block edges, so the arithmetic is that of a contiguous history.
  The backend grows scratch to the sequence being processed, rather than
  reserving the model's full context.
  AVX2 dots and weighted value accumulation have scalar tails, of explicit FMAs.
  Vectorized dot reductions change summation order and require the HF gate.
  Value coefficients are normalized once, then output accumulators stay in
  registers across the KV sequence: 32-lane tiles, eight-lane remainders, and
  scalar tails. This avoids repeatedly loading/storing output rows while
  retaining each value lane's sequence order.
- Decode rows and prompt rows: with row runs a generated token (extent 1)
  takes the decode dots and a prompt's rows the batched float path, or the
  prompt dots for routed experts (below) and for K-quant rows at least
  `kPromptDotsFrom` (4096) wide, where the float path's dequantized row
  blocks no longer stay in the first-level cache, so a row computes the same alone
  or beside others; without runs a one-column call is decode. The decode dots (`q8_dots.hpp`) quantize a call's activations once
  per block of 32, 16-bit for Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, Q6_K and MXFP4, and meet the packed
  weights in integers (`madd`), one scale per block; the float
  dots they replaced converted every weight and were bound by arithmetic.
  Routed and smaller dense Q4_K/Q5_K prompt scratch keeps weight codes as bytes
  until the shared 16-bit dot widens them. Dense prompts with at least eight
  columns expand two weight rows for sixteen columns, or four rows for the
  eight-column remainder; activations remain 16-bit in both paths.
  If a tiny finite block overflows the float reciprocal, an exceptional scalar
  path uses the smallest positive representable scale covering its magnitude
  range, then rounds double-precision ratios to nearest, ties to even. This
  preserves zeros, signs and the sum of the packed integers even when the
  ordinary scale would round to zero; tiny endpoints need not reach the integer
  limit when a finer covering scale cannot be represented. Normal-range SIMD
  arithmetic is unchanged. The fallback is checked strictly for nearest
  reconstruction; ordinary controls allow the existing float-rounding error.
  The range tests compare reconstructed values against the original inputs and
  neighbouring integer representations; they do not reuse the encoder formula.
  Gradual underflow is assumed; flush-to-zero and nonfinite input handling are
  not established by this check.
  Q8_0 always reads the original F32 activations through the existing float dots, including grouped and routed calls; its integer consumers are removed.
  The device comparison references and float-kernel checks request F32 on each matrix call; no mutable backend precision switch is needed.
  `each_run` reads the runs through `backend.hpp` `for_each_run`, keyed by whether a run is a generated token's.
- `route_experts`, `matmul_experts`, `matmul_experts_add`: routing in
  float, a row whose sum is NaN given `kNoExpert` picks and a probability below FLT_MIN counted as 0, the sqrt_softplus and sigmoid rules in `route_biased` with a taken mark a pick, each row's bias `RouteRule::bias_stride` floats after the last's, since their keys may be negative, then the entries grouped by expert, those without an expert left out. Under `RouteRule::logit_bias` the sigmoid rule ranks by the logit + bias in place of the score + bias. For types with integer dots, a generated token's entries take
  the decode dots, every such entry's rows of a call in one pool dispatch. A
  prompt's entries take the prompt dots (`q8_dots.hpp` `dot_block`): stretches
  of 16 of an expert's rows handed to workers as they free up, each against
  all of that expert's entries. The block walks the inner dimension 256
  values at a time, unpacks each weight row's 256 once into a buffer every
  entry then reads, keeps each group of 32's products exact in integers and
  meets eight groups' scales in one vector multiply-add, so a (row, entry)
  pair accumulates in the same order whatever else is in the block. The
  activations are quantized once per call, split across the pool, and gate
  and up share them. For MXFP4, whose prompt uses float products over the selected policy's inputs, or where a type has no quantized dots, including Q8_0, or with an F32 or BF16 request, a prompt's entries take float products
  (`float_rows`, the row blocks `matmul_raw`'s float path walks): stretches of 32 rows of every expert with entries are handed to workers as they free up, in one dispatch, and each entry's activation row is read and its products written in place, so an entry has the bits of its expert's plain prompt product of it alone.
  `dequantize_row` widens MXFP4 and Q5_1 rows eight values per instruction with the registry decoder's operations in its order, and every other type through the registry decoder.
  Q5_1's codes come from `q8::codes_q5_1`, the decode and prompt dots' own unpack. Q5_1's `d * q` is exact (a half scale times a 5-bit code has at most 16 significant bits), so the widened values have the decoder's bits whether a compiler fuses the decoder's `d * q + m` into one rounding or not; backend-group checks that exactness over every finite half scale and code.
  Unlike the packed prompt dots, the float path has no cutoff below which it stays on one worker: one entry still widens its expert's whole matrix, and at 2 prompt rows of Qwen3.8-Flash-Next shapes the Q5_1 down took 2.0 ms at 8 threads against 8.6 ms on one.
- Experts read from their files: an expert stack adopted with its file (`adopt_file`, `CpuBuffer::file`), which the loader does only under a device expert cache (`docs/src/inference-load.md`), is read by `read_experts`, which `expert_products` and `moe_step` call once a call's routing is known.
  The experts the call picked are read at their offsets into staging of the backend's own (one buffer a stack of the call), in 2 MiB pieces over the pool, and the products read them there (`Mat::matrix`); every other op, and a call whose picked matrices pass 1 GiB (`kExpertsRead`), such as a long prompt's every expert, reads the stack in place.
  Through a mapping each 4 KiB page of a picked expert not in memory is its own fault, where the reads take a few MiB each; the bytes are the same, so every product keeps its bits.
  On ZFS a buffered read is served from the ARC, outside a cgroup's page cache, where the mapping's pages are charged to it.
- `moe_step`: a step whose rows are all generated tokens' under the default activations runs in three pool dispatches instead of the base's six, whatever its weight types (`decode_step` decides; a step of prompt rows, another dtype, an expert cache or F8_E4M3 experts takes `Backend::moe_step`).
  The first holds the router's rows, the shared expert's gate and up and its row gate; routing then runs on the caller.
  The second holds each routed entry's gate and up rows with its SiLU, and the shared expert's SiLU under its row gate; the routed and shared SiLU outputs are then quantized on the caller.
  The row gate goes through `sigmoid_gate`, which `sigmoid_mul` also takes: a NaN activation passes through as it is, so the NaN a gated row keeps does not rest on the operand order a compiler gives each product.
  The third computes the down products a task a picked expert's stretch of 128 rows, for every entry that picked it, so a worker reads each expert's rows once as one stream and a row picked by several tokens once for all of them, with the shared down's stretches beside them.
  The caller then gives each output its routed down products summed in slot order and added, then the shared down product added, the order `matmul_experts_add` and `matmul_add` give it.
  On Qwen3.6-35B-A3B Q4_K_M's shapes (EPYC 7262, four pinned workers, random experts) this took the step from 1.108 to 0.870 ms at one row and from 9.30 to 6.72 ms at eight, the down products from 0.581 to 0.360 ms; the down products had walked every entry's row of one output before the next, eight to eighty streams a worker of a few hundred bytes each (docs/STATUS-2026-11.md, CPU MoE step down products by expert).
  Every product takes the dot its own op gives a generated row, which `decode_dot` names for `matmul_raw`, `expert_products` and the step alike: `q8::dot` where the type has decode dots, `row_dot` for a routed entry of any other type and for a dense row of float storage, Q8_0, IQ4 or a K-quant, the types `widened` names as having a dot of their own.
  A dense product with neither, such as a Q5_0 shared down or router or scaled NVFP4, runs its own op (`matmul`, `matmul_add`) in its place in the order, since the batched float path sums a row by its position in a block of four; so the step keeps the base's bits, and tasks go to workers as they free up (`tasks`).
- `memory_available()`: the host memory the process can still take, the host's available physical memory or less where a cgroup or job object memory limit leaves less (`core/host_memory.hpp`). Weights on the CPU read the mapped file in place, so what counts against it is caches, activations and what a loader materializes. `memory_kept(free)` keeps a twentieth of the room the fit read (`free`) for page tables, allocator overhead and kernel workspaces (`core::host_reserve`), a rule of the host's own rather than a price from the pass's widths, which the devices' scratch takes; the fit counts it beside its explicit buffers. `reads_in_place()` is true: `adopt` aliases the caller's bytes. `is_cpu()` is true, so experts on the CPU beside it stay on it, and `memory_is_host()` is true, so a server's automatic KV budget does not take the host's memory.
- `identity()` is `cpu`: the same code on every CPU of the baseline, whatever its worker count.
- `row_class(extent)`: two classes, a generated token (extent 1), which takes the decode dots, and every longer extent, which takes the prompt path whose rows compute the same however they are batched.
- `join(members, rows, width)`: a tensor group of CPU backends in this process, joined by its first member and refused over a backend that is not the CPU; each member's partial rows sit in host memory allocated on that member, and `sum_into` reads them in member order on the first member's workers, adding the one sum to every member's residual, eight floats a step and the tail one at a time in the same order, and `sum_in_place` writes that sum over every member's partial rows; `send` checks its lane and rows and keeps the residual it is given, and `finish` sums the lane's rows then, in place or into that residual, since the members compute as they are called; `collective_bytes_per_row` is the member's partial row.

The AVX-512 path is deferred (no dev hardware to benchmark/prove lossless); a
runtime-dispatched AVX512F/VNNI kernel can be added later without touching the
`Backend` seam.

Historical comments at `83cca18` recorded 14.1 us for an empty condition-variable
dispatch and estimated 196 matvec plus 28 attention dispatches per decode token.
They also used approximate FMA latency/throughput of 4/0.5 cycles to motivate
independent accumulators. These are preserved design notes, not measurements
repeated by the CPU interface checkpoint; the original benchmark setup and raw
samples are not identified by those comments.

`run_prefill` scopes automatic Windows placement on one logical processor per core across the complete
prefill body. See [placement](backends-cpu-placement.md) for topology, fallback
and restoration rules. Nested scopes and effective thread-count changes inside
a scope are rejected. Same-count configuration remains a no-op; the guard is
for synchronous reentrancy and does not make concurrent calls safe.

Under F16 execution, MXFP4 decode reuses this activation owner with 16-bit packed inputs. Its nibble lookup widens weights directly into integer products; exceptional scale products or nonfinite fast sums use decoded F32 weights and double products over those same activations. The format interpretation and boundary coverage live in [quant-mxfp4](quant-mxfp4.md).

The prompt dots (`q8_dots.hpp`, `dot_block`) sum the products of a group of 32 values exactly in integers, and eight groups' sums then meet their eight scales in one vector multiply-add.

Read-only Q5_0, Q5_1, Q2_K and Q3_K weights use the registry decoder and existing float products: batched dense calls reuse dequantized rows, and routed decode uses the double-dot fallback, except that Q5_1 generated rows under F16 take the packed decode dots (above). Q2_K/Q3_K F16/int8 requests use wider F32 products; BF16 rounds matrix inputs through the existing CPU precision owner. The native Q2_K and Q3_K tests check matmul and routed-product bit identity across extents assigned to the same CPU row class; these operator checks are complete. Q3_K uses the same generic product owner. IQ4_XS CPU support reuses the IQ4_NL lookup loader in `dot_float`, adding eight signed six-bit subscales and 256-value block addressing. Its accumulation body and activation arithmetic are unchanged: F32/retained F16 inputs use float products, BF16 rounds inputs, and int8 requests use the existing wider F32 path. Prompts and embedding/product roles reuse the registry and shared dispatch. The native `iq4-nl` test independently checks both formats, including finite ranges and exact widened-F32 controls. Q2_K/Q3_K read-only CPU/Vulkan support and release qualification are complete; the landing evidence is in STATUS. IQ4_XS read-only support and local qualification are also complete. The [weight type table](../MODELS.md#weight-types) summarizes current CPU/Vulkan inference and writer support.

F8_E4M3 weights run one path at every row count, so a row computes the same however it is batched: `fp8_widen` widens a row's codes exactly to F32 through a 256-entry table the registry decoder fills (an AVX2 gather of eight), and `fp8_dot` sums each 128-input partial in F32 by `dot_f32` and multiplies it by its grid scale, the scaled partials summed in input order; `fp8_rows` widens each row once and takes its dot with every column, and `fp8_scales` checks the grid's count against the matrices (`gguf::fp8_grid_count`, [weight_scales](format-weight_scales.md)) before any output is written. Under `f16` the activations are rounded once to binary16 (`fp8_input`), the 16-bit inputs whose products with the exact codes the F32 sums take, and its witness is `f16`; `f32` keeps F32 inputs, and `bf16` arrives rounded by `dtype_input`. Dense, grouped, routed and embedding calls share these owners.

TQ1_0 and TQ2_0 have read-only CPU decoders in `quant/tq.hpp`. Their registered rows use the existing generic float product path, with no TQ-specific dot or activation policy. The native `tq-format` check covers packed-byte mapping and CPU matmul; it does not establish Vulkan inference or released-model qualification.

Weight operands carry optional F32 scalar/per-expert scales in `WeightView`. The CPU validates that association and uses the effective scaled weight through embedding and the six matrix entry points, including mixed grouped and routed residual calls; callers do not issue a separate scaling pass. Independent scaled controls cover dtype requests, overflow-before-product/residual behavior and invalid grouped operands before writes.

## Kernel plan

The CPU's fast paths are kernel plan rows (`backends/kernel_plan.hpp`, `docs/src/backends-kernel_plan.md`), each beside the generic op whose bits it gives, so `--kernels generic` (`generic_kernels`) turns them all off and `take_kernel_paths` names them in the `matrix-paths` record (`docs/CLI.md`, Precision).
Each row's calls and launches are counted in one block on the heap (`RowCounts`), so a `CpuBackend` stays small on a stack; the counts are read and cleared by `take_kernel_paths` as before.
Every row needs only the build's baseline, so all are live unless the generic switch is on; a call's row is counted as taken where the plan picks it (`take`) and its routine as run where it runs (`ran`), the record naming each as `op:rule routine`.

- `prompt_tile:0` and `prompt_tile:1` (`kPromptRows`, `prompt_pairs_q4_k` and `prompt_pairs_q5_k`): a Q4_K or Q5_K call of the prompt dots of 8 or more columns takes `PromptPairs`, its twin `dot_block`.
- `dense_group:0` (`kGroupRows`, `group_dots`): a decode group of two or more projections, every one on the decode dots, quantizes its input once and runs one pool dispatch over all their rows; its twin is `Backend::matmul_group`, each projection's own `matmul`.
- `moe_step:0` (`kStepRows`, `moe_step_three`): a decode step `decode_step` takes runs in three pool dispatches; its twin is `Backend::moe_step`.

The other choices of the backend are not rows.
Which products meet quantized activations, the decode dots and the K-quant prompt dots from `kPromptDotsFrom`, is the F16 policy (`dtype_path`): it sets a product's precision, so no generic twin gives its bits.
The three-, two- and one-column float dots, the 32-, 8- and 1-column delta rule and `DOT_ROWS` are the op's own blocking, which gives every column the same bits by construction.
`dot_mxfp4_wide` and the K-quant row dots' fall back to `dot_row_dequant` are chosen by the values, to keep their range, and the Windows prefill placement (`prefill_placement.hpp`) places threads and changes no kernel.
The float decode row dots (`row_dot`), which a decode row of a type or dtype without quantized dots takes, are the decode and prompt row contract (`RowRuns`): for Q4_K, Q5_K and Q6_K they apply the block scale after the sum, another order than the batched float path a prompt row takes, so no twin gives their bits and they are not a row.
A row's plan is asked only for the calls its routine serves, and a call outside them runs the generic op uncounted, by choice: a Q4_K or Q5_K prompt call of fewer than 8 columns, a group with its own inputs or scaled weights, and a step that is not `decode_step`'s (a dtype other than f16, expert slots, or a routed or shared product without a row dot).
Those are shapes the rows leave to the generic op, which may stay silent as a set's do (AGENTS.md, Device kernel sets), so the CPU record's `fallbacks` stays empty.
`backend-group` holds the rows to their twins through the plan twin (`tests/plan_twins.hpp`).
