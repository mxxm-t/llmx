# Tensor split and the staged tensor split

The design record of phases 6 and 7 of [MULTI-DEVICE](MULTI-DEVICE.md), the tensor group and the staged tensor split, both built and run with `--tensor-width` ([CLI](CLI.md), Several devices).
It was written on 2026-10-03, before the code; the sections headed "as built" in section 8 record where building changed it.
It refines that page's Tensor split section and its Three splits, one placement description with research, a measurement and an order of work.
It is a separate page because the research, the skew analysis, serving and speculative decoding over a group do not fit inside a section of the multi-device design; MULTI-DEVICE keeps the placement model all splits share and points here.

## 1. Goal

A tensor group runs every layer of its stage on 2 to 16 devices at once, so one request decodes faster than on one device or on a layer split, and a model past one device's memory runs at more than one device's speed per request.
The staged tensor split is a layer split whose stages are tensor groups (for example 2 stages of 4 devices on 8 cards), and it is designed in from the first branch, so the first version needs no rewrite for it.
It serves many users through the same scheduler, pass API and speculative decoding as every other placement, with no separate path.

What must hold, from MULTI-DEVICE's gates and AGENTS.md:
- No regression: every placement without a group (one device, CPU, CPU experts, streamed experts, the layer split, the server) keeps main's bytes and speed.
- Correctness: the rule in section 4.4, held to the HF reference.
- Speed: single-request decode scales with the group's width, and the group is measured at 1 to 64 users against the layer split, mx-llama.cpp's ROCm tensor split and vLLM on the same cards, model and bits.
- Skew: measured and bounded at every width offered (section 4.5).

## 2. Research summary (2026-10-03)

### 2.1 What llmx already has

- **Placement per role.** `Placement` names a backend for the embedding, the head and each layer's mixer and feed-forward part (`model/runtime.hpp`), a stage is a run of layers whose mixer sits on one device, and `place_model` (`model/place.hpp`) fits layers to devices by their free memory (`model/layer_split.hpp`).
- **Passes in flight.** The pass API (`reserve_passes`, `begin_pass`, `run_pass_stage`, `pass_logits`, `end_pass`, `abort_pass`) keeps P passes of different sequences in one context; each pass owns a handoff buffer per sending device, a range of logits rows and its tickets, and each device runs its passes in formation order.
- **Crossings.** The residual leaves a stage through a host-visible handoff buffer copied inside the stage's own submission, the host waits that ticket and the next stage writes it (`send`, `receive`, `cross`).
- **Devices kept busy.** A device of a split holds a device-side wait between its submissions (`Backend::hold_between_submissions`), so a waiting card keeps its clock. A tensor group's member holds once a stage, after the stage's own submission, and not after each sum's (2026-10-07).
- **The architecture contract** (`model/architecture.hpp`): a module declares roles and runs each part (embed, mixer, ffn, head, draft) as backend ops on the device its `Step` holds.
  Every residual add a part makes is a row-parallel product at the part's end: `attn_output` or `ssm_out` in the mixer, and in the feed-forward part `ffn_down`, or the routed and shared expert projections in `blocks::moe_step`.
  So in every module today the reductions of a tensor split fall exactly at part ends.
- **The planned contract fields** (ADDING-AN-ARCHITECTURE, Future split modes): a `Role` says how its tensor shards, and a `Step` carries the member, the width, the member's heads and a group-sum hook that is the identity at width 1.
- **Exactness machinery.** Kernels choose by an entry's extent class (`Backend::row_class`), never by the batch, so a row's bits follow its entry; the head split (`feat/split-head`, kept as a record, `8b60b7aeb`) showed that a call over some rows of a matrix gives the whole matrix's bits only if the device shapes its kernels by the whole matrix, since the Vulkan tile chooses its split of K from the workgroup count (`split_blocks` in `backends/vulkan/vulkan_matmul.hpp`), which follows the matrix's rows.
- **What MULTI-DEVICE decided:** groups of width 2 to 4, column-parallel q, k, v, gate and up, row-parallel attention output and down, attention by heads with each member's KV, two sums a layer, a fixed member order for the sum, a width refused unless heads and quant blocks divide by it, and the tensor split built after the layer split.

### 2.2 Megatron-LM

- Column-parallel then row-parallel MLP and attention split by heads, so each layer needs two all-reduces forward, one after the attention output and one after the MLP's second matrix; layer norm, dropout and the residual are duplicated on every device (Shoeybi et al., arXiv 1909.08053, section 3).
- The embedding is split by vocabulary and summed; the output layer keeps the logits split and fuses cross-entropy so only b x s scalars cross (same paper; `megatron/core/tensor_parallel/cross_entropy.py`).
- Sequence parallelism replaces each all-reduce by a reduce-scatter and an all-gather with the norms sharded along the sequence: the same bytes and twice the synchronization points (Korthikanti et al., arXiv 2205.05198, section 4.2.2), a training saving that adds latency at decode.
- PP x TP: tensor parallelism inside a server's fast links, pipeline stages across slow ones, because tensor parallelism's all-reduces over slow links are impractical (Narayanan et al., arXiv 2104.04473, takeaway 1); a stage's tensor ranks each send 1/t of the boundary tensor and the receivers all-gather.

### 2.3 vLLM (v0.30.0)

- `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear` and `RowParallelLinear` in `vllm/model_executor/layers/linear.py`; when the width exceeds the KV heads, each rank holds one KV head and the KV cache is replicated (`num_kv_head_replicas`).
- Row-parallel quantized weights must split on whole quantization groups, refused otherwise (`quantization/auto_awq.py`).
- Two all-reduces a layer for dense Qwen3; for Qwen3-MoE the router is replicated, each expert's intermediate width is split, and the shared expert's output joins before one final all-reduce, so two a layer (`models/qwen3_moe.py`, `fused_moe/moe_output.py`); expert parallelism without data parallelism gives whole experts to ranks and still sums at the layer's end.
- The Gated DeltaNet of Qwen3.5 shards by heads: `in_proj` column-parallel by q, k, v and z sections, the conv by channels, `A_log` and `dt_bias` by V head, the state per head shard, `out_proj` row-parallel: two all-reduces a layer (`layers/mamba/gdn/qwen_gdn_linear_attn.py`); the attention gate is fused into Q and shards with its head (`models/qwen3_next.py`).
- The custom all-reduce (`device_communicators/custom_all_reduce.py`, `csrc/custom_all_reduce.cuh`): one-shot below 256 to 512 KB, where every rank reads every peer and sums in the same order, so all ranks get the same bits; two-shot above, whose peer order rotates by rank; disabled for more than two PCIe-only GPUs and, on ROCm, enabled only on gfx94 and gfx95, so an MI50 falls back to RCCL.
- `VLLM_BATCH_INVARIANT=1` turns the custom all-reduce off and pins NCCL to one algorithm, because by default the reduction's algorithm follows the message size, which follows the batch (`model_executor/determinism/batch_invariant.py`).
- PP x TP: ranks laid out with TP innermost, `IntermediateTensors` (hidden state and residual) crossing stages, pipeline-size batches in flight, and the docs advise pipeline over tensor parallelism without NVLink (`docs/serving/parallelism_scaling.md`).
- MTP and EAGLE drafters run inside the target's tensor group (`vllm/v1/spec_decode/llm_base_proposer.py`, read for SPECULATIVE section 7).

### 2.4 SGLang (v0.5.21)

- Its parallel linear layers are adapted from vLLM's, so the sharding rules match; Qwen3-Next's GDN shards the same way and fuses the reduction with the residual add and the next norm at a layer boundary (`python/sglang/srt/layers/layer_boundary/`).
- DP attention for MoE: attention data-parallel with no replicated KV, hidden rows gathered before the MoE layer and scattered after it, the gather exact because each rank writes only its own rows.
- Deterministic inference forces the one-shot all-reduce on ROCm ("fixed accumulation ordering") and does a reduce-scatter as an all-reduce plus a slice (`kernels/aot/csrc/allreduce/deterministic_all_reduce.hip`, `distributed/parallel_state.py`).

### 2.5 mx-llama.cpp, the user's fork, on these MI50s

- **Per-op rules** (upstream's meta backend, `ggml/src/ggml-backend-meta.cpp`, weights in `src/llama-model.cpp`): weights AXIS_1 (output rows) for Q, K, V, gate, up, the Qwen3.5 gate and the head; AXIS_0 (input) for the attention output, down and `ssm_out`, whose products come out PARTIAL; norms, embedding and router MIRRORED; KV by whole KV heads; the recurrent projections and state split by heads with Qwen3.5's interleaved V heads segmented at K scale; MoE experts split inside each expert, the reduction delayed past the expert weighting so a MoE block costs one sum.
  Two sums a layer: about 129 a token on the dense Qwen3.6-27B and 81 on Qwen3.6-35B-A3B.
- **Uneven work:** card shares from that runtime's `--tensor-split` flag rounded to whole KV-head groups and quant blocks, the last card taking the remainder; a card can get nothing (Qwen3-235B's 4 KV heads at width 8) and joins the sum with zeros.
- **The all-reduce** (`ggml/src/ggml-cuda/tp-allreduce.cu`, a port of vLLM's adapted to gfx906): one-shot broadcast of F32 partials by peer stores with flags in fine-grained memory below 32768 to 262144 elements, RCCL in BF16 above; on gfx906 peer stores need fine-grained memory or they sit in the source card's L2 until the kernel ends; the sum `0 + p0 + ... + p(N-1)` is the same on every rank, but the algorithm and the wire precision follow the message size, which grows with the batch, so results depend on the batch and the card count.
- **Bugs met:** a warp race on the release flag, missing system-scope ordering at the end barrier, a two-shot scatter overrunning a slower peer's region, relaxed atomics giving garbage, and a silent fallback to a slow path from a wrong build flag (`tp-notes/car_audit_findings.md`, commits `093f2a38f`, `6d82eb5f8`, `92607b5d1`).
- **Measured decode, tg128, Q8_0** (`tp-notes/BENCH_RESULTS.md`): Qwen3-14B 40.7 tok/s on one card, 63.2 / 74.9 / 76.5 at width 2 / 3 / 4, 54.3 at 8 and 30.2 at 10; Qwen3.6-27B 21.0 on one card, 31.8 at width 2, 40.9 at 4 (48.7 to 51.7 later with whole-token graphs), 16.7 at 9.
  The all-reduce is 25 to 27 percent of decode kernel time; host enqueue took 18.5 ms a token against 3.9 ms of waiting before concurrent per-card dispatch, ranks arrived about 90 us apart, and about 80 percent of all-reduce time was waiting at the barrier (`751b6114cd`, `5d9efc8cad`).
- **Staged** (`-tps T`, `tp-notes/SM_TENSOR_PIPELINE.md`): one meta device knows the stages, layers go to stages contiguously, the residual and every mirrored tensor cross a stage seam card k to card k; full TP wins dense decode at 4 cards and staged wins at 6 and more (Qwen3-14B on 9 cards: 66.9 tok/s at 3 stages of 3 against 45.6 at width 9).
- **On llmx's own measurement of the reference** (`docs/STATUS.md`): Qwen3-32B Q8_0 on two MI50s, tg128 18.7 tok/s with its layer split and 33.6 with its tensor split, and a server at 1 / 4 / 16 / 32 requests of 32.5 / 86.1 / 124.3 / 213.3 tok/s; Qwen3-8B Q8_0 at 512/128 served 78 to 92 tok/s on 4 cards with the tensor split at 16 and 32 users, below one card's 100 to 136.
- **Determinism:** the fork accepts different hashes across modes, greedy output changes with the ubatch even on its layer split, and staged greedy output differs from layer and full tensor on long prompts.

### 2.6 Measured on the Linux machine

Phase 0 (MULTI-DEVICE, Phase 0 results): binary semaphores cross cards as sync files, timeline semaphores do not; a card reads another's memory exported as dma-buf at 9.2 GB/s on one root complex with clocks held high, 4.8 at automatic clocks, and 1.1 GB/s across complexes; a host-relayed sum costs 227 / 346 / 639 us on 2 / 4 / 8 cards; a 20 KB hop chained on the devices through sync files costs 55 us one way.

New on 2026-10-03, two MI50s on one root complex (PCI 83:00 and 86:00), RADV Mesa 25.0.7, Linux 6.17.13, default clocks, a standalone probe built from `tools/vulkan_handoff.cpp`'s helpers, 200 exchanges a chain, median of 5 chains.
An exchange is the all-reduce of width 2: each card writes its F32 partial into the peer's inbox, waits for the peer, and adds both in member order; the probe checks every sum.

| message | dispatch floor, no peer | sync files, one thread | sync files, a thread per card |
|---|---:|---:|---:|
| 20 KB (one 5120-wide row) | 13 us | 137 to 140 us | 188 us |
| 160 KB (8 rows) | 14 us | 137 to 167 us | 207 us |
| 1.25 MB (64 rows) | 26 us | 367 to 387 us | 415 us |
| 10 MB (512 rows) | 88 us | 2.0 ms | 2.1 ms |

- Every sum through sync files was correct, and the concurrent submission tested, a submitting thread per card, did not lower the cost; telling the kernel driver's wait from host recording and member arrival needs step 0's separate timings.
- A device-side wait inside one submission, spinning on a flag the peer writes, never saw the peer's writes within 20 ms: with the inbox in device-local memory of the `VK_AMD_device_coherent_memory` uncached type exported as dma-buf, with host memory imported into both cards, and with the flag written by a shader store, after a host-release barrier, and by a command-processor buffer marker.
  The writes became visible only at the writer's submission boundary, which matches HIP on gfx906 without fine-grained memory; under Vulkan the mapping of an imported buffer is the driver's, so this path is closed to llmx without a driver change.
  The first run's spin, before it was bounded, cost each card one ring timeout with a soft recovery and nothing else.
- The same wait with the Vulkan memory model, on the coordinator's review, also never saw the peer's writes: shaders with the `VulkanMemoryModel` capability and `vulkanMemoryModel` and `vulkanMemoryModelDeviceScope` enabled on both cards, the data and the flag as `atomicStore` with release and `gl_SemanticsMakeAvailable` after an acquire-release barrier, the spin and the sum as `atomicLoad` with acquire and `gl_SemanticsMakeVisible`, at `gl_ScopeDevice` and at `gl_ScopeQueueFamily`, on both inbox placements: every wait timed out.
  The driver's ISA (`RADV_DEBUG=shaders`) shows why: the release stores and acquire loads become `buffer_store_dword` and `buffer_load_dword` with `glc` and `s_waitcnt`, which bypass only the L1, and nothing writes the L2 back or invalidates it, for which gfx906 has no shader instruction; device scope, the widest Vulkan gives, is satisfied inside one card's L2, and another card is outside every Vulkan scope.
  So on this driver and these cards a sum waits at a submission boundary; a driver that maps imported or shared memory uncached on the writer, as HIP's fine-grained memory does, would change that, and step 0 reruns the test on each driver it meets.

Step 0 (2026-10-04), `llmx-vk-handoff exchange` on the four MI50s of one root complex (83:00, 86:00, 89:00, 8c:00), the same driver and clocks, 200 epochs a chain, median of 5 chains, every sum checked and none wrong, inboxes in uncached device memory exported as dma-buf:

| width | 20 KB | 160 KB | 1.25 MB | 10 MB | members' arrival spread at 20 KB |
|---:|---:|---:|---:|---:|---:|
| 2 | 154 us | 166 us | 380 us | 2.2 ms | 60 us |
| 3 | 224 us | 293 us | 933 us | 6.2 ms | 134 us |
| 4 | 268 us | 433 us | 1.82 ms | 11.9 ms | 200 us |

- The dispatch floor with no peer is 13 to 19 us at 20 to 160 KB; host memory imported into every member as the inboxes costs about the same at 20 KB (151, 170 and 278 us) and more for large messages, bound by host writes.
- The flag wait under the Vulkan memory model, at device and queue-family scope, on both placements, never saw a peer's write inside a submission: at width 2 with modules validated by the build and declaring the device-scope capability, and earlier at widths 2 to 4 with modules that lacked it, which review found invalid and which count only as observations.
- The sum grows with the width faster than a member's work shrinks: every member writes its partial into every inbox, so a member's link carries W - 1 copies each way.
- Pass costs measured with `llmx bench` (ms a pass), the inputs of section 5: Qwen3.6-27B Q8_0 on one MI50 at 1, 8, 16, 32 and 64 rows 43.2, 107.2, 206.7, 438.2 and 1543, pp512 1972 a chunk and pp2048 8123; Qwen3-32B Q8_0 over two MI50s at one pass in flight, so the total work, 51.5, 141.4, 274.9, 496.8 and 1057, pp512 2503 and pp2048 6834, the last pipelined over the two stages.

### 2.8 The reference's tensor split on ROCm and CUDA (2026-10-04)

Read in the fork's tree (`ggml/src/ggml-cuda/tp-allreduce.cu`, `ggml-cuda.cu`, `ggml-backend-meta.cpp`) and notes (`tp-notes/TENSOR_PARALLEL.md`, `tp-notes/ENV_VARS.md`, `tp-notes/research/mi50-decode-bandwidth-roofline.md`, `mi50-meta-parallel-lane-dispatch.md`), at its HEAD `1cebb44883` and its newest all-reduce branch tip `19d784ad0e`.

**How a sum becomes visible on the other cards without the host:**
- Every rank writes its F32 partial as wide stores straight into each peer's staging buffer (peer stores, not peer loads), then `__threadfence_system`, then an entry barrier; each rank then reads the peers' slots in its own staging with non-temporal loads and adds every slot in rank order, so every rank keeps the same bits, then an exit barrier (`k_broadcast_reduce`, `tp-allreduce.cu` lines 227 to 345).
- The staging is fine-grained device memory (`hipDeviceMallocFinegrained`) and the flags are uncached (`hipDeviceMallocUncached`); with `HSA_FORCE_FINE_GRAIN_PCIE=1` the kernel's peer stores are write-through and leave the writer's L2, which gfx906 cannot write back from a shader (no `buffer_wbl2`), so they reach the peer's memory inside the kernel; without it the fork falls to a one-shot path with an N x N event handshake, 24 driver calls a sum on 4 cards.
- A rank never writes its own slot locally: a local store to fine-grained memory stays in its L2 and the non-temporal load misses it, which cost about 2 perplexity points before it was found.
- The barriers are per-block flags, a monotonic epoch, start and end arrays alternating, stored into each peer's slot with system-scope release atomics and spun on with system-scope acquire loads; relaxed ordering gave garbage on these cards.
- One kernel a rank a sum, 16 blocks of 512 threads on HIP; a two-shot form (reduce-scatter and gather by peer writes) above a size and width crossover; messages past the size gate (32768 elements at width 2) go to RCCL in BF16, so a prompt's sums and a decode token's take different paths and wire precisions.
- On CUDA the same kernels run on plain device memory with `st.release.sys` and `ld.acquire.sys`, peer access required on every pair, NCCL as the fallback.

**What a sum costs there:** implied about 42 us on 2 cards and 58 on 3 (Qwen3-14B Q8_0, no profiler), a protocol floor of 17 us; under the profiler on 4 cards a mean of 69 us of which about 95 percent is waiting at the entry barrier, the ranks starting 90 us apart because one host thread launches them in turn.

**What it does about skew:** a dispatch thread a card (`GGML_META_PARALLEL_DISPATCH`, mean sum 50 to 31 us, start spread 59 to 32 us), the whole token captured as one HIP graph (`GGML_META_TOKEN_GRAPH`), two-shot at 5, 8 and 10 ranks (+18.6 and +20.8 percent decode at 8 and 10), and staged groups past 4 cards (Qwen3.6-27B on 9 cards: 33.6 tok/s at 3 stages of 3 against 16.7 at width 9).

**Its environment:** the image `mxxm/mx-llama.cpp:gfx906` (`eefc4e732`) sets `GGML_ENABLE_CUSTOM_AR=1`, `HSA_FORCE_FINE_GRAIN_PCIE=1`, `GPU_MAX_HW_QUEUES=8`, `HSA_OVERRIDE_GFX_VERSION=9.0.6` and `LLAMA_ENABLE_MTP_OPT=1`; `tp-notes/ENV_VARS.md` adds `GGML_META_XFER_RCCL=1` for staged transfers; the image's library was built with HIP graphs and carries the lane dispatch and the token graph, on by default (Qwen3-32B Q8_0 at width 2: tg128 33.55 tok/s as shipped, 33.67 with dispatch, graph and RCCL transfers set, 32.14 with dispatch and graph off); `NCCL_MIN_NCHANNELS=8` gave pp512 573.2 against 569.8 and tg128 33.87 against 33.63, within noise; `GGML_TP_AR_BCAST_DB` is not read by this build, and the notes list it as stale and never promoted.
No script, docker file, Dockerfile or note of the fork carries a commented-out export; of the variables its notes recommend beyond the image's environment, HIP graphs (`-DGGML_HIP_GRAPHS=ON`) are built into the image, `GGML_TP_AR_BCAST_DB` is not read by this build, `NCCL_PROTO=LL` is neutral for decode beside the custom all-reduce and costs 24.5 percent of pp4096, and `NCCL_MIN_NCHANNELS=8` made no difference here.
The verbose log of every run below reads `TP custom AllReduce: initialized for 2 GPUs, path = broadcast F32 + twoshot F32 (peer-write, size-adaptive, lossless)` and `token graph owns the token`, the fast path; its kernel timing (`GGML_TP_AR_KTIMING=1`) counts 128 sums a token on the 32B, about 80 percent of each in its barriers.

**Measured here on 2026-10-04,** the same MI50s of one root complex (83:00, 86:00, 8c:00), HIP devices pinned by passing only their render nodes, default clocks, `-sm tensor -ngl 99 -fa 1 -lm dio`, `llama-bench -p 512 -n 128 -r 3`, and `llama-server -np 64 -c 65536 -cram 0` under `tools/server_load.py` with 512-token prompts and 128-token replies (output tok/s, best of two rounds); beside them llmx at main `e8995d76` on Vulkan on the same cards and workload (`llmx serve`, 64 sequences, 16 on one card, whose states do not leave room for more):

| Qwen3.6-27B Q8_0 | pp512 | tg128 | 1 user | 4 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference tensor split, 2 cards | 626 | 36.7 | 28.5 | 49.3 | 53.5 | 56.8 | 61.7 |
| reference tensor split, 3 cards | 779 | 41.5 | 34.7 | 54.9 | 63.6 | 68.9 | 72.0 |
| llmx, one card | 260 | 23.1 | 15.4 | 31.5 | 33.1 | 33.5 | 33.1 |
| llmx layer split, 2 cards | | | 17.0 | 42.5 | 62.9 | 61.6 | 66.7 |

| Qwen3-32B Q8_0 | pp512 | tg128 | 1 user | 4 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference tensor split, 2 cards | 570 | 33.6 | 26.7 | 55.2 | 65.5 | 75.8 | 87.5 |
| reference tensor split, 3 cards | 731 | 43.7 | 34.4 | 69.5 | 81.5 | 102.3 | 110.8 |
| llmx layer split, 2 cards | 205 | 19.4 | 13.6 | 34.4 | 51.3 | 48.9 | 50.9 |

- The reference's server first ran with its default 8 GiB host prompt cache, which on the hybrid 27B evicted an entry every 0.3 s and gave 8.7 tok/s at 32 users; `-cram 0` gave the rates above, and is the arm shown.
- Width 4 on one complex waits for the fourth card; it is recorded when measured.
- On this prompt-heavy load both runtimes are bound by prefill: llmx's layer split serves about 0.4 requests a second, near one 512-token prefill of 2.5 s at a time, so its stages do not overlap different requests' prompts here.

### 2.9 Upstream llama.cpp's all-reduce (read 2026-10-05)

Read at ggml-org/llama.cpp `8345f333951c` (master, 2026-10-05): `ggml/src/ggml-cuda/allreduce.cu` and `allreduce.cuh`, its dispatcher in `ggml/src/ggml-cuda/ggml-cuda.cu`, and `ggml/src/ggml-cuda/vendors/hip.h`; the file came with PR #22299 (2026-05-10) and runs under HIP since PR #27825 (2026-09-15). No code is taken from it.

- **Scope:** exactly two ranks, without peer access, staging through pinned host memory; its default on Linux is still NCCL, this path the fallback.
- **Selection** is by bytes on the wire: below 1 MiB a kernel path, from 1 MiB a copy-engine path, the threshold and chunk size set by environment variables.
  The wire is BF16 by default, both operands rounded to it before the add, so its default is not exact for F32; exact F32 needs its BF16 threshold set to 0.
- **Small path:** one kernel a rank on the rank's compute stream writes its input into its own slot of pinned host memory (allocated portable and mapped, one device pointer used by both cards), fences at system scope, stores a rising call token into its own flag with a volatile store and a system fence, spins with a short sleep until the peer's flag holds the token, fences again and adds the peer's slot; no atomics, no timeout, the flags on a 64-byte stride; pieces of 1 MiB with a new slot and token each.
  Its comment argues only single writer and single reader; that the reader sees the store promptly is assumed of the host mapping.
- **Large path:** chunks of 512 KiB to 2 MiB (a quarter of the message), each rank's device-to-host copies on a stream of their own, the peer's host-to-device copy of a chunk waiting on that chunk's event across the cards, then one add on the compute stream behind the last copy; a rank's copy in of chunk c overlaps the peer's copy out of chunk c + 1, and both directions run at once; the compute stream is still ordered behind the copies.
- **Its numbers** (PR #27825, an RX 6800 XT and an RX 9070, a 31B Q6_K model, against its butterfly fallback): pp2048 384 to 445 tok/s, tg512 23.6 to 24.2.

What applies here:

1. **Its large path is step 7's overlap in another form:** transfers issued apart from compute and ordered by events a chunk, so a chunk moves while the next is produced. Here the copies are commands of the member's own queue, so the overlap is between micro-batches of a pass (section 6, step 7), with the same chunking idea: a sum's copy of one micro-batch runs while the next computes.
2. **Its flag in host memory is the wait inside a submission that section 2.6 could not get,** and it shows which half of that failure was ours to remove.
   With a dma-buf the wait cannot work, since the import's implicit sync orders the two cards' whole submissions (section 4.3).
   With host memory imported into both cards there is no shared reservation and no implicit sync, and the flag wait failed there for another reason: RADV maps imported host memory cached, so a reader's L2 keeps the flag it read first (the sums of those runs were right once the spin timed out, the data having arrived).
   HIP's mapped host memory is read and written past that cache; under Vulkan the same mapping is a matter of the driver alone, since the kernel's address-space mapping call already takes an uncached memory type for a buffer (`AMDGPU_VM_MTYPE_UC` in `include/uapi/drm/amdgpu_drm.h`), which RADV uses for `VK_AMD_device_coherent_memory` and not for an imported host pointer; whether the kernel honours it for host pages on gfx906 is what the measurement would show.
   So a route not tried: a RADV change, with no kernel change, that maps an imported host pointer uncached on both cards, then the flag wait of `llmx-vk-handoff exchange` over host inboxes, a variant the tool had until this route closed.
   Measured so (2026-10-05, Mesa 25.0.7 patched in a container, nothing on the host changed): the kernel takes the uncached mapping of an imported host pointer and the flag is still never seen, at widths 2 and 4 and every size, the spin's reads taking about 5 ns each, a cached read; so the mapping type alone does not bypass the cache for host pages on gfx906, and this route is closed as tried.
3. **Not taken:** the BF16 wire, which is not exact; the unbounded spin; two ranks only.

### 2.7 What the research decides

1. Two reductions a layer is the floor for every Qwen layer kind (attention, Gated DeltaNet, dense and MoE feed-forward); sequence parallelism doubles the synchronization points and is not taken.
2. The reductions sit at part ends in llmx's modules, so the runtime can sum between parts and a module needs no mid-part hook.
3. A fixed reduction order gives every member the same bits, as vLLM's one-shot and the fork's broadcast do; an algorithm or wire precision chosen by message size breaks batch invariance, as the fork's results and vLLM's batch-invariant mode show, and is not taken.
4. On Vulkan here a reduction costs about 154 us at decode sizes at width 2 and 268 us at width 4 (step 0), so a width-2 group pays about 19.7 ms of sums a token on a 64-layer model; that, not bandwidth, sets Vulkan's gain (section 5).
5. Widths above 4 lose on this hardware in every measurement found (the fork, MULTI-DEVICE's skew figures), and the staged form recovers them.

## 3. Words used here

```
Group      an ordered set of devices of one backend kind and one device profile that run the same layers together; width 1 is a single device.
Member     one device of a group, in the member order placement gives it (section 4.1); member 0 is the first listed unless the group's backend times another order faster.
Stage      a contiguous range of layers on one group; the embedding goes with the first stage and the head with the last.
Partial    a member's share of a row-parallel product, summed over the group at the end of a part.
```

A layer split is stages of width-1 groups, a tensor split one stage of width W, and a staged tensor split S stages of width W.

## 4. Design

### 4.1 One placement for all three splits

- `Placement` gains its groups: the backends of each group in member order, every group of one width.
- The groups and their member order are placement's, set once before the fit and the load (`order_members` in `model/place_request.hpp`): it asks the listing's first backend once (`Backend::member_order`) for a permutation of the whole device list, each consecutive `--tensor-width` devices a group in member order, and puts the backends and names in that order, so the groups, member indices, shards, the plan's group names, `--layer-shares`, the drafter, the embedding and head slices and the first member that joins all follow it with no second path.
  The default keeps the listing, which is what the CPU and Vulkan do. ROCm and CUDA pick by one swap descent from the listing over every pair of devices in two groups: a group is its members in listing order and costs its fastest pick, any form of any transport its probes kept (4.3), at the pass's rows, or their first halving up to `kTimedCeiling` floats, on its own cards, timed once for the set, a permutation costs the sum of its groups' costs, since a token crosses every stage, and a swap qualifies only where the groups it changes sum at least 4% faster than those they replace (`kOrderMargin`).
  Of the qualifying swaps the first in listing order whose gain is within 4% of all the groups' time of the best gain is taken, and the groups go by their first member, so near ties give one pick every run, which a placement that keys anything to its devices needs.
  A group of devices of two kinds or that kept no fast transport is never formed, and the peer access a costed group's probe enabled is disabled once it is timed, so only the picked groups keep theirs. A listing of one group has nothing to swap, so it is not costed and prints nothing; otherwise under `--verbose` it prints `rocm: tensor groups ... take devices ...` with both totals and `K groups timed in X ms`; each picked group's picks are timed there into its path, so `join` times nothing twice (docs/src/backends-gpu.md, the collective).
  Two cards on sibling root ports of one x16 link sum 2.6M floats in 1.29 ms against 0.85 across (2026-11-13, an MI50 machine), which a grouping by root alone would choose the wrong way; on Qwen3.6-27B Q8_0 int8 at 2x2 pp2048 the pairing across them gained 4.2 to 4.7%.
  Member k keeps shard k and every sum adds members in member order, so the bytes do not depend on the pick; only which cards form a group and which card holds member k move.
  A timed pick without that rule gave tied pairings differently from one run to the next (four MI50s on one root complex took 0+3, 1+2, then 0+3, 2+1, then 0+2, 1+3); since the bytes do not move, a ROCm or CUDA device's identity names no index or PCI address, and a restart still adopts a kept disk directory (docs/design/DISK-TIER.md, The entry file).

  Without peer access, ROCm and CUDA run the same kernels and forms over host writes, each member's signals and slots in pinned host memory every member maps, and the join times pulls by the copy engines beside them per size (`GroupTransport` in `gpu/gpu_backend.hpp`, chosen by `group_transport` in `gpu/collective_core.hpp`; docs/CUDA.md, Collective design (planned)).
  A role names a group, not a backend; with no groups given, each backend is a group of one, which is today's placement and keeps today's code path.
- A stage is a run of layers on one group, so the pass API, passes in flight, the handoff buffers, admission over pools and the fit's balance by layer counts are unchanged in shape: the residual leaves a stage from member 0's handoff buffer (the residual is the same on every member) and the next stage writes it into every member's residual.
- The scheduler keeps P passes in flight over S stages, P = S + 1 by default for a pipelined split; a single group is one stage and runs one pass at a time, as one device does.

### 4.2 How each op shards

Each role declares how it shards, and one owner, a new `model/shard.hpp`, turns that into each member's spans of rows or columns and checks legality.
A declaration is an axis, a unit and an order:

- **axis**: output rows (column-parallel, each member's product complete for its rows), input columns (row-parallel, each member's product a partial summed at the part's end), or none (replicated, the whole tensor on every member);
- **unit**: the indivisible run along that axis, a head, a head and its gate, a KV head, or a single row or block;
- **order**: contiguous units per member, or tiled as Qwen3.5's V heads (unit j = s Hk + h belongs to K head h), so a member takes its K heads' V heads from every tile, on either axis: `attn_qkv`'s v rows, z, alpha, beta, `ssm_a` and `ssm_dt` are tiled rows, and `ssm_out` is tiled columns with the same permutation.

A tiled member's share is several spans; on the column axis each span starts and ends on a whole quant block, checked span by span and not only over the member's total.

| role | qwen3 / qwen3moe | qwen35 full attention | qwen35 linear attention | qwen4exp (QSA and linear layers) | nemochonk (GDP and sparse MQA layers) |
|---|---|---|---|---| --- |
| attention / mixer norm, q and k norms | replicated | replicated | replicated; `ssm_norm` is one V head wide and serves every head | q and k norms replicated; the mixer's own norm is its hyper-connection mix's, replicated with the mix, the indexer's projections and norms (the QSA selection) and PLE | the stream reads' and writes' weights and every norm replicated; GDP's `ssm_norm` columns by head |
| q, k, v | rows by unit: q heads, KV heads | rows by unit: a q head with its gate, KV heads | `attn_qkv`: q and k rows by K head, v rows tiled | QSA layers as qwen35 full attention; linear layers as qwen35 linear attention | GDP: q rows by head, k and v rows by head of each Householder step; sparse MQA: `attn_q` rows by head, the one KV head and the indexer replicated |
| gate z, alpha, beta, `ssm_a`, `ssm_dt` | | | rows tiled by V head | linear layers as qwen35 | GDP: `attn_gate` and alpha rows by head, beta rows by head of each step, `ssm_a` and `ssm_dt` by head |
| conv taps | | | the channels of the member's q, k and v rows | linear layers as qwen35 | GDP: the channels of the member's q, k and v rows |
| attention output, `ssm_out` | columns by head | columns by head | columns tiled by V head | QSA layers columns by head; linear layers as qwen35 | columns by head |
| feed-forward norm | replicated | replicated | replicated | the feed-forward hyper-connection mix's own norm, replicated with the mix | replicated |
| gate, up | rows | rows | rows | every feed-forward is routed (next two rows) | dense layers: `ffn_up` rows (no gate) |
| down | columns | columns | columns | every feed-forward is routed (next two rows) | dense layers: `ffn_down` columns |
| router | replicated | replicated | replicated | replicated, with the shared expert's gate | replicated, with its bias, the latent's projections and `ffn_routed_norm` |
| routed experts' gate and up, the shared expert's | rows of each expert | rows of each expert; the shared expert's rows | as full attention | rows of each expert; the shared expert's rows | up rows of each expert (no gate); the shared expert's rows |
| routed experts' down, the shared expert's | columns | columns | as full attention | columns | columns, into the latent for the routed experts |
| embedding | replicated, or rows (vocabulary) where the module declares it | replicated | replicated | replicated | replicated |
| head | rows (vocabulary) | rows | rows | rows (vocabulary), after the output hyper-connection mix, which is replicated | rows (vocabulary) |
| output norm | replicated | replicated | replicated | none; the output hyper-connection mix's norm, replicated | replicated, with `hc_head_read` |

- **Attention, KV and state:** each member runs attention and the recurrence over its own heads, keeps the KV of its KV heads and the recurrent state's common-prefix V heads, and needs no exchange inside the mixer. If a state layer has an optional per-layer F32 tail, each member also holds that complete tail under the shared slot ids. A declared token-history tail is one model-global host U32 array indexed by those slot IDs; every member receives the same current and preceding IDs for its layer step.
  Where the width exceeds the KV heads and divides into them evenly, each KV head is replicated on width / Hkv members as vLLM does, its K and V products computed on each; the fit counts the replicated cache.
- **The embedding:** replicated unless a module splits it by vocabulary rows, as DeepSeek-V4.1 does with its BF16 table, the first group's largest replicated tensor; then each member gathers the ids it holds and zero rows for the rest into its partial rows (`Backend::embed` writes a zero row for an id past its rows), the group sums them over the residual width and each member copies the sum into its residual (`Model::group_embed`), so a split table costs one sum as the pass begins, the fit counts a member's half and the group's collective rows are as wide as the residual (`sum_width`).
  A row sums to its own values and zeros, which changes no bit but the sign of a negative zero.
- **Lookup tables:** a group keeps each lookup table it holds on the devices (`--lookup-storage`) as a whole copy on every member where that fits, which reads its rows with no sum, and otherwise split by rows, unevenly where the width does not divide them, and gathers its rows as the embedding does: each member embeds the ids it holds and zero rows for the rest, the group sums them in F32 in chunks its partials hold and copies the sum into every member's lookup rows (`Model::group_lookup`), so a table too large for one member stays on the devices; as for the embedding, a negative zero in a split table's row sums to +0, where a whole copy keeps its sign.
- **The tables and the head:** every member holds the rope tables; the head's vocabulary rows are split evenly, or where the width does not divide them unevenly, the first members one row more (`blocks::shard_vocab`), each member writes its slice of every logits row into its own rows in device memory, which the fit counts on the member, and copies them into one host buffer imported into every member, so the host reads whole rows with no join copy.
- **Legality, refused at load with the projection named:** the width divides the q heads, the K heads and the V heads, and divides the KV heads or is a multiple of them; every column split falls on whole quant blocks per member; every split is even, so no member holds a remainder (section 4.5); a group's members are one backend kind with one device profile, so a sum computes the same bits on every member.
  On the models in view: Qwen3-32B (64 q, 8 KV heads, F 25600) is legal at 2 and 4 in every type and at 8 only where `ffn_down` is Q8_0 (25600 / 8 = 3200 is not whole 256-value blocks); Qwen3.6-27B (24 q, 4 KV, 16 K and 48 V heads, F 17408) is legal at 2 and 4, and at 8 only with KV replicated and `ffn_down` in Q8_0.

Each member's arithmetic is the one-device kernel over its shard, so a group adds one new op, the sum.

### 4.3 The reductions

- **Where:** at the end of the mixer and of the feed-forward part of every layer, two a layer, one in the embedding where a module splits it (section 4.2), and none in the head (its slices are joined in host memory).
- **A timing that gives up:** a group whose timed sum gives up waiting is timed once more with fresh staging, and sums by peer pulls where the second timing gives up too, or where the timing fails for another reason, such as no memory for its staging (docs/src/backends-gpu.md); each step is a line on stderr.
  The timing that picks the order of the cards is not repeated: an order whose sum gives up there is not taken.
- **What a module changes:** the part's final residual projection goes through one block helper that adds into the residual at width 1, as today, and writes the member's partial into the slot the group gives at width W; the module reads its member's head counts from the `Step`.
  At width 1 every module runs the same ops as on main, which is how gate 1 holds.
- **What the runtime does:** it runs each part on every member, then asks the group to sum the partials into every member's residual, then runs the next part.
- **A part that ends in an elementwise join** (2026-10-30): where a part's last projection is followed by a step linear in its output, the group sums the projection's output and each member runs that step on the sum, as one device runs it on its whole output.
  qwen4exp injects a 2560-wide block into four residual streams with per-stream gates, so its members sum the block in place (`Collective::sum_in_place`) and each injects it (`Architecture::join`), a quarter of the bytes of summing four injected streams; a group's bits there are `x + w * (b0 + b1)` in place of `x + (w * b0 + w * b1)`.
  DeepSeek-V4.1 sums each sublayer's output of the embedding width the same way and each member expands it into its four streams (`hc_expand`), its post and comb computed on every member from the whole residual, so its bits are `x + post * (b0 + b1)` (docs/src/model-arch-deepseek4.md).
  On Qwen3.8-Flash-Next 2x2 the sums had been 29% of each card's prompt time, all of it the copies into the peer's inbox at 9.1 GB/s (docs/STATUS.md).
- **A prompt pass cut in two parts** (2026-10-31): a group's stage records a prompt pass, of one entry or several, as two parts cut at an entry's end or on the 64-row grid from an entry's start, part by part, each part's sum sent after it and finished before its next part (`Collective::send`, `Collective::finish`), so one part's copies cross while the other part computes (`Model::cut_record`).
  A stage cuts every prompt pass of `Model::kCutRows` (128) rows or more, with no image rows, streamed layers or a marked entry, whose smaller part of a model with routed experts holds more than `Model::kRoutedWholeRows` (384) rows, where every stage's group's sums of both parts copy beside its work (`Collective::copies_beside`), a property of the devices and the sum's size: on Vulkan where every member has a copy queue and a sum of that part's floats made in one call would take one shot, on ROCm and CUDA where the group sums by peer or host writes, the part's pick is a kernel form and the part holds `kBesideRows` (128) rows of the sum's width at two or three members or 64 at four or more, never on the CPU, whose members compute as they are called.
  Stage 0 decides the row for the pass and every later stage cuts it there, a few layers a call or not, since a stage's carried rows, such as DeepSeek-V4.1's pooled rows and picks, sit at the parts' rows of the stage that wrote them.
  The entries wholly before the cut are the first part's and those after it the second's, and the entry the cut falls in continues in the second part from the history and state slot the first part writes (`Model::cut_parts`).
  A lane sends its whole part to every peer, so past the two-shot size it would move about twice the bytes of the whole pass's two-shot sum; on Qwen3.6-27B over four MI50s that cost 38% of prompt speed on the transfer family (docs/STATUS.md, perf/ts-copy-queue), and so a group of two cuts at every size and a wider one records such passes whole.
  A ROCm or CUDA lane's sum takes the shares form (`kLaneForm`) in the transport its size takes, where that size's pick is a kernel form (`GpuCollective::send`), so it moves the whole pass's bytes and a group of any width cuts: it runs on a second stream of each member, behind an event of the part's work, with at most `kBesideBlocks` (4) blocks, and 8 from four members where it adds to the part's residual rows, so it takes few compute units from the part computing beside it, and its finish holds each member's stream on the lane's event. Where the pass keeps no partial for a join, send is given the part's residual rows: the owner of each share adds its residual to the share's total and sends that, which every member stores, so the residual takes the sum as it crosses and no add waits on the member's stream; the members' residuals are equal, so this is the one add `sum_into` makes and the bits are the whole pass's.
  On eight layers of Qwen3.6-27B's 5120-wide sums over MI50s (`llmx-backend-rocm-test rates beside`, 2026-11-21) a cut of 2048 rows beats the whole pass by 10% at 2x2 and 28% at 1x4, and parts of 128 rows are the fewest that win at both widths, where 64 lose 7% at 2x2 and win 19 to 21% at 1x4, so the floor is 128 rows at two or three members and 64 from four; at 2x2 with `--ubatch 256` the slicer's slices under 256 rows had been cut into 64-row parts and lost 8% (docs/STATUS.md).
  That run's cap never reached the backend, as the harness set a copy of its own; with it reaching the backend (2026-11-28, the norms between the parts as `cut_record` records them, ms a layer), 8 blocks against 4 take 6.40 to 5.98 at 1x4 and 512 rows and 23.72 to 22.39 at 2048, 12 and 16 are slower again (6.25 and 22.45 at 12), at 2x2 4 is the fastest (9.75 and 34.75, 8 within 0.5%), and 1 or 2 blocks lose 20 to 160% everywhere, so the cap is 4 at two or three members and 8 from four where the sum adds to the residual.
  A sum in place, as a pass that keeps its partial for a join sends it (Inkling, deepseek4 and qwen4exp), keeps 4 blocks at every width: at 8 an Inkling-2-Mini Q8_0 int8 prompt of 128 to 512 tokens ran slower on four MI50s (docs/STATUS.md).
  The picks by size are timed uncapped, where a chain or a one-shot can win, but capped at 4 blocks the shares form is the fastest or within a point of the fastest at every part size the floor cuts, at both widths (2026-11-23, rates beside with each form forced): at 2x2 the cut of 2048 rows beats the whole pass by 16% in shares against 8% under the timed picks, and the one-shot loses 36 to 63% at 1x4.
  The copies run on a copy queue of each member, a transfer-only family's where the device offers one, whose copy engines take no compute units, else a second queue of the family the queue plan chose, which the graphics family an MI50 gets does not have (docs/VULKAN.md, The copy queue and `RADV_PERFTEST`); it waits the main queue's timeline value of the part it copies and signals the peers; the compute stays on the one main queue in record order, so the second part's layer runs after the first's and reads its cache and state, and nothing waits on the host between parts.
  Each part is a run of the whole pass's extent, so its row class, and so its kernels, are the whole pass's, and the cut gives the whole pass's bits; each part has its own rows of the arena, the partial rows and the inboxes, and its own lane of two inbox parities.
- **A sum with the next entry norm, striped** (2026-11-28): on ROCm, a group's prompt pass recorded whole of at least the device profile's `striped_norm_from` rows (32 on an MI50 at two and four members) fuses each layer sum with the next part's entry RMS norm (`Collective::sum_norm`).
  Member k adds the members' partials of its stripe only, the kThreads / W columns from k's in every kThreads block, into its residual, norms the stripe with the row's scale and writes its twin, and sends the twin stripe to every peer, so each member holds the norm output's twin whole and its residual and float output in its stripe alone.
  The twin is then the only whole copy of the output (a sole twin), so every product of the part reads it: the architecture names each part's entry norm and its readers (`LayerPlan::Entry`, the qwen3 and qwen35 dense parts), and the backend refuses where a reader is of the F32 class or a tiled reader needs half sums a flat map does not hold (`sum_norm_twin`), the group then summing and norming apart.
  The first sum not fused while the residuals are striped, and always the call's last, gathers them whole again (`EntryNorm::gather`), so no stripe outlives a call; a pass a stage cuts in two parts is never striped, since its lanes would evict each other's sole twin.
  The norm adds a row's squares in the held norm's order, so the bits are those of the sum then the norm; on Qwen3.6-27B's 5120-wide rows over MI50s (`llmx-backend-rocm-test striped`, 2026-11-28) the striped sum and norm take 0.86 to 0.89 of the time of the sum then the norm with a 16-bit twin from 32 to 512 rows at two members and 0.80 to 0.84 at four, 0.74 to 0.78 and 0.71 to 0.73 with an 8-bit twin, and lose 1.1 to 3.4 times at 8 rows and fewer.
  A routed model's parts each route their own rows, so each reads every expert it hits again, a cost fixed by the routed weights while the overlap grows with the part's rows, so a smaller part of 384 rows or fewer loses more there than the overlap gives: over two MI50s, Qwen4-35B-A3B Q8_0 at int8 breaks even with a part of 384 rows and wins with 448, and Inkling-2-Mini Q8_0 at f16 still loses 8% with one of 256 (docs/STATUS.md, perf/qwen4-prefill-no-cut), so a one-entry pass cuts from 896 rows.
  In the model the cut beats striping from 128 rows (docs/STATUS-2026-11.md, Striped sum with the next entry norm), so striping serves the passes of 32 to 127 rows and those `cut_row` records whole.
- **The sum** is `x + (((p0 + p1) + p2) + p3)` in member order, F32, the same kernel on every member, so every member's residual keeps the same bits; a form chosen by message size is allowed only if it adds each element in the same order, so its bits are the one-shot's for every value but a NaN made of two NaN inputs, whose payload may follow either input: Vulkan sends large sums in two shots, and ROCm in two shots or a chain of neighbours in member order, its total back down or on around through member 0, where its timing on the group's cards says so (docs/src/backends-gpu.md, the collective).
- **The collective is a backend concern** with two implementations from its first branch, which is the second use that justifies the seam:
  - **CPU:** the members are CPU backends in one process; the partials are host memory and the sum reads them in member order.
    It makes every group test runnable on the hosted runners.
  - **Vulkan:** each member's partial is written into every peer's inbox, device memory exported as dma-buf, and the member's submission signals a timeline semaphore that every peer imported once, at construction, as an opaque descriptor; each member's sum runs in its next submission, which waits on its peers' timelines at the exchange's count, and reads its inbox, in one kernel that adds the sources in member order and then the residual (`sum_rows`).
    Inboxes alternate by parity, so a member writes an inbox only after every peer has read its previous contents, which the wait chain guarantees, as MULTI-DEVICE's exchange epochs require.
    Each producer releases the copied buffer range from its queue family to `VK_QUEUE_FAMILY_FOREIGN_EXT` before signaling; the consumer acquires the same range after its semaphore wait and before reading it.
    A member's queue family is the one its queue plan chose (docs/VULKAN.md, Queue plan), so members of one group may release from and acquire into different families; under matched barriers the member records a barrier before each ownership barrier only if one is owed, from the stages used since the last one to compute and transfer.
    The devices are separate Vulkan instances on different physical devices, so `VK_EXT_queue_family_foreign` is required and enabled with the memory and semaphore extensions; `VK_QUEUE_FAMILY_EXTERNAL` does not describe this transfer.
    The same rule covers both the inbox and gather ranges of a two-shot sum.
    A producer's next copy discards the old contents and overwrites the entire range the next consumer reads, so no preserving return transfer is needed; the existing wait chain still orders the previous consumer before that overwrite.
    Acquires are recorded only after a successful exchange. On failure the existing drain precedes semaphore recreation, and retry starts with new discard writes.
    On Windows, which has neither descriptors nor dma-buf, the collective takes a host exchange where each device imports host memory (`VK_EXT_external_memory_host`) and D3D12 fences (`VK_KHR_external_semaphore_win32`) and names its adapter by LUID: each inbox and gather share is host pages its owner and its importer both import, and each member's timeline is a D3D12 fence made on its adapter, shared across adapters and imported by the member and every peer.
    Host memory every member imports has no owner, so its barriers name no queue family, no receive family is taken and one-card buffers stay exclusive.
    There the sums in place and the sums into a residual of at most `kHostTagged` floats (8192) go by a gate with no fence: each member's tagged rows and control words are uncached host-visible memory of its own driver, which the sender writes through its import of their mapping, and the receiver runs in the member's main stream after the push and its barrier, polls each slot of its own rows for the sum's epoch and adds the sources in member order as `sum_rows` does, so the bits are the fenced sum's.
    A receiver gives up after half a second of its device's clock, inside the driver's two-second timeout, and stores an abort the host reads at the batch's wait; whoever reads rows behind it asks for it (`Collective::gave_up`), and every sum after it goes by fences, as do larger sums, a cut pass's lanes and a group whose members refuse each other's rows, which is said once.
    `generate --verbose` prints each group's sums by route (`group sums: tagged N, fenced M`); the measurements, and the routes that did not work, are in docs/DEVICE-TUNING.md (Vulkan tensor group on Windows).
    The Radeon VII, a single device, is untouched.
    On Linux the sums in place and the sums into a residual of at most `tagged_crossover` floats (8192 at widths 2 to 4) go by the tagged route, whose persistent receivers run on each device's receive queue and sum in place; a sum into a residual then adds the summed rows to the residual after the gate, with the fenced route's bits; larger sums, a cut pass's lanes and a member without a receive queue, device clock or uncached memory go by sync files (docs/src/backends-vulkan.md).
  - **ROCm:** each member's kernel writes its partial into its slot of every peer's uncached staging; a small sum, the one-shot, signals with the data itself, each slot holding a signalling NaN until its value lands and a sender's value of those bits sent as its quiet twin, which an add makes of it anyway, so a member adds as the values arrive with no flag or meeting, and arms the slots again; two parity halves, flipped by the host at each one-shot, keep a member from writing a slot a peer has not read; the shares signal with the data the same way, each member adding one share of the units and sending its total to every peer, and the chain keeps its in-kernel meetings and arms again the slots it reads (docs/src/backends-gpu.md, the collective).
    A member waits for a late peer up to 30 seconds of its device's clock and then gives up, leaving NaN and turning the group conservative, so a card that is gone does not hold its peers for ever (docs/src/backends-gpu.md, the collective).
    The same kernels run over pinned host memory every member maps where peer access is refused (host writes), and a group keeps each transport whose probe passes: `join` times every form of both on the group's cards at each size and keeps the fastest transport and form per size, so on a link where peer stores are slow a prompt's sums go through host memory while a token's stay peer to peer. Every pick adds in member order, so the bytes do not follow the transport; CUDA shares the core.
- **The reference's mechanism against Vulkan:** the reference reaches visibility because its peer stores are write-through and its flags uncached in the writer's own mapping of the peer's memory, which HIP sets for fine-grained allocations.
  Under Vulkan the nearest equivalents were all tried with `llmx-vk-handoff exchange`'s flag wait: device-local memory of the `VK_AMD_device_coherent_memory` uncached type on the exporting card and an uncached type on the importing card, the same in system memory shared by dma-buf, and host memory imported into both cards, which RADV offers only as a cached type; at device and queue-family scope with the memory model's release and acquire, every wait timed out (section 2.6 and STATUS), and the ISA shows no instruction that could write the L2 back.
  The reference's exact memory was then tried too (2026-10-04): the inbox allocated through `/dev/kfd` as VRAM with COHERENT and UNCACHED, mapped MTYPE_UC on both the owning card and, through the kernel's copy of those flags, every card that imports its dma-buf, so the memory is the reference's; the sums were correct, but the in-submission flag wait still timed out at width 2.
  The cause is the second one the driver research found: the kernel creates an imported dma-buf as an implicit-sync buffer, whatever flags the exporter carries, and, with llmx's default driver configuration, RADV lists it in submissions whose command buffers reference it, so a submission on one card that names another card's imported inbox waits for that card's submission to finish rather than running beside it, and the two cards serialize (section 8, Built on Vulkan now, item 3); the reference avoids this because its KFD compute queues never go through the submission path that applies implicit synchronization.
  So neither the memory type nor the Vulkan memory model opens an in-submission cross-card wait on gfx906 with RADV: it needs a kernel that lets an import skip implicit sync, then a driver that uses it and maps the import uncached (section 8, Built on Vulkan now, item 3), and until then the sync-file collective stands.
  The reference's path is a ROCm backend's, behind the same collective call.
- **Cost on Vulkan:** about 154 us a reduction at decode sizes at width 2 and 268 us at width 4 (step 0, section 2.6), 128 a token on a 64-layer model, about 19.7 and 34.3 ms; at 512 prompt rows about 2.2 and 11.9 ms a reduction.
- **If a device-side wait works** on some driver (step 0's first measurement) and that driver documents a cross-device visibility and ordering contract for the memory involved, the Vulkan collective keeps its call and its inboxes and replaces the sync files by a release store of a flag per peer after the partial and an acquire spin before the sum, bounded far below the ring timeout with an error flag the host checks; a member's work then stays in one submission per stage, as on one device, and a sum costs about the dispatch floor plus the PCIe write, an estimated 15 to 25 us (the measured three-dispatch floor is 13 us).
  A passing probe alone does not select flags: the Vulkan shader specification disallows the CrossDevice scope and gives each device its own Device-scope instance, so a probe shows one driver's behaviour, not a guarantee.
  Without both the contract and the probe, as on RADV and gfx906 today, the collective keeps API synchronization, the semaphores, with a submission boundary at every sum.

### 4.4 Exactness and the correctness gate

A row-parallel projection's partials regroup the sum over its input, so a tensor group does not give one device's bits; no rule here weakens an existing one, and the rule a group keeps is new.

**The rule proposed:** within one group shape (the same width, backend kind, device profile and shard boundaries), a row's logits are a function of its entry alone, as on one device today:
- identical run to run;
- identical however the row is batched: alone or beside other sequences, in slices of a prompt, at any P, in the server and the CLI, and recomputed by class on a resume (the kernels on each member follow `row_class`, and the sum is elementwise in a fixed order);
- identical across stage counts at one width: a staged split of S stages of width W gives the bits of one stage of width W, since the layer split between groups is exact;
- **not** identical across widths or to one device: the difference is the regrouped sums of the row-parallel projections, computed in F32.

**The gate:** every existing gate holds unchanged for width 1; a group is held to the HF reference at the bounds of the precision its path computes in (F32 sums, the same activation dtype as one device), on the tiny F32 fixtures (new ones with even head and width counts, generated by `tools/gen_baseline.py`), on the pinned Qwen3-8B Q8_0 and on the 0.8B qwen35 files of the gate; to one device's logits through the device-reference criterion of `tests/common.py` (ranking, NLL, calibration and greedy agreement), as a device is held to the CPU today; and with the count of changed greedy tokens against one device on the fixed set reported at every merge.
The long-context checks (raw and chat 16k against file-exact HF) run before the first device merge, as AGENTS.md requires of a change of prompt or decode numerics on a device.

**Considered and not recommended, an exact mode:** every product split by output rows only, with gathers of the attention output, the residual and the SwiGLU output instead of sums, and every column-parallel kernel shaped by the whole matrix as the head split did, which gives one device's bits at every width.
It needs four exchanges a layer instead of two and more bytes: on Qwen3-32B a row's logical payload is Q + 2E + F = 44032 floats a layer against 2E = 10240 for the two sums, 4.3 times; what one member receives at width W is (W - 1) / W of each gathered vector against (W - 1) E for each sum, so at width 2 it receives 22016 floats a layer against 10240, 2.15 times.
At decode the exchanges' latency dominates, about 35 ms a token on Vulkan instead of 17.5, and the whole-shape argument is needed on every product.
Decision 1 (section 8) keeps it as the fallback, not built now.

### 4.5 Skew

**What it is:** every reduction waits for the slowest member, so each sum costs the exchange plus the spread of the members' arrival times, and that spread grows with the width.
Its sources here:
- **Launch skew:** one host thread records each member's part in turn, so member W-1 starts later than member 0 by W - 1 recordings; recording an 8B pass took 2.6 to 5.2 ms on one card (`docs/STATUS-2026-09.md`, layer split phase 3), about 4.6 to 9.2 ms a member a token on a 64-layer model, so at width 4 one thread records 18 to 37 ms a token against about 18 ms of device work, and the host, not the devices, sets the pace.
  The fork met the same: 18.5 ms of host enqueue a token and ranks 90 us apart until it dispatched per card.
- **The exchange's own wait:** a semaphore wait per peer, N - 1 of them a sum, each through the kernel driver; the slowest of N - 1 PCIe latencies is 8.2 us at 4 cards and 20.3 us at 8 for HIP peer stores (MULTI-DEVICE), and Vulkan's spread at 4 and 8 is not measured yet.
- **Uneven work:** a member with more heads, more rows, a remainder or a routed expert imbalance arrives last at every sum.
- **Card variance:** clocks, temperature and link training differ per card (a link can train at Gen1 or Gen3), and a card beside another job runs slower.
- **Topology:** a group across root complexes reads its peers at 1.1 GB/s instead of 9.2 and its 160 KB hop took 132 us instead of 72.
  Writes into a peer's memory cross at full speed, and the collective only writes across, each member copying its partial into its peers' inboxes and reading its own: `llmx-vk-handoff exchange` with dma-buf inboxes (2026-10-05, 64 epochs, median of 5 chains, three runs, every sum correct) took 119 to 130, 145 to 158, 369 to 383 and 2153 to 2213 us an epoch at 20 KB, 160 KB, 1.25 MB and 10 MB across roots (GPU[5] with GPU[6] or GPU[7]) against 121 to 127, 147 to 155, 376 to 385 and 2177 to 2192 on one (GPU[6] and GPU[7]).

**What it costs a token** on Qwen3-32B Q8_0 (64 layers, 128 sums), single request, from step 0's measured sums (section 2.6) and its measured 51.5 ms of work a token, of which about 2.9 ms is the dispatch floor that does not split:

| width | sum at 20 KB | sums a token | share of a token |
|---:|---:|---:|---:|
| 2 | 154 us | 19.7 ms | 42 percent |
| 3 | 224 us | 28.7 ms | 60 percent |
| 4 | 268 us | 34.3 ms | 70 percent |

Width 3 is not legal on Qwen3-32B (64 q heads, 8 KV heads) and shows the trend only; widths past 4 are not measured, as this machine has four cards on one root complex.
The exchange and its skew do not shrink with the width while the compute does, so past 4 the sums are most of a token on Vulkan, and on ROCm, where a whole sum costs about 42 us at width 2 and 58 at width 3 against a protocol floor of 17 us without waiting (2.8), skew is the larger part at 8 (the fork's 27 percent of an 8-card token).

**What each system does about it, and what llmx takes:**
- **Fewer reductions:** two a layer is the floor for these models (2.7); sequence parallelism and per-two-layer schemes add synchronization points or change the math, so llmx keeps two a layer, fused with the residual add.
- **Amortize per pass:** a pass of R rows pays each sum once, so wider passes and verify rows of speculative decoding divide its fixed cost by the rows (sections 4.7 and 4.8), which llmx takes.
- **Overlap:** two micro-batches of one pass, one exchanging while the other computes (vLLM's and SGLang's dual-batch overlap), pays only from 64 to 128 rows and does nothing for one request, so llmx takes it later, for prompts, only where measured (step 7).
- **Balanced work:** even splits only, with no remainder member, no zero-width member (the fork's width 8 on 4 KV heads) and replicated KV heads rather than uneven ones, which llmx takes as a legality rule.
- **Launch skew:** a submitting thread per member from width 4 on, under the one-owner-per-backend rule of MULTI-DEVICE (each member's backend belongs to one submitter), measured first at width 2 and 4 in step 0; the fork's concurrent per-card dispatch is the same remedy.
- **Device-side waits:** the chain stays queued ahead on the devices through semaphores, never relayed by the host (227 us); a wait inside a submission is closed on Vulkan here (2.6) and is the ROCm backend's path.
- **Topology:** a group may span root complexes, which cost the same for the collective's writes (above); a group is refused only where its devices cannot share memory or semaphores, naming each device and its root; the command line reports each group's roots at startup and, where the listed devices allow every group under one root and the backend times no grouping (`Backend::times_groups`, the Vulkan backend), says which order gives that, keeping the order given (2026-10-05, after the measurement; formerly a group across complexes was refused).
  A backend that times its groups (ROCm, section 4.1) prints no order, since a root says nothing of the x16 links below it and the pick may undo that order, and prints the listed groups' roots only under `--verbose`, its picked groups' transports standing for them.
- **Width up to 16, staged where it pays:** a group holds up to 16 devices (`backend::kMaxTensorWidth`, the owner's decision of 2026-11-03, section 8), every width the model's split rules accept, and more cards, or fewer to a group, form stages; 8 cards as 2 stages of 4 keep width 4's cost per sum, take the same time per token for one request (each token crosses both stages, each with half the layers), and with P = 2 serve twice the requests; the fork measured staged ahead of full width from 6 cards.

**Recommended:** the narrowest group that holds the model, staged beyond it, unless a wider group's measured cost a token says it pays; even shards, a group under any root complexes (one root is no longer required, Topology above, 2026-10-05), and a submitting thread per member from width 4.
Every width keeps the member-order sum `t = p0; t += p1; ...; t += p(W-1)`, in one shot and in two (4.3); a sum of groups of four and then their results would break that order from width 6 and is not built.

**What a sum costs past width 4**, in microseconds a sum, MI50s at default clocks: widths 2 and 4 measured (docs/STATUS-2026-11.md, ROCm tensor groups: the collective), widths 8 and 16 extrapolated linearly in the width and not measured:

| path | width 2 | width 4 | width 8, extrapolated | width 16, extrapolated |
|---|---:|---:|---:|---:|
| ROCm one-shot sum, decode | 32 to 34 | 67 to 70 | about 140 | about 280 |

At Qwen3-8B's 72 sums a token that extrapolation puts a width-16 group's sums near 20 ms a token on ROCm, slower than one card for one request, so a wide group serves a model that needs its memory, and many users' throughput, rather than one request's decode; this conclusion is extrapolated, not measured.
A prompt's sum in one shot moves (W - 1) times its rows out of each card, so a large sum goes in two shots on Vulkan from width 3 and, on ROCm, in shares or a chain in member order where the group's timing at join says so (section 4.3).
Widths 8 and 16 have not run on devices on this machine; the width-8 check by hand on 8 cards is pending (section 8, Width 16).
**Gate:** at every width offered and at 2 stages of 4, the exposed wait a sum and a token, read from GPU timestamps on every member, and the per-token cost against the model above, recorded at each merge that touches the group's execution.

### 4.6 Placement, fit and flags

**Flags.** One flag is added, beside the two a split already has:

- `--device A,B,...` lists the devices, as today;
- `--tensor-width N` splits each layer across a group of N devices. At width 1 each device takes whole layers. Vulkan uses the listed order. ROCm and CUDA can choose group members by timing sums (section 4.1).
- `--layer-shares A,B,...` gives one share per group. Each group can take more than one run of layers.

`--tensor-width` says what the user chooses, how many devices each layer is split across, where `--group-width` names an internal word; no separate mode flag is needed, since the width alone tells a layer split (1), a tensor split (the whole list) and a staged one (anything between).

| cards | layer split | tensor split | staged tensor split |
|---|---|---|---|
| 2 | `--device vulkan:0,vulkan:1` | `--device vulkan:0,vulkan:1 --tensor-width 2` | not applicable |
| 4 | `--device vulkan:0,vulkan:1,vulkan:2,vulkan:3` | `--device vulkan:0,vulkan:1,vulkan:2,vulkan:3 --tensor-width 4` | `--device vulkan:0,vulkan:1,vulkan:2,vulkan:3 --tensor-width 2` (2 stages of 2) |
| 8 | `--device vulkan:0,...,vulkan:7` | `--device vulkan:0,...,vulkan:7 --tensor-width 8` | `--device vulkan:0,...,vulkan:7 --tensor-width 4` (2 stages of 4), or `--tensor-width 2` (4 stages of 2) |
| 16 | `--device vulkan:0,...,vulkan:15` | `--device vulkan:0,...,vulkan:15 --tensor-width 16` | `--tensor-width 8` (2 stages of 8), 4 or 2 |

Refused, each before a model file is read and with the flag named, a usage error (status 2) where the command line alone is wrong:
- a device list whose length is not a multiple of the width: "--tensor-width 2 needs a device list of whole groups: 3 devices listed";
- a width above 16 (`backend::kMaxTensorWidth`): "--tensor-width 17: at most 16 devices a group; list more devices to form stages";
- `--layer-shares` with another count than the groups: "--layer-shares gives one share a group: 2 groups, 4 shares";
- a group mixing backends or device profiles, or the CPU with a card: "--tensor-width 2: vulkan:0 and cpu cannot form a group";
- a backend without a sum across its devices on this build or platform, such as Vulkan devices whose driver offers neither dma-buf nor host memory import with D3D12 fences, named in the refusal.
Refused once the model is read, with the projection named: a width that does not divide its heads, KV heads, K or V heads, one above its vocabulary rows, or a column split off whole quant blocks.
The flag means the same on every backend or is refused and reads nothing from the environment; `docs/CLI.md` (Tensor split) holds the refusals as built.
- **Fit:** the fit treats a group as one device whose budget is the least member's free memory and whose footprint is a member's share: its rows and columns of each matrix, its heads' KV and state, the replicated tensors whole, its arena, its share of the logits rows, the collective's partial slot and inboxes, and, on member 0 of every stage but the last, the handoff buffers.
  The inboxes are counted at their peak live allocation for the rows the context reserves: with two parity slots of each of two lanes and an inbox per peer, 4 (W - 1) x rows x E x 4 bytes a member (about 85 MiB at width 2 and 1088 rows of Qwen3-32B, 255 MiB at width 4), and two rows more where the group sends sums in two shots, in checked arithmetic, with a hand count and a refusal case in the existing fit tests (`placement`) and no new fit owner.
  A group that does not fit is refused with the member and the bytes, as a device is today.
- **Loading:** column-parallel rows are a contiguous span of the file per member, or one span a tile for tiled V heads; a row-parallel shard is each row's block span or spans (several for `ssm_out`'s tiled columns), which the loader packs on the host as it streams into one upload per member, so no member holds a whole tensor.

### 4.7 Serving many users

- **Passes:** the scheduler, the pass API and the policy core are shared; a stage is a group, a pipelined split defaults to P = S + 1 passes in flight, and every member of a stage runs each pass in lockstep, recorded by its submitter.
  A single group runs one pass at a time, so its host gap (sampling and the first recording of the next pass) is exposed as on one device.
- **Width of a pass:** passes widen up to the decode kernel's columns as on one device, and a wider pass pays each sum once: on Qwen3-32B at width 2, a 32-row pass projects to about 113 tok/s against the layer split's 116 at P = 2 on the same two cards, from step 0's measured pass costs and sums (section 5).
  So at 16 to 64 users the layer split keeps the throughput lead on Vulkan and the tensor split the latency lead; the staged form sits between, and the choice is the user's per deployment, as MULTI-DEVICE's Which split for which case says.
- **Predicted stage time:** the cost model of a pass (phase 3, step 9) adds the group's sum cost per reduction and per row, measured at load, so assembly keeps passes level.
- **Prefill beside decode:** unchanged; a 512-row chunk pays about 2.0 ms a sum on two cards, 0.26 s over a 64-layer model against about 0.78 s of member work, so long prompts prefer the layer split or the staged form until overlap (step 7) hides it.
- **KV, state and admission:** one block pool per group, whose members' storages share block ids, so a sequence keeps one block table per stage as today and admission, prefix reuse, forks, donors and pauses are unchanged; a member's KV is its heads' share, so per-card KV capacity matches an even layer split's where the KV heads divide by the width; where the width exceeds the KV heads, the replicated heads raise each member's KV bytes by W / Hkv against that layer split (twice at width 4 on two KV heads), which the fit counts.
  The recurrent state's slots are shared ids across the members' state storages, each holding its share of the common prefix's V heads and, when present, the layer's complete per-layer F32 tail. Declared token history follows those IDs in one host array, not one array per member.
- **Host tier and checkpoints (SPECULATIVE 2b):** `save_host` and `restore_host` copy each member's blocks and state slot into that member's slabs; a checkpoint is a slot id held by every member.
- **What vLLM and SGLang do that applies:** one scheduler with continuous batching and chunked prefill over SPMD workers that run each batch in lockstep, which is llmx's scheduler with members recorded per pass; CUDA-graph fixed shapes pad batches to captured sizes, which llmx's row classes replace without padding; DP attention is the MoE path of MULTI-DEVICE phase 6b, not this plan.
- **Gates:** `tools/server_load.py` at 1, 4, 16, 32 and 64 users, 128/128, 1024/128 and the mixed set, greedy and at the defaults, output throughput, time to first token and inter-token p50 and p99, for the tensor split and the staged form against the layer split on the same cards, mx-llama.cpp's ROCm tensor split and vLLM (matched bits, as phase 3 decided); server and CLI greedy text equal within one group shape at every concurrency; `tools/server_mix_check.py` over a group and over 2 stages of 2.

### 4.8 Speculative decoding over a group

One system, as SPECULATIVE section 3 requires: proposers over one verify, accept and retract path, with no path specific to groups.
As built, the chain's argmax is exchanged as described below, through the collective's sum with no new call of `Collective`; Step 6 as it was first built (section 8) read the head whole on every member instead.
Each member computes its vocabulary rows' logits of the drafter's head, split as the target's is, and their candidate, the largest logit, its id as a float value and a flag for a NaN or +inf, at its slot of a row of zeros (`Backend::argmax_part`); `Collective::sum_in_place` sums those rows, exact since every other member adds zeros, and each member picks the id by `argmax_rows`' rule (`Backend::argmax_pick`).
An id travels as a float value, exact below 2^24, never as an integer's bits, which a device flushing denormals would lose.
The candidates of a row take 3 floats a member, so where a model's summed row is narrower than that, as in the tiny test fixtures, the group's collective is made for more rows (`Model::ensure`).

- **The embedded MTP drafter** (SPECULATIVE section 7) is a layer of the target's last stage: its roles shard as a layer's do (its attention by heads with its KV in the group's pool, its feed-forward rows and columns, `eh_proj` replicated, a 2E by E product the draft chain reads whole), and the head is the target's vocabulary-split head.
  The draft chain's argmax over the vocabulary becomes each member's argmax over its slice and one small exchange of (value, id) pairs, the largest value winning and the lower id on a tie, which gives one device's id exactly; every member then embeds the same id from its replicated table.
  A draft row costs two sums and one argmax exchange, about 0.4 ms on two Vulkan cards, beside its share of the block and the head.
  A drafter whose roles split none (`drafts_whole`), as nemochonk's MTP block, instead runs whole on the first member of the head's group, its KV at its whole shape, with no sum.
- **The verify** is a pass with k + 1 rows a sequence, so it pays each of the 2L sums once for all its rows: on a group, whose decode is latency-bound by the sums, speculative decoding gains more than on one device, and the scheduler's measured pass price (`spec::draft_depths` over `PassCost`, landed with SPECULATIVE's step 5) sees a pass whose fixed cost the sums raise, so it drafts more there with no change of its own.
- **Rollback:** `retract` returns blocks in the group's pool, the same table on every member; the state rerun reads each member's saved inputs of its own V heads and writes its own slot, the conv and the recurrence being per channel and per head, so the rerun is local to each member with no sum, and SPECULATIVE's estimate of 1 to 2 ms a rejected round on the 27B is divided by the width.
- **vLLM and SGLang** run MTP and EAGLE drafters inside the target's tensor group, as here.
- **Gates:** drafts on against off identical within one group shape, greedy and seeded (the `spec` CTest over CPU groups, `common.check_drafts` over a group); acceptance on Qwen3.6-27B-MTP within the margin of the same file on one device; decode tok/s at 1 to 4 users with drafts against without on a group of two.

### 4.9 Code owners and the Backend interface

**One owner for the group, one narrow interface below it.** Everything that knows a model, its shards, its heads and its passes sits above the backend layer, once; a backend implements only how the members' partials meet.

- `model/shard.hpp` (step 1): each role's spans per member, their legality and refusals, the bytes a member holds of each tensor and its KV and state heads, which `footprint` (`model/place.hpp`) counts for a member; the one owner of how a model splits over a group, whatever the backend.
- `model/architecture.hpp` and the modules: a shard declaration per role, the member's head counts and partial slot in `Step`, and the residual block helper in `model/arch/blocks.hpp`.
- `model/runtime.hpp` and `model/passes.hpp` (step 0b's file): groups in `Placement`, a part run per member and the sum between parts, per-member arenas, one pool per group, the head's slices into the shared host rows.
- `model/layer_split.hpp` and `model/place.hpp`: groups as fit units, the topology check, the width in `PlacementRequest`.
- `inference/load.hpp`: shard spans and packed column shards in the upload entries.
- `cli/main.cpp`: `--tensor-width`, read once and passed down; the server and the CLI hold no group logic.
- `server/` and `inference/spec.hpp`: nothing new beyond the pass cost's sum term.

**The interface,** in `backends/backend.hpp`, sketched:

```
// A tensor group's sum over backends of one kind, made once at load (docs/TENSOR-SPLIT.md, section 4.3).
class Collective {
public:
    virtual ~Collective() = default;
    // Where member m writes the partial rows of its next sum, storage the collective owns and every member reaches.
    virtual Slice partial(size_t member) = 0;
    // Each member's residual rows gain the sum of every member's partial rows, added in member order, enqueued on every member.
    virtual void sum_into(const std::vector<Slice>& residual, size_t rows, size_t width) = 0;
    // One id a row from each member's best value and id over its vocabulary slice, the larger value and then the lower id winning.
    virtual void argmax_join(const std::vector<CSlice>& best, Slice ids, size_t rows) = 0;
};
// Backend: a collective over `members`, all of this backend's kind and profile, for sums of up to `rows` rows of `width` floats; null where this backend has none.
virtual std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width);
```

plus an output row stride on `matmul_logits`, so the members write their vocabulary slices into one host row; nothing else.

**What a new backend implements:** `join` and the three calls, over its own transport, its partial storage, its waits and its epochs: the CPU's over host memory; Vulkan's over dma-buf inboxes and timeline semaphores, built now in step 3, each member exporting its timeline once and its peers waiting on the import in their queues, with a device-side flag wait behind the same interface once one passes the probe (section 8); the ROCm backend's over peer stores into uncached staging, the one-shot's data its own signal and the larger forms' in-kernel meetings, from the reference's mechanism (section 2.8), and peer pulls behind cross-stream events where its probe fails ([backends-gpu](src/backends-gpu.md)).
**What it gets for free:** the shard plan, the loader's shards, the fit, the runtime's part loop and passes in flight, the scheduler, speculative decoding, the flags and their refusals, and the test harness.
**What its collective must pass before a group runs on it:** a `backend-*` CTest holding every member's sum to the bits of the fixed member order, at every size up to its reservation, with the refusals; for a backend with a cross-device transport, `llmx-vk-handoff exchange` or its equivalent, every sum checked, the members' arrival spread and the cost a sum at decode and prompt sizes; then the group gates: one stage against two stages at the same width bit for bit, the batch and row-class checks over a group, the HF reference at the bounds of its precision, and the device-reference criterion against one device of that backend.
Nothing specific to a backend sits above the backend layer: a group refused on one backend and accepted on another differs only in `join` returning null.

### 4.10 Out of scope

- Experts owned whole by a member, and data-parallel attention with expert parallelism: a group splits each expert's hidden rows instead (section 8, Step 8 as built), which keeps every member's work even; a file whose expert width does not split on whole quant blocks holds covering blocks (section 8, Covering blocks as built). Uneven shares stay out of scope; a cover is not a share, since every member owns the same number of an expert's columns.
- Data-parallel attention with expert parallelism (MULTI-DEVICE phase 6b), replicas (phase 5), multi-node.
- Uneven member shares, groups mixing device kinds or profiles, a group of the CPU and a card.
- A wire format other than F32, and any form chosen by message size that changes the order of a sum; the forms both backends choose by size add every element in member order (section 4.3).
- Signalling with a flag beside each value (8 bytes for 4, measured slower on PCIe than the one-shot's flags): the one-shot and the shares signal with their data, and the chain meets in its kernel.
- Command buffers recorded once and replayed (phase 3's Not doing).

## 5. What it would deliver (planned)

Modeled on 2026-10-04 from step 0's measured inputs (section 2.6): each pass's work W, measured at its row count, and the measured sum for the pass's message of rows x 20 KB, 128 sums a pass on both models; a member takes (W - F) / w + F plus the sums, F being the dispatch floor (about 3.3 ms on Qwen3.6-27B, 740 dispatches a pass, and 2.9 ms on Qwen3-32B).
The inputs are measured; the rates are projections, not measurements of a tensor split, which does not exist, and they say nothing of its correctness or of a reference gate.
The sums at 320 KB and 640 KB (16 and 32 rows) are interpolated linearly between the measured 160 KB and 1.25 MB; a group runs one pass at a time, a layer split of two stages two passes of half the rows (P = 2), and replicas each hold their share of the requests.

Decode, tok/s, with the alternative the same cards give beside it:

| model, rows a pass | one card (27B) or layer split at P = 1 (32B), measured | 2 replicas (27B) or layer split at P = 2 (32B) | tensor split, width 2 | tensor split, width 4 |
|---|---:|---:|---:|---:|
| Qwen3.6-27B Q8_0, 1 | 23.1 | 23.1 | 23.3 | 21.0 |
| Qwen3.6-27B Q8_0, 16 | 77.4 | 149.2 | 122.9 | 118.6 |
| Qwen3.6-27B Q8_0, 32 | 73.0 | 154.8 | 126.1 | 131.4 (4 replicas 298) |
| Qwen3.6-27B Q8_0, 64 | 41.5 | 146.0 | 77.9 | 103.0 (4 replicas 310) |
| Qwen3-32B Q8_0, 1 | 19.4 | 19.4 | 21.3 | 20.3 |
| Qwen3-32B Q8_0, 16 | 58.2 | 113.2 | 97.5 | 105.5 |
| Qwen3-32B Q8_0, 32 | 64.4 | 116.4 | 113.1 | 124.1 (4-stage split about 226) |
| Qwen3-32B Q8_0, 64 | 60.6 | 128.8 | 110.7 | 128.2 (4-stage split about 233) |

One prompt's prefill, ms, measured against projected:

| prompt | one card (27B) or layer split (32B) | tensor split, width 2 | tensor split, width 4 |
|---|---:|---:|---:|
| Qwen3.6-27B Q8_0, pp512 | 1972 | 1269 | 2016 |
| Qwen3.6-27B Q8_0, pp2048 | 8123 | 5192 | 8123 |
| Qwen3-32B Q8_0, pp512 | 2503 | 1534 | 2148 |
| Qwen3-32B Q8_0, pp2048 | 6834 (pipelined) | 6135 | 8593 |

- One request gains 1 percent (27B) to 10 percent (32B) at width 2, and width 4 gains less, since its sums grow faster than its work shrinks.
- Batched decode beats one card, but loses to replicas or a layer split on the same cards from 16 rows on.
- The clear gain is one prompt's time to first token: 1.55 times on a 512-token chunk of the 27B and 1.63 times on the 32B at width 2, and 1.11 times on a 2048-token prompt of the 32B against the pipelined layer split; it is a workload tradeoff to keep in view, not the purpose decision 7 gives the tensor split.
- With a 15 us sum (ROCm peer stores, or a Vulkan wait inside a submission on a driver that documents it), the same model gives the 32B about 34 tok/s at width 2 and 55 at width 4 for one request.

**A ROCm backend's tensor split, projected** the same way with the reference's measured sum (about 42 us at width 2; 31 to 69 us at width 4, with and without a dispatch thread a card) and llmx's own one-card work: Qwen3.6-27B Q8_0 about 35 tok/s at width 2 and 45 to 58 at width 4 for one request, Qwen3-32B Q8_0 about 31 and 42 to 53, against the reference's measured 36.7 and 41.5 (27B, widths 2 and 3) and 33.6 and 43.7 (32B).
The rest of the gap to the reference is per-card work, not the sum: the reference's 33.6 tok/s on the 32B at width 2 leaves about 24 ms a token of work beside its sums, where llmx's member is modeled at 27 ms.
On the prompt-heavy load of section 2.8 the reference serves 1.3 to 1.7 times llmx's layer split at 16 to 64 users on the 32B, which a group's 1.6 times faster prefill (section 5's prompt table) and a layer split that overlaps different requests' prompts each address.

## 6. Order of work (planned)

Each step is a branch from main, at most two commits, with a STATUS block opened before its code; every step keeps width 1 byte-identical to main on the CPU, one MI50 and a layer split, with `llmx-split-check` bit-identical, and runs the merge gates of its tier in AGENTS.md.

| # | branch | brings | gate |
|---|---|---|---|
| 0 | `tools/tp-exchange` | `llmx-vk-handoff exchange`: the probe of section 2.6 as a mode of the existing tool, with N cards; measurements only | first, the device-side flag wait with the Vulkan memory model (release and acquire with MakeAvailable and MakeVisible at device and queue-family scope, both inbox placements, the spin bounded) and the ISA checked for an L2 writeback or invalidate, on every driver at hand, which with a documented driver contract for cross-device visibility and ordering decides flags, and otherwise keeps sync files, for step 3; then the exchange at widths 2, 3 and 4 on one root complex and at 2 across complexes, 20 KB to 10 MB, each sum checked; the members' arrival spread; recording time a member a layer on Qwen3-32B and Qwen3.6-27B; the numbers recorded in STATUS and section 5 updated; the decision on the Vulkan collective (decision 2) |
| 0b | `refactor/runtime-split` | decision 6: a minimal move-only split of `model/runtime.hpp` by concern, in parallel with step 0, nothing renamed or changed in behaviour | byte identity against main on the CPU and one MI50 and a layer split, `llmx-split-check` bit-identical, CTest, the suite's docs and dead-code components, the hosted run, and a timing round against main with a perturbed-layout control on the hot path |
| 1 | `feat/tp-shard` | the shard ways on the roles of qwen3 and qwen35, `model/shard.hpp` with legality and refusals, a member's footprint, the loader's shard spans and packed column shards | `model-validation` with each refusal's text in `tests/data/model_refusals.txt`; every member's shards reassemble each tensor's bytes, for every type, the fused q, k and v sections of `attn_qkv` and the tiled V heads on both axes (`ssm_out`'s columns included); the fit's member footprint against hand counts; width 1 unchanged; the dead-code list names step 2 for the interfaces it leaves to step 2 |
| 2 | `feat/tp-cpu` | groups in `Placement`, parts per member and the sum between parts, the CPU collective, one pool per group, the head's slices, `--tensor-width`, staged groups with passes in flight, the fit over groups | hosted: tiny F32 fixtures with even shapes at width 2 against HF at the F32 bounds (`f32`, `qwen35`); 1 stage of width 2 against 2 stages of width 2 on four CPU backends bit for bit (`split`, `placement`); the row-class and batch checks over a group (slices, two sequences, P = S and 2S, failures mid-pass); `server-passes-cpu` and `server-resume` over CPU groups; `cli` refusals; device-reference criterion against width 1 |
| 3 | `feat/tp-vulkan` | the Vulkan collective (inboxes, sync files, parity), a submitting thread per member if step 0 asks for it, the topology check | `backend-vulkan`: the sum's bits equal on every member and to the CPU's order, every size and refusal; `vulkan-lifetime` for inboxes and semaphores; on two MI50s: HF gate (Qwen3-8B Q8_0 baseline, tiny fixtures), the 16k checks, the identity rules of 4.4, greedy agreement against one device reported; the performance gate of decision 7, the reference's ROCm tensor split on the same cards (section 2.8), at 1 to 64 users with inter-token p99, prompt speed and single-request decode, a cell below it listed in STATUS with the fast-transport recovery named; the skew gate of 4.5; the Radeon VII and Windows builds unchanged |
| 3b | `perf/tp-twoshot` | the user's direction (2026-10-05): a size-adaptive collective inside the Vulkan backend's `Collective`, broadcast for small sums and two shots (share k of every partial to member k, summed there in member order and sent to every member) where they move fewer bytes, the crossover measured on the transport and kept in the selection | `backend-vulkan` holding sums on each side of the crossover to the sum in member order; the crossover from the exchange timed at widths 2, 3 and 4 and 20 KB to 10 MB; a model at width 4 against main, identity and timing |
| 4 | `feat/tp-staged-serve` | the server over groups and stages: the sum term in the pass cost, `--passes` over staged groups, the fit's checks of handoff and logits on groups | section 4.7's gates at 1 to 64 users on 2 and 4 MI50s and 2 stages of 4 on 8, with the skew gate at 8; `tools/server_mix_check.py`; server and CLI equal within one group shape |
| 5 | `feat/tp-qwen35` | the linear attention's shards (K heads with their tiled V heads, conv channels, per-head state), states, checkpoints and marks per member | `qwen35` component at width 2 on CPU groups against HF; `arch-qwen35` checks over groups (forks at checkpoints, retract, marks, rerun) bit-identical within a group shape; Qwen3.6-27B Q8_0 on 2 and 4 MI50s: HF gate on the qwen35 gate files, 16k checks, timing against the layer split and the references |
| 6 | `feat/tp-spec` | the embedded drafter's shards and the argmax exchange, the verify and rerun over groups in the CLI and the server | section 4.8's gates |
| 7 | `perf/tp-overlap` | two micro-batches of a prompt pass, one exchanging while the other computes, only from the size where step 0 or step 3 measured a gain | prompt speed against step 3 at 512 to 16384 tokens with bits unchanged (the sum's order does not change) |
| 8 | `feat/tp-moe` | if measured worth it: experts by rows where every down shard is whole blocks, else by member, with the router replicated | the MoE HF gate at width 2, Qwen3-30B-A3B and Qwen3.6-35B-A3B decode and serving against the layer split; not built if the measurement shows no gain |

Steps 0 and 0b ran first, in parallel, after this plan landed; step 0's outcome (section 8) deferred steps 1 to 8, and the user's direction of 2026-10-04 (section 8, Built on Vulkan now) reopened steps 1 to 3.
Steps 1 and 2 follow and need no device beyond the probe's cards; step 3 is the first device merge; steps 5 and 6 follow the order of SPECULATIVE's own steps where they share files.

## 7. Risks and how each is measured early (planned)

1. **The Vulkan sum costs more than the group saves.** Step 0 measured 154, 224 and 268 us a sum at widths 2, 3 and 4 (2.6), and its outcome defers the Vulkan group (section 8).
2. **The host records too slowly for a group.** One thread records W members; step 0 measures recording per member a layer, and step 3 adds a submitting thread per member only where that measurement says the host limits.
3. **A device-side wait stays closed on Vulkan.** Measured closed on RADV and gfx906, with and without the Vulkan memory model, and explained by the ISA (2.6); the design does not depend on it, and a driver or a ROCm backend that offers it enters behind the same collective.
4. **Skew past width 4.** Bounded by the legality and width rules and measured at each merge (4.5).
5. **Quant blocks forbid a width.** Checked per projection at load with the projection named (4.2); the model list's legal widths are written in step 1.
6. **Memory.** Replicated embedding, norms and tables on every member, and replicated KV heads past the KV head count; the fit counts them, and step 1's footprint tests hold them.
7. **The exactness rule fails a gate.** Decision 1 accepted it; the exact mode's cost stays written down as the fallback.
8. **`runtime.hpp` grows past its owner.** Decision 6: the move-only split of step 0b comes first.
9. **Windows and the Radeon VII.** A group of Vulkan devices on Windows sums through host memory and D3D12 fences (section 4.3); width 1 keeps every path, and the Windows build and the Radeon VII identity check run at every device merge.

## 8. Decisions (2026-10-03)

The user delegated the plan's questions to the coordinator and the other developer, in these words (2026-10-03, about 21:50): "Open questions to me goes to [the other developer] and when you two get to agreement then continue", the bracket replacing the internal name.
The coordinator proposed answers in the shared development log (PROPOSAL re:tensor-split, 22:05) and the other developer agreed with two refinements (ANSWER re:tensor-split, 22:07): the reference floor stays visibly open, and the delegation is recorded here.

1. **Exactness:** the rule of 4.4, identical run to run, however a request is batched, at any P and across stage counts at one width, and not identical to one card or across widths; held to the HF reference at the bounds of its precision and to one card through the device-reference criterion, with the changed greedy ids reported at every merge.
   No exact mode now; it stays written in 4.4 as the fallback if a gate fails.
2. **The Vulkan collective:** step 0 runs before it is chosen; flags only with a passing probe and a documented driver or platform contract for cross-device visibility and ordering, otherwise sync files; whether step 3 is built now, or steps 1 and 2 land alone for a later ROCm backend to reuse, is decided on step 0's numbers.
3. **Width:** at most 4 per group, staged beyond it; head, KV-head, V-head and quant-block legality checked at load; wider groups refused until measured on one root complex.
4. **Flag:** `--group-width N`, later named `--tensor-width N` (Built on Vulkan now, below).
5. **MoE:** deferred to step 8, where the routed and the shared expert's partials accumulate into one cleared partial slot before one sum, and width 1 keeps today's order of the two residual adds.
6. **`runtime.hpp`:** a separate, minimal, move-only split by concern first, with its own gates (byte identity on the CPU and a device, CTest, the hosted run, and code-layout scrutiny of the hot path), so the group's bookkeeping lands in a file of its own.
7. **The merge gate** is the reference's ROCm tensor split on the same cards, width, models and loads, with its best environment (the user, 2026-10-04; section 8, Built on Vulkan now): single-request decode, prompt speed, server output at 1 to 64 users, and inter-token p99, as measured in section 2.8; beating the layer split or one card is reported but is not the gate. A reference cell not met stays visibly open under the first-support policy of AGENTS.md, with the recovery work (the fast Vulkan transport) named and following at once, never called passed because the layer split is beaten.
   Every width-1 gate stays unchanged, and no dtype or half-weight prerequisite is waived by these choices.

### The outcome of step 0 (2026-10-04)

Decided by the coordinator and the other developer under the user's delegation (PROPOSAL re:tensor-split-step3 and ANSWER re:tensor-split-step3 in the shared development log):
1. The Vulkan collective (step 3) is not built now: on Vulkan here a group gains 1 to 10 percent for one request and loses to replicas or a layer split from 16 rows on (section 5), which does not meet decision 7's purpose.
2. Steps 1 and 2 are not built alone either, since shards and CPU groups give no user gain without a device collective; the design above stays as the plan the work reopens on.
3. `llmx-vk-handoff exchange` lands as a mode of the existing diagnostic tool, since decision 2 requires the probe on every new driver; it adds no runtime code.
4. The work reopens as the Vulkan build below (the user, 2026-10-04); a faster transport, when one passes the probe, drops in behind the collective. A ROCm backend's peer stores (a whole sum about 42 us at width 2 and 58 at width 3, waiting included, against a protocol floor of 17 us without it; section 2.8) stay the longer-term route, after the Vulkan tensor split is done.
5. One prompt's time to first token, where a group of two gains 1.55 to 1.63 times on a 512-token chunk, stays a recorded tradeoff; it reopens the work only if the user asks for that workload.

### Built on Vulkan now, gated against the reference's ROCm tensor split (2026-10-04)

The user reopened step 3 and gave two directions (2026-10-04): the tensor split is built on Vulkan now, not on a ROCm backend ("we should not start ROCm until it is done on Vulkan"), and its performance gate is the reference's ROCm tensor split ("just perf gate is mx llama rocm tensor split").
Decided with the coordinator, the other developer away:

1. **The gate** is the reference's ROCm tensor split on the same cards, width, models and loads, with its best environment, as measured in section 2.8: single-request decode, prompt speed, server output at 1 to 64 users, and inter-token p99.
   Beating the layer split or one card is reported but is not the gate.
   Under AGENTS.md's first-support rule a step may merge below that gate only with the cells below it listed in STATUS and the recovery work named and following at once; here the recovery work is the fast Vulkan transport (item 3), which the projection says the sync-file sum cannot reach (Qwen3-32B width 2 about 21 against 33.6 tok/s for one request), so it is required work, not optional.
2. **Build steps 1 to 3 on Vulkan now** with the sync-file collective behind the narrow `Collective` interface (section 4.9), so a faster transport drops in later without touching the model code.
   The measured reason to build it: a single prompt's time to first token is 1.55 to 1.63 times at width 2 (section 5), and one request about 10 percent faster on Qwen3-32B.
3. **The fast Vulkan transport was required research beside the build; the kernel route it ended in is closed (the user, 2026-10-07, below).** The in-submission flag wait was tried with the Vulkan memory model, with device-uncached memory on both sides, and with the reference's own KFD-allocated uncached fine-grained VRAM (section 4.3); all failed, the last because an imported dma-buf is synchronized implicitly and the two cards' submissions serialize.
   The routes still open, in order:
   - **The kernel side first:** whether amdgpu's command-submission implicit sync can be avoided for the inbox through a uapi the kernel already has.
     Read in the mainline source (Linux 7.3-rc5) and Mesa's main branch, the answer for a reader under RADV is no: every submission adds its fence at write usage to every buffer it lists, whatever the buffer's flags (`amdgpu_cs_submit`); a submission skips implicit sync only for a listed buffer carrying `AMDGPU_GEM_CREATE_EXPLICIT_SYNC`, and waits on every other device's fences otherwise (`amdgpu_cs_sync_rings`, `amdgpu_sync_test_fence`); RADV sets that flag on its own allocations, so the exporter's side is already explicit, but an import takes only the coherence and caching flags of an amdgpu exporter, never the explicit-sync one (`amdgpu_dma_buf_create_obj`), and a reader submission that lists the import waits for the writer's outstanding fence. The RADV source details below describe when the import reaches the submission's buffer list.
     A per-context opt-out (`AMDGPU_CTX_ALLOC_FLAGS_EXPLICIT_SYNC`, Faith Ekstrand's RFC of 2024-08-07) and a per-submission one (`AMDGPU_CS_NO_IMPLICIT_SYNC`, Bas Nieuwenhuizen's series of the same day, adding the fences at bookkeeping usage) were proposed and are not in mainline; KFD queues, which the reference uses, bypass this path because they submit without the command-submission ioctl.
     **Proposed, not built:** the smallest kernel change that would serve is one line in `amdgpu_dma_buf_create_obj`, adding `AMDGPU_GEM_CREATE_EXPLICIT_SYNC` to the flags an import takes from an amdgpu exporter beside the coherence and caching flags it takes today.
     Rationale: the exporter's choice already says its buffer is synchronized explicitly, and RADV sets that flag on every allocation it does not share with a window system, so an import that keeps it lets the importer's submission skip the exporter's fences as the exporter's own submissions do, which is what an in-submission flag wait needs, while a buffer exported without the flag, as a window system's is, keeps implicit sync; nothing else in the submission path changes.
     Its risks are the ones the 2024 discussion raised against a per-buffer flag, which applies to every user of the buffer, and a reviewer may ask for one of the per-context or per-submission opt-outs instead; either would need a kernel release and a Mesa release before users have it.
     It was not tried: building or loading a kernel module on the test machine would reload amdgpu under the production server it hosts; the route is closed (the user, 2026-10-07, below).
     The work went on with the two routes below.
   - **An upstream RADV change,** the route users can actually get, since a privately patched Mesa is not a deliverable: an import without implicit sync and mapped uncached when asked, then the reference's in-kernel protocol works directly.
     Since no existing uapi lets RADV drop the reader's implicit sync, a change inside RADV alone cannot do it; it needs one of the kernel changes above first, then a small RADV change to use it, so the path to users runs through a kernel release and a Mesa release.
   - **Host-relayed events,** which avoid dma-buf implicit sync altogether: with any dma-buf in the exchange each member's submission waits for its peers' latest submissions at the time it is made, so in a symmetric exchange the second member to submit a pass waits for the first's whole pass, which waits on the second, and no in-submission wait can work.
     Host memory imported into each member as a host pointer (`VK_EXT_external_memory_host`) is a buffer of that member's own, with no reservation shared between members, so no member waits for another's submission.
     The historical probe wrote each partial to host memory and recorded a barrier and a flag. A host thread polled the flags and called `vkSetEvent` for a reader whose submitted command buffer already waited on that event. This violates `VUID-vkSetEvent-event-09543`. The measurements below describe that driver experiment. [Vulkan host event rules](https://docs.vulkan.org/refpages/latest/refpages/source/vkSetEvent.html)
     Estimated at 15 to 30 us a sum, it measured no better than sync files (2026-10-04, `llmx-vk-handoff exchange 0,1 64 host` at commit `5e24dc13c`, two MI50s of one root complex, RADV Mesa 25.0.7, default clocks, median of 5 chains of 64 epochs, three runs): at 20 KB 135.1 to 138.2 us an epoch against 139.3 to 146.6 through sync files over a 19.5 to 19.8 us floor, and level with them at 160 KB, 1.25 MB and 10 MB, every sum correct.
     The same chain with each member setting its own event, no host between them, took 137.3 to 140.5 us, and without the barrier to the host 138.7, about 118 us an epoch above the measured floor. These device-only controls measured costs on that driver. Their timings give no validity or forward-progress guarantee to the host-relayed path.
   - **A cheaper sync-file chain** (pre-queued, ring or tree): closed by the same measurement for width 2, where the chain already waits once an epoch and a queue-level wait costs what an event does; at widths 3 and 4 a ring or tree can only cut how many waits a member makes, which step 0's 224 and 268 us bound from above, and it is tried there only if step 3's sync-file collective leaves those widths short of the model in section 5.
   With both closed, the transport left for the reference's protocol is the in-submission flag wait, which needs the kernel change above, a route that is closed (the user, 2026-10-07); step 3 builds the sync-file collective behind `Collective`, and its gate stays open below the reference as section 8's decision on the gate allows.
   Whatever passes `llmx-vk-handoff exchange` goes behind `Collective`; the sync-file path stays the fallback.
4. **The flag** is `--tensor-width N` in place of `--group-width N` (section 4.6), with the refusals listed there.
5. **Width 4** of the reference on one root complex is measured (2026-10-06, `docs/STATUS.md`, a decode sum at width 4): Qwen3-32B Q8_0 pp512 502 to 511 and tg128 49 to 50 tok/s, against llmx at `--dtype int8` 586 to 588 and 12 to 16.5; the decode cell is open, a sum costing about 345 us there against the 30 to 50 it may.
6. **Width 8:** the cap of 4 (decision 3) opens once a width-8 Vulkan sum is measured with `llmx-vk-handoff exchange` and the per-token model says width 8 pays; the gate at 8 cards is the reference's best shape there, width 8 (Qwen3.6-27B Q8_0 tg256 57.2 tok/s with two-shot, against 51.7 at width 4) or staged, whichever is faster on the load measured, so llmx's 2 stages of 4 meet the reference's width 8 where that is its best.

### The kernel route is closed (the user, 2026-10-07)

The kernel route is not pursued: no patched kernel, no patched Vulkan driver, no test of either.
Two reasons, both plain.
It needs a patched kernel and a patched Vulkan driver, a custom environment a release cannot ask of users, so even a working result gives llmx's users nothing.
And it cannot be tested on the machine that hosts production without risk: every pair of test cards shares a root complex with production's cards, the storage controllers or the network ports, and one card shares its passthrough group with the network ports, so loading a changed kernel module or driver there puts the production server and its network at risk.
The reading of the sources, the two candidate patch sets and the proposal of item 3 stay in this page as a record of what was found, under the headings that say they are closed; nothing in them is planned work.
What remains for a group's decode after the member threads is an open cell in STATUS: a sum's wait costs a submission through the kernel at every sum, and its recovery is a backend whose submissions do not go through the kernel per sum, the planned ROCm backend, which follows once the tensor split is complete on Vulkan.
Until then step 3's sync-file collective is the Vulkan transport, behind `Collective`, and the decode cells it leaves below the reference stay listed as open.

### The gate at the same precision, at every width (the user, 2026-10-05)

The user wrote: "beat at same precision and tensor split must beat ROCm on all widths."
So the tensor split's performance gate is the reference's ROCm tensor split at every width it runs (2, 3, 4, and 8 once the cap of decision 3 opens), on the same cards, models and loads, with llmx at the matched precision, `--dtype int8`, since the reference computes its products from 8-bit activations; llmx at its default precision is shown beside it as another precision, not as the gate's arm.
Every cell below the reference is listed in STATUS as open under the first-support rule with its recovery work named: `--dtype int8` and the repacked Q8_0 layout for prompt rows, two shots at widths 3 and more, step 7's overlap for a sum's copies, and, for decode's sums, a backend whose submissions do not go through the kernel per sum (the planned ROCm backend), the wait inside a submission being closed with the kernel route.
For decode the gate is stated as a budget: the microseconds a sum may cost for a group to beat the reference at that width, from the group's time a token with no sum at all and the reference's time a token, against what the sync-file sum costs; STATUS carries the numbers per width.
A width llmx cannot form is listed too: a group divides a model's KV heads, so the Qwen3 and Qwen3.5 files, of 8 KV heads, split at widths 2, 4 and 8 and are refused at width 3, where the reference, which splits other axes, runs.

### The kernel route, read in source (2026-10-05, closed 2026-10-07)

A read of the sources alone, with no card, module or build: upstream Linux v6.17.13 for the test machine's 6.17.13-2-pve (the distribution's own patches to these files not checked), Mesa 25.0.7, and the vendor's amdgpu tree 6.16.13.
What it found, each by file and line of those versions:

- **RADV** (by function, in `src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c` of the 25.0.7 release). An exportable allocation already carries `AMDGPU_GEM_CREATE_EXPLICIT_SYNC`, as every allocation does that does not ask for implicit sync, which only a window system's does (`radv_amdgpu_winsys_bo_create`). An import is created with no flags and mapped with no mapping flags, so at the default memory type (`radv_amdgpu_winsys_bo_from_fd`, its call of `radv_amdgpu_bo_va_op`), the uncached type coming only with the winsys's own uncached flag (`radv_amdgpu_bo_va_op`); `radv_amdgpu_winsys_bo_from_fd` explicitly adds the import to the global buffer list under `RADV_DEBUG=allbos`. A second path in `radv_device_memory.c` calls `buffer_make_resident` when the device uses the global list. `radv_CreateDevice` selects that path for `RADV_PERFTEST=bolist`, buffer device addresses or certain descriptor indexing and binding features. With driver defaults and the features llmx enables, the submission includes an imported buffer when its command buffers reference it.
- **The kernel's import.** `amdgpu_dma_buf_create_obj` starts the import's flags at none and copies four from an amdgpu exporter, write-combined, coherent, extended-coherent and uncached, never explicit sync (`amdgpu_dma_buf.c:394-401`), and shares the exporter's reservation object (`:385`).
- **The kernel's submission.** A listed buffer with the explicit-sync flag is synchronized explicitly, any other against every fence not of the same device and address space (`amdgpu_cs.c:1251-1254`, `amdgpu_sync.c:65-77`, `210-213`), so an import always waits for the other card's fences on the shared reservation; the submission's own fence is added to every listed buffer at write usage whatever its flags (`amdgpu_cs.c:1363-1378`). The exporter's flag therefore does nothing for the importer: each importer's buffer needs the flag itself. This is also why a buffer two cards import orders those two importers.
- **Memory types on these cards.** On Vega 20 a buffer flagged uncached or coherent is mapped uncached and any other non-coherent, system pages snooped beside either (`gmc_v9_0.c:1219-1230`, `amdgpu_ttm.c:1360-1361`); the uncached mapping type a caller asks for is taken and applied for imports and host pointers alike (`amdgpu_gem.c:827-829`, `gmc_v9_0.c:1090-1091`, `1247-1248`).
- **The reference's path.** KFD's coherent, extended-coherent and uncached allocation flags become the same buffer flags (`amdgpu_amdkfd_gpuvm.c:1866-1871`, vendor tree) and its import copies them, so the reference's flag buffer is mapped uncached on both cards; KFD's own buffers never carry explicit sync (`:1829-1871`) and KFD adds only bookkeeping fences, which a submission's sync ignores.

Two candidate patch sets, neither built or tested:

1. **The KFD route.** Keep KFD-allocated coherent memory as the shared buffer, as the reference does, with Vulkan importers on both cards. Each importer adds write fences and waits on the other's, so explicit sync has to be forced on the imports: set in KFD's allocation flags and copied by `amdgpu_dma_buf_create_obj`, or forced there for a KFD exporter. It would prove that the memory type is sufficient and implicit sync the only blocker. Chance upstream: low to moderate, since it gives KFD buffers a meaning in the graphics submission path they do not have.
2. **The all-Vulkan route.** RADV's export needs nothing. The kernel adds explicit sync to the flags an import copies from an amdgpu exporter (one line at `amdgpu_dma_buf.c:397-400`, the proposal of item 3 above). RADV maps an import uncached when the exporter's memory is (the mapping call in `radv_amdgpu_winsys_bo_from_fd`), the export allocated from the uncached memory type. It would prove the scheme works with no KFD at all. Chance upstream: the kernel line moderate, since it changes existing amdgpu-to-amdgpu sharing and maintainers may prefer an importer's opt-in (the unmerged 2024 proposals were opt-ins); the RADV part plausible if it follows the exporter's memory type.

**Tested first: the all-Vulkan route,** one kernel line and one RADV line, on device memory, where the reference's mechanism is known to work; the KFD route only if that fails for the memory type.
**The probe's success** is every sum correct and the flag seen inside one submission at widths 2 and 4 at 20 KB and 10 MB (`llmx-vk-handoff exchange` with device inboxes), and the sum's cost against the 20 us a decode sum may take at width 2.
**Not determined by reading:** whether the distribution patches these files; whether an uncached, snooped mapping gives a peer's write promptly on real hardware (for host pages a test on a patched driver says not, recorded with the tensor split's step 4; device memory is untested); and whether `amdgpu_ctx_wait_prev_fence` or a dma-buf's move and pin fences order the two cards further.
It was not tested, and the route is closed (the user, 2026-10-07, above).

### Step 3 as built (2026-10-04)

The sync-file collective measured above the projection of item 1 once each peer's wait went to its next submission rather than to its submission toward the same sum, which had run the members in turn: on two MI50s of one root complex, Qwen3-32B Q8_0 at width 2 gives tg128 29.7 tok/s against the projection's 21 and the reference's 33.6, and pp512 357.6 against 570; Qwen3-8B Q8_0 gives tg128 78.8 and pp512 1328 against one card's 77 and 837.
Placing every inbox on the first member, so that a dma-buf import's implicit wait falls only on work the importer needs anyway, measured no faster, so the implicit sync of section 4.3 does not cost the sync-file collective, whose waits are at submission boundaries; it still rules out the in-submission flag wait.
On the server load of section 2.8 the group is bound by its prompts from 16 users and serves 4 to 9 percent below the layer split on the same cards; the recovery work is a pass's prompt rows beside its decode rows and the prompt cells against the reference, then a backend whose submissions do not go through the kernel per sum (the kernel route of item 3 is closed).

### Step 5 as built (2026-10-07)

A group runs the hybrid qwen35 models as section 4.2 has them, with nothing new below the model layer: a linear-attention layer's roles were already declared (`shard_linear`), so each member holds the q and k rows of its K heads, the V heads that read them from every tile, their rows of z, alpha and beta, their decay and time step, the conv's taps of its channels and its tiled columns of `ssm_out`, and runs the conv, the recurrence and the gated norm over those heads alone; the one exchange of the mixer is the sum after `ssm_out`, as a full-attention layer has after `attn_output`.
Each member keeps the recurrent state of its own heads in a state storage of its own (`shard::state`), under the slot ids the group shares, so a checkpoint, a mark and a host copy are one slot id on every member; a mark's saved inputs are a member's share of each row (`shard::saved`), and the rerun after a retract is local to each member with no sum, as section 4.8 says of it.
The real files split at widths 2 and 4: Qwen3.5-0.8B (8 heads, 2 KV heads, 16 K and 16 V heads), Qwen3.5-9B (16, 4, 16 and 32) and Qwen3.6-27B and Qwen3.8-27B (24, 4, 16 and 48), the 0.8B's KV heads replicated at width 4; width 3 is refused on each by its KV heads and its K heads.
Drafting by lookup runs over a group with this step, since it needs only the mark and the retract; the embedded drafter is step 6.
`docs/STATUS.md` has the measurements.

### Step 6 as built (2026-10-07)

The embedded drafter runs over a group with the block's roles split as section 4.8 has them, a full-attention layer's and a dense block's shards on each member, `eh_proj` and the norms whole, its KV the member's KV heads in the group's pool, and two sums a draft row through the collective as it is, into the draft step's residual rows (`ModelPlan::draft_x`).
One point differs from section 4.8, by choice: the chain's argmax is not joined over the members.
Each member reads the head whole for a draft row, a copy beside its own shard of the head (or, on a tied file, the embedding table it holds whole anyway), so each finds the row's id from the same rows by the rule one device uses, and no member waits for another before it embeds the next token.
The reason is ownership, not arithmetic: the join is a call of `Collective`, whose Vulkan implementation another branch was rebuilding with a thread a member, and a group's first support of drafting should not wait on it or add a third exchange a draft row to a path whose every exchange is a submission boundary.
What it costs is memory, the head once more on each member (1.35 GiB of Q8_0 on Qwen3.6-27B, counted by the fit), and the head's product for a draft row at one device's time instead of a member's share; `docs/STATUS.md` has the measured draft row.
The join stays the design to return to if that product shows in a profile; it would be one call more in `Collective` (section 4.9) and would change neither the drafts nor the output.
A sequence's drafts end before the first id its members disagree on, which the rule that every member computes the same bits says does not happen, so a disagreement costs drafts and never output.
The context rows of a pass need no exchange at all: every member writes the K and V of its own KV heads from the same rows and carries the last row itself.

### Step 8 as built (2026-10-07)

A group runs routed layers by splitting each expert's hidden rows, the first of the plan's two forms: the gate and up stacks by the rows of each of their experts, a member taking the same rows of every expert, and the down stack by as many columns; qwen35moe's shared expert splits as a dense block does, and the router and the shared expert's gate vector are whole on every member, so every member routes a token to the same experts with the same weights from the same rows.
The ops are one device's over narrower experts, so nothing changed in a backend: a member's routed sum goes into its partial rows, which the part's routed step clears as it starts from a row of zeros the runtime keeps on the member (`Step::zero`), with no copy of its own, the shared expert's down projection adds to them, and the part's one sum follows, as decision 5 has it; width 1 keeps the order of its two residual adds.
Experts owned whole by a member were not built: a token's eight experts would fall on the members unevenly, each sum waiting for the member with most of them, where the rows of each expert keep every member's work equal, which section 4.5 asks of a group; and it needs a routed product over a member's own choices only, which no backend has.
What the rows cost is legality: an expert's width over the group's width must be whole quant blocks of the down stack.
Qwen3.6-35B-A3B (512 hidden rows an expert, 256 experts, 16 heads over 2 KV heads, 16 K and 32 V heads) splits at width 2 in a K-quant and at 2 and 4 in Q8_0; Qwen3-30B-A3B (768, 128 experts, 32 heads over 4 KV heads) splits at 2 and 4 in Q8_0 and at no width in a K-quant, 384 columns not being whole 256-value blocks, and is refused there naming `ffn_down_exps`.
Uneven shares of an expert's columns, two blocks to one member and one to the other, would open that file and are not built: they are the uneven work section 4.5 rules out, for one file in one quantization.
`docs/STATUS.md` has the measurements.

### Covering blocks as built (2026-10-08)

The K-quant files step 8 refused run with the form decided on its measurement (`docs/STATUS.md`, the record of this date): only an expert's down stack is bound to quant blocks, since gate and up split by rows, which any type takes at any count.
Each member owns an even share of every expert's hidden columns, a shared expert's among them, as before, and holds what covers it (`ShardSection::align`, the down stack's block size): of the down stack the whole blocks covering its columns, the file's own bytes, and of the gate and up stacks one row for every covered column, the file's row where the member owns the column and a row of zero bytes elsewhere.
Zero bytes decode to zeros in every storage type (held by `raw-blocks`), so at a column another member owns the gate and up products are 0, the SiLU product is exactly 0 and the down product adds nothing whatever the block holds: each column counts once across the group, by its owner, and the part's sum is unchanged.
The zero rows are written by the loader as it places a member's storage, not left to the storage (`shard::Run::zero`, `planning_adopt`).
A file whose even shares are whole blocks holds exactly what it held; nothing changed in a backend or the collective.

| file, a K-quant | width | columns a member owns | columns it covers | its share of an expert's work, against an even split | the experts' bytes over the group |
|---|---:|---:|---:|---|---:|
| Qwen3-30B-A3B (768 an expert, 3 blocks) | 2 | 384 | 512, both members | 2 of 3, against 1 of 2 | 4/3 |
| Qwen3-30B-A3B | 4 | 192 | 256 the outer members, 512 the middle two | 1 of 3 and 2 of 3, against 1 of 4 | 2 |
| Qwen3.6-35B-A3B (512, 2 blocks, its shared expert the same) | 2 | 256 | 256 | 1 of 2, even | 1 |
| Qwen3.6-35B-A3B | 4 | 128 | 256, every member | 1 of 2, against 1 of 4 | 2 |

The cover at width 4 on Qwen3-30B-A3B is uneven, the middle members doing twice the outer ones' expert work; it is allowed and recorded, since the alternative is refusal and that width's decode is bound by its sums.
Not built, and what to measure if that cell is pursued: three members owning one block each and the fourth none, which puts every member's expert work at 1 of 3 at the price of a member with none.
Uneven shares on block boundaries open one width of one file at the same critical path, and experts owned whole by members cost an exchange a layer, about 7 ms on a 12 ms token; neither is built.

### Width 16 (the owner, 2026-11-03)

The owner asked for a pure tensor split of up to 16 GPUs, `--tensor-width 16`, on the CPU, Vulkan and ROCm, with the member-order sum kept bit for bit.
Decision 3's cap of 4 and decision 6's opening rule are replaced: a group holds up to `backend::kMaxTensorWidth` (16) devices, and a wider width's cost is a speed figure recorded per width, not a rule that admits it.
As built: the CLI's usage error reads that constant; the CPU's collective takes any width; the Vulkan sum kernel binds its sources as one array of 16 (`kSumRowsCounts`), and a device that binds fewer storage buffers a stage than the widest kernel is refused by name; the ROCm collective's signal and peer arrays are 16 wide.
Measured on this machine: groups of CPU backends at widths 2, 5, 8 and 16 in the native tests, MI50s on Vulkan and ROCm up to width 5, and the sum's kernels at 16 sources and 16 ranks on one card; widths 8 and 16 on devices are not measured.
Pending, by hand: Qwen3-8B Q8_0 at width 8 on 8 cards in a window off production, on Vulkan and ROCm, its bytes across stages, slices and passes in flight and its HF bounds, which also exercises the imports, files and inbox memory a width-8 group takes.
The element-share sum in two shots and the member-order chain on ROCm followed (2026-11-12, section 4.3).

## 9. Sources (2026-10-03)

- mx-llama.cpp's ROCm and CUDA all-reduce: `ggml/src/ggml-cuda/tp-allreduce.cu` (kernels, flags, staging), `ggml/src/ggml-cuda/ggml-cuda.cu` (dispatch and size gate), `ggml/src/ggml-backend-meta.cpp` (lane dispatch, token graph), `tp-notes/ENV_VARS.md`, `tp-notes/research/mi50-decode-bandwidth-roofline.md`, `tp-notes/research/mi50-meta-parallel-lane-dispatch.md`, commits `093f2a38fc`, `5f65f9fa38`, `19d784ad0e`, `92607b5d1d`, `751b6114cd`, `28ce13af18`, `c93294e3de`, and the image `mxxm/mx-llama.cpp:gfx906` at `eefc4e732`.
- Megatron-LM: Shoeybi et al., https://arxiv.org/pdf/1909.08053 ; Korthikanti et al., https://arxiv.org/pdf/2205.05198 ; Narayanan et al., https://arxiv.org/pdf/2104.04473 ; https://github.com/NVIDIA/Megatron-LM/blob/core_v0.19.2/megatron/core/tensor_parallel/
- vLLM v0.30.0: https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/layers/linear.py ; .../layers/vocab_parallel_embedding.py ; .../layers/mamba/gdn/qwen_gdn_linear_attn.py ; .../models/qwen3_moe.py ; .../models/qwen3_next.py ; .../distributed/device_communicators/custom_all_reduce.py ; https://github.com/vllm-project/vllm/blob/v0.30.0/csrc/custom_all_reduce.cuh ; .../model_executor/determinism/batch_invariant.py ; .../docs/serving/parallelism_scaling.md
- SGLang v0.5.21: https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/layers/linear.py ; .../srt/layers/dp_attention.py ; .../srt/distributed/parallel_state.py ; .../docs/docs/advanced_features/deterministic_inference.mdx ; https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/
- amdgpu implicit sync: Linux 7.3-rc5 `drivers/gpu/drm/amd/amdgpu/amdgpu_cs.c`, `amdgpu_sync.c`, `amdgpu_dma_buf.c`, `include/uapi/drm/amdgpu_drm.h` (https://github.com/torvalds/linux/tree/master/drivers/gpu/drm/amd/amdgpu); Mesa main `src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c` and `radv_amdgpu_cs.c` (https://gitlab.freedesktop.org/mesa/mesa); the dma-buf usage levels, https://docs.kernel.org/driver-api/dma-buf.html ; "[RFC] amdgpu: Add a context flag to disable implicit sync", https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg110771.html ; "[PATCH 5/6] drm/amdgpu: Implement disabling implicit sync per submission", https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg110795.html
- Vulkan scopes (CrossDevice disallowed, a Device-scope instance per device): https://docs.vulkan.org/spec/latest/chapters/shaders.html
- Batch invariance: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ ; tensor-parallel invariance at a cost: https://arxiv.org/html/2511.17826v2
- llama.cpp's tensor split on PCIe cards: https://github.com/ggml-org/llama.cpp/pull/19378
- mx-llama.cpp: `tp-notes/TENSOR_PARALLEL.md`, `tp-notes/SM_TENSOR_PIPELINE.md`, `tp-notes/BENCH_RESULTS.md`, `tp-notes/car_audit_findings.md`, `tp-notes/research/custom-ar-tg-broadcast-mi50.md`, `tp-notes/research/custom-ar-bf16-on-wire.md`, `tp-notes/research/mi50-current-stack-profile.md`; code `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cuda/tp-allreduce.cu`, `src/llama-model.cpp`; commits `093f2a38f`, `6d82eb5f8`, `92607b5d1`, `5f65f9fa3`, `19d784ad0`, `751b6114cd`, `5d9efc8cad`.
- llmx: MULTI-DEVICE (Phase 0 results), `docs/STATUS-2026-09.md` (Multi-device phase 0, layer split phase 3), the head split record `feat/split-head` (`8b60b7aeb`, `d48798487`), and the probe of section 2.6.
