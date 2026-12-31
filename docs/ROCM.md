# ROCm backend: design and qualification

The research and delivery plan began on 2026-10-09, based on main a1b8211b4.
The optional Linux backend and its initial Qwen3 Q8_0 inference path are now implemented. Broader operation, model, storage-type and dtype coverage and the remaining speed gates are still work in progress; [STATUS](STATUS.md) records the completed checks. The plan alone does not qualify a path. The source
comparison and pinned references are in [the research record](research/rocm-20261009.md).
The user requested the plan and on 2026-10-09 authorized its bounded hardware
probe before Vulkan tensor split was complete.
On 2026-10-29 the owner ruled that the Vulkan backend and tensor split are finished and only fine-tuning remains.
They no longer gate the implementation steps below; implementation has since begun.
The open Vulkan speed cells against the reference stay in [STATUS](STATUS.md) and are not a precondition.
The design of the Vulkan tensor split is in [TENSOR-SPLIT](TENSOR-SPLIT.md). The closed
patched-kernel/driver route stays closed.
This combines two research proposals, dated 2026-10-08 and 2026-10-09,
reviewed on 2026-10-09. The research record states the accepted inputs and the
corrections. The original probe results were: the launch correctness smoke passes on one MI50, and guarded peer
writes followed by host-synchronized ordered sums pass on groups of two, three
and four MI50s in the three public allocation modes. The subsequent one-block
device-signal probe passes with uncached payloads at all three group widths;
ordinary and fine-grained payloads fail that probe. A subsequent bounded
multi-block eager/graph screen passes with uncached storage at those widths,
including missing-member and stale-epoch controls. Model graph integration,
general failure recovery and qualified performance remained open at that checkpoint. Authorization
for the probe does not authorize landing an incomplete backend.

## Outcome and scope

Implement the existing `Backend` and `Collective` contracts using HIP, with
llmx's own kernels and ownership rules. Reuse the loader, model architectures,
placement, pass scheduler, server, dtype resolution and reference tests.
There is no second model runtime, graph scheduler or precision system.

The first delivery target is Linux MI50/gfx906. The completion target is all
currently supported model operations, quant types and requested dtypes, including
hybrid layers, routed experts, embedded drafts, layer splits and tensor groups.
What that means on main as of 2026-11-05 is listed under Scope on main, below.
The dense Qwen3 Q8_0 milestone is a bounded first implementation, not a claim
that the backend is complete. Unsupported operations/types are refused at load
through existing capability checks, before uploads or execution.

Strix Halo/gfx1151 is an explicit future hardware target. The user confirmed on
2026-10-09 that no machine is available. Until then, avoid shared wave64
assumptions and compile wave32 variants of kernels already being implemented.
Device-specific memory accounting, profile rows and other seams wait for
hardware, as do numerical, performance and support qualification. Newer CDNA and RDNA devices use
the same qualification procedure. Linux is the qualified platform; the Windows build is experimental (Windows, below).

MI300X/gfx942 is a default build target since 2026-11-17, so ROCm builds and the
release's ROCm binaries load on it. It is wave64 like gfx906, and the backend
reads wave width, compute units and shared memory from the device. It runs the
plain int16 module, since the dot module is built for gfx906 alone, and takes the
profile's defaults, which were measured on MI50 and Radeon VII. No llmx run on an
MI300X is recorded, and gfx942 is not checked against HF; it follows the same
qualification procedure as any newer device.

Radeon AI Pro R9700 (`gfx1201`, RDNA 4, wave32) is also in the default Linux
and Windows build targets; its phased performance plan (dot4, measured HIP
profile, wave32 decode fusions, HIP WMMA tiles and native FP8/BF16) is in
[R9700](R9700.md).
Its dense Q4_K prompt products at 16-bit activations run on the matrix unit as
`llmx_q4_k_tile16_mat`, with the generic tile's bits
([device tuning](DEVICE-TUNING.md), gfx12 matrix tile), its dense Q8_0 ones as
`llmx_q8_0_tile16_mat`, with the generic tile's bits
([device tuning](DEVICE-TUNING.md), gfx12 Q8_0 matrix tile), and its routed
expert products of both as `llmx_q4_k_routed_tile16_mat` and
`llmx_q8_0_routed_tile16_mat`, with the generic routed builds' bits
([device tuning](DEVICE-TUNING.md), gfx12 routed matrix tile).

GPU SDK/runtime dependencies are the existing backend exception. HIP is the
foundation. Evaluate RCCL early as an optional ROCm-backend dependency for large
collectives, pipeline transfers and fallback; excluding it in advance would
commit us to rebuilding transport before measuring the existing implementation.
The user authorized RCCL behind its own off-by-default build option on
2026-10-09; enabling a path still requires the hardware and numerical checks
below. A single-GPU backend, including future Strix Halo, needs no RCCL.
The conservative HIP path and custom sum must remain usable without RCCL.
This plan adds no runtime dependency. rocBLAS, AITER, PyTorch and Transformer
Engine remain research inputs for this delivery; no external source is copied
into llmx.

## Scope on main, 2026-11-05

The list below names what exists on main and is in the completion target.
Each item is refused at load by capability until the ROCm backend implements it.
It is a snapshot, not a second source: the code is the source, and the list is refreshed at the start of step 5.

| Area | What main holds | Where | ROCm, 2026-11-05 |
| --- | --- | --- | --- |
| Operations a backend may lack | 29 named ops: the qwen35 layer ops (`causal_conv_silu`, `gated_delta_rule`, `gated_rms_norm`, `norm_rope_partial`, `sigmoid_mul`), `routed_experts`, `mixed_experts`, the drafter ops (`argmax_rows`, `embed_ids`), the Flash-Next ops (`group_rms_norm`, `silu_scaled`, `mix_streams`, `inject_streams`, `signed_sqrt_gate`, `depthwise_conv`, `select_kv`, `sparse_attention`, `mix_rows`, `rope_streams`), the encoder ops (`layer_norm`, `gelu`, `add_bias`, `attention_full`) and the DFlash drafters' ops (`attention_window`, `unit_rows`, `sigmoid_gate_rows`, `matmul_at_ids`, `chain_pick`, `tap_weighted_rows`); the backend also has `pool_kv` for the indexer | `Op` and `Backend` in `src/backends/backend.hpp` | the qwen35 layer ops (`causal_conv_silu`, `gated_delta_rule` in the Vulkan shader's order, `gated_rms_norm`, `norm_rope_partial` over several rope streams, `sigmoid_mul`), `routed_experts` (grouped one-column products and a prompt tile), the drafter ops (`argmax_rows`, `embed_ids`) and Flash-Next's ops (`group_rms_norm`, `silu_scaled`, `mix_streams`, `inject_streams`, `signed_sqrt_gate`, `depthwise_conv`, `select_kv` with `pool_kv`, `sparse_attention` with heads 256 wide, `mix_rows`, `rope_streams`) and the encoder ops (`layer_norm`, `gelu` in both forms, `add_bias`, `attention_full` through the attention kernels' non-causal views); `attention_window` (`KVView::window`, causal and non-causal views), the DSpine block's ops (`unit_rows`, `sigmoid_gate_rows`, `matmul_at_ids`, `chain_pick`) and the DFlash2 block's `tap_weighted_rows`; `mixed_experts` and `sigmoid_routing` are refused by `implements` |
| Quant layouts | 36 active GGML layouts, among them F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, the IQ families, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 and F8_E4M3 | `src/quant/types.hpp`, [quant-types](src/quant-types.md) | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_K, Q3_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0, Q1_0, Q2_0 and F8_E4M3 under its scale grid (one descriptor row a type in `backend_core.hpp`, one block reader `kernels/quant.h`): each decoded exactly into F32 sums in the F32 class, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q1_0, Q2_0 and MXFP4 on block-int16 and block-int8 twins in the F16 and int8 classes, BF16 exact in every class, F16 exact but for its prompt tile outside the F32 class, which reads binary16 inputs and sums in F32 |
| Architectures | qwen3, qwen3moe, the hybrid qwen35 and qwen35moe, and qwen4exp (Flash-Next) | `src/model/arch/registry.hpp` | all five run, their ops implemented; checked against HF: qwen3 (Qwen3-8B Q8_0 on one and two cards), qwen35 (Qwen3.5-0.8B Q4_K_M) and qwen4exp (Qwen3.8-Flash-Next UD-Q4_K_XL at f32 on layer-4 and 2x2, docs/STATUS.md); a qwen3moe or qwen35moe file whose gate and up differ in type needs `mixed_experts` |
| Embedded drafter | The MTP block as a drafter, with checkpoint and rollback | [SPECULATIVE](SPECULATIVE.md), section 7 | the drafter ops run (`argmax_rows`, `embed_ids`), so the MTP block drafts on ROCm, drafts on and off identical in `llmx-qwen4exp-mtp-test` |
| Image encoder | The Qwen and DeepSeek-V4.1 vision encoders, with image rows in CLI prompts, chat templates and server requests | `src/model/encoder.hpp`, [VISION](VISION.md) | runs on the device that holds the embedding, every op from the GPU core's F32 kernels (docs/src/backends-gpu.md), held to the CPU in `backend-rocm vision` and to HF by the suite's `vision` and `image` components at `--dtype f32` |
| Host and disk cache tiers | The backend supplies buffer read and write only; tier policy stays in the server cache | `src/server/cache.hpp`, `src/server/disk_tier.hpp`, [DISK-TIER](design/DISK-TIER.md) | buffer read and write, as every backend |
| Lookup-table rows | Rows held under the one host budget and read ahead; a backend reads a host-held table, it does not own it | `src/model/weight_rows.hpp` | embed of prepared rows, 64-bit offsets |

Porting a quant layout is more than a decoder: the Vulkan backend carries row kernels, packed layouts and tile kernels for each family.
The effort re-estimate after step 1 counts that cost per family.
A mixed file needs the full type set of its tensors, so a model is refused whole when one type is missing.
A model whose per-layer ops a ROCm device lacks is refused at load, as `Backend::implements` does today.

## Known open items

- A tensor-group member's stream reaches its sum over a second after its peer's in about one drafts-on 2x2 serve cell in thirty, on Qwen3.8-Flash-Next UD-Q4_K_XL `--dtype int8`; the sums wait for it without a deadline, so no request fails, but its device-side cause is not named.
  Owner: A developer's megakernel and group-sum stream.
  Witness: branch `wit/group-sum` and its per-member issue and device-event dumps in `res-*` of the rig directory `<work>/grp1-20261108`.

## What the research changes

| Source | Take into this design | Keep outside this delivery |
| --- | --- | --- |
| mx fork | Peer-write F32 collectives, correctly ordered signals, measured one/two-phase selection, concurrent rank launch, stable decode graphs, packed quant layouts | Its environment-variable control surface, GGML model plumbing, silent BF16 wire reduction, hardware assumptions extended without proof |
| vLLM | Qualify topology and pointers before using a custom collective; stable storage for graph replay; explicit fallback; separate batch invariance from fast algorithms | Its newer-Instinct whitelist as evidence for MI50, framework dependencies, lossy communication by default |
| SGLang/AITER | Separate deterministic sums from alternative reduction orders; bound captured shapes and memory; preserve logical rows under padding | Its complete distributed runtime, AITER dependency, optional quantized communication |
| Megatron Core | Keep expansion projections local and reduce after contraction; overlap only independent work; respect data dependencies | Training gradients, optimizer communication, sequence/expert parallelism added without a workload |
| llmx Vulkan | Existing buffer/ticket/KV contracts, quant ownership, dispatch witnesses, tests, measured device-profile structure | RADV-specific constants, descriptor rules, shader names or wave64 assumptions presented as portable HIP tuning |

The performance hypothesis is specific: HIP can remove the per-sum host
submission/sync-file cost seen in Vulkan and can use suitable native dot/matrix
instructions. It is not a promise that translating GLSL makes every kernel faster.
The measured cause on 2026-10-29 is the sum, not the kernels: see Evidence of 2026-10-29, below.
The first probe must establish the communication gain before full backend work.

## Owners and boundaries

| Concern | Owner and boundary |
| --- | --- |
| HIP loading, devices, allocation, queues, tickets, errors, kernel dispatch and graph lifetime | One ROCm backend module below `model/`; public factory follows the Vulkan backend's shape |
| Peer buffers, membership, sum algorithm, launch coordination and communication scratch | ROCm implementation of `Collective`; no new server/model collective selection |
| Weight storage metadata and decoding definitions | Existing `quant/` owner; one ROCm descriptor per supported weight type selects its kernel family |
| Execution dtype and fallback | Existing model placement resolver; backend advertises only qualified implementations and reports executed paths |
| Physical KV/state layout and copies | ROCm backend; logical sequences, slots and transactions remain in the existing model layer |
| File loading, direct reads and progress | Existing inference loader; HIP only implements its buffer adoption/write contract |
| Device facts and tuning | Existing device-profile concern, with API-specific measured rows and narrowly owned HIP instruction traits |
| Placement and shared-memory accounting | Existing model fit consumes backend facts; the CLI does not calculate a second budget |
| Builds and packaging | CMake/config owners; add the ROCm option only with the implementation, and update both generated and fallback config |

The host core and the kernels live in `src/backends/gpu/` ([backends-gpu](src/backends-gpu.md)), shared with the CUDA backend ([CUDA](CUDA.md)): `backend_core.hpp` and `collective_core.hpp` are class templates over a vendor's `Api` of static calls, and the kernel sources in `gpu/kernels/` name a vendor intrinsic only through `port.h`.
`src/backends/rocm/` holds what is HIP's alone ([backends-rocm](src/backends-rocm.md)): the runtime table (`rocm_runtime.hpp`), the device facts (`rocm_device.hpp`), and `rocm_backend.cpp`, which embeds the code objects, defines `HipApi` and instantiates the core once.

The backend is compiled only with `LLMX_HAS_BACKEND_ROCM`, off by default, like
`LLMX_HAS_BACKEND_VULKAN`. Add it with the implementation to CMake,
`cmake/llmx-config.hpp.in` and the fallback `src/config.hpp`; without it,
`--device rocm:N` reports that this build lacks the backend. RCCL has a separate
build option under ROCm, also off by default. Enabling RCCL
without the ROCm backend is a configuration error. Neither option is a runtime
environment variable.

Keep the public header small and implementation below it. Split an internal
collective, kernel family or runtime loader into another file when it has an
actual owner and caller, not to create a speculative backend framework. Reuse
the existing CPU/device test oracles and test parameterization rather than
forking their entire suites. Match the project's exception and teardown rules:
user input, unsupported hardware and allocation errors are runtime errors;
assertions express internal invariants. Deferred failures keep their first cause,
drain owned work where possible, and never free queued destinations early.

## Hardware configuration, including Strix Halo

`src/backends/device_profile.hpp` already separates `DeviceCaps` from
`DeviceProfile`. HIP should fill facts from its own API. Vulkan does not need to
be installed or queried to configure HIP. The Vulkan tables supply hypotheses
for sweeps, not production HIP defaults.

When HIP becomes the second consumer, make profile selection distinguish the
backend API, device ISA and compiler/runtime identity. Preserve every current
Vulkan choice. Share only fields/helpers with the same meaning for both callers;
Vulkan-specific bit flags such as its Q8 reduction forms remain with that
implementation. A tuning record names the kernel family/revision it measured.
An unknown device gets a supported conservative implementation and an unqualified
performance status, not a guessed MI50 profile.

| Category | How to use it |
| --- | --- |
| Reported facts | Query wave width, compute units, LDS/workgroup limits, allocation limits, integrated-memory status and pairwise peer access; retain device/driver/runtime/ISA identities |
| Compiler/ISA facts | Keep instruction availability in one HIP traits owner, checked against built code objects and compiler features; HIP does not expose every useful instruction as a runtime boolean |
| Qualified policy | Advertise F16/BF16/int8 only after reached kernel families pass their numerical contract; an instruction or conversion intrinsic alone is insufficient |
| Measured choices | Tile sizes, row widths, splits, packing, attention crossover, graph shapes and collective crossover live in one backend tuning owner |
| Kernel invariants | Quant block layout and a kernel's required lane grouping stay beside that kernel; they are not tuning knobs |

Compile explicit code objects for selected targets; do not spoof a device's ISA.
The MI50 target is gfx906, not a generic gfx9 binary assumed to expose every
dot instruction. Confirm the intended instructions in the pinned compiler's
output; a generic target's documentation is not an executed-path witness.
Wave reductions use the target's actual wave width and masks wide enough for it.
MI50 uses wave64 and has no CDNA MFMA path. RDNA3.5 has a wave32 WMMA path with
different register/tile behavior. A matrix-instruction family is added beside
the ordinary dot family when its implementation exists, with one dispatch site.
Do not scatter checks for gfx906 or gfx1151 through models or the CLI. Compile
wave32 and wave64 variants of portable kernels being implemented; inspect ISA and resource
counts on each claimed target. Compilation is not hardware qualification.

Strix Halo shares physical RAM with its CPU. Its later hardware bring-up must:

- Account for GPU-addressable limits and host/cgroup headroom without adding
  CPU and GPU free-memory figures as if they were independent pools. Report
  host-resident copies and shared allocations accurately to the existing fit.
- Compare ordinary device allocation/upload with supported host-page registration
  and direct GPU reads. Integrated memory alone proves neither zero-copy support
  nor coherence nor speed. Pin/registration lifetime follows the Buffer owner.
- Measure cold/warm load, memory pressure, KV growth, follow-up restore and
  concurrent CPU traffic. Avoid retaining both mapped and adopted copies unless
  needed; preserve the loader's existing `reads_in_place` contract.
- Use a pinned supported OS/kernel/ROCm combination. Record firmware and memory
  mapping limits; llmx does not alter firmware, sysctls or driver settings.
- Benchmark mx on that same machine. An MI50 result says nothing about Strix Halo
  throughput. Strix is initially a single-GPU target, not an MI50 PCIe group.

Native BF16 or WMMA must not silently round exact decoded weights to fit a
matrix instruction. [PRECISION](PRECISION.md) defines activation rounding,
retained F32 operations and frozen error budgets. Use a conforming decomposition
or wider fallback until the faster form is qualified. Weight format support
remains separate from dtype support.

## ROCm 10

ROCm 10 is AMD's ROCm Core SDK, packaged as `amdrocm-*10.2` in its own repository, `https://stable.repo.amd.com/rocm/core/packages/ubuntu2404`.
Its HIP runtime keeps the name `libamdhip64.so.7`, so the binary built on ROCm 7.2.1 opens it unchanged, and the release's `rocm10` image holds that binary ([RELEASE](RELEASE.md)).
ROCm 10 publishes library kernels per target for gfx908 and later and none for gfx906; llmx uses no ROCm library and carries its own code objects, and on an MI50 the 10.2.0 runtime enumerates the card and loads them with no override, over the host's unchanged amdgpu driver.
The `rocm10` image keeps libdrm's `amdgpu.ids` beside the runtime's libdrm, and an `strace -e openat` of `generate` on the image opened no `amdgpu.ids` and no other libdrm data file, so the runtime takes the card's name elsewhere and the file is carried as the package's own data.
The runtime package `amdrocm-runtime10.2` does not carry `librocprofiler-register.so.0`, which `libamdhip64.so.7` needs; it is in `amdrocm-base10.2`, and an image without it fails with `no HIP runtime (libamdhip64.so) could be opened`.

On one MI50 (Qwen3-0.6B Q8_0, `--dtype auto`, f16, `bench --p 512 --n 128 --r 5`, interleaved rocm7, rocm10, rocm10, rocm7 twice, host load average 25 throughout, so the tg128 spread of 3 to 50 tok/s is the host's), the two images hold the same binary and read alike:

| arm | image | pp512 tok/s (mean of the two blocks) | tg128 tok/s (mean of the two blocks) |
|-----|-------|------|------|
| rocm7 | 379 MB | 8734.8 | 351.7 |
| rocm10 | 173 MB | 8583.3 (one slice at 5882) | 351.5 |

The 7.2.1 build, the 10.2 build and the 7.2.1 build on the 10.2 runtime give byte-identical logits and greedy tokens (auto and int8, prompt, decode and batched), and `ctest -R backend-rocm` passes 3 of 3 on each.
Sixty short `generate` processes of the 10.2 build on the 10.2 runtime all exit 0, and the suite's `server` component passes on it.
The ROCm 10.2 clang compiles the kernels for gfx906 and the rest of `LLMX_ROCM_ARCHS`, with other instruction choices than 7.2.1's, so a binary built on it is a separate arm for byte identity and timing.
gfx942 (MI300X) and gfx950 have the four-way 8-bit, two-way 16-bit and two-way half dots the int16 kernels use under both compilers, so the 16-bit integer dot build could cover them too; it stays gfx906 alone until one runs there.

## Compute kernels and packed weights

Develop a small set of families in their existing operation boundaries:

| Family | First implementation and measured optimization |
| --- | --- |
| Quantized decode | Coalesced packed-weight rows, reuse weights across generated columns, and qualified integer dot forms; keep logical row classes independent of physical batch size |
| Quantized prefill | Tiled products with bounded shared/register storage; compare unpack-in-tile with exact packed layouts and activation preparation costs included |
| F32/BF16 policy | Original or explicitly rounded activations with F32 sums, including dense, grouped, routed and head calls; no weight-type-based precision shortcut |
| Attention | Decode and prompt kernels over the same paged KV owner; online softmax and F32 sums, tails, GQA and both cache-side types; matrix instructions only under the declared arithmetic policy |
| Routed experts | Existing routing and grouped projection API; tile by actual expert work without inventing a second router or expert-parallel scheduler |
| Hybrid/state and drafts | Port the existing convolution, delta rule, gated norm and draft operations with checkpoint/rollback behavior first; optimize only after their recurrent numerical checks |

One backend weight descriptor selects implementations for every caller. Keep
canonical quant decoding in its existing owner. An internal repack is an exact
layout change, not a new file format or precision policy. It must support the
loader's partial writes and tensor shards without repacking incomplete data.
Choose either completion at an existing valid boundary or a deferred pack before
first use, with the stream ordering proved. Do not add model names to the loader
or dispatch to select a faster kernel.

Count packed bytes and temporary scratch in `resident_bytes` and the existing
fit queries; release upload/packing scratch when no outstanding ticket needs it.
Cache keys include allocation generation, byte span, storage type, dimensions,
strides and the packing variant. Activation caches also include their block
layout and executed dtype. The review's same-flat-buffer/different-width int8
case becomes a regression for both backends, not a HIP copy of the defect.

MI50's dot kernels, CDNA's MFMA and RDNA's WMMA are distinct implementations
behind one operation dispatch. Start with a working portable form, then add the
instruction family that an actual target can run. Measure loads, packing,
register spills, occupancy and launch gaps on real shapes before changing tile
constants. Fused epilogues use existing grouped/residual operations and must
preserve their ordering and alias rules. Newer-device support is not achieved by
expanding an architecture whitelist around the MI50 kernel alone.

## Execution and graph strategy

Begin with a correct ordered HIP stream, ticketed events, bounded reusable
workspaces and the existing pass boundaries. Compile kernels ahead of time.
Follow Vulkan's optional-runtime behavior: a CPU invocation must still start
without HIP installed. The proposed implementation uses ordinary C++ HIP API
loading and embedded per-target code objects loaded through the HIP module API;
the first build milestone proves this on the pinned toolchains. No runtime
compiler, Python package or model-time kernel download is required.

Graph replay is the GPU core's runs ([backends-gpu](src/backends-gpu.md), Runs).
HIP keeps an eager launch's kernel arguments in host memory on a PCIe device, so each kernel's first argument load crosses PCIe, while a graph exec keeps them in device memory.
The flush issues each run of held kernels as a graph exec, found again by its kernels, grids and argument bytes, so the model's pass and stage calls stay the only source of work and no second scheduler exists.
Token positions, KV block lists and the other host values kernels read sit in device memory at the same places every pass (`pass_arg`), copied there on the stream, so a decode pass repeats its runs' arguments.
The key is the whole argument bytes, not pointer reuse, so a run over other buffers, another row count or another history split builds its own exec; the execs are bounded in number and go through the graves once evicted.
A run gives the eager issue's kernels and arguments in the same order on the same stream, so both give the same bits.
The core keeps at most half of a stream's packet ring in flight ([backends-gpu](src/backends-gpu.md), Packets in flight): with HIP 7.1 to 7.2.1 a stream whose ring fills while it launches graphs on a card shared with other processes can stop for good, and the bound keeps the ring from filling without letting the device run dry.

This follows the never-wait rule of [AGENTS](../AGENTS.md), Principles.
The host queues work ahead as asynchronous submissions with device-side dependencies.
No host round trip sits inside a pass: group sums are signalled on the device, and the host does not join between stages.
A graph replay counts toward performance only if the host also does not wait for sums between stages.
The measure is device idle time between stage submissions, not host time.
A ROCm backend honours the seams the interface already has for this: `Collective::wait` with its back count, `Backend::hold_between_submissions`, `Backend::unordered` and `Backend::decode_columns`, each implemented or consciously ignored.

One member's graph must not wait on another member that the host cannot launch
until the first finishes. Prepare every member before any launch and use the
existing recorder/collective ownership to avoid duplicate worker pools. Measure
rank start skew and CPU cost with graphs on and off. Ordinary scheduling and
resource limits still apply when other users occupy the GPUs or CPU cores.

## Windows

An expert cache lookup publishes its sequence number and miss count in a
coherent host word. On a Radeon VII with the Windows HIP 5.7 runtime,
polling that word alone could time out after 30 seconds. After issuing
the lookup, the backend calls `hipStreamQuery` once to give the driver
a submission point. It accepts both success and not ready and still
checks the sequence number. It does not wait for stream completion.

A Windows build opens the HIP runtime with `LoadLibraryExW` from the executable's directory and System32 only, so no DLL is taken from the working directory: `amdhip64_<major>.dll` of the headers it was built against, then `amdhip64_7.dll`, `amdhip64_6.dll` and the display driver's `amdhip64.dll` (docs/BUILD.md, The ROCm backend on Windows).
AMD's Windows runtimes from HIP 6 on support RDNA2 to RDNA4 and no Instinct target, and have no gfx906 device; the display driver's own `amdhip64.dll` is a HIP 5.7 runtime that still enumerates a Radeon VII.
That runtime lacks `hipGetDevicePropertiesR0600`, so the backend reads a device's properties through `hipGetDeviceProperties` into the HIP 5 layout (`hipDeviceProp_tR0000`) when the newer entry is missing.
Launch test of 2026-11-27 on a Radeon VII under driver 31.0.21925.1001 (`amdhip64.dll` 10.0.3584, runtime 50731541): a gfx906 code object of version 5 or 6 fails `hipModuleLoadData` with 303 (shared object initialization failed), and the same kernel at code object version 4 loads, launches and writes all 4096 outputs correctly; a Windows build therefore compiles gfx906 at version 4.
gfx906 on Windows is experimental: it runs on a runtime AMD no longer maintains, and a driver update may drop it.
The Windows exit keeps HIP's own teardown: the CRT has no exit hook that sees the status, and whether the Windows runtime has the race of the Process exit section (below) is not known.
A Windows build's kernels take trailing pointers naming every allocation their call structs reach, since the Windows runtime orders and flushes work only for allocations passed as top-level pointer arguments (docs/src/backends-gpu.md, Seen allocations).
Tensor groups are refused on Windows, in `member_order` and `join` of `collective_core.hpp`: their stream word waits (`hipStreamWaitValue64`, `hipStreamWriteValue64`) are reported broken on the Windows runtime and peer access under WDDM is generally unavailable.
An event of the Windows runtime may read not ready until work recorded behind it ends (`Api::batched_events`): by the runtime's published source an event is the fence of the command buffer it went into, and a stream's wait for a word is a kernel, which the same command buffer may hold.
On an R9700 a cached step whose experts were all in host memory hung in both traced runs, the wave's kernel done and its tag written while the wave's event read not ready behind the pull that waits for the expert ring's reader, so the reader goes by the tag there (docs/src/backends-expert_ring.md).
The trait `Api::crossing_words`, false for HIP on Windows, holds that fact: on an R9700 pair a reader's copy behind the sender's stream word ran before the sender's work ended and read the previous round's rows in 5 of 5 runs of `llmx-backend-rocm-test handoffs`, and in a standalone probe the reader's stream waited for the word for more than 5 s.
A ROCm handoff on Windows orders its crossings by events instead (docs/src/backends-gpu.md, handoffs): a reader's stream waits for the sender's event after each send, and the sender's for each reader's event after each take; on the R9700 pair a stream wait for another device's event kept the reader's copy behind 256 MiB of the sender's work in 40 of 40 rounds and returned to the host in 0.005 ms at the median, where Linux's runtime held the calling thread until the event completed.
One sequence over the R9700 pair, against host crossings in the same code layout, reads 512-token prompts 15% faster and decodes 1.9 to 4.1% faster after 512 and 4096 tokens, while 4096- and 16384-token prompts read 1.7 to 1.9% slower and decode after 16384 tokens is 0.6% slower, inside the run's noise (issue 1643); a server and a batched bench keep the host crossings.
The runtime's free device memory (`hipMemGetInfo`) leaves out what other processes hold (`Api::counts_others`): with another process holding 20 GiB on each of two R9700s (driver 26.12.1), a new one read 34050342912 of 34208743424 bytes free on both, the same to the byte as on idle cards.
A fit therefore does not wait there for an ended process's memory to come back, which the reading would never show ([place](src/model-place.md)).
It also means that llmx cannot see a card another program has filled, and plans as if the card were its own.
No check ahead of the load catches that; only an allocation the runtime refuses can show it.
The refusal names the card, the bytes asked for and the free memory, and says that this leaves out what other programs hold.
It ends the load where nothing can be cut: a KV budget given by number that the fit kept, with no expert slots of the default's share.
Otherwise the load goes on smaller: expert slots of the default's share are cut first, with a line that gives the slots alone, then a KV budget that is automatic, that the fit had cut or that nobody gave, with a line that gives both budgets and the refusal's text.
The KV budget is cut at most twice, to half each time where the readings name no shortage, and the refusal after that, or at the least budget the request needs, ends the load.
A refused repack or matrix copy ends nothing: the matrix keeps the file's layout.
So a server that starts with a smaller cache and such a line may share its card with another program; closing that program, a smaller `--kv-tokens` or another `--device` helps.
Whether the Windows driver refuses such an allocation or grants it and moves memory to the host, which would run slowly without an error, has not been measured.

## First call

The first HIP call of a process (`hipInit`, which `hip()` in `src/backends/rocm/rocm_runtime.hpp` makes as it opens the runtime) runs while the process has one thread.
ROCm 7.2.1's HSA library unmaps each card's 4 KiB register page twice in that call: `hsaKmtReleaseSystemProperties` calls `munmap` on the page and then releases the same address again, which unmaps it a second time.
A mapping another thread makes between the two, such as a new thread's stack, can get that address and lose a page, and the process then fails wherever it next touches it.
With the two unmaps held 200 ms apart and a health client connecting between them, `serve` over two MI50s without the order below lost a page of a new thread's stack and ended with a segmentation fault in 8 of 8 starts, and with it served in 8 of 8 (2026-12-22, main 6833d2f0f and this change, Qwen3-0.6B IQ3_S).
Without the held gap main served in 8 of 8 starts, which does not say how often the fault comes; it needs 8 MiB of free addresses around the page, which 6 of those 8 starts had at the second card.
`backend::open_runtimes` (`src/backends/devices.hpp`) therefore opens the runtime for a device list that names a ROCm device: `make_backends` calls it before any backend starts a thread, and `serve` before the threads that answer health while it loads.
A client that connects in that time waits in the listener's queue.
The `hip-first-call` test holds the order for `serve`.

## Host memory

HIP keeps host memory in a context of every device, and `hipHostFree` frees it once for each of them (the function svmFree of a context in ROCm's own source, clr `rocclr/platform/context.cpp`, tag rocm-7.2.1).
The first of those calls gives the address back, and each later one looks the address up again and releases whatever it finds there.
So with two or more devices visible to HIP, whether llmx uses them or not, memory another thread allocates at that address in between is released with it: its next fill is refused with `hipErrorInvalidValue`, and work already queued on it uses memory that is gone.
That is measured on Linux: 195 of 195 allocations made there between the frees of two MI50s were lost.
On Windows it did not show: 6669 allocations on two R9700s landed at an address whose host free had not returned, and none was lost, so the lock is not known to repair anything there.
The graves thread frees dropped host memory beside the recording thread, so a lock keeps the two apart, process wide (`host_frees`, `rocm_runtime.hpp`): a host free holds it alone, and the ROCm Api's allocations and registrations and the block that `QueueWatches::open` makes share it.
An allocation that meets a host free waits for it, which may take as long as the work queued on the free's device; allocations beside each other and frees of device memory wait for nothing new.
So no host action a device already waits for may allocate: a group's flush keeps frees out (`sum_fence`), a host ring's job and a wave's request are queued before the wait for them is launched, and a copy ring makes its slots as it opens.
A free of device memory needs no such lock, since its context holds one device.
The lock goes with the first ROCm release whose host free takes the address off its list once.

## Process exit

A process that opened the HIP runtime ends from an `on_exit` hook that `hip()` in `src/backends/rocm/rocm_runtime.hpp` registers once `hipInit` succeeds: it flushes C stdio and calls `_exit` with the exit status, so HIP's own teardown never runs and the kernel reclaims the device.
ROCm 7.2.1's teardown can free state a completion handler still reads.
A stream synchronize after a batch of 8 or more commands returns on the hardware signal while the batch marker's `HsaAmdSignalHandler` may still be queued on HSA's async thread (clr `rocclr/device/rocm/rocvirtual.cpp:557-633` and `rocclr/platform/commandqueue.cpp:162`), and the runtime's static `RuntimeTearDown` (`rocclr/platform/runtime.cpp:113`) frees the virtual GPU that handler reads; the lines are clr's at b2451a4539, tag rocm-7.2.1.
No HIP call waits for that handler, and handlers HSA queues run in an arbitrary order, so no wait inside the backend closes the window; before the hook, about one ROCm process in 700 to 4000 crashed at exit with SIGSEGV when the host was contended.
Exit handlers run last registered first, so a hook registered after the runtime opened runs before the runtime's static teardown, and every way out through `exit` or a return from `main` takes it.

Nothing llmx needs runs after it: standard output goes through C stdio and is flushed, files llmx writes are published whole before `main` returns, and `serve` stops, joins and drains its work inside `main`.
What it skips is every exit handler registered before the first ROCm device opened: LeakSanitizer's leak report and ThreadSanitizer's exit status on a ROCm run (the hosted sanitizer job runs on the CPU and is unaffected), gcov's counter dumps, and HIP's and HSA's teardown.
A completion handler still queued may run on HSA's thread while the hook flushes, against HIP's state, which is still whole until `_exit`.
If `on_exit` cannot register the hook, which happens only when the C library cannot allocate, the process exits as it did before the hook, race included.
`rocprofv3 --hip-trace` still writes its whole export: a traced 16-token generate on ROCm 7.2.1 gave 12519 HIP API rows with the hook against 12518 without it.
The CUDA backend has no such hook: its driver API completes a synchronize on the calling thread, with no handler thread to race.
The hook goes with the first ROCm release whose teardown waits for its queued async handlers.

## Streams

A ROCm backend opens its streams in one order, so that each takes the hardware queue that order counts on (`GpuBackend::open_stream`, each made and marked by an event before the next):

| stream | priority | made |
|---|---|---|
| `stream_`, the device's work | normal | with the backend |
| `beside_stream_`, a tensor group's lanes | normal | when the group is made |
| `host_stream_`, the copies between `begin_beside` and `submit_beside` | normal | at the first `begin_beside`; with the first tiered layer where a ring has no copy engine |
| `land_.ring`'s and `back_.ring`'s, copies beside the work, only without a copy engine for the direction | greatest | with the backend; with the first tiered layer |
| `copy_stream_`, sums by copies | normal | never on ROCm, whose sums do not copy (`copy_sums` is false) |

So a device with copy engines has no stream of the greatest priority, and its streams of normal priority stay inside HIP's default of 4 hardware queues a device; those of the greatest priority get hardware queues apart from them on ROCm 7.2.
ROCm 10 ignores a stream's priority unless told otherwise (`DEBUG_HIP_IGNORE_STREAM_PRIORITY`, read in its source), so there every stream takes one of the same 4 queues.
A hardware queue of its own is not enough for a copy the work waits for: while a stream waits for a host word, the compute pipe of its queue runs no other queue, of whatever priority (Measurements of 2026-12-26, below).
So `stream_create_high` holds the backend's streams that wait, tries up to 8 streams of the greatest priority with a small kernel each, and gives the ring the first whose kernel ends meanwhile, which relies on no order of queues and on no priority.
While they are held no other thread's free, unregister or synchronise begins (`Gated`, `gate_fence`): HIP's free holds a stream's lock while it waits for it, and on a stream whose hardware queue lies behind a waiting one that lasts until the trial ends, which itself needs that lock for its next wait (measured on one MI50 with ROCm 7.2.1, 8 streams on 4 queues, issue 3566).
`QueueWatches::open` ends its streams and frees its block under `Fenced` for the same reason, since a second backend may open beside a trial.
The gate is process wide, so meanwhile frees and synchronises for the other cards wait too, up to 8 tries of 50 ms and as long again where `apart` is given (calculated); that is at a backend's start, at its first tiered layer and as a group is made, in no pass.
`back_.ring`'s stream is asked to run beside `land_.ring`'s too, since a landing on the same queue would wait for the copies back before it; where only a shared one runs beside the streams that wait, it is taken.
`host_stream_`, made with the first tiered layer there, and a tensor group's `beside_stream_` join those that wait, so when one is made the rings move to streams chosen again.
A backend with no tiered layer makes no `host_stream_` for its rings, since nothing there is copied back and nothing waits on it.
Where none of the 8 runs, the ring stays shut with one line a backend on stderr, every landing asked for counts as `held_up`, no slot is copied back, and the kernels read the experts from host memory in place, which waits for no other stream.
Where the runtime refuses the new stream of a move, the ring closes with a line that names the direction and the error, and later landings count as `unsupported`.
With copy engines `host_stream_` opens at its first use, since a device has four compute pipes and a stream that waits can hold the others of its pipe: a second stream a backend is one more to meet on where ranks share a card.
Only the test `backend-rocm-sixteen` has ranks share one, since `--device` refuses a card listed twice and so a group has one rank a card.
A backend chooses its copy streams against its own waiting streams alone, so two backends of one process on one card could each land behind the other's waiting stream when there are no copy engines; this was read in the code and never seen (issue 2990).
No llmx command opens two ROCm backends on one card: `--device` takes a card once as a ROCm device, in whatever spelling, and a drafter runs on its target's backends. `--device rocm:0,vulkan:0` can name one card twice, but only one of the two is a ROCm backend.
`llmx-split-check` keeps a single and a split model open at once, on the same card if asked, and runs them one after the other.
The tests that open a second backend on a card likewise hold one main stream at a time, and code that is to hold two has to give each backend the other's waiting streams first.

Without copy engines (`HSA_ENABLE_SDMA=0`) an upload above 16 KiB that HIP makes runs on a queue of ROCr's own, of normal priority and shared by every stream of the device in the process, while smaller uploads and copies within the device are kernels on the stream's own queue (read in HIP and ROCr of ROCm 7.2.1).
Where ranks share a card, such an upload of a later rank can stand behind an earlier rank's sum, which waits for that rank until it gives up after 30 s.
MEASURED on two MI50s, one a run, with ROCm 7.2.1 (2026-12-26, issue 2964), two sequences of sums on up to 4 ranks of one card:

| the longer sequence | runs that gave up |
|---|---|
| 42 rows, uploads of 16296 bytes | 0 of 8 |
| 43 rows, uploads of 16684 bytes | 4 of 6 |
| 64 rows, uploads of 24832 bytes | 4 of 7 |
| 64 rows, its copies within the device in pieces of 16000 bytes | 4 of 4 |
| 64 rows, its uploads in pieces of 16000 bytes | 0 of 8 |

That the upload stands on the compute pipe of the waiting sum is a guess from the measurements below; the driver's table of queues was not read in these runs.
With a card a rank the sums on an upload's card wait only for work issued before it, so by reading the upload can be late there but not stuck.
MEASURED on four MI50s, one a rank (2026-12-26): `backend-rocm collective` passes in 3 of 3 runs without copy engines and once with them, with 129 such uploads counted in HIP's log of a run of its own.

`Backend::land` (docs/src/backends-gpu.md) copies on an SDMA engine where HIP runs over the HSA runtime: the backend opens `libhsa-runtime64.so.1`, finds the device's GPU agent by its PCI domain and bus, device and function, and takes the copy engine between the host and that agent that the fewest rings of the process hold, of those an idle one and then the highest, since HIP takes the lowest for its own copies; where every engine is held, it shares one, and each call on it counts as `engine_shared`.
The status of idle engines is a snapshot, so a busy one is still taken where fewer rings hold it, and where it refuses the first copy the ring tries the idle ones alone; on gfx906, another id need not be another physical engine, so distinct ids keep backends apart where the runtime can and promise no more.
The copies of expert slots back to host memory take an engine of their own the same way, for the direction to the host and the backend's landing engine last, when a device with an expert cache loads its first tiered layer.
The pieces and then one 8-byte copy, from a pinned value slot to the word, go on that engine by `hsa_amd_memory_async_copy_on_engine` with SDMA forced and no dependency signal.
One engine's ring runs its copies in order, each ending with its completion write, so the word's copy starts after its pieces' have ended; a dependency signal is not used there, since a copy waiting on one waits for the runtime's host side.
Where the runtime cannot be opened, gives no engine, `HSA_ENABLE_SDMA` is 0 (where ROCr runs the copies as blit kernels), the link between the device and the host's first memory pool lacks 64-bit atomics on a hop (where ROCr counts a signal down from the host, so two copies under way on one signal could both write the same count), or the engine refuses the first copy at load, the ring copies by a kernel of its own on a stream of the greatest priority (docs/src/backends-gpu.md, Copy rings); only without the runtime itself, or where every stream for such a ring stands still behind the waiting ones (above), is `lands` false and nothing copied back.
ROCr's own copies (`hsa_amd_memory_async_copy`) are not used there, since they can stand still behind a waiting stream (Measurements of 2026-12-22, below).
MEASURED on one MI50 with experts of 2.6 MB, ROCr's copies without an engine cost the kernels beside them 173 to 198 us an expert landed and 392 to 396 us an expert copied back, against 2 to 13 us on an engine and about 200 us for a kernel that reads the frame in place.
With experts of 18.8 MB a copy back without an engine costs those kernels 3.3 to 3.4 ms, against 0.03 to 0.14 ms on one, and a landing 1.2 to 1.3 ms, against 0.03 ms on one and 1.33 ms for the read in place; the read from disk a copy back may save takes about 13 ms.
Kernels of our own that copy on a queue beside the work cost far less than ROCr's, so the ring uses one: landing with 32 waves took 1.35 ms an expert and cost those kernels 0.2 ms, copying back with 16 waves took 1.4 ms and cost 0.04 to 0.1 ms, against 1.06 and 3.7 ms of cost for ROCr's in the same run; from 64 waves on the copies back slow each other down (measured on one MI50, 2026-12-22, eight copies of 18.8 MB a run, medians of five).
`copy_waves` scales those two counts with the link's rate, so on any other card they are a guess, and a link whose rate the runtime does not give counts as 16 GB/s, a guess too.
A call refused for lack of a value slot or a signal counts as `room`.
An engine runs its copies in the order they were issued only while none of them waits for a signal: MEASURED on one MI50, copies issued behind such a one overtook it in 85 of 93 cases, so a ring's copies on an engine name none (`engine_copy`), except a word behind copies of runs, which names their signals and that of the word before it, so that no order is left to the engine there.
ROCr may still run a copy as a blit kernel where it fails to make the engine's queue, which no public call shows; backend-rocm's `land` checks re-prove the order on every card a gate runs them on.
An engine writes the card's memory past its L2 cache, and a stream's wait for a word is a polling kernel whose launch comes before the bytes, so a slot's old lines read into the cache since then are read again after the landing: MEASURED on one MI50, in 79 of 80 rounds at 4 and 12 KiB where HIP copied the slot out by a kernel meanwhile, and in none with an event recorded behind the wait.
A cached step therefore records an event between the word's wait and the pull of a wave that may read landed bytes (`hold_landed`), whose fence drops those lines; a read 4 KiB long then ends about 4 us later.
Two answers decide it for every stream that waits for such bytes: the ring's `ExpertRing::reads_landed`, whether the wave may read any, and the backend's `fences_landed`, whether its copies pass the cache, which the ring's own kernel's do not.
The backend's end waits up to a second for every call's copies, failed calls' included; past that it notes so on stderr and keeps the value slots and signals.
The Radeon VII cannot run `Backend::land`: the backend lands only on Linux, and on Windows `lands` is false, every call refused as `unsupported`.

### Queue watches

ROCr's event thread waits on a list of signals, and for every hardware queue it registers two watches that share one event.
READ in ROCr 7.1.0, 7.2.0 and 7.14.1 (the loop of its event thread, runtime.cpp): it drops the second of two equal neighbours from the list it gives the kernel driver but not that event's age, so every event behind them goes in with an old age, the wait returns at once, and the thread polls for as long as HIP watches a signal of its own.
HIP watches one while a graph runs, and while a stream waits for another's event, so a reply keeps a processor busy that has nothing to do; ROCr 10.0 and 10.2 keep the ages by event.
`QueueWatches` (`rocm_runtime.hpp`) keeps the two apart from outside: before queues are made it registers 16 pairs of watches of signals of its own, and once the queues' are in the list the second of each pair ends, whose place ROCr gives to the last watch of its list, a queue's.
That works only while little else is in the list: with launches of graphs in flight, whose watches come behind the queue's, those would take the places.
So no queue is left to be made while graphs run: as a backend opens a device, and before its first stream of the greatest priority, `QueueWatches::open` makes every hardware queue HIP will give that device at that priority, once a process, and gives up the places once.
Where HIP refuses one of its steps, a full card's 4 MiB block for instance, it says so on stderr, keeps what it made apart, and the next open of that device and priority makes the rest.
MEASURED on two MI50s (2026-12-23), starts of `llmx serve` beside a second llmx process that opens a tensor group on the same two cards: 38 of 130 failed after 30 s without this and 0 of 131 with it.
Why is a GUESS: without it a hardware queue is made while sums wait on each other.
A process that opens no other backend on that device has no such later open, and its thread may poll as it did before until it ends.
A later open can run beside launches in flight, where the four spare places may not be enough, so its queues' watches can still end up together and the thread then polls as it did before.
READ in HIP 7.1.0 to 7.2.4, 7.14.1, 10.0 and 10.2 (rocdevice.cpp), what can make a queue after that:

| Maker | After the open |
|---|---|
| a stream of the backend or a group, HIP's null stream | shares one of the four a device and priority has (`GPU_MAX_HW_QUEUES`), which HIP never gives back; 7.14 and later make a new one for every stream until there are four |
| ROCr's queue for its own work, copies to the host without an engine among them | made with the device's first queue |
| ROCr's queue for copies to the device without an engine | made by the 64 KiB copy of the open |
| HIP's transfer queue, for cooperative launches and copies between devices without peer access | not made; llmx does neither |
| a profiler or a debugger | its own affair |

With `GPU_MAX_HW_QUEUES` above 4 a fifth stream at once can still bring a queue late, or on 7.14 and later any stream until there are that many, and the thread then may poll as it did before.
A queue takes about 22 MB, nearly all of it the area its waves are saved to (CALCULATED for 60 compute units from ROCr's sizes), so a device that used two of the four before takes about 44 MB more.
A runtime that does not run a watch within a second is left alone from then on with a note on stderr, as is one that refuses a watch or lacks the call; on Windows there are no watches.
With `HSA_ENABLE_INTERRUPT=0` no signal has an event and the thread polls by design, with or without them.
MEASURED on one MI50 with a program of its own (2026-12-23, two or more runs each way in turn, 24 places registered at the start and given up once after work on every stream): a graph of 3 ms kept 0.36 to 0.95 of a processor busy in the runtime's threads before and 0.02 to 0.03 after.
Steps of one graph of 1.1 ms, processors busy in all and the median step of each run:

| Host waits by | Processors, before | after | Step before, us | after, us |
|---|---|---|---|---|
| naps of 30 us | 0.99 to 1.06 | 0.13 to 0.18 | 1097 to 1166, mean 1142 | 1106 to 1176, mean 1146 |
| yields | 1.93 to 1.99 | 1.02 to 1.07 | 1086 to 1090 | 1084 to 1098 |

A copy by HIP's own engine behind unfinished work polls for another reason, since its signal has no interrupt, and this does not change it.

### Measurements of 2026-12-22

MEASURED with `llmx-backend-rocm-test land` on one MI50, about 100 rounds a run, late counting rounds whose word came after the 60 adds beside it (2aac507ab):

| word by | late, 4 queues | late, 8 queues | 1 MiB piece beside kernels, us (4q / 8q) |
|---|---|---|---|
| a copy on the piece's engine, no dependency | 0, 0 | 0, 0 | 90.5, 90.4 / 101.3, 87.0 |
| an HSA copy whose signal a host thread spins on, then the host | 1 | 8 | 117.8 / 158.4 |
| a kernel on the greatest-priority stream (the fallback then, since gone) | 33 | 19 | 860.5 / 170.2 |

Traced with rocprofv3 on another MI50, the word's copy started 2.7 to 3.0 us after its data's ended at the median, 4 to 7 us at p99; an HSA copy with a dependency signal started 15 to 813 us after at the median and 2.8 to 4.9 ms at p90, idle or busy alike, and HIP stream forms 270 us at the median with tails of ms.
A probe of hardware queues found at 4 queues up to 5 new streams of the greatest priority running beside a normal main stream held behind a host word, normal ones up to the second and the third sharing; at 8 queues up to 8 of the greatest priority ran beside it and normal ones shared from the fifth.
An engine's first copy took 8 to 62 ms, which the backend pays at load with one copy between two value slots.

Whether work on another hardware queue ends while a stream waits for a host word (`hipStreamWaitValue64`), with 0 to 9 more HSA queues made between the two, 40 rounds each on one MI50 with `HSA_ENABLE_SDMA=0`:

| work beside the waiting stream | one stream waits | four streams wait |
|---|---|---|
| ROCr's copy to the device | stands still with 3 and with 7 queues between, else runs | stands still in all 8 orders |
| ROCr's copy to the host | runs in all 10 orders | not measured |
| a kernel on a stream of normal priority | runs in all 10 | not measured |
| a kernel on a stream of the greatest priority | runs in all 10 | runs in all 8 |

The period of 4 is that of the compute pipes, so ROCr's copy stands still on the pipe of a waiting queue, while a kernel on the ring's own stream runs there too.
In llmx the runtime's chained copies back stood still in 3 of 3 runs of backend-rocm's `queues`.

### Measurements of 2026-12-26

MEASURED on one MI50 with ROCm 7.2.1 and `HSA_ENABLE_SDMA=0`: 4 streams of normal priority (n0 to n3), then 4 of the greatest (h0 to h3), each on a hardware queue of its own; one stream waits for a host word and another gets a 1 MiB fill.

| the stream that waits | the fill does not end within 250 ms | ends within 0.3 ms |
|---|---|---|
| n0, n1, n2 or n3 | on h0, h1, h2 or h3, in that order | on the other 6 |
| h0, h1, h2 or h3 | on n0, n1, n2 or n3, in that order | on the other 6 |

It is the same with a kernel or an event behind the wait, and with the streams of the greatest priority made first; with 3 normal streams the pairs move by one (n0 with h1), so what counts is the place in the order the queues were made, modulo the 4 pipes, and not the priority.
The driver's table of queues (`/sys/kernel/debug/kfd/hqds`) showed the backend's `stream_` and the landing's stream in two queues of pipe 0 while a landing stood still.
`QueueWatches` makes 4 queues of each priority and HIP then gives a new stream the last of them, so the two met on one pipe in every process.
With two backends of one process on one card the second one's copies back first took the hardware queue of its own landings, as HIP gives the least used queue and the first backend's rings held the other two (HIP's log).
A landing of 1 MiB beside 64 MiB copied back, `backend-rocm land` without copy engines on one MI50:

| image | the copies back share the landings' queue | the landing's word |
|---|---|---|
| ROCm 7.2.1 | yes | 5.1 to 5.6 ms, behind the 64 MiB in each of 20 rounds, in 4 of 4 runs |
| ROCm 10.1 | no | 0.27 ms, round 1 |
| ROCm 7.2.1, the copies back asked to run beside the landings | no | 0.15 to 0.23 ms, round 1, in 4 of 4 runs |

With copy engines none of this runs: one user of Qwen3.6-35B-A3B Q4_K_M at f16 with all experts in host memory on one MI50, a prompt of 629 tokens and a reply of 128, reads at 83.8 -> 87.3 tok/s and writes at 20.2 -> 21.4 tok/s (medians of 5 rounds in turns, 92ca042bd5 against d94d1c727), a difference of the machine, since both programs run the same copies.

The table of 2026-12-22 has a kernel run in all orders, which this contradicts for a queue on the pipe of the waiting one; why that probe did not meet it is not known.

## Collective design and proof

Implement a conservative F32 sum first: ordered copies plus an ordered reduction
with explicit queue dependencies. It is the correctness fallback and baseline,
not the fast-path performance claim. Probe every directed peer pair; PCIe-root
labels are descriptive, not sufficient proof of visibility or performance.

The fast candidate follows the measured mx protocol: peer writes into owned
staging, correctly scoped release/acquire signals, and the local contribution
read from its original buffer. Use fixed member-order F32 accumulation on every
member. Start with a one-phase small-message kernel, then a two-phase
reduce-scatter/gather for larger messages only if comparison with RCCL justifies
implementing it. Custom paths preserve the chosen reduction order; padding and
tails are exact. The threshold is measured across message sizes and group widths,
not copied from mx.

The proposed hybrid uses custom AR where small decode messages benefit and RCCL
where large messages or transport benefit. Compare F32 RCCL all-reduce and
byte-preserving send/receive against the HIP baseline at two, three and four
members, including stage boundaries. Qualify the pinned RCCL/runtime on gfx906,
graph capture/replay, asynchronous failure handling and communicator teardown.
RCCL stays behind the existing ROCm collective/transfer owners; model, loader and
server callers acquire no vendor-specific logic. Record its package, memory and
startup costs before deciding whether to adopt it.

F32 RCCL does not imply a fixed member-order sum. Test repeated runs, equivalent
row classes, message-size transitions and graphs against llmx's numerical
contract; a path that fails it is ineligible. Byte transfers perform no reduction
and need their own visibility/lifetime tests. Do not use BF16 conversion to make
RCCL pass a performance screen. A general multi-node transport remains outside
this delivery even though RCCL can provide one later.

The 2026-10-09 numerical screen in [STATUS](STATUS.md) confirms this distinction:
RCCL send/receive followed by ordered local sums passes at two, three and four
MI50s, while native F32 all-reduce differs from member order at three and four.
Those native configurations cannot be the ordered fallback. Retain the transfer
candidate and prove any sum configuration separately; a two-member pass on the
small screen does not qualify all shapes or graph execution.

The subsequent device-signal screen also narrows the memory candidate: separate
uncached signals and uncached payloads pass 512 changing epochs at each of two,
three and four MI50s, without the fine-grain environment override. The same
compiled protocol reads stale payloads with ordinary and fine-grained payload
allocations, despite completed signal handshakes. Retain those failures and
use uncached staging for the next probe. This is one block per member and a
finite set of inputs, not qualification of arbitrary peer access, graph replay
or the complete collective. The compiled non-temporal hint does not establish
a cache-bypassing instruction: the recorded gfx906 payload loads are ordinary
global loads. See STATUS for the exact source, compiler and bounds.

Later multi-block eager/graph probes pass the bounded matrix in STATUS. The
lean candidate adds the ordered member sum to an in-place residual, matching
`Collective::sum_into`, and checks each chain's final result independently.
Its emitted scratch use is zero on gfx906 and gfx1151; the latter is compile
coverage only. The first matched Vulkan/HIP timing screen is recorded in STATUS;
its width-four graph runs show substantial host-launch skew in one block, so
the pooled latency is not a stable admission budget. The subsequent same-binary
wait-policy comparison gives consistent graph results when all ranks enqueue
before any host wait, while eager mixed chains still vary. Preserve the backend's
submission/completion separation, then complete fresh mx and conservative
transport controls and refresh the model budget. No production collective is
qualified by these screens.

Memory visibility is the first go/no-go proof. A peer-access query or successful
allocation is insufficient. Run repeated producer/consumer epochs with changing
sentinels, delayed members, cache reuse and the exact allocation kinds. Test
flags and payloads together. On MI50, investigate whether public allocation
flags alone provide the required behavior. mx's fast path relies on the external
HSA fine-grain PCIe setting on this platform. Vendor runtime and driver variables
are permitted deployment prerequisites (owner clarification, 2026-10-09). If the
pinned runtime needs this setting, document it in BUILD and OPERATING, set it
explicitly in the backend's Docker image and report whether the fast path is
available, including the reason when it is not. The conservative path remains
available and is reported. llmx's own runtime controls remain CLI flags;
temporary development variables may serve probes but are removed or converted
to flags before their code lands.

The collective owns signals, scratch, epochs and their outstanding tickets.
Prove scratch reuse across passes, signal wrap/reinitialization, startup skew,
graph capture/replay, cancellation, allocation failure and teardown. In-kernel
waiting requires a residency/progress argument and failure reporting: a member
that never launches must not leave an apparently healthy server waiting forever.
Test failures in isolated processes with bounded supervision; never reset shared
test-system devices to recover a test. Select fallback before launch. Do not attempt to
switch algorithms after some members have entered a barrier.

The backend's collective (`src/backends/gpu/collective_core.hpp`, [backends-gpu](src/backends-gpu.md)) is the one-shot candidate: each member's kernel pushes its partial rows into every peer's uncached staging, meets its peers on device signals with a second meeting after the sum, and adds the rows in member order as the Vulkan collective does, so the two give the same bytes on the same inputs.
Its conservative path pulls the peers' rows behind cross-stream events and adds them with the same kernel in the same order.
`join` probes each group once, every directed pair's peer access and one fast sum of known rows, without the fine-grain setting, and reports fast or conservative and why on stderr; a member waits for a late peer up to 30 seconds of the device clock (a second in the probe), and a fast sum gives up there, or where a member's launch or device failed and the host cancelled it, leaving NaN, throwing once on its backend and turning that collective conservative for good.
The single-call timing against the reference is an open gate recorded in [STATUS](STATUS.md), with step 6 (one sum per replayed graph, barrier tuning, concurrent member launches) as its recovery.

Keep actual wire precision in the evidence. mx can use BF16 RCCL reductions on
large messages; matching its int8 matrix inputs does not make those collectives
the same precision. That conversion is mx policy, not an RCCL requirement.
llmx keeps F32 sums/wire data under the current contract.
Record the reference's real path and retain the public best-path target; add an
F32-communication diagnostic control if supported. A lower-precision collective
would require its own approved policy and calibrated gate, not a hidden speed fix.

## Evidence of 2026-10-29

Measured on MI50 cards, one sum of a 20 KiB row.
The rows are two kinds of measurement and are not comparable with each other:

| Sum | What it measures | Width 2, us | Width 4, us |
| --- | --- | --- | --- |
| Vulkan sum in llmx | Host time inside the sum during real decode | 176-215 | not recorded |
| Private GPU-signal sum over Vulkan | Standalone round-trip latency, microbenchmark | 207.5 | 378.4 |
| Native ROCm custom sum | Standalone round-trip latency, microbenchmark | 36.3 | 75.1 |

The Vulkan cost is per-sum host work: two queue submissions back to back on the recording thread, plus the device-side gap.
The private GPU-signal route still submits twice per sum, so it does not close the gap.
The two microbenchmark rows are the same kind, so their ratio is valid: the native sum is 5.7 times faster at width 2 and 5.0 times at width 4 than that route.
No ratio is formed between the decode row and the microbenchmark rows.
On Qwen3.8-Flash-Next UD-Q4_K_XL at 2x2 a stage pass holds about 48 sums.
Part of the host cost is recoverable on Vulkan with one submission thread per queue (branch `feat/sum-submit-thread`, not landed).
Under production's CPU setup (unpinned, `--threads 8`) it gains 2.2 percent on one reply with drafts off (45.3 to 46.3 tok/s) and 3.4 percent drafted, is level on four replies with drafts off and gains 9 percent on four drafted.
A 4-CPU prototype showed 17 percent; that figure does not carry over.
With the fix, one-reply decode is close to GPU-bound.
The Vulkan control for every decision below is main with that fix once it lands, not today's main.

Step 4's collective and replayed decode steps are therefore the main expected gain of a ROCm backend, and the kernels are not.
The kernel probes below (Q8, attention) are Qwen3 dense shapes from 2026-10-10; no Flash-Next, 4-bit K-quant or IQ shape has been measured on HIP.

## Probe workloads and decision rule

The probe tests a concrete hypothesis before committing to a backend. Historical
Vulkan results identify likely gains in width-4 communication and prompt
attention, not a promise that changing APIs makes every kernel faster. The
2026-10-05 comparison in [STATUS](STATUS.md) already puts Qwen3-8B Q8_0 decode
at 77.9 tok/s on llmx int8 against 67.9 on mx ROCm on one MI50. A new backend
must also preserve llmx's strengths. Width 2 needs a profile outside the sum;
replacing a roughly 46 us sum with the reference's implied 42 us cannot explain
away its entire decode gap.

For Qwen3-32B Q8_0, 128 sums per generated token, a planning budget is
`(1 / reference_tok_s - 1 / no_sum_tok_s) * 1000000 / 128` microseconds.
The same-session 2026-10-06 record in STATUS gives:

| Group width | mx decode, tok/s, rounds 1/2 | llmx with sums removed, tok/s, rounds 1/2 | Derived budget per sum, us, rounds 1/2 |
| --- | --- | --- | --- |
| 4 | 49.8 / 48.9 | 61.6 / 62.1 | 30.1 / 34.0 |
| 2 | 33.3 / 33.9 | 36.0 / 36.3 | 17.6 / 15.2 |

For the production model the same idea needs different inputs.
Flash-Next at 2x2 has groups of width 2 and about 48 sums per stage pass.
The Vulkan control is main with the submission-thread fix, where the sums cost about 4.5 to 5.9 ms of host time per stage pass under production's CPU setup (host time in decode).
The native ROCm sums are estimated at 48 x 36.3 = 1.74 ms per stage pass at width 2 (standalone latency) and 48 x 75.1 = 3.6 ms at width 4.
The expected saving at width 2 is about 4.5 - 1.7 to 5.9 - 1.7 = 2.8 to 4.2 ms per stage pass.
It is an estimate across the two measurement kinds: a standalone latency stands in for the in-decode cost of the native sum, which only a ROCm backend running the model can measure.
The step 0 record puts the device work of a stage pass at 6 to 8 ms.
The budget rule for this model is per stage pass, not per token: advance when 48 sums at the qualified latency stay well below the device work of the pass, and the end-to-end decode on this model improves against the post-fix Vulkan control.
The per-sum figure follows from the stage-pass saving divided by 48; it is recomputed from a fresh no-sum control on the production model before the gate, not taken from the Qwen3-32B rows.
The model comparison adds Qwen3.8-Flash-Next UD-Q4_K_XL at 2x2 and Qwen3.5-9B Q4_K_M at width 4 as end-to-end cells beside the Qwen3-32B rows.

These are estimates under unchanged non-collective work, not measured HIP
latencies or release gates. The no-sum binaries produce wrong logits, and their
data, layout and scheduling can affect other work. The earlier roughly 27 us width-4
estimate combines the older no-sum result with a later 50.8-51.0 tok/s reference;
it is a useful target, not a matched measured budget. The model comparison below
refreshes the controls in one environment; these original rows remain historical evidence.

| Probe | Required comparison |
| --- | --- |
| 500 dependent small kernels | Separate CPU enqueue time and device elapsed time; HIP eager and replay against a fresh Vulkan control. The historical 4.1 us dependent dispatch is context, not host launch time. Include concurrent member launch and full token-like chains. |
| Q8_0 decode matrix | Same 4096-wide matrix, output rows, activations, dtype and residency as Vulkan; report bandwidth, arithmetic witness and end-to-end time. A cache-resident microkernel is not model decode. |
| Collective | Widths 2, 3 and 4, including the 20 KiB row and a size sweep; ordered F32 oracle, custom AR, conservative HIP and RCCL candidates, with skew and graph replay. Width 3 uses a legal synthetic shape where a real model cannot split. |
| Prompt attention | Isolate QK and PV instruction throughput, then the complete attention op with the same heads, history, rows, softmax and accumulation policy. Historical 269/1050 ms values are the model's attention totals at 2048/4096 tokens; do not compare a standalone dot to those totals. |

Freeze thresholds and workload inputs before running. Advance the HIP design
when the token-like chain shows the qualified sum fits the refreshed width-4
budget and additional launch/compute work does not consume the saving. Report
width-2 and prompt findings independently. A failed eager-launch screen first
tests HIP graphs and launch coordination. If the combined result still cannot
meet its purpose, report that result and the measured alternatives before
expanding scope; a failed prototype does not justify a production backend stub.

HRX and direct HSA/KFD remain research alternatives, not automatic next steps.
The [HRX project](https://github.com/ROCm/hrx-system) identifies itself as early
access outside the official ROCm stack; its README does not qualify gfx906.
Its existence does not measure llmx launch overhead. Changing runtime or writing
packets below HIP needs a separate concrete proposal, dependencies and hardware
qualification. The closed kernel/driver-patch route stays closed.

The [2026-10-09 control matrix](benchmarks/rocm-controls-20261009/README.md)
now includes fresh direct mx calls and conservative HIP/RCCL transfers at
widths two, three and four. All bounded outputs pass; background CPU activity,
larger-vector losses and graph/eager differences remain in the record. The
[refreshed model budget](benchmarks/rocm-model-budget-20261010/README.md)
now measures current Vulkan main, its private one-row no-sum diagnostic and
shipped mx at widths two/four with F16 and int8 kept separate. All 20 processes
complete, with output/path witnesses and every activity flag retained. The
diagnostic's decode outputs are wrong by construction; its derived budget is
an estimate. The [Q8 compute probe](benchmarks/rocm-q8-compute-20261010/README.md)
now records both the initial HIP loss and a measured load-path improvement,
with all 64 matrix processes retained. The candidate remains slower than
Vulkan; profiling overhead and the ordinary-fixture limit stay explicit.
The follow-up isolates preparation at about 1.8 us and reduces F16 latency
with wave-uniform two-row ownership, while retaining int8 regressions and
the slower one-row and spilling occupancy controls. F16 remains 8-13 percent
slower than Vulkan in those cells. The [full attention probe](benchmarks/rocm-attention-20261010/README.md)
now passes its ordinary-finite oracle and whole-output controls. Phase timing
selects wider KV staging, which reduces HIP latency by 18-25 percent without
changing output bits. It beats Vulkan on the 512-row fresh prompt, but retains
20-23 percent losses at 2048/4096 rows. The first matched shipped-mx follow-up
records prior HIP/mx latency ratios of 0.98, 1.51, 1.83 and 1.94 for 512/0,
2048/0, 4096/0 and 512/2048 rows/history, respectively, in both arm orders.
The reference's GQA reuse, dispatch and narrower arithmetic are witnessed;
its errors against llmx's unchanged bounds remain beside its speed. The
reuse/tiling screen now selects eight rows across eight query heads with 64
KV positions staged, keeping 16-token softmax steps. It passes 88 complete
output comparisons bit for bit and the full four-shape timing matrix, with
the losing controls retained. Its HIP/mx ratios are now about 0.83, 1.39,
1.72-1.73 and 1.84-1.85 in that same shape order. The large-prompt/history gaps
remain. The selected-path phase profile now puts QK/PV at about 75-76 percent of
sampled workgroup cycles, with 3.45-4.26 percent instrumentation overhead.
These are not hardware stall counters. The bounded product-loop controls now
show neutral wider PV reads and slower forced QK ordering; relaxing the
compiler dependency does not beat the selected executable. All losing arms,
background activity and reference cells remain in the attention record.
The [dependent compute/collective screen](benchmarks/rocm-combined-20261010/README.md)
now passes on two/four cards with changing Q8 products, F16/int8 and local
controls. Its one/four-product square-matrix bracket fits the earlier estimated
budget in both orders; all 64 timing processes pass, with no declared activity
flags and all unknown observations retained. Next verify actual model projection
shapes and preparation costs. The structured fixture and historical no-sum
diagnostic do not prove full-model admission or waive its remaining gates.

## Delivery checkpoints

Each row is a feature branch with a concrete exit. Land no empty backend stub.
Unimplemented operations in the bounded first backend refuse by capability.
The current [AGENTS](../AGENTS.md) gates apply at each landing; mx comparisons
are phase-final gates, with short diagnostic screens during development.

| Step | Deliverable | Exit evidence |
| --- | --- | --- |
| 0. Contract and baseline | Freeze supported first models, matrix, runtime/compiler, source hashes, device mapping and profile observations; resolve relevant open review fixes at existing owners | Exact mx path/precision witnesses; current-main control; no unresolved unsafe lifetime dependency |
| 1. Hardware proof | Isolated HIP peer-visibility/collective and launch/graph probe, widths 2, 3, 4; RCCL F32 sum and byte-transfer comparison; initial wave32/gfx1151 compile probe | Ordered-sum oracle, visibility/liveness tests, latency distributions and rank skew; explicit verdict on fine-grain prerequisite and RCCL path eligibility |
| 2. Backend foundation | Optional build/runtime loading, buffers, tickets, copies, allocation accounting and errors; basic ops and dense F32 reference execution | Native failure/lifetime tests; loader modes; tiny HF model; CPU/Vulkan unchanged |
| 3. First useful model | Qwen3 Q8_0 prompt/decode, paged attention, caches, requested dtypes and follow-up/server path | Independent HF short/depth checks, batch/row identity, one-card matched perf screen; qualify only implemented paths |
| 4. Tensor execution | F32 fallback, qualified custom collective and RCCL paths if adopted; two/three/four members, stages of groups; bounded decode graph replay | Group correctness, graph/eager identity, skew/failure tests and first dense mx matrix with all gaps shown |
| 5. Complete operations | Remaining active quant registry, grouped/routed calls, hybrid recurrence/state, embedding/head, embedded draft and rollback | Per-family numerical witnesses and HF budgets; mixed batches, draft on/off, split/restore/server tests |
| 6. Performance closure | Tune measured hot kernels, packing, attention, collectives and graph overhead at default clocks | Full same-machine mx matrix, existing-path tradeoff assessment, archived profiles and no hidden missing cells |
| 7. Future hardware | Strix Halo bring-up when available; later CDNA/RDNA devices in independent branches | Per-device correctness/perf matrix, UMA pressure tests and measured profile; otherwise explicitly untested |

Steps 2-5 may interleave by complete feature: after the buffer/execution contract
is fixed, one owner can build runtime/collectives, a second kernels/attention and
a third tests/profiles. Shared interface/dispatch edits have one integrator.
Independent correctness runs can share host/GPU resources when coordinated;
performance arms must avoid competing work on the assigned resources and monitor
unrelated activity. No developer reruns another developer's retained cells merely
to occupy waiting time. Remove answered experiment knobs and unreachable kernels.

For each kernel candidate: focused correctness and dispatch witness, short
matched performance screen, bottleneck diagnosis if it loses, then expensive
HF/depth qualification for candidates worth integrating. This short screen does
not replace the complete correctness or final performance matrix.

### Flash-Next on ROCm, plan of 2026-11-04

A developer's plan, approved by the reviewer on 2026-11-04 with seven changes, brings Qwen3.8-Flash-Next UD-Q4_K_XL to the ROCm backend through step 5's operations for that model, then step 6 for it.
All of it lives in `src/backends/rocm/`: kernels in `kernels/`, capability and dispatch in `rocm_backend.cpp`, with no model, loader or scheduler change.
`kernels/quant.h` is the one place a block layout is read on ROCm, its block sizes and bytes taken from `src/quant/types.hpp`, and each type has one row in the backend's descriptor table naming its kernels for every caller.
Each step runs only its build, one focused test and short microbenchmarks at Flash-Next's shapes beside the Vulkan figures; the landing gates run once a landing is final.

| Step | Work | Focused check |
| --- | --- | --- |
| 0 | A ROCm layer split of Qwen3-8B Q8_0 over two and four devices against one; the 2x2 memory fit | `llmx-split-check` bit for bit; free memory per card against the Vulkan fit |
| 1 | Weight types: Q4_K, Q5_K, Q6_K, then Q5_0, Q5_1, then BF16 and IQ4_NL (twins and prompt tile) | `llmx-backend-rocm-test types`: CPU rows bit for bit, products in each class, dispatch witness at the shapes of 2560->640, 640->2560, 2560->320, 2560->512 and 6144->2560 whose input a type's blocks fill (640 only for the 32-value types) |
| 2 | The qwen35 layer ops, `norm_rope_partial` over several streams | qwen35-ops cases against the CPU |
| 3 | Routed experts: route, `matmul_experts(_add)`, the fused step | each token's entry its expert alone, bit for bit |
| 4 | The six Flash-Next stream and conv ops (`group_rms_norm`, `silu_scaled`, `mix_streams`, `inject_streams`, `signed_sqrt_gate`, `dilated_conv_silu_add`) and the KV auxiliary planes (`kv_alloc`'s widths and pools, `kv_write`'s auxiliary rows) | `stream-ops`, `dilated-conv` and `kv-auxiliary` with `--device rocm:0`, then `llmx-qwen4exp-graph-test --device rocm:0` |
| 5 | Indexer and sparse attention, with `pool_kv`, which shares `select_kv`'s pooling body and is reached only beside it; sparse attention a flag on the per-row and chunk attention bodies, the per-row body built for heads 128 and 256 wide, since Flash-Next's main heads are 256 wide | `kv-selection`, `sparse-attention` and `llmx-qwen4exp-model-test` on ROCm |
| 6 | Drafter ops and the dense MTP block's attention, where Flash-Next calls `Backend::attention` with step 5's 256-wide build, a block whose compression ratio is 0 | `llmx-qwen4exp-mtp-test`, drafts on and off identical |
| 7 | Layer split over four devices, then two groups of two | short generate and bench per placement |
| 8 | Performance closure, profile first, a branch a lever | each persistent form the bits of the op it replaces |

Landing A is steps 1 to 3, landing B steps 4 to 7; STATUS names their hand checks, since no hosted runner has a ROCm device.
The kernels compile without contraction (`-ffp-contract=off`, one flag list for every kernel module), and a fused multiply-add is written as `fmaf`, so the bits of a body never rest on how the compiler fused one of its builds.
The fused designs shared with the Vulkan backend (the HC chain, the Q8_0 prompt tile, the routed GLU tile) keep the Vulkan op boundary, tile and sum order, and each ROCm branch names the commit it mirrors.
Risks: the size (re-estimated after step 1), the card queue, persistent kernels' residency and bit order.
The 2x2 memory fit and the layer split are settled by step 0, whose figures STATUS records.

## Final gate matrix and reporting

Freeze the actual model hashes and reference commands before runs. Cover dense
Qwen3 (0.6B, 8B, 32B), supported hybrid dense and MoE models, Q8_0/K-quants/MXFP4,
and the other active storage families through their fixtures. Use the existing
precision policy; no new tolerances in the backend. The model/quant list is
updated explicitly at the start if main has gained support since this plan.

| Dimension | Required cells |
| --- | --- |
| Hardware/topology | One MI50; tensor widths 2, 3, 4; staged groups and 8 cards under the existing topology rules; later Strix Halo separately |
| Precision | Default F16 and explicit F32/BF16/int8 correctness/fallback; matched-int8 speed arm against mx plus default beside it; record cache, accumulation and collective precision |
| Single user | Prefill 512/2048/4096/16384 and decode 128 at declared history depths; fresh, follow-up and restored histories |
| Serving | 1/4/16/32/64 users, short/long/mixed/skewed arrivals, cancellations and drafting off/on where supported |
| Metrics | Prefill and decode tok/s, output tok/s, TTFT, inter-token p50/p99, CPU time/token, memory peak and load throughput |
| Correctness | Native ops/range/lifetime; independent file-exact HF logits/NLL/rankings/depth; cache/state operations; same-backend batch invariance; intended group-order tolerance rather than invented cross-width bit equality |

Do not claim that tensor groups must equal a single device bit for bit: splitting
a reduction can change its arithmetic, especially routed choices. Preserve the
existing tensor gate and HF checks, and require identical member results within
a collective and identical results for equivalent batch/row classes. Existing
int8 quality exceptions remain named costs, not newly passing F16 cells.

For every rate report: model/hash, topology, precision/path, llmx before/after,
mx target, ratios, repeated-run spread and activity flags. For latency, lower is
better. Show per-cell passes/open cells, never only an average. The user's goal
is to beat mx at each required topology/workload; an uncertain difference is
inconclusive, and a first-support merge allowed by current policy is not that
goal's completion. Material tradeoffs are presented under AGENTS rather than
discarding a large gain for one noisy small loss.

Use matched release builds, hashes and versions; record code-object targets,
runtime, driver, topology and clocks. Retain every planned interleaved block and
timestamped CPU/process/disk/GPU monitoring. Profile separately from timing;
summarize launch gaps, barrier wait, memory traffic, occupancy and spills as
text/CSV/JSON. Existing Vulkan timings are context, not a ROCm baseline.

Full release also needs the applicable complete suites, docs/dead-code and
architecture checks, hosted CI at the exact head, Linux HIP build coverage and
CPU/Vulkan nonregression. Hosted no-GPU jobs cannot establish device gates.
Shared changes retain the Windows Radeon VII checks; ROCm on that machine is the experimental Windows build (Windows, below). Builds for gfx942 and gfx1151 without
hardware are labeled compile-only.

## Open decisions and checkpoint reporting

Delivery order is open, for the owner.
Option A keeps the table above: foundation (step 2), then the first model (step 3), then tensor execution (step 4).
Option B builds a thin ROCm collective and stage loop first, aimed at the decode gap in the evidence above, and then widens to full operation coverage; it moves step 4's collective and replay ahead of steps 3 and 5 for that thin path only.
The coordinator recommends B.
The checkpoint table is not reordered until the owner chooses.

Step 1 resolves the fine-grain memory prerequisite and actual custom-collective
gain, including RCCL path eligibility. The user approved the optional dependency
and the early probe on 2026-10-09. A developer owns the probe; the full backend's
implementation order remains unchanged. Freeze workloads and thresholds in the
collaboration log before running. Use the existing community ROCm image and
cards whose PCI root complex is separate from production's cards, after checking
their PCI paths. Reserve a named resource window with START and END records,
bounded supervision and no device resets; install nothing on the host.
Step 2 resolves portable code-object packaging and the minimum supported
HIP API/toolchain. Step 4 resolves graph-boundary adequacy with a working trace,
not speculative interface expansion. Strix memory behavior and tuning wait for
hardware. None of these open items is implemented by this document.

Pin the community gfx906 image by digest, its runtime/compiler versions and
recoverable build sources; do not depend on a moving tag as the support policy.
First-support milestones follow AGENTS: open speed cells are recorded with
immediate recovery work, never called a passed phase-final gate or used to hide
a regression on existing paths. The completion scope remains all current
operations/types; a Q8_0-only milestone refuses missing capabilities explicitly.
Early loader, fit and lifetime checks stay in the foundation milestone. They
cannot be postponed until after model execution and tensor groups are shipped.

At each checkpoint report implemented, validated, merged, untested and open
performance cells separately, with the next bounded task and executable path.
Re-estimate effort after steps 1, 3 and 4. Earlier calendar estimates are rough
planning ranges; source research cannot promise when every mx cell will pass.
