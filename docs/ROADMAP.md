# llmx - Roadmap

> **Dev status:** `docs/STATUS.md` tracks what's done / in flight / planned per
> feature. This roadmap is the stable long-term plan; STATUS is the living
> scratchpad. When a feature ships, its STATUS block collapses to a `Done` row
> in STATUS - this file never carries dev noise.

Ordered roughly by dependency and value. Items marked **[design]** are
specified in `docs/ARCHITECTURE.md` but not yet implemented.

## 1. More quantization formats
`quant::Registry` supplies the generic CPU path through block kernels and a
registry entry. The GGUF reader sizes tensors through the separate storage
metadata, so recognizing a file layout does not require a decoder. What a new type
takes on each layer and backend is listed once, in `docs/src/quant-types.md`. Storage metadata and checked row sizing live in
`quant/types.hpp`, block kernels and the registry in
`quant/quant.hpp`; shared K-quant kernels live in `quant/k_quants.hpp`.
- Done: `Q8_0`, `Q4_0`, `Q4_1`, plus `Q4_K` and `Q6_K` read-only. Real files
  are MIXED: Qwen3-0.6B-Q4_0 is 193 Q4_0 / 113 F32 / 3 Q4_1 / 1 Q6_K, and
  Qwen3-8B-Q4_K_M is 217 Q4_K / 37 Q6_K / 145 F32. A type on its own loads
  nothing; the set is what matters.
- K-quant kernels live in `quant/k_quants.hpp`, split out when `Q4_K` brought
  the shared 6-bit sub-scale decoder (`get_scale_min_k4`) that `Q5_K` reuses.
- `Q5_K` done (read-only). Qwen3-0.6B-Q5_K_M is 168 Q5_K / 29 Q6_K / 113 F32,
  so dense Qwen3 `Q4_K_M` and `Q5_K_M` mixtures can be read. Other mixtures
  may require additional type qualification; the hosted Qwen3-0.6B Q2_K file
  also contains Q3_K tensors. Q2_K/Q3_K qualification for that mixed file
  is complete; other mixtures still require qualification of their full type
  set (see STATUS for the published release evidence).
- A fused Q4_K row dot landed for decode: no dequantized value is materialised,
  because d*q - m factorises the dot into d*sum(q*x) - m*sum(x). 2.16 -> ~2.6
  tok/s. Fused Q5_K and Q6_K decode dots followed the same way; prefill is a
  different question since the batched path already reuses the dequantized row.
- `MXFP4` is read-only on the CPU and on Vulkan devices with its required float preservation and double arithmetic.
- `IQ4_NL` support is published for CPU and Vulkan through the existing decoder and matrix owners, with raw-format/native, tiny and 0.6B file-exact HF checks. Its released-file and 16K checks are recorded in STATUS. Original-weight quality approval and hosted download-gate inclusion remain pending; measured speed deficits remain open, with Vulkan recovery in the first quant stage and ROCm tuning in the second. Vulkan uses block-int16 signed-lookup rows on lookup-dot profiles and integer tiles where preferred, with wider float products as fallback. `IQ4_XS` read-only CPU and Vulkan support has completed local integration and qualification, including the approved exact-fixture split-F32 allowance; it is published read-only. The separate F16 packed-dot work does not implement it.
- `Q5_0`, `Q5_1`, `Q2_K` and `Q3_K` support is published read-only on CPU and Vulkan. Q2_K/Q3_K packed-prefill, specialized decode, numerical policy, released-file, depth, split, performance and landing qualification is complete; evidence is recorded in STATUS. The earlier September deferral is historical.
- `IQ2_XXS`, `IQ2_XS` and `IQ2_S` read-only CPU/Vulkan inference are supported. Independent format/operator, tiny and released-file HF, raw/chat 16K, split, integration, timing and hosted qualification are recorded in [STATUS](STATUS.md). The measured prefill/decode tradeoffs remain explicit; no blanket mx-floor claim is made. IQ1_S/IQ1_M are also supported read-only on CPU and Vulkan, with qualification recorded in STATUS. Preset names are not tensor storage types.
- `IQ3_XXS` and `IQ3_S` read-only CPU/Vulkan inference is supported. The recorded scope and evidence are in [STATUS](STATUS.md). Comparison and tuning against mx ROCm remain in the second quant stage.
- `F16` and `BF16` read-only weight support is published on CPU and Vulkan; the current storage, twin and released-file evidence is recorded in STATUS. Activation dtype support is separate from these weight formats.
  Every type multiplies the per-backend kernel work (see #4b); what a type takes is in [ADDING-A-QUANT](ADDING-A-QUANT.md).
  The 16-bit weight kernels widen to F32 exactly on the CPU and Vulkan, since gfx906 has no BF16 arithmetic. The products retain the corresponding F32-weight path's arithmetic and device float controls.
- Read-only `TQ1_0`/`TQ2_0` CPU/Vulkan support is qualified, with the approved scoped Vulkan chat baseline exception recorded in PRECISION. Read-only `NVFP4` CPU/Vulkan qualification is complete, including companion scales and the retained Vulkan comparison. Q1_0 and Q2_0 CPU/Vulkan support and current-main qualification are complete; [STATUS](STATUS.md) records their evidence and performance tradeoffs. Native FP4 hardware optimization is separate work. Share codebook and product logic where the formats justify it, while keeping distinct packed layouts explicit. Inventory and qualify every tensor type in each selected released file before claiming support for that file.
- `F8_E4M3` (FP8 checkpoints, E4M3 codes under an F32 scale grid): read on the CPU from `quant_method` fp8 and compressed-tensors `float-quantized` directories and from GGUF files with a scale a tensor or an expert, and run on the CPU and Vulkan; ROCm and CUDA follow, each held to the reference's Q8_0 conversion of the same checkpoint, whose prompts run 8-bit activation dots where llmx runs binary16 inputs, so the prompt gap is recorded as an open gate rather than a fail. A lossy Q8_0 requantization would be an opt-in of its own, never the default.
- K-quants are what most GGUF on the Hub actually uses; see #9b
- Storage metadata is owned by `quant/types.hpp`: 36 active GGML layouts, with unknown and removed IDs refused. `TensorInfo::data_size()` uses its checked `row_bytes`; the decoder registry reads the same metadata. `gguf-validation` holds the Vulkan shaders' `q.glsl` declarations to it.
  This resolves the proposed `core/storage.hpp` owner in the existing quant layer. It did not implement new decoders, backend dispatch tables or the quantization plan's kernel-class work; the ROCm and CUDA backends have since chosen their kernels from tables, the kernel plan (`docs/src/backends-gpu.md`, Kernel selection).
- `tests/roundtrip.py` decodes Q8_0 and Q4_0 from the blocks `quantize` writes, and Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4, Q8_0 and Q4_0 from raw blocks that reach every scale, min, high bit and nibble, Q8_0's and Q4_0's under negative scales, each against a decoder written from the format description.
  Each new type needs independent raw-storage checks, since the planned types stay read-only, with no quantizer. The native `half-weights` test covers every finite F16/BF16 encoding, and its Python component checks exact model outputs against the same weights stored as F32.

## 2. More model architectures
The `infer::Model` layer covers Qwen3 and its mixture-of-experts form today, and the dense Qwen 3.5, 3.6 and 3.8 on the CPU and on a Vulkan device.
Generalize to an architecture registry keyed by `general.architecture` (done: `model/arch/registry.hpp` picks the module that runs a file):
- Done: `qwen3moe` (Qwen3-30B-A3B), routed layers on the CPU and Vulkan
  backends with experts optionally on the CPU beside a device; the gate is a
  tiny random-weight model through HF `Qwen3MoeForCausalLM` (`docs/STATUS-2026-09.md`)
- In progress: Qwen 3.5, 3.6 and 3.8, which are `qwen35` and its mixture-of-experts form `qwen35moe`, designed in `docs/QWEN35.md` and planned in `docs/STATUS-2026-09.md`; `qwen35` and `qwen35moe` run on the CPU and on a Vulkan device against HF and are served with prefix reuse through state checkpoints. MTP drafting is implemented through `docs/SPECULATIVE.md`; a chunked formulation of the recurrent prompt computation remains planned.
  Three layers in four are gated delta-net linear attention, with a fixed-size recurrent state per sequence, and every fourth layer is gated full attention at head width 256 with partial rotary.
  The MoE form adds a shared expert with its own gate, and some files carry a multi-token-prediction block, which becomes one proposer of a single speculative decoding system for every kind of drafter.
  Every drafter of that system is measured on one set of three prompts, hard, medium and easy, under one rule: drafting does not lower prefill, and a prefill change does not lower drafting decode ([SPECULATIVE](SPECULATIVE.md), section 10).
  A recurrent state exists only at the end of what it has read, so reuse and pause work from checkpoints of it, and every reused state is one the CLI would have computed the same way.
  The gate is HF: tiny random-weight fixtures, the small released models, and HF's own layers run one at a time for the larger ones.
- Hy4 (Tencent Hy4-flash) and GLM-5.3
- DeepSeek V4-class: hybrid compressed sparse attention, mixture of experts, lookup-table memory, residual mixing.
  What each needs from the execution model, and the assumptions the model layer must not make so they stay additive, is in `docs/EXECUTION.md`, "Beyond dense Qwen".
  Their released sizes exceed the hardware here; the gate is a tiny random-weight model of the real architecture built by DeepSeek's own inference code, and a layered reference on the real file's weights (the owner's gate revision of 2026-09-26).
  Planned in [DEEPSEEK4](DEEPSEEK4.md): DeepSeek-V4.1-Flash-1017 (`deepseek41`); DeepSeek-V4-Flash was dropped on 2026-11-24.
  Qwen3.8-Flash-Next (`qwen4exp`), with gated residual streams, sparse attention with a compressed indexer and host-backed hashed n-gram embeddings, runs with its MTP drafter ([QWEN38-FLASH](QWEN38-FLASH.md)); its decode speed on split placements is the open follow-up.
- In progress: Inkling-2-Mini (`inkling2_loop`), mixture of experts whose middle twelve layers run three times per token, with attention residuals, short convolutions and learned relative positions, designed in [INKLING2](INKLING2.md); text first, then its DSpark drafter, then vision.
- Planned: SenseNova-Loop-9B (`sensenova_loop`), the Qwen3.5-9B backbone with its middle 24 layers run twice and two hyper-connection streams over them, designed in [SENSENOVA](SENSENOVA.md).
- In progress: MiniMax-M3.1-Flash (`minimax-m3`), mixture of experts with NVFP4 experts and block-sparse attention selected by an indexer on every layer, designed in [MINIMAX](MINIMAX.md) and planned in `docs/STATUS.md`.
- Planned: MiniMax-M4, MSA2 block-sparse attention with one K = V vector, pooled index keys and lookahead residual planes over 384 FP4-trained experts, designed in [MINIMAX4](MINIMAX4.md) from its report until its weights and reference code are published.
- In progress: Mistral 5 Nano (`nemochonk`), gated DeltaProduct linear attention and sparse MQA with an indexer over three residual streams, a latent mixture of MXFP4 experts read before each mixer, MTP and a Pixtral vision tower, designed in [NEMOCHONK](NEMOCHONK.md); its reference is written from the publisher's math, since HF has no implementation.
- Each architecture is a module under `model/arch/` on the shared runtime, selected by the registry from `general.architecture`; qwen35 is a module beside qwen3, as `docs/ADDING-AN-ARCHITECTURE.md` describes.

## 3. More formats
The model is built from `infer::ModelWeights`, whose views a second format's
reader produces as `infer::gguf_weights` does for GGUF, with its `model_type`
looked up in the architecture registry, and the loader reads
the weights it streams from `format::FileSpan`s, which
`gguf::GGUFModel::span` gives for GGUF. A second format is such a reader plus
one branch in `infer::load_model`; the CLI, the tokenizer and the chat format still consume
`gguf::GGUFModel` directly.
- safetensors, raw `.bin`+`.json`
- Choose the reader by the file's header when a second format exists
- safetensors is HF-native and unlocks most of the Hub; see #9b

## 4. Backends
GPU backends are the only compile-time concern (heavy SDKs), each gated by an
`LLMX_HAS_BACKEND_*` option in `config.hpp` that arrives with its implementation.
Vulkan and ROCm (Linux) are implemented and are the only such options today. The vendor
targets are ROCm, CUDA, SYCL (Intel) and Vulkan. This splits into two phases - the device
execution model has to land before any vendor backend is worth writing.

### 4a. Device execution model (prerequisite, backend-agnostic) [done]
Designed in `docs/DEVICE-EXECUTION.md` and complete: all six migration steps
are merged and gated. `Backend` took raw host pointers and returned scalars
synchronously, so a device backend would have re-uploaded weights and
round-tripped activations on every call. Now:
- **Device buffers**: `Buffer` handles on `Backend` with `alloc`, `adopt`,
  `read` and `copy`. Weights are adopted once when tensors are resolved and
  the model passes handles, never pointers. `adopt` does not copy on the
  host; the caller guarantees the source outlives the handle.
- **Resident activations**: an arena per device in an execution context;
  every elementwise stage, the embedding gather and the RMS norms are
  backend ops over it. A context reserved for passes shares these arenas
  in each device's submission order.
- **Attention in the backend**: causal GQA goes through `Backend::attention`
  over a `KVView`; the backend owns the physical KV blocks as buffers, their
  size and layout, and the model layer computes no offset into them
  (`docs/KV-CACHE.md`).
- **Async**: ops enqueue on one implicit stream per backend and submit with
  tickets. Crossings and logits consumption wait for the work they need;
  `sync()` drains error and teardown paths, and `read` is synchronous.
- **Type-generic matmul**: dispatch through `Backend::matmul` and
  `quant::Registry`; F32 matrices use direct rows.
- **Batched prefill**: `Model::prefill` batches tokens with `--ubatch`.

The CPU backend stayed correct and fast through the refactor and is the A/B
reference for every GPU claim (see #8). What #5 and #7 need from the
interface is designed in `docs/EXECUTION.md` and landed before the first
vendor backend, so each signature is implemented on a device once.

### 4b. Vendor backends
Four vendor targets. Each is opt-in at build time because its SDK is heavy, and
each is gated by its own `LLMX_HAS_BACKEND_*` in `config.hpp`.

What they share is not kernels, which are written per API, but the numbers that shape a launch: how wide a subgroup is, how many compute units there are, whether the integer dot is there, and the measured choices those do not imply, such as how many lanes a row takes at most or from how many rows a tiled kernel beats a per-row one.
Those live in `backends/device_profile.hpp` above any one vendor, filled by the Vulkan backend today from Vulkan properties and by a second backend from its own device properties, so bringing up hardware is filling one struct and re-measuring rather than finding literals through a backend.
A number a kernel's layout fixes, such as how many lanes share a quantized block, stays with that kernel.
Branch on what a device reports, never on who made it.
- **ROCm (HIP)**: first-class target, matches the MI50 (gfx906) test machine, and
  **Linux only**. The Windows HIP SDK supports RDNA3, RDNA3.5 and RDNA4 only
  and states that it does not support gfx906; no Instinct card appears in its
  support table. gfx906 also entered ROCm maintenance mode in 5.7 and is
  deprecated, so even on Linux it needs a community or self-built ROCm. This
  backend is therefore developed and validated on the Linux machine, never on the
  Windows workstation. `LLMX_HAS_BACKEND_ROCM`. The proposed implementation,
  hardware profiles, Strix Halo bring-up and same-machine reference gates are
  in [ROCM](ROCM.md); its source research is pinned separately. Implemented on
  Linux and run on the MI50: the text architectures, a subset of the weight
  types, `--dtype` f16, f32 and int8, layer and tensor splits, the server and
  the embedded drafter; the remaining types, the image encoder's ops and the
  speed gates are open ([ROCM](ROCM.md), Scope on main, 2026-11-05).
  The phased RDNA 4 / R9700 (`gfx1201`) performance plan (dot4, HIP profile,
  wave32 decode fusions and HIP WMMA tiles) is in [R9700](R9700.md).
- **CUDA**: NVIDIA. `LLMX_HAS_BACKEND_CUDA`
- **SYCL**: Intel, through oneAPI/DPC++ over Level Zero. This is what llama.cpp
  calls its SYCL backend. `LLMX_HAS_BACKEND_SYCL`
- **Vulkan**: the portability backend, and the **first one written**, because
  it is the only GPU path both machines can run: the Windows workstation's
  Radeon VII and the Linux MI50 are the same gfx906 silicon and neither has
  ROCm on Windows. One set of compute shaders that runs anywhere, used as
  the fallback where no vendor backend is built or available. Lower peak
  throughput than a vendor path is expected; ROCm remains the first-class
  target on Linux. Designed in `docs/VULKAN.md` against the Radeon VII's
  reported properties, with the sub-steps and gates. `LLMX_HAS_BACKEND_VULKAN`
- Hardware availability sets what can be *claimed*, not what can be written:
  only AMD gfx906 is testable here today, so any NVIDIA or Intel result stays
  marked **untested** until that hardware exists. Do not claim a backend works
  on hardware nobody has run it on.
- Runtime device selection: `--device rocm:0`, `--device cuda:0`,
  `--device sycl:0`, `--device vulkan:0`.
- Kernels are hand-written first. Decode is a memory-bound dot product over
  quantized weights, which no vendor BLAS has a kernel for: using one means
  dequantizing to F16 and streaming two or three times the bytes, so it is
  never the answer there. Prefill is a compute-bound GEMM, where a vendor
  library on a card with matrix cores is hard to match. A vendor library
  (rocBLAS, hipBLASLt, cuBLAS, oneMKL) is therefore admissible for one
  specific kernel only when the matched comparison against mx-llama.cpp on
  the same card shows the hand-written kernel cannot reach the floor, and
  that is decided per kernel with the numbers in hand, not in advance. The
  SDK is the dependency exception `config.hpp` carves out and the library
  ships inside it; gfx906 has no matrix cores, so no such case is expected
  on the hardware here.

## 5. Multi-device split: layer, tensor and staged tensor splits [implemented]
Split a single model across several devices on one machine, designed in `docs/MULTI-DEVICE.md` for many users first: layer split with passes in flight, then the tensor split, the staged tensor split and replicas, on one placement of stages and groups.
- **Layer split** [implemented]: consecutive layers on different devices, bit-identical to one device, fitted to each device's free memory or set by `--layer-shares`. Pipelined stages and a pass in flight per stage in the server are phases 2 and 3 of `docs/MULTI-DEVICE.md`.
- **Tensor split** [implemented]: every layer on a tensor group of 2 to 4 devices at once, selected by `--tensor-width`; supported architectures and device constraints are listed in `docs/TENSOR-SPLIT.md`.
- **Staged tensor split** [implemented]: stages of tensor groups, using the same flag with more devices than one group holds.
- **Replicas** [design]: several copies of a model that fits one card or group, behind one scheduler.
- **Prompt and decode on separate devices** (one possibility, not chosen): some devices read prompts while others only generate, the new rows of a prompt copied to the generating devices as each layer finishes, so a prompt arriving never slows the replies being written.
  It needs at least two placements of the model, so four devices for a model that takes two; on devices without a direct link the copy goes through host memory (a 20k-token prompt of a 27B model is about 1.4 GB, a 200k-token history about 14 GB), and a long chat's follow-up needs its whole history on the prompt devices too.
  Weighed against the cheaper measures first: prompt pieces cut by time and decode attention at depth (`docs/CACHE-PLAN.md`, section 8).
- The embedding table and the output head are placed as roles with their own cost.
- Flags are named for what fits best and mean the same on every backend.

## 6. Multi-node / cluster **[design]**
- `node_id` on each Backend, message layer for cross-node tensor exchange
- Per-layer pipeline across nodes; gradient/activation shipping
- Split mode + node count chosen at launch (CLI flags), not compile time

## 7. Multi-user server [implemented]
`llmx serve` implements this section; the design, the protocol, the scheduler
loop, the gates and the order of work are in `docs/SERVER.md`.
- Shared inference events: token delivery must support live CLI chat/generation
  and server streaming. Loading progress should report completed work
  from the loader, leaving presentation to the CLI or server. The CLI callbacks
  and progress display are implemented; validation and release scope are
  tracked in STATUS. The server's transport is `server/http.hpp`.

- HTTP/1.1 server front-end with SSE streaming, sharing read-only model weights, with independent
  sequence state and mutable KV histories (see ARCHITECTURE.md, KV state and
  concurrent execution). Prefix reuse shares immutable KV only, with explicit
  lifetime tracking; it must not share a user's mutable history.
- Continuous batching, generation queues, `/v1/generate` streaming. The model
  layer's side of this, `Model` / `Sequence` / `ExecContext` / `BatchEntry` and
  the batched attention views, is designed in `docs/EXECUTION.md` and landed
  before the server so the CLI and the server run the same forward pass.
- Separate execution scratch ownership and safe backend scheduling; internal
  worker parallelism does not make the current `Model` concurrently callable.
  A `Backend` is driven by one thread at a time; the scheduler is the single
  submitter per device.
- `server/` holds `http.hpp`, `scheduler.hpp`, its policy core `policy.hpp`,
  `api.hpp`, including the OpenAI-compatible routes. WebSockets are not implemented.

## 8. Correctness & perf gates
Two standards, both EXTERNAL. Neither may be replaced by a self-consistency
check: llmx passed a fully green suite while eight correctness bugs were live,
because every test compared llmx against itself. The subsequent bug tally
and implemented HF coverage are recorded in STATUS.
- **Correctness is the HF reference.** Golden fixtures are generated once with
  HF tooling (`tools/gen_baseline.py`) and committed; `tests/baseline.py`
  compares llmx against them with no torch at test time. A round-trip that a
  consistently wrong encoder also passes is not a correctness test.
- **Performance floor is mx-llama.cpp.** llmx must be at least as fast as the
  gfx906 fork on the same model, quant, prompt and hardware, measured as pp and
  tg tok/s. A ground-up runtime slower than the thing it replaces has no claim
  to being a runtime. Report both arms; never a single number.
- **Quant development order:** finish each missing quant against mx Vulkan,
  meeting correctness and the Vulkan performance target before moving to the
  next. Once all quants are supported, tune against mx ROCm too while retaining
  Vulkan performance. This applies to every quant, including existing support;
  record missing comparisons and deficits explicitly. ROCm deficits do not block
  first-stage quant landings. Focused development checks precede the applicable
  final gates; this sequence does not require a full matrix after every edit.
- Assess the complete performance tradeoff: a large phase/model gain can
  justify a minor regression elsewhere. Report both sides and retain failed
  screens; an isolated cutoff is not an automatic adoption decision. HF
  correctness and explicit matched mx-llama.cpp comparisons remain required.
- Record background process CPU use and system CPU/disk/GPU activity before
  and throughout timing, with identical low-overhead monitoring for each arm.
  An idle machine is not required. Declare activity flags in advance, retain
  all planned matched blocks and report potentially affected runs alongside
  the complete comparison. Use interleaved repetitions to assess noise and
  activity imbalance, without automatically stopping or replacing busy runs.
  Never remove only slow samples. Missing telemetry is a stated limitation,
  not proof of idleness; small differences may remain unresolved.
- **Precision policy.** Activation precision follows the model and the device, as vLLM resolves its dtype, instead of a choice per weight type.
  - `auto` takes a non-F32 model declaration where every device supports that policy natively; otherwise it takes a common preferred policy, or F32 when there is no common 16-bit policy. A declared F32 model also takes the preferred policy under auto. A GGUF, which records no source dtype, takes its architecture's documented default (BF16 for the Qwen families). The supported AVX2 CPU, MI50 and Radeon VII paths resolve to F16.
  - A dtype flag (`auto`, `f16`, `bf16`, `f32`, `int8`) overrides it. A valid value is never refused: a device without it natively takes a fast exact emulation, else a wider fallback, with a warning. F16 and BF16 never stand in for each other and fall back to F32. Opt-in `int8` falls back to F16 where available, else F32; its separate error budget and implemented paths are described in `docs/PRECISION.md`.
  - Weights are read exactly and ordinary sums are F32; existing wider range repair remains. The F32 intermediates llmx keeps today (norms, softmax, rope, recurrent state, residual) stay until a narrower change is measured and passes the gates.
  - A kernel may implement a dtype in another form, such as block-scaled 16-bit integers for F16, only when it passes that dtype's calibrated budget and exact range checks, with a witness that it ran.
  - One owner resolves the policy once for a run. The requested, effective and native, emulated or fallback precision of each device is shown once, on the CLI and in `/v1/health`.
  - The tests take their tolerances from one owner keyed by the precision that ran (AGENTS.md, Merge gates).
- Path-controlled perplexity on real text as the lossless gate (see
  `correctness-gate` skill)
- A long-context check of KV cache and RoPE correctness at depth
  (`tools/long_context_check.py`): the greedy reply to a 16k-token request
  sent through the chat template repeats on the same device from two fresh
  servers, and each generated token is within a margin of the CPU's top
  choice over the same tokens. A hash across backends is not the gate,
  since a near-tie can part them.
- Every GPU kernel claim gated by a CPU-vs-GPU A/B on identical inputs; the CPU
  backend is the reference implementation (see #4a)
- Micro-benchmarks per backend/quant, stored for regression comparison

## 9. Hugging Face integration
The Hub is where the models are, so "runs what the Hub hosts" is the practical
bar. Two halves with different dependencies: the download + format-coverage half
is gated on nothing and can start immediately; only the kernel half is gated (on
#4a). The position in this list is by dependency, not by priority.

### 9a. `llmx pull` - model download [implemented]
- Hub REST: `GET /api/models/{repo}` for the file list and metadata,
  `GET /{repo}/resolve/{rev}/{file}` for bytes
- Pin a commit SHA rather than `main`, so a pull is reproducible
- `HF_TOKEN` via `Authorization: Bearer` for gated repos
- A local cache with a documented layout; `llmx pull <repo>:<quant>` resolves a
  quant variant to a concrete file
- **Sharded GGUF**: the Hub splits large models into `-0000N-of-0000M.gguf`.
  Download a complete set and load it through the normal GGUF entry point.
- Multiple concurrent byte-range streams for large files, bounded by a CLI
  `--parallel` setting, with final size/hash verification before cache publication.
- **TLS is the dependency problem.** There is no HTTPS in the C++ stdlib, and
  this is the second carve-out from "dependency-free" after GPU SDKs. Shelling
  out to `curl` (present on Win10+, Linux and macOS) adds zero link-time deps
  and is the selected implementation. Require curl 8.4+ for bounded downloads
  and credential-safe redirects; a missing/old curl gives an actionable error.
  There is no runtime Python fallback. Do not link OpenSSL or implement TLS.

### 9b. Reading what the Hub actually hosts
`docs/ASSETS.md` records local model coverage. Quant support alone does not
make a model usable: its architecture and tokenizer must also be implemented.
- **K-quants** (`Q4_K_M` and friends): the dominant GGUF quant on the Hub - #1
- **safetensors**: HF-native: u64 header length + JSON header + raw tensor
  bytes. Reuse `core/json.hpp`, which now validates syntax and Unicode with
  bounded depth and finite-double number storage. The loader still needs
  schema, integer-range, tensor-extent and dtype checks before exposing data.
  No new dependency; see #3.
- **BF16 / F16 tensors**: most HF safetensors are BF16.
  `core/fp16.hpp` and `core/bf16.hpp` own conversion to and from F32. Their weight layouts have read-only decoder registry entries and CPU and Vulkan products that widen exactly to F32; GGUF weight support is published, while a native safetensors reader remains separate work.
  The native safetensors path will reuse those decoders and kernels; adding GGUF weight support does not implement a safetensors reader.
- **`tokenizer.json`**: the HF tokenizer format. `bpe::Tokenizer` reads only
  GGUF-embedded `tokenizer.ggml.*`, so safetensors repos have no tokenizer path
- **`config.json`**: architecture config. `infer::qwen3::read_config` reads only
  `qwen3.*` and `qwen3moe.*` GGUF metadata keys

### 9c. Hub kernels (additional, not a primary target) **[design]**
Gated on #4a: a kernel registry with no device execution model behind it is
scaffolding with nothing to plug into.

`kernels-community` artifacts are **not** consumable by llmx. Hub kernels are
PyTorch extensions, not portable shared libraries: they include `<torch/all.h>`
and `<torch/library.h>`, register ops through `TORCH_LIBRARY_EXPAND` into
`torch.ops`, are loaded by the `kernels` Python package, and are built per
(torch version x CUDA version x C++ ABI x Python version). Consuming them would
mean libtorch plus a Python runtime. Their *source* is ordinary HIP/CUDA and can
be read and ported by hand - that is the only supported use of them here.

What would work instead, if this is ever picked up:
- llmx defines its own kernel repo layout on the Hub and ships kernel *source*
- `hiprtc` / `nvrtc` compile at first use - both already ship in the SDK that a
  GPU backend needs, so this adds no new dependency
- Cache the result content-addressed by (source hash, GPU arch, driver version)
- Vulkan skips runtime compilation entirely by shipping precompiled `.spv`
- Payoff: no build step for users, and kernels updatable without shipping a new
  llmx binary

## 10. Image and audio input **[image paths implemented; qualification continues, audio planned]**
The Qwen image path reads a separate GGUF `mmproj`, decodes PNG and JPEG, and runs the vision encoder through CPU or Vulkan ops. The CLI places encoder rows in prompts with `--mmproj` and `--image`; the compatible chat routes accept image content parts when the server has a projector. History and cache identity carry media runs beside token ids and row classes, so a changed image invalidates reuse from its first row.

[VISION](VISION.md) records the design approved on 2026-10-25, its implementation owners and the model-specific correctness and speed gates. Implemented plumbing does not establish every released model's qualification or complete the phase's performance gate; the current work is recorded in STATUS.
- **The vision encoder** lives under `model/arch/`, with backend ops on the CPU and Vulkan and the reference checks required by `docs/ADDING-AN-ARCHITECTURE.md`.
- **Image decoding** lives under `image/`. Additional formats follow a concrete use.
- **Prompt and cache integration** share the media-run identity used by prompt positions, prefix reuse, checkpoints and the disk tier.
- **The chat routes** accept PNG and JPEG data URLs. They do not fetch remote image URLs; the exact limits and supported commands are in [CLI](CLI.md).
- **Audio input and output remain planned**, with an audio encoder using the encoder contract, an in-tree decoder, and the omni models' output side after that.

## 11. Chat and workspace companion [implemented; follow-ups]
The standard-library companion is the lightweight self-hosted interface
for chat, runtime monitoring, request inspection and managed workspace tasks.
It complements other chat clients. Operator-managed accounts have private
Chat data and basic permissions. The inference server continues to own its
own authentication and scheduling.
Non-loopback deployment requires an HTTPS public origin. Login bodies,
per-client failure records and handler connections have bounded admission in
the companion's existing transport owner; its usage page describes the limits.
The Python dead-code check now includes the nested companion and dashboard
modules, with directory-aware imports and declared discovery roots.

The [workspace usage notes](../tools/chat_ui/README.md#code-and-workspace) explain
Docker daemon access and container limits, with deployment guidance.

The standalone dashboard can read an upstream bearer key from `--api-key-file`,
through the same collector headers as the companion. This optional client
support leaves anonymous polling available; it does not enable runtime auth or
add browser authentication to the standalone dashboard.

## Non-goals (for now)
- Training / fine-tuning in-tree
- Dependencies - keep the "no external libs" property as long as practical
