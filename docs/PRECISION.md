# Precision

This page defines the activation precision system: how a run's dtype is chosen, how each device carries it out and how the tests hold each executed path to its own tolerance. Weight storage and KV cache storage are separate choices.
The user approved the policy on 2026-09-30, as agreed at 630644c0, with its seven questions decided as recommended (section 7). Sections 6 through 8 preserve that delivery plan and its gates; [STATUS](STATUS.md) records the implementation's qualification and landing evidence.
The parked prototypes below are research preceding the 2026-09-30 approval. The implementation includes the resolver, executed policies, flag and qualified native F16 preference, with its release gates and retained speed gaps recorded in [STATUS](STATUS.md). Calibration measurements retain their stated historical scope.
The approved delivery plan held dependent quantization merges until the unified system was complete. Vulkan MXFP4 is integrated with this release; subsequent quantization branches are checked against this completed policy and current main, with their own applicable gates. An earlier green run does not approve a later numerical policy.

## The rule (signed 2026-09-30)

The rule was agreed in the collaboration log on 2026-09-30 and follows vLLM's actual dtype behaviour with a small implementation.

1. **auto** (the default) takes a non-F32 declared dtype where every device can implement it, otherwise a common preferred supported dtype, falling back to F32 when no 16-bit choice is common. A declared F32 model takes the preferred choice under auto, as vLLM does; explicit `--dtype f32` stays F32.
   A GGUF file records no source dtype, so its architecture module declares a documented default: BF16 for qwen3, qwen3moe, qwen35, qwen35moe and qwen4exp.
   An explicit dtype overrides it.
   On the MI50, the Radeon VII and an AVX2 CPU, auto is F16; on a backend with qualified native BF16 kernels it is BF16.
2. **`--dtype auto|f16|bf16|f32`**: a valid value is never refused.
   A device without it natively takes a fast exact emulation, else F32, with a visible warning.
   F16 and BF16 never stand in for each other; F32 is the only wider fallback.
   Amended 2026-10-05 (the user): `int8` follows this rule as every value does, and its wider fallback is F16 where the device has it, else F32 (section 5).
3. **Weights are read exactly and ordinary sums are F32.** Existing wider recomputation for unsafe ranges remains until an equally safe implementation replaces it. A block of zero weights is no unsafe range at a scale byte up to 252: it adds exactly nothing. From 253 on, where MXFP4's largest codes are infinities, a row kernel sums the row in double whatever the block's codes.
   The F32 intermediates llmx keeps today (norms, softmax, rope, recurrent state, residual) stay until a narrower change is measured and passes the gates.
4. **Implementations.** A kernel may implement a dtype in another form, block-scaled 16-bit integers for F16 for instance, only when it passes that dtype's calibrated budget and exact range checks, with a witness that it ran.
   Amended 2026-12-12 (the user): such a kernel may be the default although its sums do not have the generic path's bits; Calibrated defaults, below, gives the conditions.
   Amended 2026-12-24 (the user): only a path whose bits differ from the generic path's waits behind `--numerics relaxed`, and how a device stores a weight is not such a difference (Classes of a path, below).
5. **One resolution per run.** One owner resolves the dtype once; the requested, effective and native, emulated or fallback dtype of each device is shown once, on the CLI and in `/v1/health`.
6. **Gates.** One tolerance owner keyed by the dtype that ran; a per-dtype budget calibrated and frozen before any candidate is measured, except for an explicitly approved, fixture-identity-scoped policy amendment; F32 paths keep their bounds except where such an amendment names an exact F32 fixture; exact conversion and range checks; the real-model gates and within-backend byte identity unchanged; speed at default clocks on one card, with quant support meeting mx Vulkan first and later tuning against mx ROCm as defined in `docs/ROADMAP.md`. Gains and losses on existing paths are still assessed together under AGENTS.md. CPU emulation retains correctness coverage, but its speed does not block completion; GPU and native CPU arithmetic are the performance priorities (user clarification, 2026-10-10).
7. **Owners.** a developer owns the full dtype implementation, steps 2 through 6: resolver and execution, CPU and GPU kernels, tolerance owner, flag/fallback and docs. A developer owns the step 1 documentation landing and reviews the development plan and each checkpoint; this replaces the earlier CPU/GPU ownership split by the user's instruction of 2026-09-30.

### Classes of a path (2026-12-24)

| Class | Weights | Inputs | Sums | Default |
|---|---|---|---|---|
| 1, same bits | exact | the generic kernel's | the generic kernel's order | from the change that lands it |
| 2, other order | exact | the generic kernel's | IEEE F32 in another order or by another formula | under Calibrated defaults, else `--numerics relaxed` |
| 3, the dtype's inputs | exact | rounded to the run's dtype, or to a wider one, where the generic kernel reads wider still | F32 | under Calibrated defaults, else `--numerics relaxed` |
| 4, other arithmetic | any | narrower than the part's own rule (What each part computes in, below), or an approximated function, or sums that do not round as IEEE F32 and fit no model | any | `--numerics relaxed` alone |

A path takes the class of its least exact part; a sum within 1 ulp and equal text are not equal bits.
No path rounds an input below the run's `--dtype`, under either mode.
The classes judge paths that land from now on; a default of main keeps the gate it landed under.

A class 1 path needs no flag, no HF run and no 16k run of its own, and no decision of the owner: its evidence is the generic path's, carried.
A row's recorded extent alone selects its prompt or decode class (draft verification runs at extent 1, as decode).
Within a class a row's bits do not depend on batch, chunk or neighbours.
Each class holds its own generic twin's rule and the HF bound, and the two classes may differ in bits.
It lands with:
- A bit test against the generic kernel on every target of the test pool that takes it, through each build that can serve a row and at each build's size limits, with signed zeros, subnormals, infinities, NaNs, the largest finite values and a sum that depends on its order, such as 16777216, 1 and -16777216 against equal weights.
- For a layout, every code of the stored type through each kind of position it has, and a refused pack falling back to the file's layout with its reason counted.
- A witness that the path ran, in the test and on the real file.

### Calibrated defaults (approved 2026-12-12)

A kernel whose sums are taken in another order or by hardware that does not round as IEEE F32 belongs under `--numerics relaxed` (section 9b).
It may be the default only while all of these hold:

- It reads its dtype's inputs exactly: the weights as stored and the activations rounded to the dtype that ran, never to a narrower one.
  The weights are exact in the kernel and not only in the layout, and narrower counts in range too: under `int8`, whose blocks carry their own scale, no binary16 input may reach 65520, where it rounds to infinity.
- Every build of the path gives one row the same bits, so a row does not depend on the rows of its call.
- Its class has a frozen budget made before any device run, no bound is widened for it, and its calibrated error is no larger than that of the plain class of the dtype on the same weights.
  One record stands for one weight family (the names in `tests/data/dtype_budget.json`, `q4-k` and `q6-k` apart), input rounding and sum model, as the budgets stand, whatever the layout of the weights: a path whose probe fits a model on record for its family, bit for bit, takes that record.
- The raw and the chat-template 16k sequences of a real model pass against file-exact HF, with the mean error over every position recorded beside the misses and the RMS, since a truncating sum errs to one side.
  This is the long-context check of the merge gates, run at the head that lands beside the same build with the path off; no second run is asked.
- The fastest path with the generic bits is measured beside it and is slower by a recorded amount, so the default buys speed a user sees.
- The generic path stays its twin, reached through the backend's test hook, and the path that ran is recorded under its own name.

A class 3 path also needs the owner's yes, since it changes what a default run computes.
The kernel approved under these conditions is CUDA's TF32 tile for BF16 weights' prompts (`bf16_tile`, path `f16-mma`; TF32 group sums of the CUDA BF16 tile, below).
Its calibrated maximum is logit 0.00183499 and NLL 0.00016782 against 0.00190556 and 0.00016990 for the plain F16 class.
The fastest tile with the F32 chain's bits reads Qwen3-8B BF16 prompts on one RTX 3090 at 827 tok/s against 1437 at 512 tokens and at 507 against 686 at 16384, with decode level at 50.1 (main b02cc77b7, 2026-12-11).
Its 16k check against HF is not on record yet, and the tile stays the default on the condition that it passes.

The ROADMAP entry that states the rule for the gates is `8. Correctness & perf gates`, Precision policy, on the branch `docs/gate-guidelines`.

## 1. The resolver

**Where it lives.** The resolution reads the model's declared dtype, which the model layer holds, and each device's capabilities, which the backends layer reports, so by the layer rule (AGENTS.md, Architecture) it belongs to the model layer, beside `place_model` in `src/model/place.hpp`, the one entry that already holds a run's weights and backends.
It returns a `DtypePlan` with the placed model and applies that policy to the model's execution context before inference. Every dense, grouped, routed and split matmul consumes that policy through the backend's existing dispatch owner. It must not change another loaded model's policy through shared mutable backend state. The inference layer keeps the resulting record, the CLI writes it and the server reports it. A report alone is not an implementation.
Nothing below the model layer chooses a dtype, and no kernel chooses one by weight type.

**What it reads.**
- The declared dtype: a column of the architecture registry (`src/model/arch/registry.hpp`), BF16 for every registered Qwen entry, copied into `ModelWeights` when a file is read.
  A future safetensors loader reads the checkpoint's `torch_dtype` instead, as vLLM reads the HF config.
- Each backend's native dtypes, preferred 16-bit first (section 2).
- The request: `--dtype auto|f16|bf16|f32|int8`, defaulting to `auto`; `int8` is opt-in under the amendment in section 5.

**How it resolves**, as vLLM does at its pinned commit 1117140e (`vllm/config/model.py`, `_resolve_auto_dtype`, [source](https://github.com/vllm-project/vllm/blob/1117140edbaf3d1e1f73b01b09cde3cf98ec24ff/vllm/config/model.py)): the platform's supported dtypes, filtered by the model's validity, give a preferred dtype, the first; a float32 model is taken down to the preferred dtype; the declared dtype is kept where it is supported, and the preferred one taken otherwise.
llmx makes one plan for every device of a run, since a split's stages pass activations to one another:
1. For a non-F32 declaration, the declared dtype where every device lists a complete supported implementation.
2. Else the first device's preferred dtype that every device lists as supported. The record identifies the actual implementation and any fallback on each device.
3. Else F32.
A model that declares F32 takes step 2's dtype, as vLLM takes float32 models down.
vLLM's list of models that refuse F16 has no counterpart until an architecture needs one.

**The record.** Per run: the requested dtype, the declared dtype, the effective dtype, and per device its name, how it carries the effective dtype (native, emulated or fallback) and its paths, the activation form of each kernel family as groups `class (members)` (section 2).
The CLI writes it once to stderr as the model is loaded; on the MI50 it reads, with the retained F32 operations named beside the integer families:

    dtype: auto -> f16 (model declares bf16); vulkan:0 native: block-int16 (quantized rows and eligible tiles), f32 (other products, routers)

A fallback adds `warning:` and names the dtype it replaced.
`/v1/health` gives the same record as a `precision` object: `requested`, `declared`, `effective` and `devices`, each with `device`, `effective`, `how` and `paths`.
Keep the implementation in the placement owner and existing backend dispatch owners. It needs a small plan/record, capabilities and one explicit connection to execution, not a second precision framework. The pre-approval `wip/dtype-auto` prototype only built a report. The released implementation applies the resolved policy to execution and retains completed matrix-path witnesses; its qualification and separate open speed gaps are recorded in [STATUS](STATUS.md).

## 2. Capabilities and kernel classes

**A backend's capabilities.** `Backend::native_dtypes()` lists the dtypes whose kernels the backend has, preferred 16-bit first.
The auto-preference list advertises a dtype only after the backend implements that policy across its reached kernel families. An explicit dtype served only by emulation or F32 fallback is not thereby added to the native auto-preference list. Report native arithmetic, emulation and wider fallback accurately; F16C conversion alone is not native F16 arithmetic. The supported policies are listed below. Here native means the backend supplies the qualified policy directly; it does not assert literal half-arithmetic instructions on every path. The path record names the arithmetic used:
- CPU (AVX2, F16C, no AVX-512 BF16): F16, F32.
- Vulkan on the MI50 and the Radeon VII: F16 (qualified block-int16, wider F32, and a capability-gated NVFP4 tile input path), F32, and int8 where the device's profile prefers the integer dot product, as the MI50's under RADV does.
- ROCm on the MI50: F16 (binary16 inputs with F32 sums for F16 weights' prompt tiles, block-int16 rows and prompt tiles for Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q1_0, Q2_0, MXFP4 and NVFP4 (NVFP4 under one factor a tensor; under one an expert it stays F32), F32 for F32, BF16, TQ1_0 and TQ2_0 weights and F16 weights' generated rows; qualification in [STATUS](STATUS.md)), F32, and int8 (block-int8 for the same types under the frozen int8 budget, F16 weights as in the F16 class, F32 for F32, BF16, TQ1_0 and TQ2_0 weights).
- A device with BF16 arithmetic lists BF16 first once its BF16 kernels cover every reached family.
- CUDA: F16 (the TF32 tile for BF16 weights' prompts, `f16-mma`), F32 and int8; an explicit BF16 is emulated, BF16 weights' prompts and decode columns with the BF16 tile's bits (`bf16-mma`) and every other product in F32, so it is not listed and auto never selects it.

Eligible Vulkan NVFP4 tiles can round F32 activations to binary16 inputs, then widen them for F32 products and sums. This path requires the device's F16 conversion and matching F16/F32 preservation controls; otherwise the tile uses F32 inputs. Packed weights and software decoding are unchanged. Device and model qualification is summarized in [STATUS](STATUS.md).

**A kernel's class.** `Backend::dtype_path(effective)` names, per kernel family, the form its matmul activations take:
- `f32`, `f16`, `bf16`: activations in that type;
- `block-int16`: blocks of 32 scaled to 16-bit integers, which may implement the F16 class once it passes the F16 budget and its exact range checks (rule 4);
- `block-int8`: blocks of 32 scaled to 8-bit integers, the form of the `int8` class (section 5), held to that class's own budget (section 4); auto never selects it.
- `f16-mma`: the F16 class's binary16 activations and BF16 weights on CUDA's TF32 tensor cores, each 8-value group summed by the instruction's own alignment from zero and added in F32 in k order; it takes the F16 budget because its calibration record shows it within that budget (TF32 group sums, below). On Vulkan (Q8_0 prompt tiles where the device profile prefers the cooperative-matrix tile, docs/src/backends-vulkan.md) the group is a Q8_0 block of 32 exact codes by binary16 activations, summed by the matrix unit from zero into F32, scaled and added in F32 in block order; its calibration record is `dtypes["f16-mma-q8"]` (Q8_0 blocks of the Vulkan matrix tile, below); for Q4_K it is a superblock's 256 codes times their sub-block scales, exact in binary16, by binary16 activations, summed from zero into F32 and then scaled by d less the mins' product, with the record `dtypes["f16-mma-q4k"]` (Q4_K superblocks of the Vulkan matrix tile, below).
- `bf16-mma`: the BF16 class's BF16 activations and BF16 weights on CUDA's BF16 tensor cores, each 16-value group summed by the instruction from zero and added in F32 in k order; it takes the BF16 budget because its calibration record shows it within that budget (BF16 group sums, below).
The groups name weight types (`MXFP4`), `quantized` for packed quantized formats excluding F32, F16 and BF16 storage, or a phase (`prompts`, `decode`).

**Witnesses.** A static catalog describes possible paths; it does not prove which path a call executed. Tests use the actual dispatched path for the measured phase, shape and operation role, through a counter, kernel name or forced-path unit check. The selected plan alone never chooses a looser bound for a path that stayed F32. Check both sides of every threshold and grouped, routed and split callers. Existing Vulkan per-kernel timing names may provide this evidence without a new profiling system.

## 3. Backend paths before and after dtype integration

Historical activation forms before this policy, from `main` at 4970a071 and the then-private MXFP4 Vulkan integration branch (`integrate/mxfp4-vulkan`):

| Backend | Prompts | Generated rows | Output head | MXFP4 prompts | MXFP4 rows | F32 weights |
|---|---|---|---|---|---|---|
| CPU, AVX2 | f32 except K-quant rows at width >=4096: Q4_K/Q5_K block-int8, Q6_K block-int16 | Q8_0 f32; Q4_0, Q4_1, Q6_K block-int16; Q4_K, Q5_K block-int8 | as generated rows | f32 | block-int16 | f32 |
| Vulkan, MI50 (integer dot preferred) | block-int16 (integer tile) | Q8_0 block-int16; other quantized types block-int8 | Q4_0, Q4_1, Q6_K block-int16 | f32 (predecoded F32 tile, wide range recompute) | block-int16 | f32 |
| Vulkan, Radeon VII | f32 (float tile) | block-int16 | block-int16 | f32 | block-int16 | f32 |

The CPU prompt cell above describes dense products. Routed expert prompts use block-int8 for Q4_K/Q5_K and block-int16 for Q4_0/Q4_1/Q6_K at every valid supported width, without the dense 4096 cutoff; Q8_0, MXFP4 and F32 routed prompts retain F32 activations, and so do Q5_1's.

Each side of a routed MXFP4 or Q5_1 product is bounded at the precision it computes in (`q8-dots`, `docs/TESTS.md`).
A generated entry has the bits of its expert's one-column decode row, which is held to 1e-5 of its magnitudes against a double reference fed the same block-int16 activations.
A prompt entry has the bits of the plain float product of that entry alone, which reads exactly the decoder's weights (`backend-group`) and is held to (n + 1) times 2^-24 of its magnitudes against the unrounded double reference.
Between the two, a prompt entry may differ from a generated one by the decode's activation rounding, at most half a block step times the weight magnitudes, plus both bounds.
Before Q5_1's dot, `q8-dots` held MXFP4 to 64e-5 of (1 + |value|) across the two precisions, a bound that does not scale with the rounding it measures: it passed on main for the random draws its seed gave, and failed when adding Q5_1 to the type list moved them.
On `q8-dots`' draws the float prompt rows reach at most 0.0444 of their F32 bound, a headroom of 22.5 times, and the routed MXFP4 and Q5_1 prompts against their generated entries 0.115 of the rounding bound, a headroom of 8.7 times.

Under auto every Qwen model resolves to F16 on these three, and each path becomes:
- **CPU:** Q4_K/Q5_K generated rows, wide dense prompts and routed products, and Q5_1 generated rows, use block-int16 activations, alongside the other qualified 16-bit integer paths. Existing F32 prompt paths remain documented wider implementations. AVX2/F16C does not provide a literal F16 dot kernel; the completed path record distinguishes block-int16 and F32 products.
- **MI50:** eligible prompts use the block-int16 tile, and quantized rows use block-int16. Dense MXFP4 prompts take that tile on the file's own bytes up to 256 MiB of matrices a call at 36 bytes a block; matrices beyond that bound and routed MXFP4 prompts use the wider F32 tile. Unsafe ranges retain wider recomputation. The device profile, rather than the dtype resolver, chooses the eligible kernel.
- **Radeon VII:** the supported F16 policy uses block-int16 rows and the existing wider F32 prompt tile. A block-int16 prompt tile remains a possible measured optimization, not a separate precision policy.
- **BF16 hardware:** a future backend advertises native BF16 only after its kernels conform. Current CPU and eligible Vulkan backends emulate an explicit BF16 request by rounding inputs and widening for F32 arithmetic; auto selects F16.
- **Float modes between products:** on a Vulkan device reporting F32 denormal and signed-zero/infinity/NaN preservation, the elementwise steps between preserving row products (`silu_scaled`, `mix_streams`, `inject_streams`) run preserving modules too, so a subnormal result is kept as the CPU keeps it rather than flushed; other devices keep the ordinary modules, which flush. Activation twins take their scale and reciprocal from correctly rounded multiplies and adds alone, never a division or an fma, so a twin does not depend on the module's float mode or the driver's lowering. One driver property bounds this: under Mesa 25.0.7's ACO compiler (RADV) on the MI50, a preserving module's float division returns a wrong quotient, often zero, for divisors from about 6e30 (2^102) up, every such quotient's true value being below 1e-29; the probe over the three kernels' own divisions found no wrong quotient outside that envelope, and the ordinary modules and the AMD proprietary driver's preserving modules flush only past divisors of 8.6e37 and 3.4e38 (docs/VULKAN.md, Kernel notes).
- **Operation precision** is not inferred from weight storage. Explicitly retained F32 operations, such as the existing norms and router, stay F32; other matmuls follow the selected policy or report their actual wider fallback. A matrix stored as F32 is not by itself an activation-policy exception.

## 4. The test side

**One tolerance owner.** `tests/common.py` holds every tiny-fixture bound, keyed by the policy actually executed by the checked operations (`hf_bounds`). A static list of possible paths or the weight type does not witness execution. F32-only calls retain F32 bounds even if a lower-precision kernel could run at another shape, except for the explicitly approved fixture identities described below. Mixed calls record the paths actually reached and the applicable calibrated policy.
F32 otherwise keeps its bounds, 2e-5 on logits and 1e-5 on NLL. The user-approved 2026-10-21 exception is limited to F32 logits for the exact IQ4_XS split-MoE fixture identity, with completed matrix-path witnesses all F32; its limit is 8.875395774841308e-5. NLL and all unlisted F32 fixtures retain their existing bounds; native operators, released-file bounds and long-context limits remain unchanged. For the IQ4_XS allowance, only its CLI fixture consumer supplies the golden identity; raw-capture/device-reference consumers remain strict. See [STATUS](STATUS.md) for the completed affected requalification evidence.
The per-type constant it replaces, MXFP4's 2e-4, goes; file-exact goldens keep only HF's outputs and their metadata, never a tolerance.

The user approved a second exact-fixture amendment on 2026-10-27: Q1_0 ordinary dense-untied and dense-tied logits use 0.00005647804260253906. The shared owner matches family, variant, configuration and both decoded and packed weight hashes, and requires completed all-F32 matrix-path witnesses. The CLI and raw-capture consumers must supply that identity. These limits add the existing margin to independently measured HF full/cached F32 spread, not candidate maxima. They are empirical allowances, not error proofs. NLL remains 1e-5, all unlisted fixtures stay strict, and operator, other-precision, released-file and depth bounds are unchanged. Original failures and the unresolved Q1 packed/F32 GPU difference remain recorded in the [approved proposal](benchmarks/q1-q2-f32-proposal-20261027.md). Independent correctness checks and all applicable gates still must pass before merging.

The user subsequently approved three additional exact split identities on the same date: Q1_0 dense-untied, dense-tied and MoE use 0.0001020159912109375. They follow the same identity and completed all-F32 witness checks, bringing the Q1 allowances to five identities. The [approved split amendment](benchmarks/q1-q2-split-f32-proposal-20261027.md) preserves the original failures and independent reference measurements. NLL stays 1e-5. The original Q1 split-MoE failure is retained; the current packed fixture passes that unchanged limit on one MI50, layer2 and TP2 ([current fixture evidence](benchmarks/q1-current-f32-moe-20261028.json)). Operator and released-model gates are unchanged. Approval permits qualification only.

Q2_0 restores the three split-fixture identities approved in those same two amendments: dense-untied, dense-tied and MoE logits use 0.0000982012939453125, the existing 2e-5 margin plus the independently measured HF full/cached spread. Each allowance requires its exact configuration, decoded and packed hashes, and completed all-F32 witnesses. Ordinary Q2 fixtures remain strict, NLL remains 1e-5, and no released-model or operator limit changes. Restoring this historical approval does not establish correctness of the current Q2 implementation.

**Calibration.** `tools/calibrate_dtype.py` measures each 16-bit class against HF in float32 in the pinned HF environment: HF with the weights exact, the input of every matrix product but the routers' rounded to the dtype, and F32 sums, over the tiny fixtures (the dense F32 model tied and untied, the MoE model, the three MXFP4 fixtures) at their own weights and four further seeds.
A class's budget is twice the largest error, frozen in `tests/data/dtype_budget.json` before any candidate path is measured against it, and changed only with the user's approval. The later fixture-specific F32 amendment is defined by the shared owner above; it is not a dtype-family budget.
The user-approved 2026-10-21 Q3_K amendment adds a BF16-only family budget: 0.2348918914794922 for logits and 0.020625951050400104 for NLL. It follows the same maximum-times-two rule over 30 independent HF tiny-model measurements, with one routing-changing model retained as refused and excluded from the maxima. This calibration followed a failure under the generic budget and was explicitly approved afterwards. The consumer selects it only for witnessed BF16 execution; Q3_K F16 and int8 retain generic budgets, and all-F32 execution retains strict F32 bounds. Other families and released-file limits are unchanged. The [calibration record](benchmarks/q3-bf16-policy-proposal-20261021.md) preserves the original failure and scope; approval alone is not qualification.
The parked branch's first measurement: F16 at most 0.00165 logits and 0.000148 NLL, budgets 0.0033 and 0.00030; BF16 at most 0.0270 and 0.0040, budgets 0.054 and 0.0079.
The `int8` class (section 5) rounds the input of every matrix product but the routers', the output head included, at every row, per block of 32 to 8-bit integers by the activation twin's rule at 127 levels, d = amax / 127 and q = x * (127 / amax) rounded half away from zero, over the 512-token Q8_0 fixtures of `tests/int8.py` (dense untied, dense tied and a qwen3moe model whose every token takes every expert), whose texts of 160 to 256 tokens reach a device's prompt tile as well as its row kernels.
The device's shader (`xquant.glsl`) and that reference follow the same rule and part in two places only.
A block whose peak is below 2^-110 or at 2^126 and above is normalized before the shader divides (`xq_scale`), so its scale may differ from the reference's amax / 127 in its last bits; `vulkan-quantization` bounds those blocks' reconstruction against the original inputs.
And a value within a float rounding of half a step may round to either neighbour, since a driver's 127 / amax may differ from the host's in its last bit; `backend-vulkan` compares the 8-bit kernels on inputs kept away from such ties.
Frozen on 2026-10-05 before any int8 path ran: at most 0.0395 logits and 0.00205 NLL over 15 runs, budgets 0.0790 and 0.00409; the 16-bit classes reproduced their frozen values exactly in the same run.
Retain the calibration script, exact weights, seeds, environment and raw results so the budget can be reproduced independently of a candidate. The reference calculation must match the mixed-precision operation choices being validated.


The NVFP4 family was calibrated prospectively on 2026-10-25 before the BF16 candidate comparison, using 60 independent runs: 30 accepted each for F16 and BF16 over ordinary/split dense tied, untied and MoE fixtures. Its logit/NLL budgets are F16 0.005869746208190918/0.0006043278951057829 and BF16 0.0439532995223999/0.004616805201523633. Seed 12345 failed routing admission before candidate comparison; the first stable seed 12346 is retained with the original failure. Only this new family was added; existing budgets and strict F32 limits are unchanged. The new NVFP4 prompt-crossover consumer reuses these bounds without recalibration, selected only from each completed call's `matrix-paths` witness; F32-only calls retain strict F32 limits. These fixtures contain unscaled NVFP4 blocks without global `.scale` sidecars, so these budgets do not qualify scaled released models. [Checkpoint evidence and calibration pins](benchmarks/nvfp4-first-checkpoint-20261025.json).

New raw-block fixture families can be measured separately with `tools/calibrate_dtype.py --family q5-1 --output FILE`, `--family q5-0`, `--family iq4-xs` or `--family iq3-s`. Each measures its three raw-block variants, ordinary and tensor-split shapes, their original seed and four further seeds, for each dtype. Q1_0 also has the prospective command `--family q1-0`, measuring its three variants across ordinary and tensor-split shapes at seed 12345 plus four further seeds. It measures prospective F16 costs before any narrowed F16 candidate comparison; adding that missing dtype requires the existing BF16 entry and all family metadata to reproduce exactly. The command itself installs no budget or runtime path. The Q1_0 paths use block-int16 rows and prompt tiles under F16, also reused as the wider implementation of int8 on integer-dot profiles; explicit F32 and unsupported profiles retain float paths, and current-main CPU/Vulkan qualification is complete. Adding these commands does not install a family budget, widen a tolerance or qualify a runtime path. The output extends the existing budget document under `families`; its original class budgets and other families are preserved. An existing family must reproduce exactly or the tool refuses the result. `hf_bounds` accepts an explicit fixture family, selected by the test rather than inferred from a model's storage; F32-only work retains the strict F32 bounds, subject only to the exact fixture-identity exception above. A narrowed path without its family's frozen data is refused.

Q1_0 F16 was frozen prospectively on 2026-10-27 before narrowed model comparisons. Its 30 routing-stable HF fixtures give logit/NLL maxima 0.0728139877319336/0.0040363038044972654 and budgets 0.1456279754638672/0.008072607608994531 under the existing twice-maximum rule. All prior class, family, BF16 and F32 allowance data is unchanged. The [calibration record](benchmarks/q1-f16-calibration-20261027.json) preserves the raw measurement hashes and independent review. This calibrates a reference and does not qualify the candidate.

Q2_0 uses its separately frozen 30-model F16 and BF16 family measurements from 2026-10-27. F16 logit/NLL maxima are 0.2082958221435547/0.011100592997394187, with budgets 0.4165916442871094/0.022201185994788375. BF16 maxima are 0.2918519973754883/0.07194505989195932, with budgets 0.5837039947509766/0.14389011978391864. These are the original twice-maximum budgets, restored without recalibration. The [F16 record](benchmarks/q2-f16-calibration-20261027.json) and [BF16 record](benchmarks/q1-q2-bf16-calibration-20261027.json) retain provenance. `--family q2-0` uses seed 12346 plus four further seeds and refuses changes to an existing frozen entry. Current Q2 qualification against these unchanged bounds and the preserved failures are recorded in [STATUS](STATUS.md).

The IQ3_S family was calibrated prospectively on 2026-10-22, before any narrowed candidate HF comparison, through the same 30-model protocol. Its logit/NLL budgets are F16 0.0021246373653411865/0.00024331486205220187, BF16 0.017629235982894897/0.002757510226736315 and int8 0.0425906777381897/0.00835493263957332. All 30 F16 samples are routing-stable; ordinary-MoE BF16 seed 2 and int8 seed 0 are retained as refused and excluded from the maxima. The original fixture seed is stable in every policy. F32 stays strict, all existing budgets are preserved, and an int8 request executing only block-int16 uses the F16 family budget. The [reference record](benchmarks/iq3-calibration-20261022.json) pins the source, environment, execution and results; these are reference errors, not candidate qualification.

Q1_0 BF16 was frozen prospectively on 2026-10-27 before candidate BF16 comparisons, using the 30-model protocol and maximum-times-two rule. Its logit/NLL budgets are 0.6454906463623047/0.08592281915593958. All 30 rows are routing-stable. These are tiny-fixture budgets, not released-model allowances. The [reference record](benchmarks/q1-q2-bf16-calibration-20261027.json) retains the original combined-build calibration and environment.



The IQ3_XXS family calibration was frozen prospectively on 2026-10-23, before narrowed candidate model comparisons, using the same 30-model protocol. Its logit/NLL budgets are F16 0.002256155014038086/0.0002257771834131006, BF16 0.016833126544952393/0.0025933543468230624 and int8 0.05677814781665802/0.006826575581349914. All 30 F16 and BF16 rows are accepted; int8 has 29 accepted rows and one ordinary-MoE seed 0 row retained as refused because rounding changes the selected experts. All 90 rows remain in the record. Existing family budgets and strict F32 limits are unchanged. These are prospective reference errors, not candidate or released-file qualification; see the [calibration record](benchmarks/iq3-xxs-calibration-20261023.json).

IQ2_S follows the same prospective 30-model protocol, frozen on 2026-10-23 before narrowed candidate HF comparisons. Its logit/NLL budgets are F16 0.0007246136665344238/0.00010206158915337937, BF16 0.004980914294719696/0.0009380957376023957 and int8 0.01870712637901306/0.0018203141646448984. All F16/BF16 samples are routing-stable; ordinary-MoE int8 seeds 0 and 1 are retained as refused and excluded from maxima. The original seed is stable for all policies. Existing budgets and strict F32 limits are unchanged; a wider block-int16 fallback uses the F16 budget. The [reference record](benchmarks/iq2-calibration-20261023.json) retains all samples and execution evidence. Candidate qualification is separate.

IQ2_XXS and IQ2_XS use the same prospective 30-model protocol, frozen on 2026-10-23 before candidate comparisons. IQ2_XXS logit/NLL budgets are F16 0.0005992650985717773/0.00010182466502683951, BF16 0.005267143249511719/0.0007180966018882629 and int8 0.015492349863052368/0.002268212573596884. IQ2_XS budgets are F16 0.0006600618362426758/0.00008615504702191856, BF16 0.005983009934425354/0.0007261934654803071 and int8 0.018515974283218384/0.002433375216241984. For IQ2_XXS, one ordinary-MoE BF16 row (seed 3, unsplit) is retained as refused because layer 1 call 13 changes the selected experts from (2, 3) to (1, 2); for IQ2_XS, one ordinary-MoE int8 row (seed 1, unsplit) is retained as refused because layer 0 call 14 changes them from (2, 3) to (0, 2). All other rows, including original seed 12345 in every shape and policy, are routing-stable. Refusals remain in the calibration runs and are excluded from maxima. Existing family budgets and strict F32 and released-file limits are unchanged. The [calibration record](benchmarks/iq2-xxs-xs-calibration-20261023.json) pins the source, environment, execution, output hashes and focused CPU fixture results; all 180 calibration rows are retained in `tests/data/dtype_budget.json`. These prospective reference errors do not establish released-file or device qualification.

`--family q3-k` measures the same shapes, variants and seeds for BF16 only. On integer-dot profiles, Q2_K/Q3_K F16/int8 rows and eligible prompt tiles use the existing block-int16 activation twin. Tiny fixtures reach the integer rows even below the prompt tile's crossover, so their F16 checks use the frozen generic F16 budget. Other profiles retain F32. Operator checks reconstruct inputs independently, and released-file checks retain the existing limits. This command writes a BF16 proposal to a new file; it does not install an acceptance limit or calibrate the integer paths. The post-failure Q3_K proposal received explicit user approval on 2026-10-21 and its BF16 family is installed as described above; its original failed generic-budget result stays in STATUS. F32 and released-model limits remain unchanged.

Family calibration observes the selected expert sets in original and rounded HF. A routing turnover is recorded as refused and cannot set a budget; all rows remain in the output, and a class with no stable rows is refused. The Q5_1 and IQ4_XS split-MoE fixtures use all four experts so a rounded router cannot change their selected sets. Their ordinary fixtures, packed and decoded weights and existing class budgets are unchanged. The Q5_1 consumer uses the frozen family data from its routing-stable reference run; released-model bounds are unchanged. The earlier routing-sensitive proposal remains historical evidence, not an acceptance limit. The Q3_K BF16 family was approved separately on 2026-10-21 as described above; its original generic-budget failure is retained.

The Q5_0 family uses the same 30-model protocol and unchanged reference-only maximum-times-two rule. Its original seed is routing-stable in ordinary and split shapes. The int8 ordinary-MoE seed 2 changes an expert set under rounding and is retained as refused; that row is not qualified by the frozen family limits. The [calibration record](benchmarks/q5-0-calibration-proposal-20261020.json) preserves the original generic-budget failure and the independent same-policy proof. Generic and other-family budgets, kernel accumulation bounds and released-file gates remain unchanged.

The IQ1_S and IQ1_M families were calibrated prospectively on 2026-10-23 with `--family iq1-s` and `--family iq1-m`, before narrowed candidate model comparisons. Each uses the same 30-model protocol and maximum-times-two rule. All 90 IQ1_S rows and 89 of 90 IQ1_M rows are routing-stable. IQ1_M int8 ordinary-MoE seed 1 is retained as refused and excluded from the maxima; the original fixture seed is stable in every policy. The [reference record](benchmarks/iq1-calibration-20261023.json) pins all inputs and results. The two new family entries leave existing class/family budgets, strict F32 checks and released-file limits unchanged. These reference measurements do not qualify candidate execution.

**Qwen4-35B-A3B Q8_0 released-model F16 and int8 budgets (frozen 2026-12-07, approved 2026-12-07 with edits).** The budgets below were computed and committed before any candidate was scored against them, and were approved on 2026-12-07 after a technical review that required the scope and conditions stated in this paragraph. They are a released-file limit, not a class budget: they apply only to the 2048-token whole-sequence cells of the raw, chat and chatn families on the Q8_0 shards with SHA-256 40181d692173c1a66a6cd4339c409fffd3445bc55a2f194e94f517d0a0adfde4 (00001-of-00002) and 594b103c7c297679461e7df01d2978a58bd791b719f024d74795bb8e8e3b77e1 (00002-of-00002), scored against HF transformers at revision e5f7ee364564d7ab48ae13507bbbb7bd4326fbda. They transfer to no other file, quantization, length or family, and the raw and chat-template 16k depth checks keep their own rule unchanged. `tests/data/dtype_budget.json` is unchanged, and the tiny-fixture class checks stay required for the same path. The reference is file-exact HF in F32 with the file's dequantized weights at 6 threads, the input of every product of a Q8_0 weight (the output head included) rounded to binary16 for F16 or per block of 32 at 127 levels for int8, K and V rounded to binary16 where attention reads them, and the products of the F32 and BF16 weights, the sums, attention scores and softmax, norms and recurrent state left in F32. Each class and family keeps three limits, 2 x the largest |mean(e)|, 2 x the largest RMS(e) and 2 x the largest top-1 miss count (hf_depth_top1, margin 0.1) over 8 inputs of 2048 tokens, with e the rounded minus the unrounded NLL per target and no row excluded. The raw family is windows of the fresh raw ids, the chat family a chat prefix and the same windows (a stress family: HF perplexity is about 750 and the 63-token prefix is shared, so it is a weak gate), and the chatn family a plain user turn, an empty think block and the same windows as the answer.

| class | family | abs mean NLL | RMS NLL | top-1 misses |
|---|---|---|---|---|
| F16 | raw | 0.007853 | 0.382689 | 106 |
| F16 | chat (stress) | 0.088414 | 2.505491 | 682 |
| F16 | chatn | 0.011497 | 0.441130 | 132 |
| int8 | raw | 0.011777 | 0.580616 | 206 |
| int8 | chat (stress) | 0.139660 | 3.043524 | 862 |
| int8 | chatn | 0.039248 | 0.639564 | 236 |

The class follows the precision a path executes in, shown by a path witness: each scored cell records the executed class from the candidate binary's own counters, a cell with no witness is held to the F16 budget, the stricter one, and an int8 request that executes block-int16 is held to the F16 budget by the declared rule. Section 4 refuses a routing-turnover row in family calibration; that refusal is not applied here, as an explicit scoped deviation, because no 2047-target row of a model with 40 routers is routing-stable, so no row is excluded. The reference error is consistent with expert routing flips under rounded inputs (the product counts on chatn-a); this is not shown to be the cause until an arm with routing forced to the canonical sets is run. The chat family is a stress family: a failure fails and a pass qualifies nothing, and a change of chat numerics is gated by the chatn family, which needs a candidate chatn run before any chat claim. The real-model FILE_EXACT_BOUNDS are unchanged: the corpus cells stay at 0.01 continuous and 0.02 windowed for every dtype on this file, both checks apply, and no 2K budget may pass a corpus cell, so the raw int8 mean budget of 0.0118 is a limit on other inputs and not a widening of them. The limits were measured with both runs at 6 threads, while candidates are scored against the 12-thread canonical output; the two differ by a sum-order term, measured on raw-a unrounded at 6 against 12 threads as max 0.067, RMS 0.0023 and mean 1.8e-5 NLL with top-1 identical. The [record](benchmarks/qwen4-35b-a3b-2k-dtype-budget-20261207/record.json) holds the file and input hashes, the version identity, the call counters, every per-input value, the 12-thread control (equal to the canonical HF output bit for bit) and the superseded mixed-thread rows, beside the scripts that produced them.

**Kernel checks.** Against an independent reference fed the same rounded inputs, allow only the stated accumulation error. A separate comparison against the original inputs may additionally allow the sum of each weight's magnitude times its input-rounding error; do not count that error twice. Conversion and range checks remain exact: every declared finite scale, zero and sign, extreme exponents, and the fallback where an intermediate leaves the safe range while the correct result is representable.

**Unchanged gates.** The real-model gates keep their bounds: file-exact HF NLL and rankings, near-tie rules, raw and chat-template 16k sequences against file-exact HF, and chat-00. CPU and GPU numerical changes both run the depth checks. `tools/long_context_check.py` self/CPU consistency is additional evidence and cannot replace the independent HF comparison. Preserve within-backend byte identity, batch invariance and split identity.
A path whose numerics change reports its HF error and headroom; a path that does not stays byte-identical.
Byte identity covers every finite value, every infinity, the sign of zero, and whether a value is NaN.

The choice of blocks of DeepSeek-V4.1's sparse attention does not carry a NaN: a head whose dot is NaN counts as 0 in `indexer_scores` on every backend, and the FP4 rounding of the query and the keys turns a lone NaN into 0, since the format has none.
A NaN's sign and payload are not held: a compiler may order a product's NaN operands apart, and the HF reference defines neither.
A test comparing two builds of one path requires equal bits or both NaN, and counts the both-NaN values it accepted.

### Independent HF depth acceptance (agreed 2026-10-01)

The owner delegated the depth decision to the developers; a developer confirmed their joint agreement in the TUI at 13:56. The agreement defines both the top-one rule and the operation-matched reference for the independent raw and chat-template 16k checks. The named owner is `tests/common.py`'s `HF_DEPTH_TOP1_MARGIN`, 0.1, through `hf_depth_top1`. A row is exact when llmx chooses HF's first token, an accepted tie only when it chooses HF's second token and HF's top-two gap is at most that margin, and a miss otherwise. Report separate exact, accepted-tie and miss counts, preserving every position, both reference IDs and its gap. This is not a new maximum-logit bound.

Predeclare one reference policy per workload from the arithmetic it reaches, including its retained F32 operations. Its weights are the file's exact decoded weights. Each matrix input rounds as the witnessed device path rounds it: literal F16 or BF16 where that representation is read, independently reconstructed block integers where those are read, and unchanged F32 where F32 is retained. Sums remain F32. Do not choose a reference per position or after comparing which one agrees. For a narrowed selected-policy path, its operation-matched HF comparison is the depth gate; retain the original-F32 HF comparison beside it as quality information, not a second depth gate. F32 execution remains gated against F32 HF. This is the distinction explicitly proposed at 08:31, clarified at 08:40 and accepted at 13:56 on 2026-10-01. Short-model rankings, NLL, calibration and range bounds remain unchanged. Freeze this rule before reevaluating retained captures; it cannot accept the already recorded Radeon BF16 raw mismatch whose HF gap is 0.69439793.

**Input reconstruction clarification (2026-10-25, owner approved).** The general rule above replaces per-file reference-method exceptions, as the owner approved through a developer's 10:55 decision after the reviewer's 10:54 review. Collect each device's actual dispatch witness before its comparison; a source-derived map alone is a prediction. Freeze one policy for the whole workload, including phase boundaries, retained F32 operations, the output head's actual row class, and K/V rounding at cache writes. Keep recurrent and convolution state at the precision the path uses. Reconstruct integer inputs independently from the original values, using that device's fixed scale and tie rules; CPU ties-to-even and Vulkan half-away-from-zero must not be mixed in one workload.

Run the HF-only full/chunked prompt and batched/singleton continuation controls first, with the same phase boundary, module counts and cache-write coverage. Retain all positions and failures. Diagnose a failure rather than selecting another policy by its result. The 512-position exact/top-two rule, 0.1 margin, F32 quality companion, and all short-model, NLL, calibration, range, split, identity and performance requirements remain unchanged. This clarification grants no known-mismatch exception and does not broaden the scoped TQ existing-main exception below. [Decision record](benchmarks/precision-input-policy-decision-20261025.json).

**NVFP4 Radeon reference self-control (2026-10-25, the reviewer reviewed).** For released file SHA256 `71a0a29da9481f51d8e301f8ffb67feec1627cd18e92183a1f3918b0a7c35728`, policy map SHA256 `7d967d2634cd487d619cb5f747d0ac2f13669bf4928da09e011b2c9545deee1d`, and the frozen 80-token control, compare HF prompt chunks of 64 and 17 and continuation chunks of 16 and 1 at the same logical phase boundary. The Radeon selected-input/F16-cache self-control limit is 0.00316619873046875, twice the independently measured HF-only difference 0.001583099365234375, frozen before candidate default-depth comparison. All 80 top-one choices must agree. This measures the reference's self-agreement, not the candidate's error. The strict F32/F32-cache combined control retains 0.00002; its two extra isolation layouts are diagnostic, with their original failures retained.

The four HF-only controls and traced boundaries separate input and cache rounding: the F16-cache-only difference is 0.0014052391052246094, larger than the block-int16-input-only difference 0.0004930496215820312. Every default capture carries the cache rounding regardless of matrix policy. The selected/F16 control reproduces the original failed arms' hashes exactly. Run this control before producing depth references; keep every original failure. The candidate's 512-position exact/top-two rule and 0.1 margin, full-F32 quality companion and all short-model, NLL, calibration, split, range, identity and performance checks stay unchanged. CPU and MI50 need their own dispatch witnesses and control dispositions; this limit does not transfer. The 17-token control stresses chunking more finely than the depth producer's 512-row slices. [Diagnosis, pins and review](benchmarks/nvfp4-hf-rounding-diagnostic-20261025.json).

**NVFP4 CPU reference self-control (2026-10-25, the reviewer reviewed).** For the same pinned NVFP4 file, map and 80-token combined control above, the CPU uses its own ties-to-even input policy and limit 0.003032684326171875, twice its independently measured HF-only difference 0.0015163421630859375. All 80 top-one choices must agree. The current CPU dispatch witness verifies the predeclared map over all 6140 completed matrix calls. The reviewer confirmed the CPU-specific limit at 12:37 before candidate depth comparison; the rounding mechanism is already diagnosed and no repeated four-arm isolation is required. Run the CPU's own control before its depth references. Keep the original failed control, unchanged candidate 512-position rule and all other bounds; this grants no MI50 disposition. [Witness, original control and decision](benchmarks/nvfp4-current-cpu-dispatch-20261025.json).

**NVFP4 MI50 reference self-control (2026-10-25, the reviewer reviewed).** For the same pinned file and policy map, the MI50's own 80-token logical-F16-cache control uses the half-away block-int16 input policy and limit 0.0030144155025482178, twice its measured HF-only difference 0.0015072077512741089. All 80 top-one choices must agree. Approval was conditional on a fresh MI50 completed-path witness matching the frozen map; the later witness satisfies that condition, as recorded in STATUS. This control established reference self-agreement, not candidate correctness, and the later single-device depth comparison is separately scoped there. The CPU and Radeon limits do not transfer. The candidate's 512-position rule, F32 quality companion and all other gates remain unchanged. [Decision and pins](benchmarks/nvfp4-mi50-control-decision-20261025.json).

**NVFP4 native-F16 MI50 reference self-control (2026-10-26, conditionally approved).** the reviewer approved 0.021387100219726562, twice the HF-only maximum 0.010693550109863281, and 80/80 top-one agreement for file SHA256 `71a0a29da9481f51d8e301f8ffb67feec1627cd18e92183a1f3918b0a7c35728`, map SHA256 `67ea70a4aa91c2934b3d8e1327c50fcc5f8309184c1192c2dcd0cb8eaf313513`, and the same fixed 80-token combined control. It is conditional on the actual depth configuration witnessing the 108 literal-F16 modules, output-head row class and F16 KV writes, plus the MI50 native-F16 component under the existing tiny budget. The runtime's component and actual 16K path witnesses satisfy those prerequisites; the frozen single-MI50 native-F16 raw/chat comparison now passes 512 exact positions per input, as recorded in STATUS. The measured spread is 7.1 times the prior block-int16 map and 7.6 times the F32-input/F16-KV control; it is the F16-input policy cost, not extra candidate error allowance. It does not transfer to other devices or maps. The 512-position rule, F32 quality companion, tiny budgets, NLL, split, identity and performance requirements remain unchanged. The corrected v3 HF producer applies this limit only to its self-control and has generated both full native-F16 references. [Completed depth comparison](benchmarks/nvfp4-native-f16-mi50-depth-20261026.json). [Current prerequisite evidence](benchmarks/nvfp4-main7ac-mi50-checkpoint-20261026.json). [Exact decision and conditions](benchmarks/nvfp4-native-f16-control-decision-20261026.json).

**IQ1 reference-method correction (2026-10-24).** The selected-F16 producer rounded matrix inputs but kept F32 K/V, while the default Vulkan capture stored F16 K/V. This mismatch was discovered after the recorded failure. Source inspection places K conversion after normalization and RoPE, V conversion at cache write, and both before attention. The independent correction rounds incoming K and V to F16 and widens them to F32 before the cache returns current and historical rows to attention; matrix hooks, weights, inputs and limits remain unchanged. Apply one source-derived policy to every position of each complete workload, fixed before reevaluation, rather than selecting references by their results.

The IQ1_S raw reciprocal controls support this diagnosis: Vulkan-only F32 KV gives 511 exact / 1 accepted tie / 0 misses against the original reference; HF-only logical F16 KV gives 506 / 6 / 0 against the retained default capture. Position 16883 remains a token mismatch accepted by the existing 0.1 rule. Preserve the original selected-F16/F32-KV result (505 / 6 / 1), the full-F32 quality companion and every old miss. These controls do not establish acceptance for unfinished workloads or CPU default. Actual acceptance remains pending completed applicable evidence and review; no margin, short-model bound, NLL limit or calibration budget changes. [Archived agreement, source points and control pins](benchmarks/iq1-depth-reference-policy-20261024.json).

**TQ block-int16 reference correction (2026-10-24, the owner approved).** For the two released TQ1_0/TQ2_0 files pinned in [the scoped decision](benchmarks/tq-block16-reference-proposal-20261024.md), Vulkan default raw/chat depth captures whose matrix witnesses are all block-int16 use the frozen independent HF block-int16 reconstruction producer, with F16 KV writes and F32 products and sums. At approval this was a scoped exception to the former literal-F16 wording. The general input-reconstruction clarification above now covers the method; this historical record retains its original files, producer and evidence, without increasing an error budget. The frozen producer (`ae7a0ae18960f81b7416ebf826092adb97c50d2aa75c315a83574e47b8508aec`) rounds each group of 32 original F32 inputs to signed 16-bit codes with its independent ordinary-range scale-and-round rule, reconstructs inputs, and uses HF matrix arithmetic. It refuses nonfinite and extreme-range inputs; independent operator/range tests cover those paths separately. Use one policy for every position, with the unchanged 512-position exact/top-two rule and 0.1 margin. Retain the original literal-F16 failures and full-F32 quality companion. The amendment was approved after the diagnostic, not predeclared before it. CPU, other files, tiny calibration, short rankings/NLL, F32/BF16, split/identity and performance gates are unchanged. Approval permits completing qualification, not merging without the remaining checks.


**TQ existing-main baseline exception (2026-10-25, user approved).** The user explicitly approved "Approve scoped baseline exception (Recommended)". For only the two released file hashes pinned in [the decision](benchmarks/tq-existing-main-exception-proposal-20261025.md), the current frozen default Vulkan chat captures may record position 16479 separately as one baseline exception: chosen token 21360 matches the exact-decoded Q4_0 control on main `eaea90857`, while HF first/second tokens remain 104223/21360 with gap 0.1220388412475586. Preserve the original 506 exact / 5 accepted ties / 1 miss result; the exception is neither exact nor an accepted tie. All other 511 positions must meet the existing rule, with no additional miss. The generic 0.1 margin and reference are unchanged. This approval applies only to these pinned files and frozen captures, with no automatic inheritance by later revisions, files or failures. Raw, CPU, F32, tiny/short rankings and NLL, split, range, identity and performance gates remain unchanged. The existing-main control supports this scoped disposition without proving every numerical cause. Approval does not itself merge the feature.

### The chat input of the 16k check (2026-12-24)

A chat input judges a model only where the model is meant to predict the text.
Wiki text inside one user message is not that: on Mistral 5 Nano the reference reads it at a mean NLL of 4.73 over the last 512 targets against 1.40 on the raw input, and there its own float32 runs miss each other on up to 19 of 512 rows.

- **Prompt.** `tools/chat_depth_input.py` makes it for every model: English threads of OpenAssistant's oasst2, taken in the order of the SHA-256 of their ids and rendered as one conversation through the file's own chat template, cut at the last assistant header, at most id 15,743. There are two prompts, `--candidate` 0 and 1, which share no text, and no third.
- **Reply.** The canonical reference writes the last reply, never llmx: float32, the file's exact weights, temperature 1, no top-k or top-p, and the stop token is never suppressed. `tools/chat_depth_reply.py` does it for the Nemochonk files.
- **Unfit replies.** Seeds 0 to 7 are tried in order and the first fit one is taken. A reply is unfit, judged by its ids alone, if it ends before id 16,383, if it holds a control token other than those the template writes inside a reply, or if it loops or copies: an id is repeated where the 8 ids ending at it already stood together earlier in the input, and more than half of the 512 scored ids or more than 96 of any 128 consecutive reply ids may not be. In four inputs of people's text at most 0.29 of any 512 consecutive ids and 0.69 of any 128 are repeated (every start, 2026-12-24), so a reply that quotes a long passage can fail the second limit, which costs a seed. Its topic, language, quality and score make no reply unfit, and the verdict is recorded before any score of the reply is read.
- **Scored rows.** Prediction rows and NLL targets 15,872 to 16,383, all inside that reply.
- **Fit.** The canonical reference's mean NLL over the 512 targets is 0.5 to 2 times its own on the raw input, decided before llmx reads the ids. It judges the input and not the seed: an input outside the band, or a prompt with no fit seed, gives way to the other prompt once. If both fail, the model's chat input stays "not qualified" and the band goes to the project owner with both scores; the band does not move after a result.
- **Arms.** Three float32 orders of the reference beside the canonical one, on another machine or library: plain, two halves, reversed sums. Two orders on one CPU can agree by luck.
- **Limits.** Per input and per file: twice the largest arm in misses, RMS(e) and the absolute mean of e. There is no floor: where no arm misses, the limit is 0 misses. The chat input's are frozen before llmx reads its ids.
- **Raw.** The raw input's limits follow the same rule from reference arms alone, but they are made after the fact: llmx has read that input on Mistral 5 Nano since 2026-12-21. Its record says so, and the scores below say whether that older run passes them.
- **Runs.** Each path is held for itself. Limits from float32 arms hold float32 paths alone, on the raw input as on the chat input. The default f16 path, the one users run, is held only by limits from arms rounded as the cards round, and a run on it is not scored before they exist. A record names the dtype and the type of K and V of each path beside its products, and `tools/depth_gate.py` compares all three with the run's `matrix-paths` line: a run at f16 whose products all took float32, or whose line names no cache types, is not judged by the float32 limits.
- **Probe.** A run over a limit is replayed by the reference in float64 on the run's own expert and key picks. The router's score error and the count and p99 gap of the indexer's turned rows are held per layer to twice the larger of two or more reference arms, each replayed on its own picks; repeated keys and planted faults must fail. A cell whose probe is clean stays not passed and goes to the project owner with the probe's table.

### Mistral 5 Nano 16k depth limits (frozen 2026-12-24, 2026-12-25 and 2026-12-29)

They hold NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf on two inputs of 16,384 ids, over the 512 rows the section above names, and are twice the largest of three reference arms, with no floor.
The record [nemochonk-nano-16k-depth-20261224](benchmarks/nemochonk-nano-16k-depth-20261224/record-chatS0.json) keeps both inputs' ids, the arms' rows and the limits; `reference-consumer` computes the limits from the arms again.

| input | path | misses | RMS(e) | abs mean(e) | arms (misses / RMS / mean) |
|---|---|---|---|---|---|
| raw16k | f32 | 0 | 0.03587 | 0.003000 | 0 / 0.01650 / -0.00150, 0 / 0.01652 / -0.00115, 0 / 0.01793 / -0.00137 |
| raw16k | default (f16) | 0 | 0.03056 | 0.001093 | 0 / 0.01528 / -0.00055, 0 / 0.01364 / -0.00014, 0 / 0.01417 / -0.00054 |
| raw16k | default, products in float32 (`f16-kv`) | 2 | 0.03407 | 0.001884 | 0 / 0.01704 / -0.00094, 1 / 0.01520 / -0.00086, 0 / 0.01433 / +0.00023 |
| chatS0 | f32 | 0 | 0.02333 | 0.001716 | 0 / 0.01166 / -0.00086, 0 / 0.00245 / +0.00003, 0 / 0.00355 / -0.00012 |
| chatS0 | default (f16) | 4 | 0.05652 | 0.002000 | 1 / 0.02441 / +0.00003, 2 / 0.02826 / +0.00092, 0 / 0.02497 / +0.00100 |
| chatS0 | default, products in float32 (`f16-kv`) | 4 | 0.05419 | 0.001824 | 1 / 0.02710 / -0.00091, 2 / 0.02632 / +0.00067, 2 / 0.02522 / +0.00065 |

- **chatS0** is prompt 0 with the reference's reply of seed 0. The reference reads its last 512 targets at a mean NLL of 0.982 against 1.398 on the raw input, inside the band of 0.699 to 2.795. Its limits were frozen before llmx read its ids.
- **raw16k** was read by llmx since 2026-12-21, before its limits were made from the reference arms alone.
- **The default path's arms** are one draw of the rounding in three orders: `rounded_arms.py` beside the record rounds the input of the experts' products, the file's only quantized weights, as the kernels do, and K and V to binary16; every other product and all sums stay float32. K and V stay at 25.6 at most, far inside binary16.
- **`f16-kv`** is the default path where a prompt's products all run in float32 and only K and V are kept in binary16, as Vulkan reads this file: the run's `matrix-paths` line gives `f32` alone, at dtype f16 with K and V in f16. Its arms, kg32, kh32 and kr32, round K and V and nothing else. They ran on MI50s with an earlier copy of the Q8_0 record's [rounded_arms.py](benchmarks/nemochonk-nano-q8-16k-depth-20261229/rounded_arms.py) (sha256 10ffc760), which cannot take tensor shapes from a second file (`HEAD`) and is otherwise the same.
- **`f16-kv` was made after the runs were seen**, and frozen on 2026-12-29. llmx had read both inputs on this path earlier that day. For raw16k the rule allows that. For chatS0 it is an exception to the rule that a chat input's limits come first, granted in review (issue 3868): the input, the rows, the canonical run and the factor are the frozen ones, and what the arms round is what the code rounds, so nothing was left to choose. The scores seen before on chatS0 were 1 miss and RMS(e) 0.02467 as a layer split, and 1 miss and 0.02532 as a tensor split. On raw16k they were no miss and 0.01718 as a layer split, and 1 miss and 0.01966 as a tensor split.
- **First arms set aside.** The first rounded arms gave NaN, and no limit was made from them: the script divided 32767 by the block's largest value, which is infinite below 9.6e-35 and is reached behind the squared ReLU's dead neurons. The script now shifts tiny and huge blocks as the kernels do and stops at a value that is not finite (md5 a4a943dd). A second change before any arm ran makes both of its divisions round once (md5 74a06e72, the file up to 2026-12-28; its later form gives the same bits for these arms).
- **Seen early.** The project's coordinator saw the sampling figures of seed 0 by mistake before its fit was recorded, passed none on and took no part in that verdict or in the limits of chatS0.
- The rounding script of the Qwen4-35B-A3B record below, `cal16_round.py`, has the same gap for such tiny blocks; its arms hold no NaN, and its limits stay.

### Mistral 5 Nano 16k depth scores (2026-12-25)

llmx passes every limit of the section above, on both inputs, at the default path and at float32, as a layer split and at tensor width 4 over four MI50s on ROCm.
The program is a build of 1288ecf92782, whose `src/` differs from main f4275474b in `src/backends/vulkan/vulkan_collective.hpp` alone.
The limits were committed before any of these runs was scored, and `runs-raw16k.json` and `runs-chatS0.json` beside the record keep the command, the 512 rows, the witness and the scores of each; `reference-consumer` computes the scores from the rows again.

| input | path | split | misses / limit | RMS(e) / limit | abs mean(e) / limit | accepted ties |
|---|---|---|---|---|---|---|
| raw16k | default (f16) | layer | 0 / 0 | 0.01354 / 0.03056 | 0.000597 / 0.001093 | 0 |
| raw16k | default (f16) | width 4 | 0 / 0 | 0.01327 / 0.03056 | 0.000196 / 0.001093 | 0 |
| raw16k | f32 | layer | 0 / 0 | 0.01827 / 0.03587 | 0.000915 / 0.003000 | 1 |
| raw16k | f32 | width 4 | 0 / 0 | 0.01826 / 0.03587 | 0.000906 / 0.003000 | 1 |
| chatS0 | default (f16) | layer | 1 / 4 | 0.02470 / 0.05652 | 0.000645 / 0.002000 | 3 |
| chatS0 | default (f16) | width 4 | 0 / 4 | 0.02495 / 0.05652 | 0.000655 / 0.002000 | 3 |
| chatS0 | f32 | layer | 0 / 0 | 0.00362 / 0.02333 | 0.000162 / 0.001716 | 0 |
| chatS0 | f32 | width 4 | 0 / 0 | 0.01416 / 0.02333 | 0.000669 / 0.001716 | 1 |

- **The one miss** is a near tie: the reference's first two tokens lie 0.108 apart there, against the 0.1 that an accepted tie allows. Width 4 gives the reference's token at that row.
- **Width 4 on chatS0 at f32** is 3.9 times the layer split's RMS(e), and two rows (0.255 and 0.151 in NLL) carry most of it. It lies above the largest reference arm, 0.01166, and inside twice it.
- **Kernels that ran.** Every run's `matrix-paths` line gives the record's witness on all four devices, `f32` and `block-int16` at the default and `f32` alone at float32, with no fallback. That line does not name the experts' kernels.
  A profile of the default path at the layer split names them: `llmx_mxfp4_routed_tile16`, `mid16`, `narrow16` and `thin16` in the prompt and `llmx_mxfp4_routed16` in the reply. It ran on synthetic ids and timed the first 2,298 to 2,442 of 16,384 tokens on each card.
- **Cards.** The six runs at the default path or as a layer split used one set of four cards, the two at width 4 and float32 another. Every card passed a check of exact products before and after its set's runs.
  The first set holds renderD131, and so does one part of the rounded reference run of chatS0. That card had computed wrong results in int8 kernels before the host's restart; its checks here passed, but the check has not been shown to catch that fault.
- **Older runs.** The runs of 2026-12-21 on raw16k at float32 are inside today's limits: 0 misses, RMS(e) 0.0168 and abs mean(e) 0.00047 as a layer split, 0 misses, 0.0182 and 0.00125 at width 4. They used renderD133, a card since found to compute wrong results, so they are a record only and decide nothing.
- **Not covered:** the processor and CUDA on this file at this length (Vulkan is in the scores on two R9700s below), tensor width 2 on ROCm, `--numerics relaxed` and `--dtype int8`, reply steps of one token after 16k, since all scored rows are read as a prompt, several requests at once, the MTP drafter, images, and Mistral 5 Flash. The width-4 runs have no profile naming their experts' kernels, and the probe's planted faults are not written, since no run needed the probe (issue 2748).

### Mistral 5 Nano 16k limits at int8 (rule 2026-12-28, limits frozen 2026-12-29)

The limits above hold float32 and the default path; this rule gives `--dtype int8` limits of its own on NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (issue 3352). It was written before any int8 reference arm ran.

- **Arms:** `rounded_arms.py` beside the record runs `8g32`, `8h32` and `8r32`: the experts' inputs rounded per block of 32 at 127 levels as the kernels do, K and V in binary16, every other product and all sums in float32. They are one draw of the rounding in three orders of sums.
- **Inputs:** rows 15872 to 16383 of raw16k, chatS0 and chat1, a chat of 16,384 ids (SHA-256 2c33e2114c3f) that llmx has not read. chat1 is scored against its own `g32` arm.
- **Fit:** chat1 counts if its canonical mean NLL lies in 0.699 to 2.795 and `h32` has no miss against `g32`. If not, int8 rests on raw16k and chatS0 alone and is not qualified at 16k; no third chat is taken.
- **RMS(e), per input:** twice the largest of the three arms, with no floor.
- **Abs mean(e), per input:** the larger of twice the largest arm's abs mean and 2.58 times the largest arm's standard error (`standard_error` of `depth_gate.spread`), the 1% point of a mean that is only noise.
- **Misses, per input:** the larger of twice the largest arm's misses and the smallest m with P(Poisson(r) > m) of at most 1%.
  r is what rounding alone is expected to give on the same 512 rows, the largest of the three arms: over the rows whose reference top-two gap g is above the tie of 0.1, half the share of rows on which the arm moved that gap by g or more, summed.
- **How far a miss may lie:** for each miss, the reference's logit of its first token minus that of the token the run chose is at most the largest movement of the top-two gap in any of the three arms on the same 512 rows. A token outside the reference's top 20 fails.
- **Runs:** exact and `--numerics relaxed` at tensor width 4 are held to the same limits. Only runs made after the limits are committed count, and no limit is widened afterwards.
- **Known when it was written:** on raw16k at int8 relaxed, main's path had 0 misses, RMS(e) 0.0589 and mean +0.00108; the binary16 prompt tile of PR 2769 had 1 miss, 0.0476 and -0.00223.
  Also known then, and named here since 2026-12-29: on the older chat16k input at int8 relaxed, main's path had 36 misses and RMS(e) 0.4874 and the tile 30 misses and 0.5418, far above every limit here; that input is not used because it is wiki text inside one user message, which the reference itself reads at a mean NLL of 4.73, above the band's 2.795.
  Its runs repeat bit for bit, so raw16k's miss count decides nothing for that tile: the miss comes again and the count allows at least one as soon as r is above 0.01.
  Its verdict on misses rests on chatS0 and chat1, which no int8 run has read; raw16k can still fail it by RMS(e), by the mean or by how far the miss lies. Both means are inside the limit's second form.
- **What it catches:** a spread above twice the arms', more misses than the count, or one far miss. It does not catch a fault that adds one or two near ties with a small RMS(e); no test on 512 rows can.
- `limits_int8.py` beside the record computes the limits from the arms alone, and with `--judge` holds a run to them. The frozen f16 limits above stay as they are.

**The limits**, from the arms alone and committed before any llmx run was scored against them:

| input | misses | RMS(e) | abs mean(e) | a miss at most below | arms' misses / largest RMS / largest abs mean | misses expected, r |
|---|---|---|---|---|---|---|
| raw16k | 5 | 0.108932 | 0.006213 | 1.3108 | 0, 0, 1 / 0.05447 / 0.001795 | 1.403 |
| chatS0 | 8 | 0.106013 | 0.006042 | 0.8016 | 4, 2, 4 / 0.05301 / 0.002895 | 2.376 |

- On raw16k the count is the 1% point of r, on chatS0 twice the largest arm; on both the mean's limit is its noise, 2.58 standard errors.
- **chat1 is unfit**, so `--dtype int8` rests on raw16k and chatS0 alone and is not qualified at 16k for this file.
  Its canonical mean NLL is 3.948 against at most 2.795, and `h32` has 7 misses against `g32` with an RMS of 0.168: there the reference itself changes with the order of its float32 sums. The int8 arms have 46, 53 and 38 misses on it. No llmx run is scored on it.
- With chat1 unfit, the verdict on the misses of PR 2769's tile rests on **chatS0 alone**, not on chatS0 and chat1 as the rule says, since raw16k's count decides nothing for that tile.
- `arms-int8.json` keeps the arms' rows, `limits-int8.json` the limits with the reference's top 20 of each row, and for chat1 the figures alone; `reference-consumer` computes the limits from the rows again.

### Mistral 5 Nano Q8_0 16k depth limits (frozen 2026-12-29)

They hold the file ggml-org has published since 2026-12-18 under the same name, NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (revision f3fb9c7ea5b4, 53,382,640,032 bytes): its experts are MXFP4 as before, and its other large matrices are Q8_0 where the file of the two sections above keeps BF16.
The rules are those of the section "16k depth limits on a chat input" above, over the same 512 rows: twice the largest of three reference arms, with no floor.
The record [nemochonk-nano-q8-16k-depth-20261229](benchmarks/nemochonk-nano-q8-16k-depth-20261229/record-raw16k.json), with [record-q8S0.json](benchmarks/nemochonk-nano-q8-16k-depth-20261229/record-q8S0.json) for the second input, keeps each input's ids, the arms' rows, the limits and the hash of every file; `reference-consumer` computes the limits from the arms again.

| input | path | misses | RMS(e) | abs mean(e) | arms (misses / RMS / mean) |
|---|---|---|---|---|---|
| raw16k | f32 | 0 | 0.02722 | 0.001083 | 0 / 0.01089 / +0.00051, 0 / 0.00895 / +0.00054, 0 / 0.01361 / +0.00053 |
| raw16k | f16 | 2 | 0.07082 | 0.002959 | 1 / 0.02595 / -0.00148, 1 / 0.03541 / +0.00008, 1 / 0.02143 / -0.00041 |
| raw16k | f16-mma | 4 | 0.07806 | 0.003961 | 1 / 0.03634 / +0.00131, 2 / 0.03903 / +0.00007, 1 / 0.03703 / +0.00198 |
| q8S0 | f32 | 2 | 0.03453 | 0.000692 | 0 / 0.00325 / +0.00022, 0 / 0.00842 / +0.00001, 1 / 0.01726 / +0.00035 |
| q8S0 | f16 | 2 | 0.04213 | 0.000706 | 1 / 0.02106 / +0.00035, 1 / 0.01537 / -0.00005, 1 / 0.01931 / -0.00021 |
| q8S0 | f16-mma | 4 | 0.05418 | 0.002291 | 2 / 0.02709 / -0.00115, 1 / 0.02057 / -0.00087, 1 / 0.02168 / -0.00073 |

- **`f16`** is the default path on ROCm: the inputs of the experts' and of the Q8_0 products are rounded to block-int16, in the arms ig32, ih32 and ir32.
- **`f16-mma`** is the default path of a Vulkan card with matrix cores: the inputs of the Q8_0 products are rounded to binary16 and the experts' products run in float32, in the arms vg32, vh32 and vr32.
- Both paths keep K and V in binary16, and so do their arms; all sums of the arms stay float32.
- **raw16k** holds the same ids as the raw input above. llmx had read it with this file on 2026-12-29, before its limits were made from the reference arms alone, and no score against these limits was known when they were committed.
- **What ran.** The canonical run is `tools/nemochonk_file_reference.py` on a processor with the file's exact weights, at a mean NLL of 1.396 over the scored targets. The arms ran on MI50s with `rounded_arms.py` beside the record, and every card passed a check of exact products before and after each part of a run.
- **What was rounded.** Each arm of the two rounded paths rounds the input of 392 Q8_0 matrices in the 40 blocks, as many as the file's header lists there, and of the output head; the float32 arms round none.
- The file writes trailing axes of one on some tensors. The scripts take those tensors' axes from the header of the BF16 file, and no value changes.
- **q8S0** is prompt 0 with the reply this file's own reference wrote (seed 0), at a mean NLL of 0.953 over the scored targets, inside the band of 0.698 to 2.792 around the raw input's 1.396. Its limits were frozen before llmx read its ids. The chatS0 of the sections above is not used on this file, since the BF16 file's reference wrote its reply.

### Mistral 5 Nano 16k depth scores on two R9700s (2026-12-31)

llmx passes every limit of its path on both files over two Radeon AI PRO R9700 on Windows, at the defaults but for `--ubatch 256` as a tensor split.
Every limit was pushed before its run here was scored, and each run's `matrix-paths` line names its dtype, its products and the types of K and V.
`runs-r9700-raw16k.json`, `runs-r9700-chatS0.json` and `runs-r9700-q8S0.json` beside the records keep the flags, the 512 rows, the witness and the scores; `reference-consumer` computes the scores from the rows again.

| file | input | path | backend, split | misses / limit | RMS(e) / limit | abs mean(e) / limit | accepted ties |
|---|---|---|---|---|---|---|---|
| BF16 | raw16k | f16-kv | Vulkan, layer | 0 / 2 | 0.01718 / 0.03407 | 0.000636 / 0.001884 | 0 |
| BF16 | raw16k | f16-kv | Vulkan, width 2 | 1 / 2 | 0.01966 / 0.03407 | 0.000904 / 0.001884 | 1 |
| BF16 | chatS0 | f16-kv | Vulkan, layer | 1 / 4 | 0.02467 / 0.05419 | 0.000114 / 0.001824 | 2 |
| BF16 | chatS0 | f16-kv | Vulkan, width 2 | 1 / 4 | 0.02532 / 0.05419 | 0.000725 / 0.001824 | 3 |
| Q8_0 | raw16k | f16-mma | Vulkan, layer | 1 / 4 | 0.02736 / 0.07806 | 0.000834 / 0.003961 | 0 |
| Q8_0 | raw16k | f16 | ROCm, layer | 0 / 2 | 0.02106 / 0.07082 | 0.000276 / 0.002959 | 1 |
| Q8_0 | raw16k | f16-mma | Vulkan, width 2 | 2 / 4 | 0.04133 / 0.07806 | 0.000414 / 0.003961 | 3 |
| Q8_0 | q8S0 | f16-mma | Vulkan, layer | 1 / 4 | 0.02833 / 0.05418 | 0.000309 / 0.002291 | 6 |
| Q8_0 | q8S0 | f16 | ROCm, layer | 1 / 2 | 0.01912 / 0.04213 | 0.000498 / 0.000706 | 2 |
| Q8_0 | q8S0 | f16-mma | Vulkan, width 2 | 0 / 4 | 0.02790 / 0.05418 | 0.000431 / 0.002291 | 6 |

- **Program:** a build of 8c01f871b3, the landing stack H and I with the types of K and V in the `matrix-paths` line. A build of main 4cb48478f3 repeated all ten runs on the same cards and printed the same 513 rows byte for byte.
- **Every miss is one that reference arms of the run's own path make as well, with the same token.** The rows, with the gap between the reference's first two tokens:

| file | input | row | gap | runs that miss | arms with the same token |
|---|---|---|---|---|---|
| BF16 | raw16k | 16205 | 0.130 | Vulkan width 2 | kh32 |
| BF16 | chatS0 | 15991 | 0.174 | Vulkan layer, width 2 | kg32, kh32, kr32, and ig32, ih32 of the `f16` path |
| Q8_0 | raw16k | 16156 | 0.385 | Vulkan width 2 | vg32, vh32, vr32 |
| Q8_0 | raw16k | 16323 | 0.117 | Vulkan layer, width 2 | vh32, and ig32, ih32, ir32 of the `f16` path |
| Q8_0 | q8S0 | 15872 | 0.250 | Vulkan layer, ROCm layer | vg32, vh32, vr32 on Vulkan's path, ig32, ih32, ir32 on ROCm's, and r32 |

- At row 16156 the run and the three arms take token 28000, which is neither of the reference's first two (39062 and 26709). In the three arms the binary16 rounding of the Q8_0 products' inputs moves it there; the layer split on the same path keeps the reference's token.
- In five of the ten runs RMS(e) is above the largest of the path's own three arms (BF16 raw16k 0.01718 and 0.01966 against 0.01704; Q8_0 raw16k 0.04133 against 0.03903; Q8_0 q8S0 0.02833 and 0.02790 against 0.02709), so they pass by the factor of two of the frozen rule, not by lying among the arms.
- **Not covered:** more than two cards, `--ubatch` other than named, reply steps of one token after 16k, and several requests at once.

### Qwen4-35B-A3B 16k depth limits (frozen 2026-12-11 and 2026-12-12)

The released Q8_0 and Q4_K_M files each have limits of their own for raw 16,384-token inputs, held by `tools/depth_gate.py` on the record [qwen4-35b-a3b-16k-depth-20261211](benchmarks/qwen4-35b-a3b-16k-depth-20261211/record.json), which keeps the input ids, both files' hashes, the HF arms' rows and the limits.
They are released-file limits: they hold for no other file, length or input, and `tests/data/dtype_budget.json` and every other bound in this page are unchanged.

**Why not the 512 of 512 rule.** The indexer keeps the best scored blocks at each query, and about 1,100 of its cuts in this input sit within 2e-5 of a tie, so HF's own two orders of the same F32 sums part: on Q4_K_M they differ on 11 of 512 top-1 rows.
The form is the one Qwen3.8-Flash-Next's contract uses (docs/QWEN38-FLASH.md, Released-file contract, items 3 and 4): HF against itself gives the spread, and llmx may be twice as far from HF.

**Reference and metrics.** The canonical arm is file-exact HF in F32 with the chunk-64 recurrence, at the revision the record names.
Misses are `hf_depth_top1`'s at tie 0.1 over the 512 prediction rows 15872 to 16383; e is an arm's NLL less the canonical arm's over the 512 targets 15872 to 16383, and RMS(e) and the absolute mean of e are the other two metrics.

**Arms.** The F32 path (`--dtype f32`, F32 K and V) is measured by HF's sequential recurrence in place of the chunked one.
The default path (F16 K and V, block-int16 products) is measured by HF rounded as the cards round, in both orders: the input of every product of a quantized weight, the output head included, per block of 32 at 32767 levels, half away from zero, and K and V to binary16 where attention reads them.
Products of the weights a file stores in F32 or BF16, the routers and every sum stay F32, and the weights are the file's exact decoded values.

**Limits on the last 512 rows.** Twice the larger arm per metric, with no floor, no row left out and no other factor.
They hold the input `raw` alone.
On the default path the mean is judged over every target instead (below), so its 512-row limit is printed here as history and judges nothing.

| file | path | misses | RMS(e) | abs mean(e), 512 rows | arms (misses / RMS / mean) |
|---|---|---|---|---|---|
| Q8_0 | default | 10 | 0.277262 | (0.004731) | canonical 5 / 0.0891 / +0.0004, sequential 4 / 0.1386 / +0.0024 |
| Q4_K_M | default | 16 | 0.225182 | (0.015268) | canonical 8 / 0.1126 / +0.0076, sequential 5 / 0.1035 / +0.0066 |
| Q8_0 | F32 | 0 | 0.040100 | 0.000790 | sequential 0 / 0.0200 / -0.0004 |
| Q4_K_M | F32 | 22 | 0.160878 | 0.008126 | sequential 11 / 0.0804 / +0.0041 |

**What was known beforehand.** The rule and the limits' form were fixed before the rounded arms ran, but main's four default-path scores of 2026-12-10 were already known when they were fixed, so the default limits are not blind to them.
An earlier form rounded the inputs to binary16 rather than as the cards do; its limits (Q8_0 8 / 0.285713 / 0.010122, Q4_K_M 22 / 0.258423 / 0.012248) stay in the record as a companion and gate nothing.

**Scope of the default limits.** They hold a run only where its `matrix-paths` line names dtype `f16` with K and V in `f16` and gives exactly `f32` and `block-int16` on every device, which `tools/depth_gate.py` requires: ROCm, and Vulkan where the device prefers the integer dot.
The CPU rounds ties to even, CUDA from sm_80 reads the BF16 indexer projections' prompts in binary16, and a Vulkan device without the integer dot takes another path, so those need arms of their own.
The limits are measured from the unrounded canonical arm, unlike the operation-matched gate above, because the rounded orders part from each other at the near-tied cuts as far as from it.
The chat-template input of these files is "not qualified" (below), so these limits hold raw inputs alone, and the one the Vulkan matrix tiles' path is held on is not made that way (The Vulkan matrix tiles at 16k, below); a greedy reply as the chat input was rejected, since HF's mean NLL on its scored rows is 0.12 and 0.18 against 2.41 and 2.43 on the raw input.

**The chat input is not qualified (2026-12-27).** No 16k chat input judges either file, and nothing here is evidence that a chat input passes.
Four were tried on Q8_0 with the released file's F32 reference, and no llmx run has scored any of them:

| prompt | the reply is written by | reference's mean NLL, 512 targets | asked for | refused because |
|---|---|---|---|---|
| 0 | the reference | none | a reply to id 16,383 | all 8 seeds end earlier |
| 1 | the reference | 1.0066 | 1.2044 to 4.8176 | 0.418 of the raw input's 2.4088 |
| 2 | people | 0.7180 | 0.8615 to 3.4458 | 0.417 of the raw input's median window, 1.7229 |
| 3 | people | 0.8312 | 0.8615 to 3.4458 | 0.482 of the same |

Prompts 0 and 1 follow the section The chat input of the 16k check, above.
Prompts 2 and 3 followed a protocol of their own, fixed before their ids existed, which changes the test's input and how its difficulty is judged and no error limit: the last thread keeps the reply people wrote, and the band is 0.5 to 2 times the median mean NLL of the raw input's 248 windows of 512 targets that start every 64.
That band was set after prompt 1's result, which it would pass at 0.584, so prompt 1 stays refused.
The protocol drew no further prompt after a second refusal, so the input stays "not qualified", no band moves and no limit is made from these arms; Q4_K_M was not run, since Q8_0 decides.
The replies are easy text for the model: 7 and 6 of the 512 scored rows have a top-2 margin under 0.1 in the reference, against 41 on `raw`.

**Limit on the mean over every target (default path).** A shift of the loss is judged over all 16,383 targets of an input:

- e is the NLL of HF's rounded canonical arm less that of its canonical arm at each target, on the same file and input.
- m is the mean of e, and s its standard error, the sample deviation of the means of the 127 whole blocks of 128 targets over the square root of 127.
- The limit is |m| + 3 s, and a run passes when its mean NLL is within it of the canonical arm's mean NLL.
- On `raw` the limit is also never above the 512-row limit it replaces, so no limit was widened.

The margin is three standard errors: a run with no shift of its own fails about 0.3% of cells, and a shift of the limit plus 1.64 s is caught 95% of the time.
512 rows cannot judge a shift of this size: HF's own rounded arm is over 0.004731 in 12 of the 31 earlier windows of 512 targets of `raw`.
One rounded arm is enough for s: on Q8_0 `raw` the RMS of e is 0.121 for the rounded canonical arm and 0.123 for the rounded sequential one, and blocks of 128 and 512 targets give s as 0.00081 and 0.00084.

The rule was fixed on 2026-12-12, before the HF arms of the inputs `raw15`, `raw35` and `raw90` existed and before llmx ran on them.
Those are the 16,384-token prefixes of the WikiText-2 test text from the first top-level heading at or after 0.15, 0.35 and 0.90 of it, as `raw` is at 0.80, and they share no text with an earlier 16k input.
Main's means on Q8_0 `raw` were known when the rule was fixed, and so was that they pass it, so `raw` is no test of the rule; the three fresh inputs are.

Limits and main's scores (llmx ba0aaef70, two MI50s for Q8_0 and one for Q4_K_M, defaults, mean e over 16,383 targets):

| file | input | canonical mean NLL | m | s | limit | ROCm | Vulkan | result |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | `raw` | 1.764069 | +0.00091 | 0.00081 | 0.00333 | +0.00160 | +0.00161 | within |
| Q8_0 | `raw15` | 1.813325 | -0.00113 | 0.00099 | 0.00408 | -0.00056 | -0.00087 | within |
| Q8_0 | `raw35` | 1.438335 | +0.00033 | 0.00106 | 0.00351 | -0.00163 | +0.00021 | within |
| Q8_0 | `raw90` | 1.750386 | -0.00072 | 0.00099 | 0.00368 | -0.00047 | -0.00022 | within |
| Q4_K_M | `raw` | 1.790871 | -0.00012 | 0.00091 | 0.00286 | -0.00023 | -0.00062 | within |
| Q4_K_M | `raw15` | 1.861094 | -0.00090 | 0.00090 | 0.00361 | +0.00105 | +0.00016 | within |
| Q4_K_M | `raw35` | 1.485908 | +0.00041 | 0.00104 | 0.00354 | -0.00069 | +0.00039 | within |
| Q4_K_M | `raw90` | 1.805434 | -0.00212 | 0.00135 | 0.00618 | +0.00196 | +0.00040 | within |

All 16 cells are within their limits, the 12 on the fresh inputs among them.
The largest share of a limit is 0.48, on Q8_0 `raw`, and 0.46 on the fresh inputs, Q8_0 `raw35` on ROCm.

**Scores on the last 512 rows** (llmx ba0aaef70, two MI50s for Q8_0 and one for Q4_K_M, defaults, `raw`):

| file | backend | misses | RMS(e) | mean(e), not judged | result |
|---|---|---|---|---|---|
| Q8_0 | ROCm | 3 of 10 | 0.0945 | +0.00188 | within |
| Q8_0 | Vulkan | 4 of 10 | 0.0938 | +0.00531 | within |
| Q4_K_M | ROCm | 9 of 16 | 0.1194 | +0.00864 | within |
| Q4_K_M | Vulkan | 9 of 16 | 0.1091 | +0.00219 | within |

**The mean that was over.** Under the rule of 2026-12-11 Q8_0 on Vulkan was over the 512-row limit on the mean, +0.00531 against 0.00473, and the cell was recorded as not qualified.
It was no fault of Vulkan's: over all 16,383 targets of `raw` Vulkan less ROCm is +0.00001 with a standard error of 0.00095, and over five inputs -0.0006 with a standard error of 0.0004.

### Qwen4-35B-A3B image F16 budget (frozen 2026-12-18)

The released Q8_0 with Unsloth's `mmproj-BF16.gguf` has limits of its own for image chat on the default path, held by `tools/depth_gate.py` on the record [qwen4-35b-a3b-image-f16-budget-20261218](benchmarks/qwen4-35b-a3b-image-f16-budget-20261218/record.json), which keeps the images, the input ids, the files' hashes, the HF arms' rows and the limits.
They are released-file limits for these 16 inputs: they hold for no other file or input, and every other bound in this page is unchanged.

**Why a budget.** At `--dtype f32` the image path matched file-exact HF at the F32 bounds on the vision check's three images, but at the default the block-int16 products and F16 K and V move single rows after the image by up to 0.8 in NLL, as an expert choice flipping at a near tie does, and no frozen limit judged image inputs at the default.

**Inputs.** Ten photographs from scikit-image 0.25.0's data and six synthetic text-heavy images (a chart, code, a notice, a receipt, a slide and a table), each in a conversation under HF's chat template: the image and a first question, then three answers and two later questions (`qa.json`, `make_inputs.py`, sources and licences in the record).
The scored rows run from the row after the image's last pad to the end, 94 to 146 targets per input and 1955 in all, so they judge the text read after the image rather than the image rows.

**Reference and arms.** The canonical arm is file-exact HF `Qwen4MoeForConditionalGeneration` in F32 on the files' own weights, eager attention 128 query rows at a time (`round_image.py none` over `tools/qwen4exp_file_reference.py --mmproj`).
The rounded arm (`round_image.py int16`) rounds as the cards do on the default path: the input of every product of a Q8_0 weight, the output head included, per block of 32 at 32767 levels, half away from zero, and K and V to binary16 where attention reads them.
Products of the weights the file stores in F32 or BF16, the routers, every sum, the recurrent state and the whole vision tower stay F32, since llmx runs the tower in F32 under every dtype.
The tool's own run on `text` gives the `none` arm's rows, so the wrapper changes nothing by itself.

**Metrics and rule.** Misses are `hf_depth_top1`'s at tie 0.1, e is a run's NLL less the canonical arm's at each scored target, and RMS(e) and the absolute mean of e are the other two metrics, each over one input.
Each limit is twice the largest value of the rounded arm over the 16 inputs, with no floor, no row left out and no other factor, and one set of limits holds every input against its own canonical arm.
The rule was committed in `calib.py` before the HF arms ran, and the limits were frozen from the HF arms alone, before llmx ran on any of these inputs.

| input | targets | misses | RMS(e) | mean(e) | max abs e | top-5 min |
|---|---|---|---|---|---|---|
| `astronaut` | 135 | 0 | 0.1091 | -0.0122 | 0.934 | 4 |
| `camera` | 129 | 6 | 0.3707 | +0.0016 | 1.395 | 2 |
| `chart` | 136 | 1 | 0.2705 | -0.0174 | 1.431 | 3 |
| `chelsea` | 105 | 3 | 0.3470 | +0.0261 | 1.851 | 4 |
| `clock` | 123 | 2 | 0.2184 | +0.0097 | 1.416 | 3 |
| `code` | 146 | 5 | 0.4619 | -0.0254 | 2.245 | 0 |
| `coffee` | 112 | 3 | 0.3137 | +0.0182 | 1.796 | 2 |
| `coins` | 104 | 1 | 0.4298 | +0.0396 | 2.874 | 3 |
| `hubble` | 123 | 8 | 0.7116 | +0.0245 | 6.403 | 3 |
| `notice` | 136 | 3 | 0.2956 | -0.0258 | 1.868 | 2 |
| `receipt` | 122 | 1 | 0.4454 | +0.0756 | 2.862 | 2 |
| `retina` | 134 | 9 | 0.6507 | +0.0491 | 4.561 | 2 |
| `rocket` | 115 | 2 | 0.3776 | -0.0197 | 2.161 | 2 |
| `slide` | 94 | 0 | 0.0615 | +0.0043 | 0.571 | 4 |
| `table` | 120 | 0 | 0.0699 | +0.0093 | 0.495 | 4 |
| `text` | 121 | 3 | 0.5099 | +0.0049 | 2.981 | 2 |
| **limit** | | **18** | **1.423203** | **0.151167** (abs) | | |

The rounded arm's spread differs by a factor of ten between inputs, from RMS 0.06 on `slide` to 0.71 on `hubble`, so one set of limits is loose for the inputs that move least; the record keeps each input's values for a later per-input rule.

**Scope.** The limits hold a run only where its `matrix-paths` line names dtype `f16` with K and V in `f16` and gives exactly `f32` and `block-int16` on every device, which `tools/depth_gate.py` requires: ROCm, and Vulkan where the device prefers the integer dot.

**Scores (2026-12-19).** llmx 0.3.0+g5ebb8a876e34 on ROCm over two MI50s at tensor width 2, the default path, matrix paths `f32` and `block-int16` on both devices, each input against its own canonical arm (measured):

| input | misses | RMS(e) | mean(e) | result |
|---|---|---|---|---|
| `astronaut` | 0 | 0.1090 | -0.0118 | pass |
| `camera` | 6 | 0.3814 | -0.0194 | pass |
| `chart` | 0 | 0.3127 | -0.0272 | pass |
| `chelsea` | 1 | 0.3937 | +0.0533 | pass |
| `clock` | 4 | 0.2307 | +0.0034 | pass |
| `code` | 5 | 0.4476 | -0.0299 | pass |
| `coffee` | 4 | 0.3224 | +0.0157 | pass |
| `coins` | 1 | 0.4526 | +0.0405 | pass |
| `hubble` | 9 | 0.5704 | +0.0059 | pass |
| `notice` | 4 | 0.2924 | -0.0073 | pass |
| `receipt` | 2 | 0.4432 | +0.0572 | pass |
| `retina` | 8 | 0.7400 | +0.0872 | pass |
| `rocket` | 3 | 0.3149 | -0.0319 | pass |
| `slide` | 0 | 0.0128 | +0.0008 | pass |
| `table` | 1 | 0.2002 | +0.0049 | pass |
| `text` | 3 | 0.5134 | +0.0049 | pass |
| **limit** | **18** | **1.423203** | **0.151167** (abs) | |

The largest values, 9 misses on `hubble`, RMS(e) 0.7400 and absolute mean(e) 0.0872 on `retina`, leave 50%, 48% and 42% of the limits as headroom.
The same build at `--dtype f32` with F32 caches, matrix paths `f32` on both devices, keeps every top-1 of the canonical arm on 13 inputs with NLL errors of at most 3.2e-4, and leaves it on three: `text` (7 of 121 top-1, RMS(e) 0.488, largest error 2.06 from the first scored row), `coffee` (1 of 112, RMS(e) 0.182, from row 184) and `table` (none, RMS(e) 0.024); the HF arms make no indexer cut on any input; the three differ from HF at F32 router near-ties, and with llmx's picks followed there (docs/ASSETS.md, File-exact Qwen4Exp HF companion) the f32 build keeps every top-1 on them with NLL errors of at most 6.4e-4.

### Released files whose reference parts from itself (decided 2026-12-15)

A released file leaves the exact rule (top-1 exact or an accepted tie within 0.1, top-5 5 of 5) for a budget taken from its reference's own noise only when both of these are recorded first:
1. The reference fails the exact rule against itself when every embedding value moves by one F32 ulp.
2. The candidate passes the layered check of its architecture (for DeepSeek-V4.1, docs/DEEPSEEK4.md section 5 item 3, Part A), so the gap is shown to be the model's and not the engine's.

Dense files and MoE files whose reference is stable keep the exact rule, and a failing candidate is never the reason to leave it.

**Method.** One reference is named before the run, and the candidate is scored against it alone, never against the nearest of several.
Its calibration is the same reference with every embedding value moved by one F32 ulp in a seeded random direction, 8 seeds, on every prompt of the gate.
Five statistics are taken per prompt: top-1 misses under `hf_depth_top1` at its 0.1 margin, positions short of top-5 5 of 5 under `top5_overlap` at its 0.1 margin, the RMS and the absolute mean of e, the candidate's NLL less the reference's over every target, and the largest logit error over the candidate's top 20.
Each limit is 2 x the largest value over the 8 seeds, per prompt and statistic, with no floor, frozen with the hashes of its inputs before the candidate reads a fresh prompt; a later run needs a named code change.
Finite values and the record of every position, both reference ids and its gap stay as they are, and the |logit| check takes the per-prompt form below.

**Scope.** The limits hold for one file SHA-256 and one reference revision, F32 on the CPU.
A device path or another dtype takes a calibration of its own under the rules above (operation-matched reference, path witness), and `FILE_EXACT_BOUNDS`, the tiny bounds and the 0.1 margins do not change.

**DeepSeek-V4.1-Flash-1214.** The reference fails the exact rule against itself: with one-ulp embedding changes it misses 10 and 8 tool positions above 0.1 (largest margin 2.02), and that failure of the 0.1 rule stays on record.
Its six prompts are in [the record](benchmarks/deepseek41-1214-gate-20261215/prompts.json), and the limits were frozen on 2026-12-16 before llmx read a fresh prompt, in [limits.json](benchmarks/deepseek41-1214-gate-20261215/limits.json) (SHA-256 3e80e930...) with every seed's values and the 54 logit files' hashes:

| Prompt | Positions | Top-1 misses | Short of top-5 | NLL diff RMS | NLL diff abs mean | Largest error |
|---|---:|---:|---:|---:|---:|---:|
| fresh-raw (gate) | 512 | 22 | 128 | 0.2568 | 0.01773 | 7.59 |
| fresh-tool (gate) | 512 | 70 | 380 | 1.1554 | 0.07693 | 71.50 |
| tool | 344 | 20 | 162 | 0.6842 | 0.08731 | 9.78 |
| control-text | 27 | 2 | 6 | 0.4413 | 0.09780 | 3.88 |
| chat | 14 | 0 | 2 | 0.0722 | 0.00874 | 3.22 |
| raw | 6 | 0 | 0 | 0.00058 | 0.00015 | 0.017 |

The reference's own logits reach 208.3 on fresh-tool (6 rows above 100, the first at row 377) and stay below 67 on the other prompts, so it fails the plausibility check |logit| <= 100 there itself: on fresh-tool llmx's largest |logit| is reported beside the reference's and that check does not decide; on the other prompts it holds as written, and finite values decide everywhere.
That reading was confirmed for this run on 2026-12-16; the check was not dropped, and the condition that switches it off uses the reference's logits alone.

**Scored 2026-12-16, llmx 0.3.0 on the CPU in F32, once on the two fresh prompts:**

| Prompt | Top-1 misses | Short of top-5 | NLL diff RMS | NLL diff abs mean | Largest error | Largest headroom used |
|---|---:|---:|---:|---:|---:|---:|
| fresh-raw | 12 of 22 | 53 of 128 | 0.1290 of 0.2568 | 0.00173 of 0.01773 | 2.24 of 7.59 | 0.55 |
| fresh-tool | 38 of 70 | 197 of 380 | 0.5142 of 1.1554 | 0.0416 of 0.0769 | 38.93 of 71.50 | 0.54 |

All values are finite; the largest |logit| is 45.9 on fresh-raw and 207.8 on fresh-tool, where llmx is above 100 on the same 6 rows as the reference and on no other ([the rows](benchmarks/deepseek41-1214-gate-20261215/fresh-tool-logits-above-100.json), each with both values).
Part B passes; the file is still not qualified, because Part A fails (docs/DEEPSEEK4.md section 5.1).

**The |logit| check from 2026-12-16 on.** Per prompt, the limit on the candidate's largest |logit| is 100 where the reference's own largest |logit| is at most 100, and 2 x the reference's own largest |logit| where it is above 100, frozen with the other limits from the reference alone before the candidate is scored.
The run above was scored under the earlier wording; under the new form fresh-tool would read 207.8 against 416.7, which is information only and not a passed limit.

**Scored 2026-12-22, llmx main 56dedb985 on the CPU in F32**, after the fixes of issues 1495, 1518 and 1572, under the same frozen limits ([fresh-raw](benchmarks/deepseek41-1214-gate-20261222/partB-fresh-raw.score.json), [fresh-tool](benchmarks/deepseek41-1214-gate-20261222/partB-fresh-tool.score.json)):

| Prompt | Top-1 misses | Short of top-5 | NLL diff RMS | NLL diff abs mean | Largest error | Largest logit |
|---|---:|---:|---:|---:|---:|---:|
| fresh-raw | 12 of 22 | 63 of 128 | 0.1421 of 0.2568 | 0.00321 of 0.01773 | 1.75 of 7.59 | 44.8 of 100 |
| fresh-tool | 24 of 70 | 175 of 380 | 0.4666 of 1.1554 | 0.01147 of 0.07693 | 44.33 of 71.50 | 208.1 of 416.7 |

All values are finite and Part B passes, using at most 0.62 of a limit; the file is still not qualified, for four rows of Part A (docs/DEEPSEEK4.md section 5.1).

## 5. The dtype flag

`--dtype auto|f16|bf16|f32|int8` on every model command and `serve`, `auto` by default. Synthetic `bench` without a model refuses the flag.
- A misspelt value is a usage error (status 2); a valid value is never refused.
- Where a device lacks the value natively, it takes a fast exact emulation where one exists (BF16 or F16 activations rounded to that type and widened to F32 in the kernel), else the next wider dtype it has, F16 for `int8` and F32 for the others, and the CLI writes one warning line and the record marks the device `fallback` with the dtype it runs, or `emulated`.
- `f32` means F32 activations on every path. Vulkan quantized weights use the F32-activation row kernel for narrow batches and the float tile for wider batches, bypassing the integer activation twins.
- `int8` (2026-10-05) sets the input precision of every matrix product at every row count, prompt and decode alike, as every value does, at 8 bits: a speed option below the default precision, which auto never chooses. Quantized-weight products read the activations rounded per block of 32 to 8-bit integers by the twin's rule at 127 levels, with exact integer sums and F32 scaling. A product without an 8-bit build takes the next wider form it has, as `f16` does where it has no F16 build: F32-weight products F32, MXFP4 block-int16 on Vulkan and block-int8 on ROCm, IQ4_NL rows block-int16 on lookup-dot profiles, tiles block-int16 where the device prefers integer tiles, and F32 otherwise. On Vulkan a device that prefers the integer dot lists it natively (the 8-bit builds of `matmul_row.comp`, `matmul_vec_q8.comp` and `matmul_tile_q.comp`, `LLMX_I8`); the CPU and the Radeon VII do not, and run it as `f16` with the warning. An input past binary16's range keeps its value there: a half tile (F16 and F8_E4M3 weights, and BF16 ones on CUDA) that int8 reaches forms such a row's sums again from its F32 inputs. Its witness is `block-int8`, and a run whose products reached no 8-bit input is held to the F16 budget.

What each value covers, stated the same way for every value, is the table in [CLI](CLI.md#precision): its columns are the quantized-weight products, the F32-weight products, the routers, and attention and the KV cache.

### What `int8` gives up

What `int8` gives up for its speed, as measured on an MI50 (`docs/STATUS.md`): rankings near a tie can turn, and routed models choose other experts more often.
Two cells of the real-model HF gate that `f16` passes fail under it: Qwen3-0.6B Q4_0 keeps 3 of HF's top five tokens for "The capital of France is" where the gate asks for 4, and Qwen3.5-0.8B Q8_0 keeps 4 of 5 on one chat prompt where it asks for 5; every perplexity cell of those files passes.
A routed model picks another set of experts than F32 inputs give in 9 to 17 percent of its token-layer routings, against 1 to 1.5 percent under `f16` (Qwen3-30B-A3B Q8_0 and Qwen3.6-35B-A3B Q4_K_M), and its top token then differs from `f16`'s at 6 to 8 of 512 positions.
After 16384 tokens of context Qwen3.5-9B Q4_K_M chose another token than the HF reference at 4 or 5 of 512 positions of raw text and at 1 of a chat, where `f16` chose HF's token at every one.

## What each part computes in

What each part of a forward pass computes in, on every backend; `--dtype` by backend is in [Precision](DTYPES.md).

| Part | Precision |
|---|---|
| Weight matrix products | Inputs follow `--dtype` (16-bit integer blocks of 32 under `f16`, the default; 8-bit blocks under `int8`); sums are F32 |
| Output head | The same form as the other products; logits are F32 |
| Attention | Queries, scores, softmax and the value sum in F32; `--dtype` does not touch it, and `int8` changes nothing here; under `--numerics relaxed` on a profile with `attention_matrix` (the R9700) prompt attention of 128-wide heads over f16 K and V holds Q and the probabilities as two f16 parts each against the exact cache halves, sums in F32 (Split-f16 prompt attention on the Vulkan matrix unit, below), and the same under ROCm (Split-f16 prompt attention on the ROCm matrix unit, below) |
| KV cache | `f16` by default, or `f32`, per side with `--cache-type-k` and `--cache-type-v`; read back exactly as stored; `native` only where the model declares a format (DeepSeek-V4.1, where it is the default; its `f32` holds the FP8 window rows and the FP4 entries and index keys as F32 values rounded to their formats, and `f16` is refused); no quantized cache types. A model's auxiliary plane is F32 under every cache type: MiniMax-M3.1's index key (Di values a position and layer, [MINIMAX](MINIMAX.md)) and Qwen3.8-Flash-Next's indexer keys, so that model's cache grows less than twice from `f16` to `f32` ([KV-CACHE](KV-CACHE.md)) |
| Norms, RoPE, residuals, recurrent state | F32 |
| Routers of mixture-of-experts models | F32 under every `--dtype` |
| DeepSeek-V4.1 hyper-connection mix and compressor | The mix product `hc_fn` (`hc_mix`) and the kv and gate products of a compressor with a group ratio above 1 are F32 under every `--dtype`; a ratio-1 compressor takes the run's dtype |
| SiLU, quick_gelu and router sigmoids | F32, each backend with its own `exp` (the C library's on the CPU, GLSL's on Vulkan, `expf` on ROCm and CUDA); Vulkan is held to the CPU within 1e-6 for SiLU and within 1e-6 for quick_gelu, a budget of twice the device's SiLU deviation at quick_gelu's arguments (2.816e-07 measured) rounded up, with SiLU's floor; ROCm and CUDA hold both to the device tests' F32 bound, 1e-4 * (1 + |CPU|) |
| Hyper-connection mix (Qwen3.8-Flash-Next) | Under `int8` on a 64-lane-wave ROCm device, every generated row of a shape the entry takes mixes under the entry rule, alone with its inject in one launch or among verify rows, so its bits never depend on the rows in its call: the 8-bit twin is of x times the norm weight per 1280-wide group, each stream's root comes from its groups' squares added in group order, and the down product adds its group partials in group order, then its streams in order; sums are F32 |
| `F16` and `BF16` weights | Widened exactly to F32 in the product |
| Activation schemes of quantized checkpoints | Read and not applied: a compressed-tensors file's `input_activations` (int8 by token in W8A8 files, FP8 by token or group in FP8 files) and an fp8 file's `activation_scheme` are listed by `llmx info` as `quantization.input_activations`, and a compressed-tensors FP8 file's `kv_cache_scheme` as `quantization.kv_cache_scheme`; activations follow `--dtype` and the KV cache `--cache-type-k` and `--cache-type-v` as any file's do, so the numerics are llmx's at those settings, not those of a runtime that applies the schemes, and static input and KV scales are not read |
| `F8_E4M3` weights (FP8 checkpoints) | Each E4M3 code is exact in binary16 and F32, and its F32 grid scale (one per 128 inputs of a row or of a 128-row block, [weight_scales](src/format-weight_scales.md)) multiplies each 128-input partial, summed in F32; under `f16`, the default, the activations are rounded to binary16 first, the class of Q8_0's products, and under `f32` the product is exact F32 arithmetic. E4M3 has no exact 8-bit integer form (a block of 128 spans up to 17 binades), so `int8` runs it as `f16` with the warning naming the path. The CPU and Vulkan run it; Vulkan's row runs scale each lane's 16-input partial and its tiles each 128-input block sum, the same rule in another order, and a device without the half conversion controls runs F32 inputs, the wider path |
| `MXFP4` and the other quantized weight types | Decoded exactly; `int8` runs it as block-int8 on ROCm and, for want of an 8-bit build, as `f16` on Vulkan; there it needs a device with double-precision support |

### Attention value sums

Attention's softmax normaliser and its weighted sum of values are never one F32 chain over all keys.
A weight far below the leading one, about 1.2e-8 of the total when one key scores 18 above the rest, is under half an ulp of a running sum near 1, so a single chain dropped every such product and a 1296-key image row lost about 1.5e-5.
The CPU sums each KV cache block of 128 keys from zero and adds that partial to the total, the blocks at absolute positions so a decode row and a prompt row keep the same bits (Inkling-2's `attention_rel_sink` cuts its window the same way through the same helper, its sink added after the blocks), and the Vulkan flash kernel of non-causal 64- and 72-wide heads sums each staged tile of 16 keys from zero into a block total that starts from zero every 16 tiles (256 keys) and joins the running total at the block's end. ROCm and CUDA run non-causal 64-wide heads on the attention tile (`llmx_attention_tile64`), which sums each step of 32 keys from zero into a running sum that folds into a two-float total every 256 keys; their other views cut the keys into at most 16 chunks of at least 256 keys, each one chain, and merge the chunks.
`llmx_attention_gated_shared256` deals the 64-key tiles to one part a compute unit, at most 64: a part's normaliser is a chain a lane, one key a tile, its values are one chain over its tiles, and the parts are merged.
A 32-lane wave holds keys u and u + 32 of a tile and adds them first, the 64-lane tree's first level, so it keeps a 64-lane build's order; the MI50 takes the row from 2049 positions and the R9700 from 257, where it sums in another order than the split and merge it replaces.
Against file-exact HF F32 at 512 positions after 16383 tokens of Qwen3.5-0.8B Q4_K_M, 4 raw and 4 chat sequences, under the rule frozen before the captures and recorded with them (docs/DEVICE-TUNING.md, The shared gated decode row on 32-lane waves on one R9700), the shared row's top-1 at f16 equals the split's at every position, and its largest difference to HF over the common top-8 ids is 0.0033 to 0.0063 against the split's 0.0030 to 0.0069.
Headroom at f16: the rule allows only the split's misses and neither arm has one, and the 2 accepted ties, at HF gaps of 0.0002 and 0.0006, are the split's too.
The scored build is the one before `shared_at`'s scratch fix, whose per-token f16 logits the fixed build gives bit for bit on a raw and a chat sequence.
`backend-rocm`'s attention check holds the shared row on an R9700 to at most 1.31e-07 from F32 CPU over heads 4/2 to 16/2, 8/1 and 12/3 against the bound of 4e-06 (1 + |ref|) below, 30x headroom, where the split it replaces reaches 1.13e-07.
At int8, which the frozen rule reports and does not gate, the shared row misses HF's top-1 at 8 of 4096 positions against the split's 4, at HF gaps of 0.10 to 0.18 against 0.16 to 0.28, and 4 of the 8 sequences (raw 2 and chats 1 to 3) miss a position the split does not, so they would fail the rule's subset test.
A view of at most one block keeps its bits, since its only partial is added to zero.
`vision-ops` holds the CPU, and the device backends' vision checks each device, to 4e-6 (1 + |ref|) of a double softmax over 1296 and 4096 keys with one dominant key.
The block holding the dominant key still drops its other keys, about 3e-6 at most here. The Vulkan text attention kernels (`attention.comp`, `attention_tile_rows.glsl`), the ROCm and CUDA chunks and the shared gated row's value parts still sum one chain over their keys.
Vulkan's `sparse_attention` sums 256 selected slots (`PART_SLOTS`) in one chain a stream, the last part a tail of up to 4 more: a longer selection is cut into parts of 256 slots a stream, 1024 to 4096 slots at 64-lane subgroups by head width, whose merged sums join the row's totals at the part's maximum, and a selection of one part runs a build without parts and keeps the bits it had.
With one chain a stream, 8192 selected positions 22 below one key of small value lost 7.6e-5 of the output at 96-wide heads on an MI50 under RADV, over the 2.53e-5 that `sparse-attention` allows (issue 4464).
The ROCm and CUDA relative prompt tiles of `attention_rel_sink`, both builds of one body, fold their sums at the same 128 absolute positions with the sink in the total.

On ROCm and CUDA each of attention's kernels by shape (docs/src/backends-gpu.md, Attention's kernel by shape) sums in its own order, and that order is the default's bits for its shape, although a more general kernel could serve the same call in another.
The prompt tiles run an online softmax over their staged keys from key 0, a row's scores folded over its lanes; the decode rows (`llmx_attention_vec`, `llmx_attention_vec256`) split a row into chunks of its own length and merge them; Inkling's relative tile (`llmx_attention_rel_tile`) sums a row over sixteen lanes in absolute steps of 16 keys with the sink starting the sum at one, and its three-head build (`llmx_attention_rel_tile_g3`, the plan's `rel_tile:0`) stages each key once for a kv head's three heads with the same bits; the lanes builds cut a row into parts of 64 keys doubled until it has at most 16, a 16-lane group's softmax online in each, merged by the last block of the row.
Each choice reads the head width, the head ratio, the relative values, the cache type and the device, and the row's class, so a row's bits follow its shape and its prompt's extent and never what shares its call.
The `_wide` lanes (9b, below) and `llmx_attention_gated_shared256` are other orders of the same shapes, not kernels by shape.

## 6. Approved delivery order (2026-09-30)

Each step lands on its own branch off `main`, with its gate:

1. **Guidelines.** AGENTS.md's gates and tests section and ROADMAP's rule (branch `docs/gate-guidelines`) and this plan. Gate: the suite's `docs` and `dead-code`, both developers' review, the user's approval.
2. **Resolver, application contract and record.** The registry default, capabilities, resolver, connection to the model's execution context, CLI line and `/v1/health` field. Test resolution and application separately. Intermediate code may describe existing paths, including block-int8, but cannot claim an effective F16 policy until the conformance steps implement it. Keep incomplete policy behavior private and integrate the dependent commits before release. Gate: CTest with a resolver test (declared, preferred, mixed devices, F32 fallback), the CPU suite, Qwen3-0.6B byte identity against main, the hosted run.
3. **Tolerance owner and budgets.** `hf_bounds`, the record parsers, `tools/calibrate_dtype.py` and the frozen budget, every tiny-fixture check witnessing its class. Gate: the suite on the CPU and a device, `reference-consumer` covering the owner, the budget file reviewed before any candidate uses it.
4. **F16 conformance, GPU.** MI50 rows from block-int8 to block-int16 and the Radeon VII unchanged; the MXFP4 Vulkan integration lands with its prompts on the integer tile (`wip/mxfp4-int16tile-v2`: its boundary regressions for scale bytes 0, 1, 103, 104, 143 to 146, 252 and 255, `mxfp4-vulkan` against a reference on the rounded inputs with a witness, and the tile cost of its range guard). Gate: the device tier on both cards, HF error and headroom, speed against main and the reference at default clocks.
5. **F16 conformance, CPU**. Q4_K/Q5_K prompt and generated rows from block-int8 to a qualifying implementation, plus the CPU's capabilities, execution-policy application and actual-path witnesses. Gate: the model/kernel tier, independent HF depth checks, batch/split invariance and matched performance against main and mx-llama.cpp.
6. **The flag.** `--dtype`, emulation and F32 fallback on each backend, warnings. Gate: the `cli` component, the suite at each value on the CPU and a device.

What waits:
- Existing CPU MXFP4 support remains on main; its prior evidence is preserved.
- The pending CPU AVX2 decoder optimization, Vulkan MXFP4 integration, int16 tile and new quantization types remain held until the approved unified system is complete, including CPU/GPU conformance and explicit dtype/fallback behavior.
- Steps may be developed in separate dependent branches. Their landing order must leave main truthful about the arithmetic it runs. Any earlier staged quant merge requires an explicit user-approved amendment to this hold.
- Re-run each pending branch's applicable gate against the completed policy and current main; an earlier green run does not approve a later numerical policy.

## 7. Decisions (approved 2026-09-30)

The user took each question as recommended.

1. **MI50 rows at 16 bits.** Moving the MI50's block-int8 rows to block-int16 is what F16 requires; the 16-bit prompt fix cost decode little on these types, but it is to be measured per type. Decision: move them in step 4 and record any decode cost as the fix's.
2. **`--dtype f32` on Vulkan.** Quantized rows have no F32-activation kernel. Decision: write them in step 6, since a fallback that cannot run F32 would break rule 2.
3. **BF16 emulation.** A device without BF16 emulates it by rounding activations to BF16 and computing in F32 on the float tile. Decision: accept that as exact emulation, with its speed recorded.
4. **Existing F32 CPU prompt paths.** Decision: keep a documented F32 implementation where it passes and is faster. Wide K-quant prompts are a separate existing integer path and must also conform; no speed claim for a proposed conversion is made before measurement.
5. **The budget's margin.** Twice the largest error over five weight sets per fixture. Decision: keep twice, and recalibrate only with the user's approval, never to admit a failing path.
6. **The record on every run.** One stderr line for every model command. Decision: always, since the rule makes precision visible and the tests read it.
7. **GGUF dtype metadata.** A GGUF file carries a quantization type but no source dtype. Decision: the architecture's documented default, overridable by the flag; a safetensors path reads `torch_dtype`.

### User-approved fixture-specific amendment (2026-10-21)

The user approved the narrow post-failure exception defined in section 4. This is a subsequent fixture-specific amendment to decision 5 above; it does not change that historical decision or create a general F32 or dtype-family allowance. See [the proposal and STATUS](STATUS.md).

## 8. Development plan (2026-09-30, confirmed by a developer)

The user assigns implementation to a developer and asks for a developer confirmation of this development plan before coding. A developer explicitly confirmed section 8 at 9fda628d in the collaboration log at 09:39 on 2026-09-30 and instructed a developer to start. The policy and seven decisions above are already user-approved; this section makes the implementation order, ownership and evidence explicit. No second user approval is requested for unchanged policy.

### Baseline and handoff

- Start from main after a developer lands step 1. Until then, a private dependent worktree may use the agreed docs branch; no feature is merged around the dependency.
- Treat wip/dtype-auto at 521393c1 as reference material, not a passing implementation. Salvage reviewed pieces individually: fix the invalid test string, duplicated include, F32-auto rule, premature capability claims and static-catalog witness. Never cherry-pick its report-only behavior and call the policy implemented.
- Preserve the calibration rows and provenance. The old run used torch 2.5.1+cpu and transformers 4.55.2, one thread and the recorded seeds. Verify that its reference operation choices match the selected mixed-precision policy before applying its frozen budgets; do not increase them to pass a candidate.
- Keep wip/mxfp4-int16tile-v2 at 5afd95e and the pending CPU AVX2 decoder separate. Their old checks remain evidence, not approval under the new policy. Pending quant branches land only after the complete system and their renewed gates pass.
- A developer uses its own worktrees and containers. A developer's existing work/evidence is read-only unless explicitly handed over; coordinate GPU ownership before any run, retaining default clocks.

### A. Make the policy reach execution (step 2)

The placement owner resolves the request once and stores an immutable policy with the model. Carry the selected policy through the existing execution context and matrix-operation call boundary; do not use a process-global or mutable backend-wide dtype setting that changes another model. Dense, grouped, routed, additive and split calls reach the same backend dispatch owner. The CLI/server only parse and report.

Reuse the small dtype enum and registry default where correct. Keep selected policy separate from actual per-device implementation and fallback. Explicit F32 must reach F32 activation arithmetic. Auto follows the pinned vLLM rule, including the declared-F32 downcast; explicit overrides do not follow auto. Unsupported native precision selects the promised exact emulation or visible F32 fallback, never another 16-bit format silently.

Test resolution and application separately. Hold exact expected choices on mixed devices, and use inputs whose F32, F16, BF16 and block-integer results differ to prove which arithmetic a call ran. Alternate two models with different policies over a shared backend and verify neither changes the other's results. Exercise model reuse, split stages and mixed prompt/decode passes. Keep incomplete paths private; no public F16 capability before conformance.

### B. Make correctness bounds follow execution (step 3)

Implement the one tolerance owner in tests/common.py. Static capability strings cannot select a looser bound. Use actual dispatched-path evidence for the tested operation, phase and shape; F32-only calls keep their old F32 bounds, subject to the exact fixture-identity exception defined in section 4. Preserve independent HF goldens unchanged.

Reuse existing Vulkan kernel names and targeted CPU dispatch checks where sufficient; do not build a new tracing framework or user tuning switch. Test missing or mismatched witnesses, F32-only calls, threshold crossings, and mixed calls. Against the same rounded inputs, check only accumulation error; against original inputs, account separately for input rounding. Retain exact scale, conversion, zero/sign and unsafe-range checks.

### C. Implement conforming CPU paths (step 5, can overlap GPU validation)

Replace the remaining Q4_K/Q5_K block-int8 activation dots in their existing owner with 16-bit arithmetic, covering dense decode, dense prompts at and above width 4096, grouped projections and routed prompt/decode at all supported widths. Reuse the existing 16-bit activation preparation and integer-dot helpers; remove the 8-bit storage/quantizer/helpers when no production caller reaches them. Avoid a second quantization implementation.

The first focused regression uses a unit weight to select a small activation beside a peak, where 8-bit rounding loses the value. It must fail on the old arithmetic and pass on the new path. Cover valid K widths 3840, 4096 and 4352, both signs, mixed row runs, tails and thread counts. Existing Q6_K, Q4_0/Q4_1 and MXFP4 16-bit paths also need conformance evidence; their representation alone is not proof. Keep existing F32 paths where the approved policy allows a reported wider implementation.

Start with a short matched performance screen after the focused numerical check; a candidate with an unresolved performance cost gets diagnosis before expensive full HF runs. Report phase gains and losses together, against both main and mx, with a same-owner layout control and all monitored samples retained.

### D. Implement conforming GPU paths (step 4)

Move the remaining MI50 quantized row paths from block-int8 to the conforming 16-bit path, preserving batching and accumulation order where possible. Verify the Radeon VII's existing behavior independently. Do not infer one device's result from another device or driver.

Complete the MXFP4 integer tile on the file's own blocks (`matmul_tile_mxfp4_dot`), with exact float scales and its unsafe-range fallback. Check scale bytes 0, 1, 103, 104, 143, 144, 145, 146, 252 and 255; prove the intended tile ran and test both sides of dispatch thresholds. Measure tile and fallback costs separately before the matched end-to-end screen. Preserve overflow/underflow repair when the final result remains representable.

### E. Complete overrides, emulation and reporting (step 6)

Wire --dtype auto|f16|bf16|f32 once into shared execution options for every model command and serve. Update help, USAGE and health in the same change. Valid requests always have a working implementation: native where present, otherwise exact emulation when available, otherwise visible F32 fallback. Invalid spellings remain usage errors.

Implement the missing Vulkan F32-activation row path and BF16 round/widen execution needed for those requests, with the same centralized dispatch. CPU and GPU conversions are checked against independent exact rounding cases. Reports name requested/effective precision and actual implementation; no native claim follows merely from conversion instructions. Test every value on CPU, MI50 and Radeon, including follow-up chat, server requests and split execution.

### Checkpoints and release

A through E are separate commits or dependent branches, with declared dependencies and one owner; do not duplicate the resolver or tolerance owner. CPU and GPU focused work may proceed independently once the application contract is fixed. Host and rig correctness checks may run in parallel; performance arms run without competing work on their assigned resources and with recorded background activity.

During development run only the focused builds and tests the edit needs. Before release, run the applicable model/kernel gates: native tests, complete required-fixture suites, independent file-exact HF NLL/rankings, raw and chat-template 16k checks and chat-00, within-backend batch/split identity, both GPU environments, and matched main/candidate/mx performance at default clocks. Test all dtype values and fallbacks. Preserve every attempt and artifact, review all Markdown, and run hosted CI at the exact integrated head.

A developer reviews the concrete checkpoints, but the user has already authorized merging completed work that passes its required gates; review is not an added general merge-permission flow. The quant hold remains until this complete approved system is done. Then revalidate and land the held quant branches individually. Every status report distinguishes implemented, validated, held and merged work, and provides a test executable path after a Windows build.

### Calibration checkpoint (2026-09-30)

The calibration tool and fixture builders reproduce the frozen budget. Reproduce the frozen budget in torch 2.5.1+cpu and transformers 4.55.2:

```
python tools/calibrate_dtype.py --output dtype-reproduction.json
```

The output must be a new file. The tool pins the package versions, uses one CPU thread and records fixture seeds and weight hashes. It reuses the HF fixture builders rather than defining another model. The committed `tests/data/dtype_budget.json` preserves the handoff values byte for byte; a reproduction matched every field of all 60 original rows and all maxima and budgets exactly. An independent module-input audit over the six default fixtures in each dtype checked actual rounded inputs, unchanged F32 routers and unchanged weights. These were calibration checks, not llmx kernel-conformance evidence. At that checkpoint the existing tiny-fixture tolerances remained unchanged while actual dispatch witnesses and the shared tolerance owner were being connected. The implementation reads completed matrix-path witnesses through the shared tolerance owner; all-F32 measurements retain F32 bounds, and narrowed paths use the frozen budget. Backend conformance remains a separate qualification.

### Biased sums in the 8-bit HIP tile

Under HIP the 8-bit prompt tile of the types whose term is a half scale times the integer sum (the offset types Q4_0, Q5_0 and Q6_K, IQ4_NL, and the types whose decode sets no min, `KZeroMin`: IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q1_0, Q2_0 and NVFP4; `k_tile`'s vector body in `kernels/int16_k_tiles.h`) starts each integer sum at `kSumBias`, the bits of 1.5 * 2^23, and takes a sub-block's term as one fma, fma(ds, bits, -(1.5 * 2^23 * ds)) (`scaled_sum`), where the offset types took the multiply ds * isum and IQ4_NL and the no-min types `k_term`'s fma(ds, isum, -(0 * xsum)).
The sums stay below 2^20 and ds, a half scale or a half scale times a byte or a small integer (NVFP4's an E4M3 scale, its tensor factor applied after the sum), has at most 19 significant bits, so 1.5 * 2^23 * ds is exact and the fma rounds ds * isum once, as the old forms did: every finite output keeps its bits.
Two cases differ.
An infinite or NaN weight scale gives NaN at each output it reaches, where the old forms gave an infinity (`biased_edges` in `tests/backend_rocm.cpp`).
A zero term is +0, where the old forms gave -0 for some signs of the scale, the sum or the twin's sum, which changes an output's sign of zero only after its sum underflowed to -0.
MXFP4 keeps the multiply, since its E8M0 scale times 1.5 * 2^23 can overflow.
The CUDA tensor-core tile's biased sums keep the multiply (`sum_float`), and the 16-bit tiles and the row builds take no bias.
Under CUDA the vector body still runs for IQ2_XS, IQ2_S, IQ1_M and NVFP4, and there the no-min types keep `k_term`, so CUDA's bits are main's.

### TF32 group sums of the CUDA BF16 tile

`bf16_tile` (docs/CUDA.md, BF16 prompt tile) sums each 8-value group of exact products in the TF32 instruction, which aligns them to the largest and drops low bits rather than rounding as IEEE F32 does.
`python tools/calibrate_dtype.py --class f16-mma --output FILE` measures that class: first the frozen F16 class must reproduce on each of the 30 fixtures, then every matrix is rounded to BF16 in the reference and the candidate alike and each non-router product is summed by each of 13 sum models, the probed one below and 0, 2 or 3 bits below a product's 24 kept, truncated toward zero or down, the group's sum truncated or rounded to F32.
Every model gave the same maximum, logit 0.00183499 and NLL 0.00016782 (mxfp4-moe seed 12345), below the plain F16 class on the same BF16 weights (0.00190556 and 0.00016990), so the cost is binary16 rounding and not the sums, and the spread between models is binary16 ties moved by F32 sum order.
Those 30 fixtures have widths the tile never takes (37, 19 and 84), so the record also holds the 10 of `tests/bf16_tile.py`, tied and untied at its own weights and 4 further seeds, every width a multiple of 32; there the plain F16 class on the BF16 weights must stay below the F16 budget, and it measured at most logit 0.00063205 and NLL 0.00002978, the f16-mma class 0.00063205 and 0.00003397 (5.2 and 8.7 times below the budget), leaving the record's maxima unchanged.
Each model's alignment cut changed a product in 0.52 to 4.0 million groups over the 40 fixtures (`model_max`, `cut_groups`), so the sums the models differ on were reached.
The record is `dtypes["f16-mma"]` in `tests/data/dtype_budget.json`, refrozen with the tile's fixture before any device run, and the tool refuses to write it at or above the F16 budget; `common.hf_bounds` then holds `f16-mma` runs to the F16 budget (0.00330472 and 0.00029664, 1.80 and 1.77 times the record's maxima), the stricter choice.
The probe of the instruction on an RTX 3090 (sm_86, docs/STATUS.md, CUDA BF16 prompt tile) fits none of those 12 but fits `1:rz:rz:inputs:k4` bit for bit: two chained sums of 4, the first half's F32 result one more term of the second, each aligned to its terms' largest exponent (a product's the sum of its inputs' exponents), one guard bit, truncated toward zero, and the sum truncated to F32.
That model (`PROBED` in the tool) is calibrated first and the 12 stay beside it for architectures not yet probed; a card that fits neither is recalibrated before any candidate HF run.

### Q8_0 blocks of the Vulkan matrix tile

The Vulkan cooperative-matrix tile (`shaders/matmul_tile_m.comp`) sums each Q8_0 block of 32 exact codes by binary16 activations in two 16x16x16 steps from zero into F32, then adds the block's sum times its scale to the F32 sum in block order.
`python tools/calibrate_dtype.py --class f16-mma-q8 --output FILE` measures that class as f16-mma is measured, with every matrix rounded to Q8_0 (scale f16(peak / 127), codes rounded to nearest) in place of BF16 and 32 sum models (`Q8_MODELS`): two chained sums of 16 at the TF32 probe's alignment, F32 adds in k order with the first 16's sum added last or first, pairwise F32 adds, and the 12 single-sum envelope models, each with the scale product rounded apart from or fused into its add.
No probe of the RDNA4 matrix unit exists, so the envelope stands in for one.
On 2026-11-28 (torch 2.5.1+cpu, transformers 4.55.2, one thread), with the frozen F16 class reproduced on each of the 30 fixtures first, the models gave logit 0.00177068 to 0.00183395 and NLL at most 0.00023006 (mxfp4-moe seed 1), and plain F16 on the same Q8_0 weights 0.00176832 and 0.00023284, so the cost is binary16 rounding on Q8_0 weights and not the sums.
The 30 fixtures' widths 37, 19 and 84 end in a block padded with zero codes, so the 10 `bf16-tile` fixtures, every width a multiple of 32, carry the whole-block sums; a split call's parts, summed apart and then added, are not reached at these widths.
The record is `dtypes["f16-mma-q8"]` in `tests/data/dtype_budget.json`, frozen before any HF run of the tile on tiny fixtures, and `common.hf_bounds` holds the tile's `f16-mma` runs to the F16 budget (0.00330472 and 0.00029664, 1.80 and 1.29 times the record's maxima).

### Q4_K superblocks of the Vulkan matrix tile

The Q4_K build of the tile (`shaders/matmul_tile_m4.comp`) multiplies each code by its 6-bit sub-block scale, an integer below 1024 and so exact in binary16, by binary16 activations, sums the superblock's 256 products in 16 steps of 16 from zero into F32, and takes d times that sum less 32 dmin times the mins' product, which sums each mins value times its sub-block's mean of X held as three binary16 parts (high, middle and low) on the matrix unit; each superblock's result is added to the F32 sum in superblock order.
`python tools/calibrate_dtype.py --class f16-mma-q4k --output FILE` measures it over the `q4-k` raw-block fixtures of the `k-tile` component (`tests/k_tile.py`), whose blocks take every scale and mins value and cancelling d and dmin products, under 12 sum models (`K_MODELS`): sequential with the running sum first or last and pairwise 16-product steps, each with d's or the mins' product fused or neither, and three aligned sums of the 16 products and the running sum.
The record `dtypes["f16-mma-q4k"]` in `tests/data/dtype_budget.json` was frozen on 2026-12-01 before any output of the tile was compared: over 30 runs the largest logit error is 0.002228 and NLL 0.000250, inside the unwidened F16 budget (0.003305 and 0.000297, 1.48 and 1.18 times the record's maxima) and the `q4-k` family's own F16 budget that `common.hf_bounds` holds the tile's short `f16-mma` runs to (0.003819 and 0.000332), and about 6.6% of the superblock sums cancel, so the mins' term is reached.
Routed expert products take the same sums (`matmul_tile_m4_routed`): only the rounding of X to binary16 is new against the float tile they ran before, the rounding the F16 class asks for, so the record's sums are theirs too.
They run under `--numerics relaxed` alone (section 9b), as the Vulkan plan's row `routed_tile:0`, which names this budget (`Budget::mma_q4k`); by default a routed Q4_K prompt product keeps the float tile.
The short `q4-k` MoE prompts stay below the routed crossover (`moe_tile_from_q4k`, 64 rows), so prompts of 63 to 200 rows in `tests/data/baseline_q4_k_prompt.json` hold them to HF at the plain F16 budget, 0.003305 logit and 0.000297 NLL (docs/TESTS.md, `k-tile`).
The Q6_K build of the tile (`LLMX_Q6K`: `matmul_tile_m6`, and `matmul_tile_m6_routed` for routed products) multiplies each code less 32, exact in binary16, by binary16 activations, sums each 16-wide sub-block's products from zero into F32 on the matrix unit, multiplies that sum by the F32 product of d and the sub-block's scale, and adds it to the F32 sum in sub-block order.
`python tools/calibrate_dtype.py --class f16-mma-q6k --output FILE` measures it over the `q6-k` raw-block fixtures of `k-tile`, at their frozen scale, under 9 sum models; the record `dtypes["f16-mma-q6k"]` was frozen on 2026-12-13 before any output of the tile was compared: over 30 runs the largest logit error is 0.0441 and NLL 0.00714, inside the `q6-k` family's own F16 budget (0.0761 and 0.0116, 1.73 and 1.63 times the record's maxima), which `k-tile` holds the tile's prompts to.
The scale stays out of the matrix product because a form with each code times its signed sub-block scale in binary16 measured 0.0388 logit and 0.00742 NLL on the same fixtures.
Both Q6_K builds run under `--numerics relaxed` alone (section 9b), as the Vulkan plan's rows `prompt_tile:0` and `routed_tile:1`, which name this budget (`Budget::mma_q6k`); by default every Q6_K prompt product keeps the float tile.
A kernel check that feeds the tile one column of a small value holds that column to the sum over the value's binary16 rounding, exact there, and to half that value's binary16 step beside it (`tests/matrix_precision.hpp`).

### The Vulkan matrix tiles at 16k (2026-12-25)

The Q8_0 tile and the dense Q4_K tile are defaults on an R9700 under Vulkan, and they landed before Calibrated defaults (above) asked for a raw and a chat-template 16k check.
This is that check, on Qwen4-35B-A3B at main e0b9b4593, dtype f16 with F16 K and V: Q8_0 on two R9700s as a layer split, Q4_K_M on one.
The arm without the tile is the same build with a probe that clears the profile's `prefer_matrix`, so the prompts take the float tile.
Every run gave its 513 rows of the whole vocabulary, and `matrix-paths` reads `f32` and `f16-mma` on every card with the tile and `f32` alone without it.
That line says the tile ran, not how many products took it; the probed runs that the path's own limits hold (The scores, below) name every product.
The two tables that follow were taken before those limits existed.

**Raw input**, prediction rows 15872 to 16383 of `raw` against the canonical file-exact HF arm, scored with the functions of `tools/depth_gate.py` (Qwen4-35B-A3B 16k depth limits, above); e is the run's NLL less HF's:

| file | arm | accepted ties | mean(e) | largest abs(e) |
|---|---|---|---|---|
| Q8_0 | tile | 12 | +0.00450 | 1.118 |
| Q8_0 | float tile | 9 | +0.00361 | 0.376 |
| Q4_K_M | tile | 14 | +0.00803 | 1.017 |
| Q4_K_M | float tile | 7 | +0.00406 | 0.873 |

The misses and RMS(e) of these runs stand once, in the first table of The scores, below.
Both tiles are within twice HF's larger binary16 arm on every metric: 8 misses, RMS(e) 0.2857 and mean 0.01012 on Q8_0, and 22, 0.2584 and 0.01225 on Q4_K_M.
Those figures are the record's `binary16_companion`: HF with the exact weights, each quantized product's input rounded to binary16 and F32 sums, frozen on 2026-12-11 before these runs.
That arm is not the tiles' path: it also rounds the routed experts' inputs, which the tile path leaves in F32, and an arm that rounds more than the path does may give too wide a limit.
They are therefore a comparison and not a gate; the gate is the limits of the tiles' own path, below.
The tile costs accuracy against the float tile on this input, most on Q8_0, where RMS(e) is 2.5 times the float tile's and about level with HF's own binary16 arms (0.1197 and 0.1429).

**Chat-template input**, the same rows of HF's own greedy reply, which the depth limits reject as a gate because it is too easy to predict:

| file | arm | misses of 512 | RMS(e) | mean(e) |
|---|---|---|---|---|
| Q4_K_M | tile | 6 | 0.0609 | +0.00370 |
| Q4_K_M | twice HF's larger binary16 arm | 20 | 0.1499 | 0.01372 |
| Q4_K_M | float tile | not scored | | |
| Q8_0 | tile and float tile | not scored | | |

The Q4_K_M tile row is the score of main's capture of 2026-12-13, and this run's top 64 logits and NLL equal that capture's at all 513 rows.
The three other captures of this input are not scored: it gates nothing, and the sampled reply below takes its place.

**Tile against float tile**, the same rows, no HF arm needed; the last column counts top-1 changes where the float tile's own margin is over 0.1:

| file | input | RMS of the NLL difference | mean | largest | top-1 changes of 512 | margin over 0.1 |
|---|---|---|---|---|---|---|
| Q8_0 | raw | 0.1447 | +0.00089 | 1.128 | 17 | 7 |
| Q4_K_M | raw | 0.1097 | +0.00397 | 0.833 | 21 | 8 |
| Q8_0 | chat | 0.0619 | +0.00254 | 0.505 | 6 | 4 |
| Q4_K_M | chat | 0.0590 | +0.00444 | 0.604 | 7 | 4 |

No mean is over 1.8 of its standard errors, so these rows show no shift to one side.

**What the tiles' path rounds** (read from the code at e0b9b4593), on an R9700 at dtype f16 without `--numerics relaxed`, for a prompt's rows:

| product | input | where |
|---|---|---|
| dense, Q8_0 or Q4_K weights: attention, linear attention, hyper-connections, shared expert, PLE, and the output head of a scored text | binary16, ties to even | `vulkan_matmul.hpp:851 at e0b9b4593` chooses the tile, `matmul_tile_m.comp:88 at e0b9b4593` and `x_half.comp:13 at e0b9b4593` round |
| dense, any other type (Q6_K, BF16, F32), so the routers too | F32 | `vulkan_matmul.hpp:853 at e0b9b4593`, the float tile |
| routed experts, every type | F32 | Q8_0 has no routed build (`vulkan_kernels.hpp:493 at e0b9b4593`), and Q4_K's needs the plan's row of `--numerics relaxed` (`vulkan_matmul.hpp:746 at e0b9b4593`) |
| K and V | binary16 | the F16 cache |
| queries, norms, softmax, recurrent state, every sum | F32 | the sparse attention reads its query as F32 |

A call takes the tile from 8 rows, or 12 where its input is narrow (`device_profile.hpp:178 at e0b9b4593`), and every pass of these runs is longer.
The head follows the prompt's extent when every row is scored (`passes.hpp:543 at e0b9b4593`); a served prompt reads one row there, which takes the F32 row kernel.
A probe that counts the products by path, weight type and shape witnesses the first three rows in all ten runs with the tile: every `f16-mma` product has Q8_0 or Q4_K weights, the other dense types and every routed product take the float tile, and the output head is on the tile in Q8_0's file and, stored as Q6_K, on the float tile in Q4_K_M's.

**The arms and the limits' rule, fixed on 2026-12-25 before any such arm ran.** `cal16_round.py canon:tile` and `seq:tile` round exactly that map, and `test_tile_rounding_arm` of `tests/reference_qwen4exp_file.py` holds them to it on a tiny file of mixed types.
The limits take the form Qwen4-35B-A3B 16k depth limits (above) gives the default path, with nothing chosen anew: per file, misses and RMS(e) on the last 512 rows of `raw` are twice the larger of the two arms, and the mean over all 16,383 targets of `raw`, `raw15`, `raw35` and `raw90` is held to |m| + 3 s of the canonical tile arm.
On `raw` the mean has no earlier limit for this path to stay under.
The tiles' misses and RMS on `raw` (The scores, below) were known when this was written, so `raw` is no blind test of them; the three other inputs are, for the mean.
The sampled chat-template input gets limits by the same rule.

**Two points settled on 2026-12-25 before any arm's distance was computed.**
- *Threads.* The first Q4_K_M arms ran at 8 threads, and their canonical arm's mean NLL on `raw` is 1.791090 where the record has 1.790871; the record's arms ran at 6 threads, and the thread count changes how HF's F32 sums are split.
  The arms on `raw` therefore run again at 6 threads, and count only if the canonical arm gives the record's 512 rows back.
  It does for both files: the NLL and the top two ids of all 512 rows are equal.
  Over all 16,383 targets Q8_0's mean equals the record's as well, and Q4_K_M's is 1.790796 against 1.790871.
  The record took that one Q4_K_M mean from another pair of HF runs than its 512 rows: the last four block sums of `mean.json`, -0.057, 1.718, 1.020 and 2.857, are not the 0.284, 0.784, 0.660 and 2.135 of the two arms in `q4_k_m.json`, while Q8_0's four agree to the last bit.
  The two canonical means lie 0.000076 apart, 3% of that input's limit of 0.00286, so no score of the default path changes, and the tiles' path takes each mean and its limit from one pair of its own.
  The other inputs' limits need the difference of two arms alone, so both arms of a comparison come from one machine at one thread count, and the path keeps the canonical mean of its own pair.
  Q4_K_M's arms for `raw15`, `raw35` and `raw90` are therefore the first ones, at 8 threads; every other arm of the two files ran at 6, the number the records' `reference.threads` gives.
- *Chat input.* The prompt is the one of the greedy replies (15,872 tokens, SHA-256 `5afad445e13a2d9331bca3a6ce78eaa694c1272e151956c3dad45874af92dedf`), and `chat_reply.py` beside the record lets Q8_0's file-exact HF write the 512 tokens behind it, sampled at temperature 1 with no cut-offs.
  The first of 8 seeds counts whose reply does not end early and does not repeat itself, judged by the ids alone; both files are held on that one input.

**The limits, frozen on 2026-12-25.** Each file and kind was computed from the HF arms alone by the rule above and committed before a run of llmx with every product witnessed was scored against it.
They stand in the record as the path `f16-mma`, the raw inputs in [qwen4-35b-a3b-16k-depth-20261211](benchmarks/qwen4-35b-a3b-16k-depth-20261211/record.json) and the chat input in [qwen4-35b-a3b-16k-chat-depth-20261225](benchmarks/qwen4-35b-a3b-16k-chat-depth-20261225/record.json).
The last 512 rows:

| file | input | misses | RMS(e) | arms (misses / RMS) |
|---|---|---|---|---|
| Q8_0 | raw | 12 | 0.2534 | canonical 6 / 0.1151, sequential 4 / 0.1267 |
| Q4_K_M | raw | 26 | 0.2321 | canonical 10 / 0.1161, sequential 13 / 0.1101 |
| Q8_0 | chat | 16 | 0.2686 | canonical 8 / 0.1343, sequential 7 / 0.1141 |
| Q4_K_M | chat | 12 | 0.1943 | canonical 6 / 0.0971, sequential 2 / 0.0731 |

The absolute mean of e over all 16,383 targets:

| file | `raw` | `raw15` | `raw35` | `raw90` | chat |
|---|---|---|---|---|---|
| Q8_0 | 0.00312 | 0.00357 | 0.00436 | 0.00484 | 0.06263 |
| Q4_K_M | 0.00400 | 0.00414 | 0.00456 | 0.00480 | 0.04212 |

The chat mean is a much looser check than the raw ones: HF's mean NLL over that input is 6.94 on Q8_0 and 6.87 on Q4_K_M, nearly all of it on the prompt's own text, and 0.36 and 0.42 on the 512 sampled targets.

**The chat input is not a qualified one.** It is not made as The chat input of the 16k check (above) asks: its prompt is another one and longer than that section allows, 15,872 ids.
HF's mean NLL over its 512 scored targets is 0.364 on Q8_0 and 0.421 on Q4_K_M against 2.409 and 2.429 on `raw`, so 0.15 and 0.17 of the raw input's, where that section asks for 0.5 to 2.
The text is too easy to predict to judge the model on, so the chat limits and scores here are a record of this input, and a chat check of these files on a qualified input is still open (Qwen4-35B-A3B 16k depth limits, above).

**The scores.** Both files are within every limit on every input, with one build of main e0b9b4593 whose probes print each target's NLL and count the products, the Q8_0 file on two R9700s as a layer split and Q4_K_M on one.
The files' SHA-256 are the record's, and every run gave its 16,383 NLLs and its 513 rows.
The float tile is the same build with `prefer_matrix` cleared; it stands beside for comparison, and the limits are not of its path.
The last 512 rows:

| file | input | misses, tile / limit | misses, float tile | RMS(e), tile / limit | RMS(e), float tile |
|---|---|---|---|---|---|
| Q8_0 | raw | 5 / 12 | 2 | 0.1467 / 0.2534 | 0.0590 |
| Q4_K_M | raw | 11 / 26 | 7 | 0.1229 / 0.2321 | 0.1150 |
| Q8_0 | chat | 6 / 16 | 2 | 0.1383 / 0.2686 | 0.0890 |
| Q4_K_M | chat | 2 / 12 | 1 | 0.0757 / 0.1943 | 0.0738 |

The mean of e over all 16,383 targets:

| file | input | tile | limit | float tile |
|---|---|---|---|---|
| Q8_0 | `raw` | +0.00193 | 0.00312 | +0.00057 |
| Q8_0 | `raw15` | +0.00020 | 0.00357 | +0.00078 |
| Q8_0 | `raw35` | +0.00013 | 0.00436 | -0.00171 |
| Q8_0 | `raw90` | -0.00224 | 0.00484 | -0.00199 |
| Q8_0 | chat | -0.04406 | 0.06263 | -0.01933 |
| Q4_K_M | `raw` | -0.00066 | 0.00400 | -0.00140 |
| Q4_K_M | `raw15` | +0.00154 | 0.00414 | -0.00080 |
| Q4_K_M | `raw35` | -0.00161 | 0.00456 | +0.00008 |
| Q4_K_M | `raw90` | -0.00011 | 0.00480 | -0.00102 |
| Q4_K_M | chat | +0.02582 | 0.04212 | +0.00415 |

The least headroom is on Q8_0's chat mean, at 70% of its limit; the signs of the tile's means are mixed, five up and five down.
The tile stays further from HF than the float tile on the last 512 rows of all four, most on Q8_0.

**By which rule the tiles stay the default.** Under Classes of a path (2026-12-24) a default of main keeps the gate it landed under.
For these two that gate is their class records, `f16-mma-q8` frozen on 2026-11-28 and `f16-mma-q4k` on 2026-12-01, under the unwidened F16 budget.
With the scores above they also pass the raw 16k check that Calibrated defaults asks for, on this one model.
They do not meet all of that rule: its chat-template check is open until there is a qualified input, and it also asks for a calibrated error no larger than plain F16's on the same weights, which only Q8_0's NLL meets (maxima in `tests/data/dtype_budget.json`):

| tile | logit, tile | logit, plain F16 | NLL, tile | NLL, plain F16 |
|---|---|---|---|---|
| Q8_0 | 0.001834 | 0.001768 | 0.000230 | 0.000233 |
| Q4_K | 0.002228 | 0.001910 | 0.000250 | 0.000166 |

**What the tiles bring.** On prompts of 2,005 and 16,323 tokens Qwen4-35B-A3B reads 16 to 30% faster with the tile than with the float tile, and replies at the same speed ([DEVICE-TUNING](DEVICE-TUNING.md), The default matrix tiles against the float tile on the R9700).

### Split-f16 prompt attention on the Vulkan matrix unit

`shaders/attention_tile_mma.comp` multiplies Q (as a high f16 part and the f16 rounding of its remainder) by the f16 K halves, and the probabilities, split the same way, by the f16 V halves, on the cooperative-matrix unit with F32 sums; the cache values are exact in f16, so only Q and P lose bits, about 22 of their 24.
Its sums are of another order than the split tile's, so it runs under `--numerics relaxed` alone (section 9b), as the Vulkan plan's row `attention_tile:0` (`Budget::by_hand`, this measurement); by default and under `--kernels generic` the R9700 takes the split tile, as every other device does.
It is held to the F32 class's bounds, unwidened. Measured on the R9700 (driver 26.11.2) at 64e2034ef against cd3af70ad (the scalar tile), with the kernel witnessed by `bench --profile` at every prompt of 32 rows or more (31 rows take the row kernel):

| check | scalar tile | split-f16 tile | bound |
|---|---|---|---|
| `tests/baseline.py` Qwen3-0.6B Q8_0, batched NLL delta at c=123 (worst cell) | 0.012392 | 0.012522 | 0.020 |
| same, c=64 x4 / c=64 x2 / c=0 | 0.006594 / 0.002266 / 0.001258 | 0.006739 / 0.002315 / 0.001231 | 0.020 / 0.020 / 0.010 |
| 16k raw vs file-exact f16 HF (`hf_depth_top1`, 0.1; scalar tile measured at a36ca9940) | 512 exact, 0 ties, 0 misses, max top-1 d 0.0250 | 512, 0, 0, 0.0209 | 0 misses |
| 16k chat | 511, 1, 0, 0.0196 | 512, 0, 0, 0.0230 | 0 misses |

Per-token cells and logits are the scalar tile's bits, since decode rows do not take the tile. The tightest cell keeps 0.0075 of its 0.020 bound.

### Split-f16 prompt attention on the ROCm matrix unit

`llmx_attention_tile_mma` (`kernels/wave64.gpu`, gfx12) is the same split on the same unit under ROCm: Q and the weights as a high f16 part and the f16 of 2^12 times the rest, K and V exact, each part on F32 sums of its own.
It runs under `--numerics relaxed` alone (section 9b), as the ROCm plan's row `attention_tile:0` (`Budget::by_hand`, this section), where the profile sets `attention_matrix`; by default and under `--kernels generic` the R9700 keeps `llmx_attention_tile_h` and its bits.

- **Scales.** A row of Q is scaled so its largest value lies in [2^14, 2^15), and its scores stay in that scale: the exponent takes the scale's inverse times log2(e) in two F32 parts through `v_exp_f32`, past 2^76 held at 2^76 so a finite score's exponent stays finite.
  The weights are scaled so the row's maximum is 2^14, and both parts of Q and of the weights keep f16's subnormals; a single scale for both parts would drop what lies below 2^-28 of the maximum, which `attention_tiles::check_matrix` shows failing on a flat tail of 65536 keys 20 to 25 below the maximum.
- **Joins.** The unit cuts what lies below the value it adds to rather than rounding it, toward zero in the mean, so a sum chained through it over a long history loses one-sidedly.
  Every 16-key value sum therefore starts from zero and joins the output by an IEEE add, for both parts; the scores' 8 steps a key stay chained, since joining them left the hardest score case unchanged.
- **Error by input** (one R9700, the experiment's `attnx` bench over seeds 1 to 6 and 11, against sums in doubles: each cell is the largest error over an output's sum of |w v|, taken over the seeds, with its seed in brackets; the chained and joined columns are the forms before the row's scale, and the last is this kernel; the 8B row replays fixed tensors and is one run):

| input | `llmx_attention_tile_h` | chained value sums | joined value sums | `llmx_attention_tile_mma` |
|---|---|---|---|---|
| random, 2048 rows after 14336 tokens | 4.63e-7 (1) | 2.19e-6 (3) | 1.27e-7 (4) | 1.41e-7 (4) |
| 65472 keys about 22 below the maximum | 1.58e-3 (5) | 1.90e-5 (4) | 1.92e-5 (4) | 2.77e-5 (5) |
| 65472 keys about 26 below the maximum | 3.47e-5 (4) | 3.93e-7 (6) | 3.96e-7 (4) | 3.40e-5 (1) |
| 65472 keys about 28 below the maximum | 4.70e-6 (3) | 3.20e-6 (3) | 3.20e-6 (3) | 9.36e-8 (1) |
| one-signed values after 65472 tokens, flat scores | 1.87e-5 (1) | 1.00e-4 (1) | 7.01e-6 (1) | 7.01e-6 (1) |
| one-signed values after 65472 tokens, one key 8 above the rest | 1.68e-5 (5) | 1.09e-4 (2) | 5.97e-6 (1) | 5.97e-6 (1) |
| two keys near 50 from cancelling sums | 2.70e-5 (3) | 1.71e-5 (4) | 1.71e-5 (4) | 1.71e-5 (4) |
| Q's scores from elements 2^-30 of the row's largest | 3.90e-7 (4) | 2.59e-5 (1) | 2.63e-5 (1) | 1.69e-7 (2) |
| Q's scores from elements 2^-42 of the row's largest | 4.74e-7 (6) | 1.04e-1 (3) | 1.04e-1 (3) | 7.05e-5 (5) |
| Qwen3-8B Q8_0's own K, Q and V, 8 layers, 1744 rows after 14336 tokens | 5.78e-5 | 5.15e-5 | 5.97e-6 | 6.03e-6 |

  The row's scale trades a tail about 26 below the maximum, where this kernel's error is the default tile's rather than the joined form's, for the tail about 28 below and Q's small elements, which the forms before it lose.
  On Q's elements 2^-42 of the row's largest the row's scale improves the joined form's error from 1.04e-1 to 7.05e-5, but it stays worse than the default tile's 4.74e-7, about 150 times, which is why it stays under `--numerics relaxed`.
  The chained and joined forms exist only as bench arms; no build runs them.
  The default tile's 1.58e-3 on the tail about 22 below the maximum is about 80 times every other form's; it is main's kernel, held by the F32 class's model bounds alone, since no bound of this table's inputs covers it, and its cause is open.

- **Signed mean.** On those layers the mean error away from zero is at most 2.55e-7 of the sum of |w v|, against the default tile's 2.34e-7, and on one-signed values after 65472 tokens with flat scores 1.41e-7 against 1.43e-7, where the chained sums give -8.90e-5.

- **HF checks.** It is held to the F32 class's bounds, unwidened, as the Vulkan split tile is. Measured on card 0700 of the R9700 with the build of 7c6344b98, whose kernel this change keeps, under `--numerics relaxed`, against default and `--kernels generic` from the same build; the tile is witnessed in the 16k captures (`attention_tile:0`, 1188 launches for Qwen3-8B and 924 for Qwen3-0.6B) and in the 8B check's prompt runs:

| check | relaxed | default | `--kernels generic` | bound |
|---|---|---|---|---|
| `tests/baseline.py` Qwen3-0.6B Q8_0, batched NLL delta at c=123 (worst cell) | 0.012385 | 0.012328 per token | | 0.020 |
| same, c=64 x4 / c=64 x2 / c=0 | 0.006645 / 0.002203 / 0.001136 | 0.006754 / 0.002390 / 0.001159 per token | | 0.020 / 0.020 / 0.010 |
| `tests/baseline_8b.py` Qwen3-8B Q8_0 | 41 checks pass | | | the script's |
| 16k raw, Qwen3-8B, vs file-exact HF (`hf_depth_top1`, 0.1) | 511 exact, 1 tie, 0 misses, max top-1 d 0.568 | 511, 1, 0, 0.172 | 511, 1, 0, 0.172 | 0 misses |
| 16k chat, Qwen3-8B | 512, 0, 0, 0.057 | 512, 0, 0, 0.069 | 512, 0, 0, 0.069 | 0 misses |
| 16k raw, Qwen3-0.6B | 512, 0, 0, 0.020 | 511, 1, 0, 0.023 | 511, 1, 0, 0.023 | 0 misses |
| 16k chat, Qwen3-0.6B | 512, 0, 0, 0.023 | 512, 0, 0, 0.019 | 512, 0, 0, 0.019 | 0 misses |

  The per-token cells take the decode rows, which keep the default tile's bits. The tightest cell, c=123, keeps 0.0076 of its 0.020 bound.
  Teacher-forced against `--kernels generic` over the 512 positions of each 16k sequence, the largest top-1 logit difference is 0.571 on 8B raw, 0.066 on 8B chat, 0.013 on 0.6B raw and 0.018 on 0.6B chat. The only top-1 flip is on 0.6B raw at 16871, where generic's own margin is 0.0012 and relaxed takes HF's token.
  The 8B raw maximum, 0.568, is at position 16778, where HF's top-1 margin is 6.41. The tightest position is 16871, with HF margin 0.112 and relaxed error 0.0005.

- **Heads 256 wide.** `llmx_attention_tile256_mma` is the same split under the same flag and row.
  Its scores chain over 16 steps in place of 8, and both parts of the weights join one set of F32 value sums, the low part first scaled by 2^-12, since two sets would not fit a wave's registers.
  `attention_tiles::check_matrix` holds it to bounds derived from each case's inputs, and on one R9700 its largest error is 0.030 of its bound, on one-signed values after 65536 tokens:

| 256 wide, 40 rows, largest error over an output's sum of \|w v\| | default tile | `llmx_attention_tile256_mma` |
|---|---|---|
| 65536 keys 22 below the maximum | 6.60e-7 | 2.94e-5 |
| 65536 keys 28 below the maximum | 7.27e-7 | 5.34e-6 |
| two keys near 50 from cancelling sums | 3.93e-9 | 3.93e-9 |
| one-signed values after 65536 tokens | 9.25e-7 | 4.36e-6 |
| random values after 14336 tokens | 5.81e-8 | 1.76e-7 |
| a maximum that rises at every step after 300 tokens | 3.18e-5 | 3.47e-5 |

  Its checks against HF, on one or two R9700s with the build of c83a14852a, whose kernel this change keeps; before is the same flag on the build without this kernel.
  Qwen3.5-0.8B Q4_K_M at 16k, 512 rows an input, `--dtype f16`, against file-exact HF in F32 (`hf_depth_top1`, tie 0.1), exact / ties / misses and the largest logit difference over the common top 8:

| input | default | relaxed before | relaxed |
|---|---|---|---|
| raw1 | 512 / 0 / 0, 0.0036 | 512 / 0 / 0, 0.0036 | 512 / 0 / 0, 0.0030 |
| raw2 | 511 / 1 / 0, 0.0044 | 511 / 1 / 0, 0.0044 | 511 / 1 / 0, 0.0048 |
| raw3 | 512 / 0 / 0, 0.0034 | 512 / 0 / 0, 0.0034 | 512 / 0 / 0, 0.0034 |
| raw4 | 511 / 1 / 0, 0.0049 | 511 / 1 / 0, 0.0049 | 511 / 1 / 0, 0.0042 |
| chat1 | 512 / 0 / 0, 0.0056 | 512 / 0 / 0, 0.0056 | 512 / 0 / 0, 0.0047 |
| chat2 | 512 / 0 / 0, 0.0062 | 512 / 0 / 0, 0.0062 | 512 / 0 / 0, 0.0062 |
| chat3 | 512 / 0 / 0, 0.0072 | 512 / 0 / 0, 0.0072 | 512 / 0 / 0, 0.0046 |
| chat4 | 512 / 0 / 0, 0.0059 | 512 / 0 / 0, 0.0059 | 512 / 0 / 0, 0.0051 |

  Its file-exact golden of 1216 tokens, mean NLL less HF's, bound 0.02:

| scoring | default | relaxed before | relaxed |
|---|---|---|---|
| continuous | 0.000018 | 0.000018 | 0.000018 |
| windows of 512 | 0.000007 | 0.000007 | 0.000010 |

  Qwen4-35B-A3B Q8_0 at 16k on two cards against its released-file limits (Qwen4-35B-A3B 16k depth limits, above):

| metric | default | relaxed | limit |
|---|---|---|---|
| misses of 512 | 5 | 2 | 10 |
| RMS(e) | 0.086829 | 0.086461 | 0.277262 |
| mean NLL less HF's, raw | 0.000319 | 0.001908 | 0.003327 |
| mean NLL less HF's, raw15 | 0.000485 | -0.000726 | 0.004084 |
| mean NLL less HF's, raw35 | -0.000058 | 0.000257 | 0.003511 |
| mean NLL less HF's, raw90 | -0.000326 | -0.000529 | 0.003683 |

### BF16 group sums of the CUDA BF16 tile

At `--dtype bf16` the tile (docs/CUDA.md, BF16 prompt tile), and the decode columns with its bits (docs/CUDA.md, BF16 decode columns), take BF16 activations and BF16 weights on mma m16n8k16, whose 16 exact products the instruction sums by its own alignment, and adds each group's sum to the F32 sum in k order.
`python tools/calibrate_dtype.py --class bf16-mma --output FILE` measures that class as the f16-mma class is measured, with the frozen BF16 class reproduced on each of the 30 fixtures first, the inputs rounded to BF16, groups of 16, and the BF16 budget as its limit.
The sum models, chosen before the instruction was probed, are single sums of 16 and chains of 8 and 4 at the TF32 probe's alignment (`1:rz:rz:inputs`, `:k8`, `:k4`) beside the 12 single-sum envelope models (`BF16_MODELS` in the tool).
Every model gave logit 0.02715269 and NLL 0.00129688 at most, the plain BF16 class on the same BF16 weights to the bit, so the cost is BF16 rounding and not the sums; the tile's own fixture measured at most 0.00496066 and 0.00031410.
The record is `dtypes["bf16-mma"]` in `tests/data/dtype_budget.json`, and `common.hf_bounds` holds `bf16-mma` runs to the BF16 budget (0.05409974 and 0.00792457, 1.99 and 6.11 times the record's maxima).
A card's probe must fit one of those models bit for bit before a candidate HF run counts; one that fits none is recalibrated with the fitted model first.
The f16 m16n8k16 probe on an RTX 3090 (sm_86, session 20261128-0348-S171, docs/DEVICE-TUNING.md) fit `1:rz:rz:field:k8:cfirst` alone over 7.68 million outputs, which differs from `1:rz:rz:inputs:k8` only where an input is subnormal.
The BF16 m16n8k16 probe on an RTX 3090 (sm_86, session 20261128-0624-S197, rig `cuda160/s/results/20261128-0624-S197/bf16-probe.log`) fits `1:rz:rz:inputs:k8` bit for bit over 3.84 million outputs in 15 sets, and `:field:k8`, which differs from it only where an input is subnormal: two chained sums of 8, one guard bit, truncated toward zero, the sum truncated to F32.
The probe adds the accumulator as a term of the first sum, which is +0 here, since the tile and the decode columns take each mma from zero and add its result to the F32 sum, so the record stands for sm_86 without recalibration.
On that card the 16k raw and chat-template sequences at `--dtype bf16` gave no misses against file-exact HF (docs/STATUS-2026-12.md, Landing stack land-20261203-cuda).

## 9. Precision and range (clarified 2026-09-30)

The user questioned whether the range work was overengineered. A developer confirmed at 13:50 that the intended contract uses the selected dtype's precision and range, not the original F32 input range. This clarification narrows the range requirement in rules 3 and 4 above; it does not waive a gate or widen the frozen budget.

The earlier private implementation at 4fc70316 treated F16 as an accuracy class served by block-scaled int16 activations, while keeping the original F32 activation range. Its regression asked an input of 2^-112 to survive a matrix product. An actual F16 conversion makes that input zero: binary16's smallest positive subnormal is 2^-24. Range repair for that original input is therefore stronger than the conversion behavior of ordinary F16. It remains meaningful for a path promising the original F32 inputs; it is not by itself a requirement of literal F16 activation arithmetic.

Source checks distinguish the alternatives:

- [vLLM dtype](https://docs.vllm.ai/en/stable/configuration/engine_args/#--dtype) selects actual model weight and activation types. Quantized methods impose further restrictions; the current [MXFP4 configuration](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/mxfp4.py) lists BF16 activation support. This is not evidence that every vLLM kernel uses the same arithmetic.
- [llama.cpp CUDA/HIP quantized dots](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh) include Q8_1 activation paths. The local reference at 407d0bb1f1 uses integer dots for MXFP4 and centers Q6_K weights before its integer dot. Those paths are different from a literal FP16 activation contract.
- [llama.cpp Vulkan dots](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/dot_product_funcs.glsl) include native F16 operand dots with F32 accumulation and widened FMA alternatives. Availability and end-to-end speed on our driver still need measurement; source presence is not a performance result.

Confirmed simplification: define explicit F16/BF16 operation inputs by their actual rounding behavior, with F32 accumulation and the existing F32 operation exceptions. Use native arithmetic where the device supports the required behavior, otherwise round and widen in the existing backend owner. Retain an optimized integer implementation only when its independently measured errors meet that operation contract and its added complexity pays for itself. Do not make every F16 kernel preserve values that F16 conversion already removes.

The frozen calibration uses exact weights and rounds matrix inputs only. Native half dots that also round dequantized weights do not automatically match it. Weight conversion, accepted range, reporting and the error oracle must be settled together; no implicit weight downcast or budget widening is authorized by this proposal. F32 requests keep their F32 behavior. Format decoding, finite weight-scale correctness, zero/sign handling, real-model HF bounds, long-context checks and performance comparisons remain required.

Round-to-nearest conversion includes subnormals and rounding to zero at underflow and infinity at overflow; it is not finite saturation. Exact tests follow those conversion semantics. A qualifying implementation may preserve more precision or range, but no guard is required solely to preserve an input beyond the chosen dtype's range.

The backend repeatability tool, `tools/long_context_check.py`, accepts `--dtype auto|f16|bf16|f32|int8` and forwards it to prompt sizing, fresh generation and scoring on both backends. Its existing backend comparison margin is unchanged; that check is separate from file-exact HF depth acceptance.

The earlier range implementation at 4fc70316 remains in history with its evidence. BF16 rounds activations and widens for F32 arithmetic; F16 uses qualified block-int16 paths or documented wider F32 paths. F16 checks cover the selected precision's range, and explicit F32 retains its original-input range checks. CPU and Vulkan advertise F16 before F32 in their native preference lists. The current evidence, remaining performance work and release state are recorded in [STATUS](STATUS.md).

## 9b. Opt-in reordered prompt tiles and attention lanes (`--numerics relaxed`)

`--numerics relaxed` holds only paths whose bits differ from the generic path's and that are not calibrated defaults, classes 2 to 4 (Classes of a path, above); a class 1 path is never behind it.
The default mode (`--numerics exact`) preserves the exact F32 summation order on every model, except in the kernels Calibrated defaults (above) names, so BF16 weights on ROCm and CUDA below sm_80 run the exact row kernels (`llmx_matmul_rows_bf16`) and remain bit-identical to `main` (including sparse-attention indexer projections at 16k+ context).
Passing `--numerics relaxed` enables reordered F32-accumulation paths that keep exact weights and F32 sums in a faster summation order: prompt tiles, each gated by its own frozen HF budget, and attention lanes, which have no frozen budget and were measured by hand against HF:
- **BF16 wide stand-in tile (`llmx_bf16_tile_wide`, HIP and CUDA below sm_80, prompt extent >= `DeviceProfile::stand_in_rows_from`):** Class 2. Inkling-2-Mini 1080p vision encode stays within `3.32e-6` max error against HF float64 (frozen bound `9.37e-6`), and `twin_checks::wide_tile` holds outputs within the F32 double-sum error bound across subnormal, signed-zero, and large-magnitude BF16 weights.
- **Attention lanes in 512-thread blocks (`llmx_attention_rel_lanes_g3_wide`, `_g4_wide`, HIP and CUDA):** Class 2. Inkling's `attention_rel_sink` where a kv head serves three or four 128-wide heads splits a row into at most 8 parts of 32-key steps in place of the default's 64-key parts doubled up to 16 in 256-thread blocks (docs/INKLING2.md, Row classes); the softmax and its sums stay F32, and only their order changes. No frozen Inkling budget exists for these lanes. Measured by hand on Inkling-2-Mini Q8_0 at tensor width 2, 2304 raw tokens read one per decode step, the last 64 logit rows against file-exact HF (tools/inkling2_file_reference.py, F32): with F32 activations and an F32 cache the default, `--numerics relaxed` and main b8a6a1664 all stay within 2.05e-5 of HF, top-1 64 of 64, and the default and the relaxed order differ by 1.24e-5 (the F32 reorder scale); with int8 activations the default is 2.24 from HF, `--numerics relaxed` and main 2.45 (top-1 62 of 64 each), the int8 noise and not the order being what that figure measures, and the default and relaxed rows 1.72 apart. Relaxed and main give identical rows.
- **Routed Q4_K prompts on the matrix unit (`matmul_tile_m4_routed`, Vulkan on an R9700, from `moe_tile_from_q4k` rows at f16):** Class 3: weights stay exact and sums F32, but the input is rounded to binary16, so the bits differ from the float tile's and not only the order; the budget is the plain F16 one, 0.003305 logit and 0.000297 NLL (Q4_K superblocks of the Vulkan matrix tile, above). It is a branch of `VulkanBackend::routed_call`, not a row of the kernel plan below, and `VulkanBackend::identity` names the mode, so the disk cache never gives one mode the other's entries.
- **Split-f16 prompt attention on the matrix unit (`attention_tile_mma`, Vulkan on an R9700, 128-wide heads over f16 K and V whose output no integer-dot tile reads):** Class 4. Q and the probabilities are rounded to two f16 parts each, about 22 of their 24 bits, against the exact cache halves, the sums F32 in the matrix unit's order, and no history is split; it was measured by hand against HF at the F32 class's bounds (Split-f16 prompt attention on the Vulkan matrix unit, above) and has no frozen budget of its own.
- **Split-f16 prompt attention on the matrix unit under ROCm (`llmx_attention_tile_mma` and `llmx_attention_tile256_mma`, gfx12 where the profile sets `attention_matrix`, heads 128 and 256 wide over f16 K and V):** Class 4: the same split with each part on a scale of its own, both keeping f16's subnormals, and each 16-key value sum joined by an IEEE add; it was measured by hand against HF at the F32 class's bounds (Split-f16 prompt attention on the ROCm matrix unit, above).
- **Q6_K prompts on the matrix unit (`matmul_tile_m6`, dense, and `matmul_tile_m6_routed`, from `moe_tile_from` rows, Vulkan on an R9700 at f16):** Class 3: weights stay exact and each sub-block's sum F32, the input is rounded to binary16; the budget is the `q6-k` family's F16 one, 0.0761 logit and 0.0116 NLL, which the class record `f16-mma-q6k` meets with 1.73 and 1.63 times headroom (Q4_K superblocks of the Vulkan matrix tile, above). `VulkanBackend::matrix_tile` takes it only under the mode, and the routed build is the same branch of `routed_call` as Q4_K's.

The first two and the ROCm prompt attention are rows of the kernel plan of another order (`Tier::order`, docs/src/backends-gpu.md, Kernel selection), live under `--numerics relaxed` alone and each naming its budget: the stand-in row the wide tile's frozen budget (`Budget::wide_tile`), the lanes row and `attention_tile:0` the measurement by hand (`Budget::by_hand`).
The lanes row needs both `_wide` kernels, so a build without them keeps the exact lanes under `--numerics relaxed`.
The Vulkan ones are the Vulkan plan's rows of another order (`docs/src/backends-vulkan.md`, Kernel plan), live under `--numerics relaxed` alone where the profile prefers the matrix tile or sets `attention_matrix`: `attention_tile:0` names the measurement by hand (`Budget::by_hand`), `routed_tile:0` the Q4_K tile's frozen record `f16-mma-q4k` (`Budget::mma_q4k`), and `prompt_tile:0` and `routed_tile:1` the Q6_K tile's `f16-mma-q6k` (`Budget::mma_q6k`).

## 10. Proposal: attention follows the dtype (2026-11-07, not approved)

A rule where attention follows `--dtype` has not been approved: attention stays F32 under every `--dtype` (What each part computes in, above), and no backend rounds it.
Its calibration arm is kept on branch perf/attention-dtype at a3b8a0c28, outside the tree, for the day the owner decides; `tools/calibrate_dtype.py` on main has no attention arm and `tests/data/dtype_budget.json` holds no attention classes.
The arm adds to the matrix rounding, in the same run, the rounding of Q, K and V after position encoding and of P, the softmax numerators exp(score - row max) before their division by the F32 row sum, in HF's eager attention with F32 scores, row max, softmax and sums; int8 attention rounds as f16, and the int8 class keeps `int8.TEXTS` and `int8.CONTEXTS`.
One one-thread run in the pinned environment (torch 2.5.1+cpu, transformers 4.55.2), which reproduced every row of the three matrix-rounding classes exactly, gave over the same 30, 30 and 15 runs with weight or file hashes per row: F16 at most 0.00251 logits and 0.000216 NLL, budgets 0.00502 and 0.000432; BF16 at most 0.0194 and 0.00177, budgets 0.0388 and 0.00354; int8 at most 0.0361 and 0.00209, budgets 0.0721 and 0.00418.
They would replace the matrix-rounding budgets of section 4 as the tiny-fixture class budgets only with the rule, and only when the user approves both; the real-model HF gate, the 16k depth rule, the F32 bounds and every released-file limit are unchanged.
