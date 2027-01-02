# llmx - Test assets

Where the real models and corpora used for manual verification live. These are
environment-specific paths (this dev machine); the automated suite
(`tests/run_tests.py`) generates its own synthetic fixtures; its real-model HF
checks need the pinned fixtures below and otherwise skip, unless
`--require-baseline` is set.

Dated validation/research sections preserve the source revision and state at
that checkpoint. Their old next steps and binary revisions are historical,
not current instructions. STATUS.md is the current branch/merge tracker; later
sections record follow-up results without pooling separate timing sessions.

> `llmx pull` (`docs/ROADMAP.md` #9a) now manages its own cache; the hardcoded
> paths below remain the record of what is on this machine outside it.

## Benchmark evidence files

`docs/benchmarks/` holds the numbers, not the raw bytes. Where a run produced
a large payload, per-sample traces, monitor logs, tar archives, the file here
is a summary: every scalar and short list verbatim, long lists and large maps
replaced by a count with their first and last entries, long strings truncated
with their length. Summaries made from retained raw payloads record `raw_archive`, `raw_bytes`
and `raw_sha256` so the original can be located and verified. Some older files
were already summaries when archived and explicitly have no raw copy; their
summary cannot reconstruct the omitted payloads.

Raw payloads live outside the repository, under
`<home>/Desktop/Projects/llmx-evidence/`. A source tree should not
carry 119 MB of measurement traces that every clone pays for; it should carry
what the documents cite.

## Current-source placement follow-up and 8B supplement (2026-09-20)

The supplement to `d846115` uses the same frozen `291ce2c` control/candidate
sources in `%TEMP%/llmx-placement-current-02`. Only driver paths changed from
the earlier study. All 188 integration source identities remain unchanged.

| Check | Result |
|-------|--------|
| Primary/followup1/followup9 on both Q8 models | 12 processes, six exact full-vector pairs |
| Finite values compared exactly | 911,616 |
| Separate placement callbacks | 20 |
| Affinity applies/restores | 120/120, zero errors or decode setters |
| Optional 8B HF consumer | 37/37 |
| Continuous 8B NLL difference from HF | 0.001494413 <= 0.01 |
| Maximum windowed 8B NLL difference from HF | 0.002185356 <= 0.02 |

Each callback verifies six distinct physical cores and complete restoration.
Fixed token-prefix/suffix workloads supplement the ordinary interactive chat
tests. Serial NLL is not active-prefill evidence; the separate witnesses cover
placement. This does not establish full-corpus or maximum-context correctness.
The two integration-checkpoint gaps below are now closed. Production source
is unchanged and matched performance acceptance remains open. All jobs are
terminal; all 25 Markdown files reviewed. Raw text outputs, commands, source
identities and local vector hashes are in
[supplemental evidence](benchmarks/prefill-current-followup-20260920.json).

## Placement integration on current validated source (2026-09-20)

Scratch `%TEMP%/llmx-placement-current-02` applies the same four-file placement
delta onto `291ce2c`, retaining GGUF, JSON conversion and Qwen construction
checks. The old `a61c414` snapshots and seven deferred preflights remain intact.
Production source and the root executable are unchanged.

| Check | Windows | Linux |
|-------|---------|-------|
| Native CTest | 10/10 | 10/10 |
| Required-HF Python suite | 11/11 | 11/11 |
| Active six-thread HF cases | 28/28 | Placement pass-through |
| 0.6B F32/Q8 long continuation | 33 exact vectors/model | Not rerun |

The long check uses 1,943 prompt tokens and 32 forced continuation steps,
checking 5,013,888 finite values per arm/model against current production and
the unchanged HF bounds. Affinity witnesses verify six participants, full
restoration and no decode setters. This is not full-corpus, maximum-context or
8B long-context evidence. Current-source short follow-up placement witnesses
and the optional 8B consumer are not included in this checkpoint.

`run-current.py` uses current-source binaries and unchanged comparison order,
contention criteria and statistical reporting. It has not launched model timing.
The quiet-window performance gate and observer limitations remain open.
All 25 Markdown files were reviewed. Preparation failure, source delta,
manifests, build/test commands and raw results are retained in
[checkpoint evidence](benchmarks/prefill-current-integration-20260920.json).

## Qwen model construction validation (2026-09-20)

Branch `fix/qwen-model-validation` starts at JSON conversion checkpoint
`92ac73c` in the isolated `llmx-model-validation` worktree. Configuration
checks precede narrowing/division and required tensor checks precede model
activation/KV/RoPE allocation. They preserve valid separate projection widths,
tied/untied weights, supported F32/block types and singleton tensor axes.
Declared unsupported architecture, tensor layout or RoPE scaling other than YaRN is rejected.
Metadata defaults apply only to absent optional keys.

Native `model-validation` uses independently sized in-memory fixtures with
literal block sizes. It checks invalid types/ranges/default substitutions,
duplicate consumed keys, geometry and capacity limits, every required matrix
and norm layout, duplicate names and payload count/alignment/extents. Valid
aliases and unused scalar/empty F32 tensors are retained. Allocation failures
do not count as expected rejection. The 371 checks include positive/negative
configurations and layouts, not 371 independent real models.

| Validation | Windows MSVC | Linux GCC |
|---|---:|---:|
| Native CTests | 10/10 | 10/10 |
| Required-HF Python suite | 11/11 | 11/11 |
| Model validation checks | 371 passed | 371 passed |
| Current model test under ASan/UBSan/float-cast-overflow | Not run | 371 passed |
| Real 8B short HF rankings | 6/6 top-1; top-5 overlap 5/5 | Not run |
| 8B printed top-10 outputs vs prior validated build | 6/6 exact | Not run |

The shared required-HF suite keeps the existing tiny F32 and real 0.6B
Q8/mixed-Q4 numerical bounds. No forward arithmetic changes or timing claims
are made. Numerical weight contents, arbitrary token IDs and all dynamic
request boundaries are outside these construction checks. Backend construction
can precede them; borrowed model metadata/storage must remain unchanged.
The new 8B check does not extend perplexity or long-context coverage. Commands,
source identities and logs are in
[checkpoint evidence](benchmarks/qwen-model-validation-20260920.json).
Linux's mapped Windows worktree reports build revision `unknown`; manifests
pin its tested source. All 25 Markdown files were reviewed at this checkpoint.

## GGUF reader validation (2026-09-20)

Branch `fix/gguf-tensor-extents` starts at `5859762` in the isolated
`llmx-gguf-validation` worktree. Checked metadata lengths, tensor-size arithmetic
and file ranges prevent wrapped allocations or seeks. Both reader and writer
honor declared alignment; the default remains 32. Nested arrays remain supported
with a depth limit of 256, and quantized rows must contain whole blocks.
These rules follow the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).

| Validation | Windows | Linux |
|---|---:|---:|
| GGUF cases, including writer-alignment round trip | 122 pass | 122 pass |
| Native CTests | 9/9 pass | 9/9 pass |
| Required-HF suite | 11/11 pass | 11/11 pass |
| ASan+UBSan format and loading-progress tests | Not run | 2/2 pass |
| Pinned 8B full load and `info` comparison | Exact output | Not run |
| Fresh short 8B HF rankings | 6/6 top-1; top-5 overlap 5/5 | Not run |

Fixtures are constructed independently of the production writer, except the
dedicated writer-alignment round trip. Coverage includes truncation, invalid
counts/lengths/ranks/depth/types, arithmetic overflow, offset wrap, valid unordered
and overlapping ranges, zero/scalar tensors and nondefault alignment. Structural
failures emit no progress; a separate file truncated after validation still
throws a stream error without reporting completion.

The first full Windows build failed because the compiler include environment
was absent. Its logs remain alongside the passing vcvars64-initialized run.
The fixed implementation passes sanitizer checks; the old memory-corruption
case was not executed. Linux uses the mapped worktree and persistent build
`/root/llmx-work/gguf-validation`; its build identifier is `unknown` because
the Windows worktree Git path is not directly usable by Linux Git.

Source identities, commands, fixtures and results are in
[checkpoint evidence](benchmarks/gguf-reader-validation-20260920.json).
Raw large `info` outputs remain in `%TEMP%/llmx-gguf-validation/large-model`
with recorded hashes. No inference hot path changed; timings are diagnostic
only and the independent placement performance gate remains open. The new 8B
check covers loading and short ranks, not perplexity or long context. Model
schema, metadata string encoding, JSON tensor shapes, writer hardening and
resource budgets were outside that checkpoint. The later conversion checkpoint
below addresses JSON tensor shapes. All 25 Markdown files were reviewed.

## JSON quantize tensor validation (2026-09-20)

Branch `fix/json-tensor-extents` starts at GGUF checkpoint `d2b5a32` in the
isolated `llmx-json-extents` worktree. Quantize validates positive integral
dimensions in the stored-double range `1..2^53-1`, rank 1..4 and whole 32-value
rows. It reuses GGUF checked tensor arithmetic and checks total input bytes,
aligned output storage, allocation limits and the exact binary extent before
payload allocation. Read/seek failures throw, and input validation precedes
output creation. Valid Q8_0/Q4_0 quantizer arithmetic is unchanged.

`tests/roundtrip.py` exercises 32 invalid inputs per writable type, including
dimension/product/byte/sum boundaries, wrong ranks and partial rows, plus short
and extra payloads. Every rejection checks its diagnostic and unchanged output
sentinel; separate checks verify that invalid input does not create a missing
output. Valid cases cover all four ranks, equivalent integral decimal/exponent
spellings and empty tensor lists. The upper parsed-dimension boundary reaches
the binary-length check without allocating a huge buffer.

Twelve valid-input comparisons against the prior Windows binary produce exact
GGUF bytes: empty, rank 1, rank 2, rank 3, rank 4 and mixed-rank inputs for both
writable types. This is a compatibility check, not independent model accuracy.
The prior binary is used only with valid inputs.

| Validation | Windows MSVC | Linux GCC |
|---|---:|---:|
| Native CTests | 9/9 | 9/9 |
| Required-HF Python suite | 11/11 | 11/11 |
| Invalid conversion inputs, with output preservation | 64 passed | 64 passed |
| Valid GGUF byte comparisons against prior build | 12/12 exact | Not run |
| Current CLI roundtrip under ASan/UBSan/float-cast-overflow | Not run | Passed |

Source identities, commands and results are in
[checkpoint evidence](benchmarks/json-tensor-extents-20260920.json). Linux uses
the mapped Windows worktree, so its build identifier is `unknown`; source
manifests pin the exact tested inputs. All 25 Markdown files were reviewed.
Timing from concurrent correctness jobs is diagnostic only; the independent
placement comparison remains deferred by its activity preflight. Dimensions
are validated after conversion to double, not against exact decimal spelling.
Float payload suitability, duplicate-name semantics, model execution schemas,
general writer failure recovery and dequantize aggregate arithmetic remain
outside this change.

## Windows benchmark activity logs

Start the stdlib-only recorder before a performance comparison and keep it
running throughout every arm:

```
python tools/monitor_windows.py --output activity.jsonl --seconds 1200 --stop-file activity.stop
```

The output and stop file must not already exist. Creating the stop file ends
recording after the next sample; `--seconds` bounds its lifetime and
`--interval` defaults to one second. The JSONL contains recorder PID, counter
availability, system CPU/disk/GPU readings, per-process CPU intervals and a
terminal record. Process CPU uses 100% for one logical CPU, not the whole
machine. Keep benchmark PIDs and phase timestamps beside this log.

PID plus creation time identifies process CPU observations, avoiding legacy
Windows same-name performance-counter ambiguity. Inaccessible processes and
new processes without a prior observation have unknown deltas. Invalid/missing
counter data, sampling gaps and a missing terminal record cannot establish
idleness. Do not sum GPU engine percentages. Counter behavior is documented in
[Microsoft PDH](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw).

The local 24-sample controlled CPU-load check detects a median 99.995% of one
logical CPU and reports 0.53125 recorder CPU-seconds over 24.01487 elapsed
seconds, including initialization. System CPU/disk/GPU counters are available;
124-126 inaccessible processes remain explicit. This checks CPU-load detection,
not controlled GPU/disk saturation or the recorder's effect on model timings.
Use identical monitoring in all arms and declare contention criteria before
timing, as required by AGENTS.md. Preserve affected matched blocks.

## Prefill placement reassessment correctness (2026-09-20)

Fresh Windows scratch builds restore the four saved callback/placement headers
against `a61c414`, retaining its JSON reader/writer fixes. Production source is
unchanged. The enabled candidate and exact production control each pass 8/8
native CTests; the candidate required-HF suite passes 11/11 with diagnostic
timing only. Fresh callback/lifecycle tests pass 17/27 cases respectively.

| Active candidate check | Observed | Existing HF requirement |
|---|---:|---:|
| Tiny F32 full logits, 10 cases | Max error 6.991024018e-7 | Error < 2e-5 |
| Real 0.6B Q8/F32 and 8B Q8, 18 cases | Top-1 match; top-5 overlap 5/5 | Same |
| Long 0.6B F32 logits | Max error 0.000126362 | <= 0.001 |
| Long 0.6B F32 mean continuation NLL | Absolute difference 0.000000645211 | <= 0.0001 |
| Long 0.6B Q8 mean continuation NLL | Absolute difference 0.007011817 | <= 0.01 |

Each short candidate process verifies six placement applies/restores with no
errors or leftover restrictions, and exact printed output against production.
The long check uses 1,943 prompt tokens plus 32 forced HF continuation tokens;
all 33 full vectors per model are finite and byte-identical between arms
(5,013,888 floats per model per arm). Placement is active only during prefill; decode makes
zero affinity setters. All 36 historical input hashes are verified against the
earlier committed evidence before execution. This is finite excerpt coverage,
not full-corpus, maximum-context or 8B long-context HF validation.

Source restoration, commands, logs, input identities and monitor smoke results
are in [checkpoint evidence](benchmarks/prefill-reassessment-correctness-20260920.json).
All 25 project Markdown files are reviewed at this checkpoint. Fresh monitored
mx comparisons, short-follow-up timing and observer-effect assessment remain
open; the historical screen failure has not been rewritten as a pass.

## Contention preflight and follow-up correctness (2026-09-20)

The reopened placement candidate passes additional Linux, 8B and prefix-reuse
checks. These runs establish correctness only; their timings are not accepted
performance measurements.

| Check | Result |
|---|---:|
| Linux native / required-HF suites | 8/8 and 11/11 pass |
| Enabled-candidate optional 8B HF regression | 37/37 pass, unchanged bounds |
| Primary / one-token / nine-token suffixes, both Q8 models | 12/12 processes pass |
| Fresh production vs candidate full final vectors | 6/6 exact pairs; 911,616 finite floats |
| Individually verified placement callbacks | 20; six distinct physical cores each |
| Apply / restore operations | 120 / 120 |
| Decode setters / placement errors / active leftovers | 0 / 0 / 0 |
| Activity evaluator, synthetic and known CPU load | 20/20 checks pass |

Follow-ups reuse a fixed token prefix and compare each partition against fresh
production with that same partition. This is not interactive chat-template
coverage. Serial-step 8B NLL tests do not activate placement; separate callback
witnesses establish activation and restoration. Linux uses pass-through behavior.

The first comparison preflight detected sustained unrelated CPU and physical
disk activity and stopped before launching any model benchmark. Accessible
background CPU ranged from 23-44% of one logical CPU, physical disk busy from
29-41%, and the busiest GPU engine was about 5%. Disk ownership was not
established. All 56 frozen artifact identities remained unchanged. No new
throughput result or candidate rejection follows from this deferred preflight.

The prospective comparison uses production, placement and pinned mx arms on
both models and all three workloads, with an outer warmup plus eight measured
rounds. Contaminated matched blocks remain recorded and permit at most two
whole-block replacements. Recorder effects on model timing remain unmeasured;
small effects require the separate observer check before interpretation.

Sources, plans, commands, results and hashes are in
[supplemental evidence](benchmarks/prefill-contention-followup-20260920.json).
Raw activity and vector payloads stay in `%TEMP%/llmx-prefill-performance`
with their hashes recorded; the archive does not embed those payloads. Preserve
the deferred `comparison` directory and archived runner. Its output path is
exclusive; the next execution needs a fresh directory and recorded runner
identity. All 25 Markdown files are reviewed at this checkpoint.

## Model locations

Models are kept in the LM Studio model directory:

```
<home>\.lmstudio\models\
```

The [quant registry](src/quant-quant.md) lists the implemented tensor decoders.
The [weight type table](MODELS.md#weight-types) separates qualified CPU and Vulkan inference from quantize writers.
Q1_0 read support is qualified on CPU and Vulkan; [Q1](Q1.md) and [STATUS](STATUS.md) link the current-main evidence and hosted run.
Q2_0 (GGML type 42, 64 values in 18 bytes) has qualified read-only CPU and Vulkan inference support. [STATUS](STATUS.md) records the file-exact HF, device, split, performance and hosted checks, including the retained performance tradeoffs and earlier failures.
GGUF metadata inspection recognizes 35 storage layouts independently of these decoders; metadata recognition does not make a type executable.
IQ2_XXS, IQ2_XS and IQ3_XXS have published read-only CPU/Vulkan inference support; completed qualification and remaining follow-ups are recorded in [STATUS](STATUS.md).
TQ1_0 and TQ2_0 support read-only CPU/Vulkan inference, with completed applicable qualification and the approved scoped default Vulkan chat baseline exception in PRECISION. The [candidate inventory](benchmarks/tq-candidate-headers-20261024.json) records their revisions, verified complete payload hashes and companion tensor types.
IQ2_S and IQ3_S have read-only CPU/Vulkan inference support; the recorded scope and evidence are in [STATUS](STATUS.md). The pinned Bartowski Qwen3-0.6B IQ2_M file combines IQ2_S, IQ3_S, Q5_K and F32 tensors; IQ2_M is a preset name, not a storage type. Its complete type inventory, file-exact HF and raw/chat 16K checks are recorded there.
Dense Qwen3 Q4_K_M and Q5_K_M mixtures are supported;
support for their tensor encodings does not add new architectures. Dense F32
embeddings, matrices and norms are supported, including tied output weights.

IQ4_NL has a read-only CPU decoder and fused float decode-row dot, with raw-conversion, native, tiny dense/MoE HF and pinned 0.6B file-exact HF coverage. The native `iq4-nl` test checks every finite binary16 scale and lookup code in every position, signed zero, scale-before-product range, and exact products against independently widened F32 weights through dense, grouped, routed, additive, head and embedding calls. The CLI raw-block check uses the independent spec decoder. The pinned 0.6B IQ4_NL file passes the existing file-exact HF consumer on the CPU with default F16 KV and on MI50 Vulkan; the [2026-10-20 checkpoint](benchmarks/quant-depth-file-exact-20261020.json) records the latter's six ranking and eight NLL checks. Original-weight quality approval and inclusion of real IQ4_NL files in the hosted HF download gate remain pending. Vulkan implements block-int16 signed-lookup rows on lookup-dot profiles and integer tiles where preferred, with wider float products as fallback; Radeon VII keeps its faster F32 tiles. The [completed 16K raw/chat checks](benchmarks/quant-recovery-depth-20261020.json) meet the existing file-exact HF rule. Feature qualification is published; new-type speed deficits remain open as recorded in STATUS.

| Model                                            | Format | Status                       |
|--------------------------------------------------|--------|------------------------------|
| `Qwen\Qwen3-8B-GGUF\Qwen3-8B-Q8_0.gguf` (8.11 GiB)| Q8_0   | **Usable** - optional independent HF checks pass on Windows and Linux |
| `Qwen\Qwen2-0.5B-Instruct-GGUF\...fp16.gguf`     | FP16   | Storage metadata recognized; inference not supported |
| `lmstudio-community\...\Qwen3-30B...Q4_K_M.gguf` | Q4_K_M | `qwen3moe` implemented; this local file needs its own validation |
| `lmstudio-community\...\Qwen3-Coder...Q4_K_M.gguf`| Q4_K_M | `qwen3moe` implemented; this local file needs its own validation |
| `unsloth\...\Qwen3.5-4B-BF16.gguf`               | BF16   | Matrix kernels implemented; this model still needs its own validation |
| `unsloth\...\mmproj-F32.gguf`                    | F32    | Multimodal projector (not a main model) |

These assets exercise both tensor-format coverage and architecture support
(`docs/ROADMAP.md` #1-3). Check both before selecting a validation model.

Use the Qwen3-8B Q8_0 model for the manual real-model checks that the suite
can't cover - e.g. the lossless correctness gate (path-controlled perplexity)
and real throughput:

```
llmx.exe generate <home>\.lmstudio\models\Qwen\Qwen3-8B-GGUF\Qwen3-8B-Q8_0.gguf "The capital of France is" -n 32
```

## Gate fixture models (HF cache)

`tests/baseline.py` looks these up in the Hugging Face cache automatically, and
skips if they are absent. `LLMX_BASELINE_GGUF` overrides the lookup.
Keep the fixture's original filename when using the override: it selects the
quantization-specific logit/PPL bounds. Only that model's numerical checks run
when an override is set; unsupported filenames are rejected.

| Repo / file | Why this one |
|---|---|
| `Qwen/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q8_0.gguf` | Small enough to gate on, and the tokenizer golden's model |
| `unsloth/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-UD-Q8_K_XL.gguf` | F16 matrices beside Q8_0, under the same bounds as Q8_0: top-5 overlap 5, NLL delta 0.01 continuous and 0.02 per chunk. Same revision as the Q4_0 fixture |
| `unsloth/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q4_0.gguf` | **Load-bearing.** Mixed Q4_0/Q4_1/Q6_K/F32, and its Q6_K `token_embd` has a subnormal super-block scale. The Q8_0 fixture has almost no subnormal scales (0.0061% of blocks against 5.89% in Qwen3-8B), so without this model the logit gate is blind to the f16 subnormal bug class - it passed with that bug deliberately reintroduced until this was added. |
| `unsloth/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q5_K_M.gguf` | The K-quant path: 168 Q5_K, 29 Q6_K and 113 F32 tensors, so the fused Q5_K and Q6_K dots and the device K-quant kernels are under the HF gate. Same repo and revision as the Q4_0 file. Bounds set from the measured deltas plus margin: top-5 overlap 4, NLL delta 0.05 continuous, 0.16 per chunk |
| `unsloth/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q4_K_M.gguf` | The most common download's type: 168 Q4_K, 29 Q6_K and 113 F32 tensors, so Q4_K, which the suite otherwise checks only against a decode written from the format description, is under the HF gate end to end on every backend. Same repo and revision as the Q4_0 file (Qwen's own GGUF repo has no Q4_K_M). Bounds set by the Q5_K_M rule below: top-5 overlap 4, NLL delta 0.13 continuous, 0.25 per chunk |

The gate's two Qwen3.5-0.8B files, Q8_0 and Q4_K_M, are described with the other qwen35 files (The qwen35 real-model references, below).

The K-quant fixtures' bounds are the CPU's measured HF deltas plus a margin.
Q5_K_M measured 0.026 continuous and 0.130 per chunk (the four 64-token windows) and took 0.05 and 0.16, a margin of 0.024 and 0.030, with its top-5 overlap bound at its lowest measured overlap, 4.
Q4_K_M takes the same margins over its own largest deltas, rounded up to a hundredth, and the same overlap rule.
Measured on 2026-09-25 on the CPU (Windows, MSVC build of `ea3a255`), batched and `--per-token`, with the default f16 caches:

| Q4_K_M case | HF NLL | batched NLL | per-token NLL | largest delta | bound |
|---|---:|---:|---:|---:|---:|
| continuous, 247 tokens | 3.360286 | 3.465460 | 3.461910 | 0.105174 | 0.13 (0.105174 + 0.024) |
| 64 / all four | 4.030360 | 4.245600 | 4.242460 | 0.215240 | 0.25 (0.215240 + 0.030) |
| 64 / 2 | 3.710157 | 3.897280 | 3.897010 | 0.187123 | 0.25 |
| 123 / 2 | 3.630794 | 3.804750 | 3.801350 | 0.173956 | 0.25 |

Its logits give the HF top-1 on all six prompts, a top-5 overlap of 4, 4, 5, 4, 5 and 4 (bound 4, the lowest), and the exact top-5 order on one.
With f32 caches, as the HF job's second pass runs it, the largest deltas are 0.105454 continuous and 0.215150 per chunk, with the HF top-1 on all six prompts and a top-5 overlap of at least 4, so the bounds hold for both cache types (0.105454 + 0.024 still rounds up to 0.13).
The same build measured Q5_K_M at 0.026144 and 0.027534 continuous and 0.129440 at most per chunk, the values its bounds were set from.

Fetch and SHA-256 verify the gate's pinned snapshots with `python tools/fetch_test_models.py` (Python standard library only, about 4.1 GB for the seven gate files).
Repos, revisions, files, digests and sizes are recorded in `tests/data/fixtures.json`, the gate's models marked `gate`, which the downloader and `tests/baseline.py` both read, and each gate model's bounds in `tests/baseline.py`, or `tests/baseline_qwen35.py` for the qwen35 files.
The numerical checks use those exact snapshots unless explicitly overridden.

### Larger half-weight validation fixtures (2026-10-02)

These files exercise the F16/BF16 weight-storage branch; they are not additional
hosted HF fixtures. The 4B F16 and 8B mixed files were fetched with native
`llmx pull` at clean `36fb1548`, verified against the pinned Hub size and SHA-256,
then verified again after staging on the Linux rig. Both are also in the
workspace's dedicated model cache. This acquisition record is not a correctness
or performance verdict. STATUS records their validation.

| Repository / file | Revision | Bytes | SHA-256 |
|---|---|---:|---|
| `unsloth/Qwen3-4B-Instruct-2507-GGUF` / `Qwen3-4B-Instruct-2507-F16.gguf` | `a06e946bb6b655725eafa393f4a9745d460374c9` | 8,051,285,344 | `336228a2810f17724ecd6e9e2e40e8381eee81e886316fee311ade2899c31030` |
| `unsloth/Qwen3-8B-GGUF` / `Qwen3-8B-UD-Q8_K_XL.gguf` | `a6adef130ffb23ddaf1a62fec9dced968c9bc482` | 10,824,038,208 | `67df3caf1ccc9c9aacff028410e4d5ad9a3a4870f19822a22aa3ac14dcab051b` |

The 4B file has 253 F16 matrices and 145 F32 vectors; the 8B file has 63 BF16
matrices, 191 Q8_0 matrices and 145 F32 vectors. Each has 36 layers. The quant
selector for the latter is `Q8_K_XL`, with `--file` selecting the exact filename;
`UD-Q8_K_XL` is not a valid selector because the selector excludes hyphens.

The required 30B-A3B mixed fixture is separately pinned to
`unsloth/Qwen3-30B-A3B-GGUF` at `d5b1d57bd0b504ac62ae6c725904e96ef228dc74`,
file `Qwen3-30B-A3B-UD-Q8_K_XL.gguf`, 35,989,944,896 bytes, SHA-256
`25693e28926e2277d9edd0f55d33ddb6fea8f10e344105b02e4bf328f37f1c3a`.
Native `llmx pull` at clean `36fb1548` fetched it directly on the rig with four
streams. The transfer and an independent full-file size/SHA-256 check both
passed. That copy, under `<pool>/models/llmx-xdev-half-weights-20261002/cache`,
was gone by 2027-01-01; its numerical and speed checks remain separate work.

**Its 16k reference (2027-01-02).**
HF's float32 rows of this file's own decoded weights exist for a raw and a chat input of 16,895 ids each, at the last 512 positions (16383 to 16894), each row with its 20 largest logits.
They were made on a CPU host with transformers 4.55.2 and torch 2.5.1+cpu by the layered forward of `tools/gen_layered_reference.py` (the file whose SHA-256 is `36d4edc947335478155f11094a7be2ccecc022a23531e4a4ee54932a0c4077e0`), one layer in memory at a time, F32 K and V, attention in chunks of 512 queries; the tokenizer and config are those of `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.
The producer read the file's SHA-256 as the one above.
The text is 160,000 bytes with the words `wiki.test.raw` begins with, its white space differing, SHA-256 `06766bc8d4a5e6894063e1ad51224698df6bfe1349515d2db40d60437a5a1966`; the chat input puts its start in a user turn and the text that follows it in the reply, after an empty think block.
On the tiny qwen3moe Q8_0 fixture the same producer equals HF's whole model with difference 0.
The rows are kept outside the tree and named by their SHA-256:

| File | SHA-256 | Mean NLL of 511 ids | Rows whose two largest logits lie within 0.1 |
|---|---|---:|---:|
| `30b-a3b.json`, both inputs' rows | `b42788c91440f0bbe55566d18d7792d58fffe1e0f1ee6e71e6e92ea5a944750f` | | |
| `raw.ids` | `ac6a4d7fe477cc92e5687b75100c279f1d04c1a85f3edee65a6f65b5b2623830` | 1.455735 | 16 of 512 |
| `chat.ids` | `26c9be414e77613052ab1e87e20d4e549cc4bfb39f3a612459accaf8aeab4f08` | 1.592679 | 16 of 512 |

No llmx run has been compared with them yet.
They hold a run at `--dtype f32` with K and V in F32 alone, each input for itself, by `hf_depth_top1` of `tests/common.py` with its margin of 0.1 and no miss.
A change that reaches qwen3moe at `f16`, the default, or at `int8` is not held by them: those need rows whose inputs are rounded as the witnessed path rounds them, with F32 sums, and no such rows exist for this file.
A run counts only with its `matrix-paths` record, held to the kernels expected for its wide passes and its short last one, which are written down before it starts.

### Type fixtures, spec decoders and file-exact references (2026-09-26)

Six more files from the same repository and revision as the Q4_0 and Q5_K_M fixtures are pinned in `tests/data/fixtures.json`, for the tensor types the quantization plan adds.
Their SHA-256 and sizes match the Hub's LFS records at `50968a4468ef4233ed78cd7c3de230dd1d61a56b`, and the downloader verified all six.
UD-Q8_K_XL now has `gate` true and joins `BASELINE_MODELS` with the approved Q8_0 bounds; the other five keep `gate` false.
`python tools/fetch_test_models.py --all` fetches them with the gate's files.
`hosted` marks the three the hosted HF job is to fetch once their types join the gate (1.51 GB); the other three are checked by hand.
`tests/baseline.py` refuses a gate model not marked `hosted`, since the job downloads and requires every gate model, so one of those three joins the gate only with a change that lets the job leave it out.

| `unsloth/Qwen3-0.6B-GGUF` file | Tensor types (count) | Bytes | SHA-256 | Hosted |
|---|---|---:|---|---|
| `Qwen3-0.6B-BF16.gguf` | BF16 197, F32 113 | 1,198,182,848 | `f9c9f1d3c1e21755b82d4e165f88dbbbd4355646d632fb5d6cef7c66ed4ee04e` | no |
| `Qwen3-0.6B-UD-Q8_K_XL.gguf` | Q8_0 171, F16 26, F32 113 | 844,288,704 | `523982b2bb2ce75857aa0de6763c41e46ef2be5f79c26867f73be143f2ba8bad` | yes |
| `Qwen3-0.6B-IQ4_NL.gguf` | IQ4_NL 196, Q6_K 1, F32 113 | 381,566,656 | `f1b14e28a6de64f21672ddf2c8f24736c389da4c64ebf024b1204f4f43a4fd71` | no |
| `Qwen3-0.6B-IQ4_XS.gguf` | IQ4_XS 196, Q6_K 1, F32 113 | 367,804,096 | `dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d` | yes |
| `Qwen3-0.6B-Q2_K.gguf` | Q2_K 112, Q3_K 84, Q6_K 1, F32 113 | 296,238,784 | `26d035ea15c4a2853e8d20ffc56a76f6164e17dbb6c9e532c5766700c404519d` | yes |
| `Qwen3-0.6B-Q3_K_S.gguf` | Q3_K 196, Q6_K 1, F32 113 | 323,075,776 | `1d61e10a443e3e335a979eecde30bab6c2489a1e876632e22e0695178d368b67` | no |

The Q6_K tensor of the four lower files is the tied `token_embd`.

Current-source note (2026-10-21): Q2_K and Q3_K have read-only CPU/Vulkan
inference implementations using the existing decoder and matrix owners. On
Vulkan integer-dot profiles, F16/int8 rows and eligible prompt products use
block-int16 activations; other profiles retain F32. BF16 rounds matrix inputs.
Neither format has a `quantize` writer. Qualification of both types, including
the mixed Q2_K file above, is complete and recorded in [STATUS](STATUS.md).
The separate Q3_K_S file is not marked hosted; adding it to the HF gate is a
separate asset-selection change.

`tests/spec_decode.py` decodes every one of these types, and every type llmx reads, in a pure form and a numpy form, written from the GGUF type layouts and, for MXFP4, the OCP Microscaling Formats (MX) v1.0 specification.
Its MXFP4 rules: code 8 (-0) decodes as +0; every E8M0 byte e, 255 included, scales by 2^(e - 128) times the doubled E2M1 value, so e = 255 is 2^127 rather than NaN; exponents 0 and 1 keep their subnormal f32 scales; a value of 2^128 or more is an infinity of its sign.
`tests/raw_blocks.py` holds both forms to values computed from the fields, each zero to the sign the format's arithmetic gives it (see AGENTS.md).
On the real files:

| Check | Result |
|---|---|
| Numpy form against a separate Python GGUF reader, every tensor of the six files and of Q4_0, Q5_K_M and Q4_K_M, Windows (numpy 2.4.3) | 2,790 tensors, all bit for bit equal |
| Pure form against numpy form, 128 blocks of each of the first four tensors of each type in those files, Windows | all equal |
| Numpy form against the separate reader on the Linux host (numpy 2.2.6), every tensor of those nine files, of Q8_0 and of the MXFP4 writer's file, with the pure form on the first and last 8 blocks of every tensor | 3,410 tensors, all equal |
| MXFP4 against the separate reader on 20,000 random blocks, the first 256 with every E8M0 byte from 0 to 255 | all 640,000 values equal |
| Numpy form against `llmx dequantize` on every tensor of Q8_0, Q4_0, Q5_K_M and Q4_K_M, Linux host | every value equal, and every bit but the sign of zero in the 193 Q4_0 tensors of the Q4_0 file; every bit, the sign of zero included, since the Q4_0 decode below |
| The BF16 file's 310 tensors, widened by the spec decoder, against `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` | 310/310 bit for bit equal; the tied head is not in the file |

In those Q4_0 tensors, where the scale d is negative and the nibble is 8, llmx wrote +0: it computed nibble*d - 8*d, and the format's d*(nibble - 8) gives -0.
That was 26,631,920 values, and no sum changed.
llmx's own Q4_0 quantizer never writes a negative d, so `tests/roundtrip.py` sees it only on raw Q4_0 blocks under every scale of its set, negatives included, which it compares with the spec decoder bit for bit, the sign of zero included.
The spec decoder keeps the format's -0, and `tests/raw_blocks.py` holds both of its forms to it.
llmx's decode now computes d*(nibble - 8).
On the Linux host's CPU those raw blocks fail on the old decode at 8 of their 512 values, each +0 where the spec decoder gives -0, and pass with the new one.
With it, `llmx dequantize` gives the numpy form's bits on every tensor of Q8_0, Q4_0, Q5_K_M and Q4_K_M, 596,049,920 values each; a binary with the old decode, measured beside it, differs in the sign of those 26,631,920 zeros and nothing else.

#### MXFP4 writer

No dense Qwen3 MXFP4 file is published, so `tools/write_mxfp4.py` writes one from the pinned BF16 file: every tensor of two dimensions, the tied embedding included, becomes MXFP4, and every other tensor is copied byte for byte.
The metadata is copied in order without `general.file_type`, `general.quantized_by` and `general.repo_url`.
Each block of 32 values takes the OCP scale rule: its shared exponent is floor(log2(amax)) - 2, amax being the block's largest magnitude and 2 the exponent of E2M1's largest value, 6.
The exponent is clamped at -127, which is also the exponent of an all-zero block, and stored as the E8M0 byte exponent + 127.
Each value divided by 2^exponent rounds to the nearest E2M1 magnitude of {0, 0.5, 1, 1.5, 2, 3, 4, 6}, a tie going to the one whose mantissa bit is 0, and saturates at 6.
Its sign bit is set only when it rounds to a nonzero magnitude, so code 8 is never written.
The output replaces nothing until the spec decoder has read every tensor back as exactly the values the writer intended.

```
python -X utf8 tools/write_mxfp4.py --output Qwen3-0.6B-MXFP4.gguf
```

It wrote 322,830,656 bytes with SHA-256 `84de98ed82dbcd8ee077731a03806b6861839684916b468569e65e8b26ddce45`, twice on Windows (numpy 2.4.3) and twice on the Linux host (numpy 2.2.6).
It holds 197 MXFP4 matrices and 113 F32 tensors, with E8M0 bytes from 115 to 125 and no code 8, and the separate reader decodes it to the same values.
The file is local and not hosted; regenerate it and compare the digest.

#### File-exact HF references

`python tools/gen_baseline.py file-exact --weights-gguf FILE --output-dir DIR` constructs the reference from the pinned `Qwen/Qwen3-0.6B` config and tokenizer, replaces every parameter with the file's own tensors as the numpy spec decoder reads them, and writes logit and PPL goldens in the format of `tests/data`, labelled with the file's name, SHA-256, repository and tensor types.
Qwen3 and Qwen3-MoE file-exact references do not load the original checkpoint weights. Their `weights.tensors_equal_to_reference` field is null because no checkpoint-weight equality comparison was made; GGUF tensor coverage and identity checks remain required.
The [loader proof](benchmarks/q1-q2-file-exact-config-proof-20261027.json) first checks original parameter and buffer bytes, configuration and topology, then compares both HF constructions with equal parameter storage alignment. Its retained clone/restore diagnostic shows CPU output sensitivity to storage alignment with identical weights; the equal-alignment control belongs only to the proof harness. Original mismatches remain recorded, and no existing golden or numerical budget changes.
It runs on the CPU in float32 with eager attention.
For Qwen3 file-exact references, the GGUF owns output topology: an explicit `output.weight` creates an independent HF head, and its absence ties the head to the embedding, regardless of the original checkpoint configuration. Every resulting parameter must be replaced by an independently decoded file tensor. The shared weight loader also accepts a redundant head on an already tied model only after verifying decoded shape and binary32 bits, including zero signs; it marks that case `tied_output_verified` and refuses a mismatch.
`python -X utf8 tests/baseline.py --file-exact DIR --model FILE` then holds llmx on that file to the Q8_0 fixture's bounds, since the format's loss is on both sides.
The file-exact consumer checks the reported trained context against the GGUF metadata, including Qwen3's 4096 default when that key is absent. It refuses an invalid metadata value or a differing reported context; the registered baseline fixture keeps its own 40960 expectation. This changes no numerical bound.
These goldens were generated on Windows with torch 2.5.1+cpu and transformers 4.55.2 and are not committed; each type's branch commits the ones it is gated on.
`--round int8` makes the same reference with the input of every matrix product but the routers rounded per block of 32 to 8-bit integers as the GPU activation twin rounds them (`round_int8` in `tools/calibrate_dtype.py`), with float32 sums, and records that in each golden as `activation_rounding`: the HF-int8 control that separates the int8 class's own cost from a kernel's (docs/PRECISION.md).
Both consumers refuse a directory of such goldens, since no path is held to a rounded reference.
A pinned qwen35 file takes its own checkpoint instead, with the converter's changes undone (The qwen35 real-model references, below).

| File | Reference mean NLL over the excerpt | Windows of 64, two windows of 64, windows of 123 |
|---|---:|---|
| fp32 reference (`baseline_perplexity.json`) | 3.360285580 | 4.0304, 3.7102, 3.6308 |
| BF16 | 3.360285580 | 4.0304, 3.7102, 3.6308 |
| UD-Q8_K_XL | 3.356609853 | 4.0287, 3.7065, 3.6311 |
| Q8_0 (the gate's fixture) | 3.361663511 | 4.0370, 3.7126, 3.6432 |
| Q5_K_M | 3.386461556 | 4.1599, 3.7778, 3.6550 |
| Q4_0 | 3.491839425 | 4.1979, 3.7791, 3.7512 |
| IQ4_NL | 3.521144849 | 4.2098, 3.8577, 3.8132 |
| IQ4_XS | 3.530625278 | 4.2054, 3.8622, 3.8080 |
| MXFP4 from the writer | 3.554803849 | 4.3593, 3.9596, 3.8755 |
| Q3_K_S | 3.862358879 | 4.6171, 4.0592, 4.1637 |
| Q2_K | 4.214239009 | 5.0164, 4.5511, 4.4188 |

The BF16 file's goldens reproduce the committed fp32 ones: every PPL number and token ID is identical, the top-10 IDs agree on 6/6 prompts, and the rounded logits differ by at most 0.0001, as in the 2026-09-19 regeneration below.
llmx meets its file-exact goldens on the Q8_0, Q4_0 and Q5_K_M gate files at the Q8_0 bounds, on the Linux host's CPU, with builds of main's C++ sources at d48f2b2 and at b7b585f giving the same numbers:

| File | Top-1, top-5 set | Largest NLL delta, batched | Largest NLL delta, `--per-token` |
|---|---|---:|---:|
| Q8_0 | 6/6, 6/6 | 0.000224 (continuous, bound 0.01) | 0.012932 (windows of 123, bound 0.02) |
| Q4_0 | 6/6, 6/6 | 0.000083 | 0.000153 |
| Q5_K_M | 6/6, 6/6 | 0.000096 | 0.012446 (four windows of 64, bound 0.02) |

The Q8_0 file's goldens given the Q4_0 file are refused by SHA-256.

### Generating pinned HF references

`tools/gen_baseline.py` accepts the selectors below. The default is `all`, which does not include every specialized selector; `--help` lists the current choices.

| Reference family | Selectors |
|---|---|
| Default group | `all` |
| Tokenizers | `tokenizer`, `tokenizer-qwen35`, `tokenizer-deepseek41`, `tokenizer-inkling2`, `tokenizer-nemochonk`, `control-text-deepseek41`, `control-text-nemochonk` |
| Released text models | `logits`, `perplexity`, `qwen35`, `file-exact` |
| Synthetic graphs and activation policies | `f32`, `moe`, `moe-q8`, `int8`, `qwen35-tiny`, `qwen35-mtp`, `qwen4exp-tiny`, `tensor-split`, `tensor-split-moe` |
| FP4 formats | `mxfp4`, `nvfp4` |
| Q formats | `q1-0`, `q2-0`, `q2-k`, `q3-k`, `q5-0`, `q5-1` |
| IQ formats | `iq4-nl`, `iq4-xs`, `iq3-s`, `iq2-s`, `iq2-xxs`, `iq2-xs`, `iq3-xxs`, `iq1` |
| Ternary formats | `tq` |
| Images and vision | `image-decode`, `vision-tiny`, `vision-file-exact`, `image-tiny`, `image-qwen4exp`, `image-qwen4moe` |

`q2-0` is a separate selector for raw-block Q2_0 tiny-HF fixtures; it is not part of `all`. The ordinary and whole-block split references are committed as [`baseline_q2_0.json`](../tests/data/baseline_q2_0.json) and [`baseline_q2_0_split.json`](../tests/data/baseline_q2_0_split.json). Hosted tests consume these frozen files and do not regenerate them.
`moe-q8` writes the goldens of the Q8_0 model of `tests/moe.py`, needs numpy, accepts only `--output-dir` and is not part of `all`.
Real-model modes default to `Qwen/Qwen3-0.6B` at commit `c1899de289a04d12100db370d81485cdf75e47ca`.
Both model and tokenizer loaders receive that revision.
Logits and PPL use CPU float32 eager attention with six threads by default; `--threads N` selects another positive count.
Generated numerical metadata records the revision, execution settings and package versions; logit cases also record the exact input token IDs.

For review, generate into a separate directory before replacing any goldens:

```
python tools/gen_baseline.py all --output-dir reference-review
```

Another model requires `--repo`, `--revision` (a full 40-character commit SHA),
`--output-dir`, `--gguf-repo` and `--gguf-file`. The last two are associated
GGUF labels; independently verify that the GGUF derives from the intended HF
weights. A changed model or revision cannot write into the default `tests/data`
directory. Local model-directory paths are rejected because they bypass Hub
revision selection. Explicit output directories are caller-owned and can be
overwritten on subsequent runs.

`f32` generates the independent deterministic tiny model, uses one thread and
accepts only `--output-dir`. `all` includes this same tiny fixture even when
another real-model repository is selected. Tokenizer mode does not accept
`--threads`; it does no numerical inference. Use `--help` for the flag reference.
Generation needs the optional HF tooling described in the script. The
ordinary suite can run with Python's standard library and the built runtime,
but its numpy raw-block checks skip without numpy; `--require-tools` makes
that missing dependency a failure.

#### The Flash-Next reference checkpoint

`python tools/gen_baseline.py qwen4exp-tiny --output-dir DIR` runs a small synthetic Qwen4-Exp graph through HF itself, with `tools/qwen4exp_reference.py`, as the independent reference of the [Flash-Next implementation](QWEN38-FLASH.md).
The mode is not part of `all`, takes only `--output-dir` and downloads no weights.

It needs an isolated environment with Torch 2.11.0+cpu, Transformers 5.16.1, NumPy 2.2.6 and safetensors 0.8.0, and refuses other versions, modified model, config or cache sources and optional accelerated kernel packages.
It runs CPU F32 eager attention on one thread.
Torch 2.5.1, which older reference modes use, cannot run this model's int32 scatter, so the environments stay separate.

Its three outputs are `qwen4exp_config.json`, `qwen4exp_weights.safetensors` and `qwen4exp_reference.json`.
The reference holds the weights' canonical and file hashes, the pins and settings, every logit of whole-prompt, sliced and token-by-token cached execution, two follow-up steps, end-of-text cases, the sparse-selection masks and top-k margins, the whole tiny state dictionary, and the exact n-gram lookup ids observed at HF's embedding input, which must agree over all three executions.
All three files are staged before any is published, so a failed reference publishes nothing.
The reference keeps the earlier block where HF's indexer scores at the top-k cut are exactly equal, as `Backend::select_kv` does, since many blocks score exactly 0.0 and torch.topk would keep others, and it refuses a cut within 2e-5 of a tie; the long-prompt fixture was regenerated with a prompt that clears that margin.
The tool reads both indexer layouts HF has had: one top-k row of complete-block scores with a selected-token mask, and, from Transformers b725e7712460 on, batched top-k rows where -inf marks a block HF never selects and per-query selected indices padded with -1; a row with no more complete blocks than the budget keeps them all and adds no cut.
`tests/data/qwen4exp_reference.json` is the committed fixture; the config and weights are regeneration artifacts identified by their recorded hashes.
The reference config sets `output_gate_type` to `sigmoid`, the architecture's output gate, although GGUF does not carry that HF field.

`tests/reference_qwen4exp.py`, in `reference-generator`, checks the dependency and source refusals, the refusal of nonfinite logits, incomplete staging and the fixture's coverage of sparse selection, a partial block, the longest convolution tap and end-of-text boundaries, without importing Torch.
`tests/qwen4exp.py` maps the state to a tiny F32 GGUF without Torch or safetensors, and `tests/qwen4exp_fixture.py`, in `reference-consumer`, checks that mapper's inverse transforms and decodes every tensor independently.
The Qwen4 variants' pinned HF references are `tests/data/qwen4_reference.json`, `qwen4moe_reference.json`, `qwen4tied_reference.json`, `qwen4sigmoid_reference.json`, `qwen4moesigmoid_reference.json` (the routed fixture with the released model's sigmoid gate), `qwen4long_reference.json` and the split-shaped `qwen4split_reference.json` and `qwen4moesplit_reference.json`.
The native checks that read the fixture are listed in [AGENTS](../AGENTS.md), Tests.

A persistence case uses the same weights with `max_position_embeddings` raised to 512 for that case only: independent HF eager forwards of a 257-token prefix and the full 269-token input give the rows a restarted server is held to.

#### File-exact Qwen4Exp HF companion

`tools/qwen4exp_file_reference.py` runs the original pinned HF model on a GGUF's own stored weights.
In the same isolated environment as the tiny reference, pass the pinned HF `config.json`, all six GGUF shards, the token ids and a new output path:

```text
python -X utf8 tools/qwen4exp_file_reference.py --config config.json --gguf shard-00001-of-00006.gguf shard-00002-of-00006.gguf shard-00003-of-00006.gguf shard-00004-of-00006.gguf shard-00005-of-00006.gguf shard-00006-of-00006.gguf --input-ids '[1,2,3,4,5,6,7,8,9,10,11,12,13]' --output hf.json
```

Attention and experts use HF's eager implementations on CPU F32, and HF's expert loop is kept, an adapter loading only the indexed expert's gate and up or down weights at a time.
`loaded_modules` loads ordinary weights around each HF module call and releases them after it, on failure too.
The lookup tables use HF's own row selection, with `tests/spec_decode.py` decoding only the selected spans, so no whole table or expert stack is materialized.
It reads every tensor type the numpy form of `tests/spec_decode.py` decodes, so a released file of mixed types, such as UD-Q4_K_XL, is read on its own weights.
`--max-decoded-mib` (default 3072) bounds one decoded span, not the process, and `--max-tokens` (default 128) bounds the sequence.
The output records each shard's size and SHA-256, the decoded types and coverage, the largest span, the peak RSS, the logits and the mapping round-trip diagnostics.

The same tool reads Qwen4 and Qwen4-MoE files, whose architecture is also `qwen4exp`, the family taken from the config's `model_type` (`qwen4` or `qwen4_text`, `qwen4_moe` or `qwen4_moe_text`, none or a `qwen4_exp` type for Qwen4Exp) and run in that family's reference environment, Transformers at the commit `tools/qwen4exp_reference.py` pins for it.
For these families it runs eager text attention only, refusing `--attention sdpa`, takes `--mmproj` for Qwen4-MoE alone, whose released checkpoint carries the tower, and refuses a GGUF of another architecture, a routed file under a dense config or the reverse, and a file naming no gate whose loader default differs from the config's gate.
Its indexer cuts follow the tiny references' tie rule, an exact tie at the top-k cut keeping the earlier block as `Backend::select_kv` does; it refuses a cut within 2e-5 of a tie, and the output records the rule and the cuts it saw, equal-score and other cuts with their least margins.
`--indexer-ties record` keeps HF's own selections where a cut falls within that floor, lists every such cut as layer, query position, gap and the blocks kept last and dropped first, with a count a layer, and labels the output `not tie-clear`; `refuse` stays the default.
HF's indexer scores one query per top-k, so the position is the query's last visible key, which the record reads from the query's own key list; outputs written before 2026-12-10 list a group and a row of 0 in its place and cannot place a cut.
A reference written that way is a record-only reference: it is not tie-clear, it qualifies no change, and the floor is not widened for it.
`tools/indexer_probe.py --reference REF (--hf-arm ARM | --llmx ROWS) [--nll-limit X] [--output FILE]` says which missed or over-limit rows of a 16k cell such a record's cuts can explain, the probe a cell over its frozen limits needs (docs/QWEN38-FLASH.md, item 5).
ARM is a second record-mode HF output on the same ids and ROWS the stdout of `llmx logits --last N` on them, with `--top` at the vocabulary size when `--nll-limit` is given; a row is checked when `common.hf_depth_top1` calls its top-1 a miss or its NLL differs from the reference's by more than X.
A cut both HF arms list with the same blocks kept and dropped is `same` and explains nothing; one they list with other blocks is `parted`, and one only one side lists is `open`.
A checked row is explained by a `parted` or `open` cut at or before its position, since a cut changes its query's attention and every later row reads that row's keys; the report names the nearest such cut, the count at or before the row, the earliest one and the unexplained rows, and exits 1 when there are any.
Against llmx every cut is `open`, as llmx does not expose its indexer picks or margins, so an early cut explains every later row; an exact llmx probe needs llmx's picks at each recorded cut, as llmx-route-probe gives a router's.
`--routes FILE`, for a Qwen4-MoE file alone, reads llmx-route-probe's routes file of the same ids (docs/TESTS.md, Suite components) and takes llmx's router picks where HF cannot order the experts, by the MiniMax reference's rule (The minimax-m3 file-exact reference, below).
Where a position's picks differ and every expert they differ in scores within `ROUTE_MARGIN_ULPS` ulps of HF's k-th softmax score, the pick is llmx's, weighted by HF's own rule, its scores over their sum; any other differing pick stays HF's and is counted beyond the margin.
`ROUTE_MARGIN_ULPS`, 26240, is twice the largest deviation of llmx's CPU F32 router scores from HF's, 13120 ulps, over two image prompts on Qwen4-35B-A3B Q8_0 whose picks all agree with HF's, measured before any followed run and frozen.
The output's `routes` is the follower's record, as in the MiniMax reference's `hf.json`, and is null without `--routes`.

`--hf-dir DIR` in place of `--gguf` reads a Hugging Face safetensors directory under HF's own names, such as the Qwen4-35B-A3B FP8 release: an F8_E4M3 weight is decoded and multiplied in float32 by its [128, 128] `weight_scale_inv` grid or its one `weight_scale`, the PLE table's rows are read from its numbered shards, and the stored PLE integer vectors must equal HF's own construction.
`--input-ids JSON` or `--input-ids-file FILE` (a JSON array) gives the ids.
`--attention eager|sdpa` selects HF attention, eager by default; SDPA first checks the pinned `transformers.integrations.sdpa_attention` source by SHA-256.
`--last N` passes `N` to HF's `logits_to_keep`, zero keeping every row, and the NLL is computed in float64 as log-sum-exp minus the next token's logit over the transitions the returned rows cover.
`--top K` writes only each row's top `K` ids and logits, ties by id, with the target ids and logits the NLL needs; a top-only record does not measure the omitted logits.
`--mmproj FILE --image FILE` (and `--image-max-pixels N`, by default the processor's 16777216) runs HF's `Qwen4ExpForConditionalGeneration`, or `Qwen4MoeForConditionalGeneration` for a Qwen4-MoE config, instead: HF's own vision tower and merger on the mmproj's own weights, each tensor decoded by `tests/spec_decode.py` and laid out as `tools/vision_reference.py` maps it, the image read by the processor `tools/vision_reference.py` pins, and HF's own forward placing the rows at the ids' image tokens with its own positions; the ids must hold as many image tokens as the image has merged rows.

`python -X utf8 tests/reference_qwen4exp_file.py` checks the shard spans, the HF adaptation and the recovery after a failure: the adapted and the ordinary eager HF logits must be identical on the tiny model, the router ids must match the grouped control, and the non-self-inverse value-head permutation must hold with nonzero hyper-connection norms.
Its `PinnedHFQwen4` cases run in the Qwen4 reference environment, named alone (`python -X utf8 tests/reference_qwen4exp_file.py PinnedHFQwen4`) since the other pinned cases need the Qwen4Exp one.
One of them, `test_tile_rounding_arm`, runs the 16k record's arm that rounds as Vulkan's matrix tiles do on a tiny file of mixed types, and checks product by product that only the dense Q8_0 and Q4_K inputs, K and V hold binary16 values (docs/PRECISION.md, The Vulkan matrix tiles at 16k).
They hold the `qwen4` and `qwen4moe` fixtures' files to full eager HF under the same tie rule within 2e-7, with the same indexer cuts, also with zeroed indexer projections so every cut is an exact tie; they check the floor's refusal and the refusals above, and that the dense file reads its feed-forward tensors and no expert tensor.
A file that holds the paired projections as merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`), as the public Qwen4-35B-A3B files do, is held to the same bound and to its split file's cuts, and a merged tensor beside one of its halves or a row short is refused by name.
Its image cases run the tiny image models' GGUF and mmproj files (`tests/data/vision`) through the image path and hold every logit row of `tests/data/baseline_image_qwen4exp.json` and, in `PinnedHFQwen4`, `tests/data/baseline_image_qwen4moe.json`, HF's full forward, within 2e-5; it needs the image references' Pillow and torchvision beside the pinned environment.

#### The deepseek41 tiny reference

`python tools/gen_baseline.py deepseek41-tiny --checkpoint DIR --output-dir DIR` runs a tiny DeepSeek-V4.1 model through DeepSeek's own inference/model.py and inference/engram.py, with `tools/deepseek4_reference.py`, as the reference of the [deepseek41 plan](DEEPSEEK4.md)'s tiny gate (its section 5.1).
`--checkpoint` names a directory holding DeepSeek's files of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`; the tool copies the 13 files it reads (the inference code, inference/config.json, inference/requirements.txt, encoding/encoding.py, config.json, tokenizer.json and tokenizer_config.json) into its staging directory and refuses any whose git blob oid or SHA-256 is not the one `SOURCE` in the tool pins.
On the test machine that directory is `<pool>/llmx-dsdev3-20261104/hub-1bae0e10`, fetched at that revision on 2026-11-04 (code, configuration and tokenizer only, no weights, with the coordinator's leave); every file it shares with the local checkpoint `<pool>/models/DeepSeek-V4.1-Flash-1017` is byte-identical, and the checkpoint lacks inference/config.json.
The mode is not part of `all` and downloads nothing.

The environment is a Python 3.12.13 venv made in the `python:3.12.13-slim` image, installed offline from kept wheels by `pip install --no-index --find-links WHEELS --require-hashes -r tools/deepseek4_requirements.txt`: torch 2.11.0+cpu, numpy 2.2.6, safetensors 0.8.0, tokenizers 0.23.2, sympy 1.14.0 (engram.py's prime search), Pillow 13.0.0 (image_processor.py, which model.py imports) and their dependencies, 26 lines.
It runs in that image with the venv mounted at the same path and no network (`--network none`).
The tool refuses another Python, any distribution at another version than that file pins, and any distribution it does not pin, so neither TileLang, DeepGEMM, FlashMLA nor transformers can be present; after model.py's import it also refuses those modules in `sys.modules` and an initialized process group.

DeepSeek's kernel.py is TileLang; `tools/deepseek4_kernel.py` stands in for it as the `kernel` module, an F32 CPU form of each name model.py imports, read from the kernel's arithmetic: FP8 E4M3 quantize-dequantize with a power-of-two scale per 32 (`act_quant`), FP4 E2M1 with an E8M0 scale per 32 or an E4M3 scale per 16 (`fp4_act_quant`), sparse attention with its sink and empty-row zeros, and the Sinkhorn split in the kernel's order; casts round to nearest, ties to even, as the CUDA conversions do, and the two GEMMs over quantized activations refuse, since the F32 model has none.
The model formats' quantization runs (the window keys, the index keys and queries, the compressed entries); the activations' does not: the FP8 cast of the attention output (model.py:787 at e5decd76) is left out, as the plan's section 4.5 has it, and the BF16 cast of an Engram row is kept F32 after a check that it changes no value.
The sparse attention runs in F32 throughout as well, so the reference's attention rounds no activation: the kernel's BF16 q and kv inputs and its BF16 cast of the probabilities before the PV product (`acc_s_cast`) are left out, and a one-shot maximum over the row stands in for its block-wise online softmax, as the plan's section 4.5 has it.
Top-k runs in llmx's total order, score then lower index, through a stable sort in place of torch's `topk`.

The tiny model has 8 layers: 0 and 1 window only, 2 to 4 at ratio 2 (2 and 4 compress, 3 reads 2's), 5 to 7 at ratio 1 (5 compresses and picks 4 candidate blocks of 8, 6 reads 5's, 7 selects inside 5's candidates), Engram on 1 and on the ratio-2 source 4, as the file has it on 1 and 14; width 64, four streams, 4 heads of 32 with 8 rotary dims under YaRN, 4 experts at 2 a token with a shared one and a SwiGLU limit of 1, 8 index heads of 32 keeping 16, the real window of 128, a 128-token vocabulary, and Engram's real tokenizer map and multipliers over 2 heads of 32 a n-gram order.
Its weights come from `tests/fixture_deepseek4.py`'s seeded generator, torch-free, so the suite rebuilds them from the golden's seed; Engram's tables are E2M1 values under power-of-two scales, exact in the checkpoint's FP8 and in MXFP4, and `engram_q` and `engram_k` BF16 values whose product is exact in F32.
The seed, 411027, is the one of 60 whose least selection margin was largest; every index, candidate-block and router cut must clear 2e-5, the tiny models' per-logit bound, and cleared 3.8e-5, 1.2e-4 and 3.8e-5.

The golden `tests/data/deepseek41_reference.json` holds the pins, versions, seeds and arguments, the 200-token prompt and every row's logits and next-token NLL, each layer's selections by position (index ids, candidate blocks, routed experts) with the least margin of each kind, the Sinkhorn split and each sublayer's output (the input of `hc_post`, 64 floats, for the attention and the FFN of every layer) at positions 0, 1, 127, 128 and 199, and Engram's constants (primes, offsets, multipliers, the mapped pad id, the 128-id map prefix and the full 129280-id map's SHA-256), every position's hash ids and its gates at positions 0 to 3.
The whole prompt at 1, 2, 3, 64, 127, 128, 129 and 200 tokens and the prompt read at 1, 128 and 129 tokens then decoded token by token to 200 must each give the 200-token prompt's rows within 1e-5 (the largest difference was 9.5e-7), its sublayer outputs at every position within 1e-5 (the largest difference was 2.1e-7) and the same selections at every position, which holds the 1017 fix of the index keys published at every decode step, and the window ring across 128.
Engram's pins: the pad id 2 stands in the text at position 9, where DeepSeek's hash treats it as an ordinary token, the token at position 0 maps to another id, Engram's modules hold no convolution, and the six table rows position 5 reads on layer 1 are zero, so its key row is zero, each stream's dot is +0 and its gate is sigmoid(+1e-3) = 0.50025 under DeepSeek's `copysign` (model.py:362 at e5decd76), not 0.5.
It also writes the tiny file in both `deepseek41` layouts, `deepseek41-tiny-fork.gguf` (the other project's names, the tables in MXFP4, `engram_q` and `engram_k` apart) and `deepseek41-tiny-upstream.gguf` (upstream's names, one table for both layers as F32 with continuing offsets, and `engram_gate` as the product), and records their SHA-256; the golden and both files are staged and published together, and the files are regeneration artifacts.
`tests/reference_deepseek4.py`, in `reference-generator`, holds the golden to the generator's pins, versions, seeds and prompt, rebuilds both files torch-free to the recorded digests and reads every tensor back through `tests/spec_decode.py`, the numpy form under `--require-tools`, equal to the state bit for bit, and checks the tool's refusals and the pure E4M3, E8M0, E2M1 and FP4-per-16 decoders.
By hand, `python tools/deepseek4_reference.py --self-test` in the environment holds torch's E4M3 and E8M0 decoding of every byte to those pure decoders, the port's E2M1 rounding to nearest with ties to even over a grid of 4801 values, and the port's Sinkhorn split to float64 within 1e-5 (largest difference 1.4e-7 on 2026-11-04).
`python tools/deepseek4_reference.py --codecs tests/data/deepseek4_codecs.txt` in the same environment writes the port's codec outputs on the seeded blocks `deepseek4-ops` draws, which that CTest holds bit for bit.
`python tools/deepseek4_reference.py --groups --checkpoint DIR --output-dir DIR` in the same environment writes `deepseek41_groups_reference.json`, the same reference of the same model with four output groups in place of two (`fixture_deepseek4.GROUP_ARGS`), which a tensor group of width 4 can split; the file it is of is not kept, since the tests rebuild it from the golden's seeds.
Its weights have nine seeds, 413162 for the parameters outside the layers and 413166, 413162, 413258, 413194, 414293, 413399, 413236 and 414325 for layers 0 to 7 (`layer_seeds` in the golden), since no one seed for the whole model passed: of 2000, 411162 to 413161, 976 have a selection margin of exactly 0 and 14 came to the last of the four points below.
From layer 0 up, each layer takes the first seed from 413162 on with which, over the layers below it, every selection margin is at least 2e-5 and no value coded to FP8 or FP4 and no scale of its blocks lies nearer than 3e-6 to where its code changes; DeepSeek's code alone judges, and llmx was not run.
The complete model must also pass the golden's 11 other runs, 8 shorter prompts and 3 decoded from the cache, at the bounds the generator holds them to.
It then holds four points: every margin is at least 2e-5; 16 runs with every F32 weight moved by at most one rounding step select the same; they move a logit by at most 5e-6 and a sublayer output by at most 2.5e-6 (here 1.3e-6 and 2.9e-7); and no coded value lies nearer than 1e-6 to an edge where it matters, which the 3e-6 covers.
2737 seeds were turned down on the way: 2732 for a value near an edge (3, 0, 96, 32, 1129, 237, 74 and 1161 for layers 0 to 7) and 5 for a margin (1 on layer 0, 2 on layer 4 and 2 on layer 7); the first start passed.
`python tools/deepseek4_reference.py --groups --search 413162 417161 --checkpoint DIR` repeats the search, some seconds a seed on one CPU; the first number is also the seed outside the layers, so another range gives another model.
The 3e-6 lies above llmx's largest rounding before such a coding on a CPU, 2.9e-6; a graphics card's was not measured here, so a card that takes another code is looked into and no other seed is taken for it.
Without the FP8 rounding the golden's logits would move by up to 0.157 and without the FP4 rounding by up to 0.291, against the bound of 2e-5.
Its runs differ from the 200-token prompt's by at most 1.1e-6 in the logits and 2.0e-7 in the sublayer outputs, and its least margin is 2.39e-5 (2026-12-30).

`python tools/deepseek4_reference.py --dspark tests/data/deepseek41_reference.json --checkpoint DIR --output-dir DIR` in the same environment writes the tiny DSpark reference, `deepseek41_dspark.json`, and its sidecar, `dflash-tiny.gguf`, staged and published together, the sidecar a regeneration artifact: the golden's trunk with three DSpark stages of 6 experts at 3 a token, a block of 5, noise id 127, taps on layers 3, 4 and 6 and a Markov rank of 16 (`fixture_deepseek4.DSPARK_ARGS`), whose state must hold the golden's trunk bit for bit; the stages' own parameters (`mtp.*`) are drawn from the drafter seed `DSPARK_SEED`, 46.
Of the 208 seeds searched between 1 and 340 it has the largest least margin over the window rows, the stages' context rows coded to FP8, and the block rows, values and block scales alike: 3.05e-5 code spacings on its block rows and 1.55e-4 on its window rows, the next best seed's 2e-5.
No floor holds them: the block site codes 128,640 values over the two cases, so its least margin follows the count rather than the seed, and no seed passed 3.34e-5 there.
`--dspark GOLDEN --checkpoint DIR --search FIRST LAST` repeats that search (`fixture_deepseek4.search_drafter_seed`, a run a seed of about a minute on one CPU).
It runs DeepSeek's `forward_spec` on the F32 kernel port, the window's FP8 cast of the stages' context and block rows kept as the trunk's, after each decoded token of the golden's prompt read at 1 and at 130 tokens, past the window, and records each block's drafts, the reference's last pick and each row's margin between its top two logits, the drafts' logits at positions 1, 2, 3, 64, 126 to 131 and 199, the least draft margin and each coding site's least margin (`format_margins`: `window`, `block` and the trunk's window keys, index keys and queries and compressed entries, the trunk's least of them 3.93e-6), every window row's codes by stage and position (`window_codes`, the E8M0 exponent byte then the 32 E4M3 bytes, the same from either prompt read) and the sidecar's SHA-256.
`arch-deepseek4`'s `--dspark` mode, run by the suite's `deepseek4` component, holds llmx's drafts and draft logits to it (docs/TESTS.md).
`python tools/deepseek4_reference.py --vision tests/data/deepseek41_reference.json --checkpoint DIR --output-dir DIR` (or `python tools/gen_baseline.py deepseek41-vision --checkpoint DIR --output-dir DIR`, which reads the trunk golden from the output directory) in the same environment writes the vision references from DeepSeek's image_processor.py, vision.py and model.py at the pinned revision, all four outputs staged and published together; it ran in about a minute on 2026-11-16.
`deepseek41_image_fit.json` holds the padded fit under the release's processor arguments (patch 14, merge 3, min_pixels 544 squared): `plan_image_grid` and `load_image` with Pillow 13.0.0 for 5 images of `tests/data/images` (each named with its SHA-256) at 13 budgets from 4 rows to 1024, which reach the raise to min_pixels, the solve's normal, very tall and very wide branches, scaling up and down, padding on either side and budgets met exactly, each case's size, grid, block rows, padded RGB and BF16 patches (as F32 bytes in row order) by SHA-256, and what the official code does below 4 rows (budget 1 fails in its square root, budgets 2 and 3 plan an empty grid), which llmx refuses; `image-decode` reads it (docs/TESTS.md).
`deepseek41_vision_reference.json` holds the tiny -vl model: the golden's trunk with `fixture_deepseek4.VISION_ARGS` (a tower of width 32, 2 heads, 2 blocks and a feed-forward of 48, onto width 64, min_pixels 42 squared, image id 127), the tower and markers drawn from seed 411101 and each layer's `bias_vl` from bias seed 411101, the first tried, whose cuts cleared the floor.
Its encoder cases are five images through `load_image` and the model's tower in float32, in float32 with the attention's exp and PV sums taken over keys in sequence as llmx's CPU attention takes them (`llmx_order_attention`, replacing vision.py's `scaled_dot_product_attention`), and in float64 (the same weights widened, block rows with the start, end and newline rows): 420-16x16.jpg at grid 3x3 (4 rows, one token), rgb-23x37.png at 4x3 (6 rows), photo-300x200.png at budget 20 (8x12, 17 rows), photo-300x200.jpg at 15x22 (47 rows) and photo-300x200.png at budget 5 (2x3, 4 rows, thinner than one token, which the aligner pads), whose float32 errors against float64, relative to max(1, the row's largest magnitude), were 9.6e-8, 1.5e-7, 1.1e-7, 1.6e-7 and 7.0e-8, and 9.6e-8, 1.4e-7, 1.3e-7, 1.5e-7 and 7.6e-8 in llmx's order; each image's bound is twice the latter (1.9e-7, 2.7e-7, 2.6e-7, 3.1e-7 and 1.5e-7), and llmx's CPU rows were 5.2e-8, 5.3e-8, 7.9e-8, 1.1e-7 and 7.6e-8 from float64.
Its prompt is `<user>`, the marker, the release's blank-line join, `Describe.` and `<a>` as `fixture_deepseek4.VL_TEMPLATE` renders an image part and its text, 37 ids with the 17-row block of photo-300x200.png at budget 20, through `Transformer.forward(ids, 0, images, token_types)` whole, with the trace of the trunk golden: every logit row, each layer's routed experts, the least margins (router 4.4e-4 over 296 cuts, index 5.4e-5, candidate 1.9e-3, all above 2e-5), the hash ids with the three text positions after the block whose n-grams the block cuts, and the logits' move when the tower's rows are float64's, 2.1e-6, from which the bound is 2e-5 plus twice it, 2.42e-5.
The prompt reruns with each image mechanism taken out of DeepSeek's classes, bias in place of bias_vl, the hash given no mask (no Engram cut) and Engram given no mask (no skip), and the generator refuses a golden where one of them moves no routed expert and no top-1 token; at seed 411101 they move 31, 7 and 75 routed selections and 3, 4 and 18 top-1 tokens, bias_vl already on image rows of layer 0, the first MoE layer, whose rows hold the text before the block, the block and the text after it, and the golden records each move (`witnesses`).
The -vl file and the mmproj are regeneration artifacts the suite rebuilds torch-free to the recorded SHA-256s (aaabb7eb6ce4... and 65cf300304aa...).
The layered file-exact reference on the real file is a later branch.

#### The minimax-m3 tiny reference

`python tools/gen_baseline.py minimax-tiny --output-dir DIR` runs `tools/minimax_reference.py`, which writes `minimax_m3_reference.json`, the golden of the suite's `minimax` component (docs/TESTS.md), from transformers' own `MiniMaxM3VLForCausalLM`.
The environment is the HF reference venv of [MINIMAX](MINIMAX.md): Python 3.12.13 in the `python:3.12.13-slim` image, torch 2.11.0+cpu and transformers 5.23.0, built with `python -m venv ENV`, `ENV/bin/pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu` and `ENV/bin/pip install transformers==5.23.0 numpy` in that image (numpy 2.5.5 on 2026-11-29), run with no network; the tool refuses another Python, torch or transformers, or transformers sources other than the pinned ones (the minimax_m3_vl modeling and configuration modules and the cache utilities, each by SHA-256), and keeps the Hub offline.
If a version differs, the diagnostic names the required and installed versions before the tool reads the modeling files.
The mode is not part of `all` and downloads nothing.

Each fixture of `tests/fixture_minimax.py` (`small` and `wide`, docs/MINIMAX.md, Classes and checks) is built from its seed by that module's generator, torch-free, loaded into HF's model with every parameter and buffer, the router bias among them, checked by name and shape, and run in float32 with eager attention on one CPU thread.
Norm weights are Gemma offsets on a grid of 2^-19 below 1/8, so the file's folded `1 + w` is HF's scale exactly.
The scored sequence is 64 or 272 ids from 2 to 127, run whole and token by token through HF's cache, whose rows must agree within 1e-5 (7.8e-7 and 1.9e-6); the golden keeps the whole run's logits and next-token NLL.
Greedy decoding takes 24 ids after the prompt `the quick brown fox`, its bytes as ids, the fixture's vocabulary being the 128 byte-level characters.
The seed is the first from 312026 whose router and index cuts and greedy picks all clear 2e-5, the per-logit bound: 312026 for both, least margins 1.9e-4 (router), 2.6e-3 (index) and 4.0e-3 (greedy) for `small`, 3.2e-4, 6.0e-2 and 1.0e-2 for `wide`.
The same weights keeping every block give rows past the first drop 0.92 and 0.10 away, recorded as the witness that the selection ran.
It also writes each fixture's GGUF and records its SHA-256, so the suite's writer is held to the reference's file; a second run gives the same bytes.

#### The nemochonk tiny reference

`python tools/gen_baseline.py nemochonk-tiny --output-dir DIR` runs `tools/nemochonk_reference.py`, which writes `nemochonk_reference.json`.
No transformers implementation of the architecture exists, so the reference is llmx's own F32 torch model written from the publisher's model definition ([NEMOCHONK](NEMOCHONK.md), 7. Precision and references); it needs Python 3.12 and torch 2.11, runs on one CPU thread and downloads nothing.
It reads tensors in the convention of the GGUF files: stream weights after their sigmoid, the retention as a diagonal mix, `ssm_a` as -exp(A_log) and the Householder keys, values and betas in update-major order.

The fixtures of `tests/fixture_nemochonk.py`, torch-free, are `nano` and `flash`: the same weights of every block kind (a delta-product mixer with a dense FFN, alone and with a latent MoE, sparse attention with a latent MoE and with a dense FFN, and the MTP block), on the two sides of each switch the released models differ by.
`nano` selects experts by score plus bias, has no decay bound and its MTP MoE reads the shortcut; `flash` selects by logit plus bias, bounds the log decay at -1 and its MTP MoE reads the FFN input.
The routed experts are exact MXFP4 values; every other tensor is F32.
The scored sequence is 48 byte-token ids, run whole, in chunks of 7 and token by token through the caches, whose rows agree within 3.1e-6; the MTP block's logits are kept for each position with the next token, run whole and token by token.
The indexer keeps 5 keys, so positions from 5 on are sparse; keeping every key moves the logits by up to 1.7, the witness that the selection ran, and the counts of bias-moved selections and clamped decays witness the switches.
The seed is the first from 512026 whose router and indexer cuts and greedy picks all clear 2e-5: 512026 for both, least margins 3.0e-4 (router) and 6.4e-5 (indexer) for `nano`, 7.2e-4 and 2.2e-4 for `flash`.
Greedy decoding takes 16 ids after the first 8 of the sequence.
The golden records the SHA-256 of each fixture's file with and without the MTP block, so the suite's writer is held to the reference's file.

`python -X utf8 tools/nemochonk_reference.py --images` writes `tests/data/nemochonk_image_reference.json`, the prompts with images of `fixture_nemochonk.IMAGE_CASES` on the nano fixture; it needs cv2 and Pillow too.
The images' rows are `tools/pixtral_vision_reference.py`'s tower on the tiny mmproj, laid out as mistral_common's `ImageEncoder` lays them out, whose ids they equal, and take the place of the marked ids' embeddings.
Each case keeps its ids, every logits row, 8 greedy ids and its bound, the F32 bound plus twice what the tower in float64 moves the logits by; the seed is the first from 512026 whose cuts and greedy picks clear 2e-5 and whose rows read in chunks of 7 agree within 5e-6: 512029.
`tools/nemochonk_file_reference.py run --image-rows ROW=FILE` takes an image's rows on a real file the same way.

`tools/nemochonk_file_reference.py run` runs the same model on a GGUF's stored weights, each block decoded by `tests/spec_decode.py` just before every row runs through it and a routed expert only when a token picks it, and writes per row and position the top 20 logits, the log-sum-exp, the next id's NLL and the SHA-256 of the F32 row, with `hf-NAME.npy`, the F32 logits of the row's last 512 positions; `selftest` holds that layered run to the whole forward on the tiny fixtures' files, bit for bit, and on both to a run that follows the reference's own picks, by score on `nano` and by logit on `flash`.
The file's router scores often sit within an ulp of each other at the cut, where the reference's F32 cannot order the experts, so `run --routes DIR` reads `DIR/NAME.routes` from llmx-route-probe and takes llmx's pick there through `RouteFollower` of `tools/qwen4exp_file_reference.py` (File-exact Qwen4Exp HF companion, above), weighted by the reference's own formula, with the distance measured on the keys the file's `router_bias_space` names, sigmoid score or logit plus bias; a differing pick beyond the space's `MARGIN_ULPS` stays the reference's and fails the row.
`margin` follows every llmx pick of a row and prints the router's largest score deviation from llmx's in ulps of the k-th score; `MARGIN_ULPS` is twice that over the first 64 ids of the long raw row, frozen before the gate's run ([NEMOCHONK](NEMOCHONK.md), 7. Precision and references).
For each sparse position, past the indexer's top-k of 2048, the run also records how far keeping every key would move the attention output, the witness that the selection ran; a tie across the indexer's cut keeps its lower keys, as llmx does.
`compare --output-dir OUT --name NAME --llmx FILE` holds llmx-route-probe's rows of a row to the run's with `tools/minimax_file_reference.py`'s compare, at the file-exact bounds of `tests/baseline_qwen35.py` (window NLL 0.02, top-5 overlap 5 at the last position), and fails a row with a pick beyond the margin.

#### The sensenova_loop tiny reference

`tools/sensenova_loop_reference.py --modeling FILE [DIR]` writes `sensenova_loop_reference.json`, the golden of the suite's `sensenova-loop` component (docs/TESTS.md), from transformers' `Qwen3_5ForCausalLM` with the loop and routers that the modeling_sensenova_loop.py of `sensenova/SenseNova-Loop-9B` installs (docs/SENSENOVA.md, 4. Correctness).
The environment is Python 3.12.13 in the `python:3.12.13-slim` image with torch 2.11.0+cpu and transformers 5.18.0, the version the checkpoint's config.json names, run with no network; the tool refuses another Python, torch or transformers, transformers sources other than the pinned ones (the qwen3_5 modeling and configuration modules and the cache utilities) and a modeling file other than the pinned one, each by SHA-256.
transformers 5.23.0 does not run the remote code, which returns a `Qwen3_5ModelOutputWithPast` that 5.23.0 no longer defines.

The fixture of `tests/fixture_sensenova_loop.py` is built from its seed torch-free, loaded into HF's model with every parameter checked by name and shape, and run in float32 with eager attention on one CPU thread; HF's execution plan must be the fixture's visits, and every forward must call two routers for each loop visit.
The scored sequence is 64 ids from 0 to 255, run whole and token by token through HF's cache, whose rows must agree within 1e-4; the golden keeps the cached run's logits and next-token NLL, HF's `inv_freq` and attention scaling, and the router mixes' range.
Greedy decoding takes 24 ids after the prompt `the quick brown fox`, its bytes as ids; the seed is the first from 412026 whose greedy picks clear 2e-5: 412026, least margin 4.6e-3, whole and cached rows within 3.9e-6, 1440 router calls over the 90 forwards, router mixes in [1.0e-11, 1] and attention scaling 1.06931.
It also writes the fixture's GGUF and records its SHA-256, so the suite's writer is held to the reference's file.

#### The minimax-m3 file-exact reference

`tools/minimax_file_reference.py` runs transformers' own `MiniMaxM3VLForCausalLM` on a GGUF's stored weights, in the minimax tiny reference's pinned environment (above), float32 with eager attention and eager experts.
`rows --hf DIR --output-dir OUT` tokenizes the rows offline with the checkpoint's own tokenizer and chat template (`config.json`, `tokenizer.json` and `chat_template.jinja` in DIR) and writes `rows.json` and each row's ids: `raw`, tokens [0, 512) of `tests/data/wiki.test.raw`; `chat`, one user message (an instruction to summarize and characters from 200000 of the same text) rendered with the generation prompt to 512 ids; `long`, tokens [512, 2816), which crosses the first sparse drop at position 2048.
`run --hf DIR --gguf SHARD... --output-dir OUT` writes `hf-NAME.npy`, the logits of each row's last 512 positions, and `hf.json`: each row's next-token NLL in float64, each layer's least router and index cut margin and its index cuts within 1e-3, the first position whose kept blocks are fewer than its visible ones, the shards' sizes and SHA-256, the decoded types and the peak RSS.
Every module's weights are read by `tests/spec_decode.py` just before HF calls it and released after (`loaded_modules`), embedding rows as the ids select them and the head whole, and the expert loop indexes one expert at a time, decoded by a pool of threads ahead of the loop in the router's hit order, so the run holds about 7 GiB at 8 tokens.
Every norm is stored as 1 + w; the reference takes the stored value less 1 and refuses a norm whose 1 does not add back exactly.
`compare --output-dir OUT --name NAME --llmx FILE` reads `llmx logits --last 512 --top V` output over the whole vocabulary and reports the largest logit and target NLL errors, the window's mean NLL against HF's, top-1 agreement with HF's margin at each disagreement, and top-5 overlap, held to the file-exact bounds of `tests/baseline_qwen35.py` (`FILE_EXACT_BOUNDS`: window NLL 0.02, top-5 overlap 5 at the last position).
`tests/reference_minimax_file.py` holds the adapter on both tiny fixtures' files to HF's model with eager experts bit for bit, first sparse position included; HF's default grouped expert products, which the tiny golden ran, sit 4.8e-7 from eager on `small` and 0 on `wide`.

The file's router biases sit near 20, where F32 steps by 1.9e-6, so two experts' biased scores often round to the same value at the cut, and HF's top-k, whose order at a tie is unspecified, takes either; there HF is no reference for the pick (docs/MINIMAX.md, Classes and checks).
`run --routes DIR` reads `DIR/NAME.routes`, which llmx-route-probe writes beside its rows (docs/TESTS.md, Suite components), and a router hook compares llmx's pick of each position with HF's.
Where they differ and every expert in which they differ scores within `MARGIN_ULPS` ulps of HF's k-th score, the pick is llmx's, weighted by HF's own formula; any other differing pick stays HF's and is counted beyond the margin.
The hook is `RouteFollower` of tools/qwen4exp_file_reference.py, which tools/inkling2_file_reference.py and the Qwen4-MoE file reference take as well with their own margins (docs/INKLING2.md, 6. Correctness, and File-exact Qwen4Exp HF companion, above); it keys each router call by llmx's layer key and reads that key's rows in order, so chunked and looped forwards follow too.
`MARGIN_ULPS`, 98, is a frozen budget sized from raw[:64] before the full rerun, the distance on HF's own scores within which its F32 cannot order the experts; since it is measured on HF's scores, a larger llmx deviation can only fail a row (docs/MINIMAX.md, Classes and checks).
`hf.json` then gives each row's `routes`: the margin, each routed layer's followed, exact-tie and beyond counts with its largest score and router logit deviations from llmx's and the position of its largest score deviation, every differing pick with its distance in ulps, and the first position where a pick differs.
`compare` adds those counts, fails a row with a pick beyond the margin, and prints `PASS with N tie picks followed`, so the claim names the picks HF could not order.
The pinned tie case builds a fixture whose router scores tie at the cut at every position and holds the reference, given each pick of the tie, to HF's model with that expert biased a step ahead, and a pick outside the tie to HF's own output, counted beyond the margin.

A device check of the real file (docs/MINIMAX.md, Classes and checks) needs two references of its row, rebuilt from the file and the checkpoint whenever they are lost:
`rows --hf DIR --output-dir OUT` (the tokenizer alone, seconds), then `llmx-route-probe SHARD1 IDS CPU/raw 512 512` on the CPU with IDS the `raw` ids of `rows.json` space separated, which writes `raw.txt`, the CPU F32 rows a device row is held to, and `raw.routes`, then `run --hf DIR --gguf SHARD... --output-dir OUT --rows raw --routes CPU`, which writes `hf-raw.npy` and `hf.json` for `compare`.
Neither holds the file in anonymous memory: the probe maps it and the reference reads each span with `read`, so both run on a machine with less memory than the file.

#### The qwen35 tokenizer reference

`tokenizer-qwen35` writes `tests/data/baseline_tokenizer_qwen35.json` from the `tokenizer.json` of `Qwen/Qwen3.5-0.8B` at commit `2fc06364715b967f1860aea9cf38778875588b17` (SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`), read with the `tokenizers` library, and the `tokenizer_config.json` of the same commit (SHA-256 `49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c`).
It refuses either file when its SHA-256 differs, and `tests/reference_generator.py` requires the committed golden to record the generator's texts, commit and digests.
It accepts only `--output-dir` and is not part of `all`.
It holds HF's ids for its texts and the part of the vocabulary those texts reach: every merge that forms a substring of a text, the tokens those merges form, the 256 byte tokens and the added tokens, so `tests/tokenizer.py` checks llmx's pretokenizer without a model file.
It keeps apart the 7 control tokens only `tokenizer_config.json` adds, which `tests/tokenizer.py` holds to one id each, and gives every added token the type the GGUF files give it.

It was generated in a second isolated venv, which the qwen35 references share and which leaves the transformers 4.55.2 environment above as it is: Python 3.12.13 with torch 2.5.1+cpu, transformers 5.17.0, tokenizers 0.23.2, huggingface_hub 1.33.0, safetensors 0.8.0, numpy 2.2.6 and Jinja2 3.1.6.
Since 2026-10-25 it also holds torchvision 0.20.1+cpu and Pillow 13.0.0 for the image references below, which `qwen35_environment` requires of every qwen35 reference; no text reference was regenerated, and every text fixture's bytes are unchanged.

Every Qwen3.5, 3.6 and 3.8 GGUF read on the Linux machine holds the same 248,320 tokens, token types and 247,587 merges.
That is 45 distinct files: 18 qwen35 and 11 qwen35moe models, 2 DFlash drafters (`dflash`), and 14 files of Qwen3.8-Flash-Next (`qwen4exp`) and its MTP heads, which carry the same tokenizer.
They are that `tokenizer.json`'s vocabulary, merges and 26 added tokens, 7 control tokens it lacks (248070 to 248076, from `tokenizer_config.json`) and 243 unused padding entries.
An added token is control (type 3) when HF marks it special or it is written `<|name|>`, which takes in the six fim and repo tokens (248060 to 248065) that HF leaves unspecial, and user-defined (type 4) otherwise: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>` and `</think>`.
That gives 27 control and 6 user-defined tokens in each file.

transformers 5.17.0 loads this repository as `Qwen2Tokenizer`, which replaces the file's pretokenizer with the qwen2 regex and adds the 7 control tokens.
Its ids therefore differ from `tokenizer.json` on text with combining marks (Thai and Devanagari) and on those 7 tokens, so the qwen35 tokenizer golden takes its ids from `tokenizers` and the file itself, and any qwen35 reference that tokenizes through `AutoTokenizer` must be checked against it.

#### The deepseek41 tokenizer reference

`tokenizer-deepseek41` writes `tests/data/baseline_tokenizer_deepseek41.json` from the `tokenizer.json` of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at commit `1bae0e1088993b9b82de08f59de5be5a34e42170` (SHA-256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`), read with `tokenizers` 0.23.2, and the token types of the first shard's header of the 1017 GGUF file.
`--checkpoint DIR` names the directory holding that `tokenizer.json`, on the test machine `<pool>/llmx-dsdev3-20261104/hub-1bae0e10`, fetched for the deepseek41 tiny reference, and `--weights-gguf` the shard, `<pool>/models/DeepSeek-V4.1-Flash-1017-GGUF/DeepSeek-V4.1-Flash-MXFP4-00001-of-00012.gguf`, of which it reads the metadata alone.
It refuses a `tokenizer.json` of another SHA-256, a header naming another pretokenizer than `joyai-llm`, and a header whose tokens or merges are not the `tokenizer.json`'s; `tests/reference_generator.py` requires the committed golden to record the generator's texts, commit and digest.
It is not part of `all` and downloads nothing; it ran offline in a Python 3.12.13 venv in the `python:3.12.13-slim` image.
As for qwen35, it keeps the merges that form a substring of a text with the tokens they form, the 256 byte tokens and the 1283 added tokens, and each fixed text's pretokenized pieces, which `tests/tokenizer.py` prints beside a failing text.

The `tokenizer.json` holds an empty normalizer, three `Split` pretokenizers with `Isolated` behaviour and a `ByteLevel` one without its regex, and BPE without byte fallback over 128000 tokens and 127741 merges, with 1283 added tokens (1229 special, none stripped or single-word).
The first shard's header names `tokenizer.ggml.pre` `joyai-llm` and holds that file's 129280 tokens (the vocabulary and the added tokens) and merges content for content, which the generator checks; `add_bos_token` is false in both.
Every added token has type 3 (1278 of them) or 4 (5) there and every other token type 1, so llmx matches all of them before pretokenization, as `tokenizers` matches its added tokens; the golden takes these types from the header, not from a naming rule.
`tokenizers` 0.23.2's regex engine reads Unicode 16.0, which the golden's version probes pin: letters of 15.0, 15.1 and 16.0 join a letter run and code points 16.0 leaves unassigned do not; its `\s` is White_Space, so U+001C to U+001F, U+180E, U+200B and U+FEFF are not spaces.

#### The nemochonk control-text reference

`control-text-nemochonk` writes `tests/data/nemochonk_control_text.json` from Mistral 5 Nano's `tekken.json` in `--checkpoint`, the chat template `tools/nemochonk_chat_template.jinja` and the merges in the header of the GGUF file `--weights-gguf` names, with mistral_common 1.13.1, transformers 5.17.0 and Jinja2 3.1.6.
It holds mistral_common's ids of conversations whose text spells control tokens or whose parts hold images, each image as its one `[IMG]`, checked to be the template's text, and replies as its own parsers (`experimental/think.py`, `experimental/tools.py`) split them by token.
The generator also holds the template to mistral_common on 740 orders it does not store: one to four of two texts, an empty text and an image in a user message, and one or two of them in each of two messages in a row.

#### The deepseek41 control-text reference

`control-text-deepseek41` writes `tests/data/deepseek41_control_text.json` from the same `tokenizer.json` (SHA-256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`) and the `encoding/encoding.py` of `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `8108c1f` (SHA-256 `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`), which the release's card calls the authoritative prompt format, read with `tokenizers` 0.23.2 and Jinja2 3.1.6.
`--checkpoint DIR` names a directory holding the two files, encoding.py under `encoding/`; the generator refuses either at another SHA-256, downloads nothing, and is not part of `all`.
It holds seven conversations in chat mode whose request text holds control-token text (a user's text with `<think>`, the DSML marker and a grounding marker, a quoted prompt in user and tool content, a plain one, a system message, grounding markers in an assistant's content, a tool call whose arguments hold them, and every added token but the image marker between words), each with encoding.py's prompt, its `tokenize_prompt` ids and HF's ids for the whole string.
encoding.py gives control ids only for its template's markers and, in an assistant's content, reasoning and call arguments, the eight grounding markers it lists, which the golden records as `kept`; every other text of a request is encoded without the added tokens, so the ids differ from the whole string's in every case but the plain one (user 19 against 14, the quoted prompt 59 against 27, every added token 18866 against 2568).
The golden's template writes each conversation as encoding.py does, which the generator checks under Jinja before it records it, and it keeps the part of the vocabulary the prompts reach as the deepseek41 tokenizer golden does, with that golden's token types; `tests/reference_generator.py` requires it to record the generator's template, pins and those types, and runs the generator to its end on stand-ins for DeepSeek's two files.
It was written on 2026-12-14 in a Windows venv of Python 3.12.1.

#### The inkling2 tokenizer reference

`tokenizer-inkling2` writes `tests/data/baseline_tokenizer_inkling2.json` from the `tokenizer.json` of Inkling-2-Mini (SHA-256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`), read with `tokenizers` 0.23.3, and the token types of the header of `unsloth/Inkling-2-Mini-GGUF`'s `Inkling-2-Mini-UD-Q8_K_XL.gguf`.
On the test machine `--checkpoint` is `<pool>/models/hf/Inkling-2-Mini-config` and `--weights-gguf` `<pool>/models/Inkling-2-Mini-unsloth/Inkling-2-Mini-UD-Q8_K_XL.gguf`; it ran offline in the venv at `<work>/ink5/job/venv` in the `python:3.12.13-slim` image.
It refuses what the deepseek41 one refuses, with `inkling2` as the pretokenizer, and keeps the same parts of the vocabulary, with every piece of a text that the vocabulary holds whole, which `ignore_merges` reads.
It also takes the first 8 vocabulary entries, by id, that are whole UTF-8, one piece of the split, and split by the merges alone, each with the ids BPE alone gives, so the test shows the whole-piece lookup ran.

The `tokenizer.json` has no normalizer, a `Split` of the o200k_base pattern with `Isolated` behaviour and a `ByteLevel` step without its regex, and BPE with `ignore_merges` over 199998 tokens and 424413 merges, written as pairs, with 60 added tokens, all special.
The header names `tokenizer.ggml.pre` `inkling2` and holds those 200058 tokens and the merges content for content; every added token has type 3 there and every other token type 1.
#### The nemochonk tokenizer reference

`tokenizer-nemochonk` writes `tests/data/baseline_tokenizer_nemochonk.json` from the `tekken.json` of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (SHA-256 `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c`), its ids from mistral_common 1.13.1's `Tekkenizer` (tiktoken 0.14.0), and the tokens, types and merges of the header of `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`'s `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, of which the first 64 MiB suffice.
It ran in a Windows venv of Python 3.12.1 with `tokenizers` 0.22.2, whose `Split` of the file's pattern gives the pieces a failing text prints.
It refuses a `tekken.json` of another digest, a header naming another pretokenizer, and a header whose tokens are not tekken.json's 1000 special tokens and then its 261144 byte-mapped vocabulary entries, with type 3 for the specials and 1 for the rest.
The `tekken.json` pattern is o200k_base's without the contractions and with digits cut in groups of three from the right (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`); the header names `tokenizer.ggml.pre` `tekken-num3` and carries 532391 merges, by which BPE alone forms every vocabulary entry whole, so the golden has no whole-piece witness.
Tekkenizer never reads a special token's text, so a text holding one takes the special's id, the longest special first at each place, and the Tekkenizer's ids of the text between them, as the chat template's markers are read.

#### The minimax tokenizer reference

`tokenizer-minimax` writes `tests/data/baseline_tokenizer_minimax.json` through the same generator as `tokenizer-deepseek41`, from the `tokenizer.json` of `MiniMaxAI/MiniMax-M3.1-Flash` (SHA-256 `bb1f1626cf01448f1e3b6036d0a061ffc66c91d9046aada14ea23a5441b5ad6e`), and the token types of the first shard's header of `unsloth/MiniMax-M3.1-Flash-GGUF` UD-Q8_K_XL at revision `b17b7f5459c0b8f127ea12ee774409b282521d6a`.
The copy read, on the test machine `<pool>/models/MiniMax-M3.1-Flash/hf`, records no revision, so the golden pins it by digest alone (`tokenizer_revision` null); `--checkpoint` names that directory and `--weights-gguf` `<pool>/models/MiniMax-M3.1-Flash-UD-Q8_K_XL-00001-of-00007.gguf`.
It ran offline in the minimax tiny reference's venv (The minimax-m3 tiny reference, above) with `tokenizers` 0.23.3, in the `python:3.12.13-slim` image.
The `tokenizer.json` holds an NFC normalizer, one `Split` with `Removed` behaviour and `invert` and a `ByteLevel` pretokenizer without its regex, and BPE without byte fallback over 200000 tokens, with 61 added tokens, none stripped, normalized or single-word.
The header names `tokenizer.ggml.pre` `minimax-m2` and holds those 200061 tokens and the merges content for content, then 3 padding tokens of type 5 (200061 to 200063) that `tokenizer.json` lacks, which the generator allows past its tokens only as type 5; the added tokens have types 3 (54) and 4 (7).
As for deepseek41 it keeps the merges that form a substring of a text, here of the text and of its NFC form, and the fixed texts' pieces, which HF gives for the normalized text.

#### The Unicode class table

`src/core/unicode_class.hpp` and `src/core/unicode_nfc_table.inc` are written by `python tools/gen_unicode_table.py --ucd DIR` from four files of the Unicode 16.0.0 character database, the first two fetched on 2026-11-04 with the coordinator's leave and the NFC pair on 2026-11-15, and refused by the generator unless each has its SHA-256:

| File | URL | SHA-256 | Bytes |
|---|---|---|---:|
| `DerivedGeneralCategory.txt` | `https://www.unicode.org/Public/16.0.0/ucd/extracted/DerivedGeneralCategory.txt` | `7676ab755a41ef82108460238569e60ad65c191ddafe61b36c6765ec1353f293` | 274423 |
| `PropList.txt` | `https://www.unicode.org/Public/16.0.0/ucd/PropList.txt` | `53d614508e2a0b2305a8aa21cd60d993de9326cdf65993660dfcce4503548583` | 144253 |
| `UnicodeData.txt` | `https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt` | `ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f` | 2175362 |
| `DerivedNormalizationProps.txt` | `https://www.unicode.org/Public/16.0.0/ucd/DerivedNormalizationProps.txt` | `4d4c03892dea9146d674b686e495df2d55a28d071ac474041d73518f887abddc` | 1372269 |

The files are not committed; on the test machine the first two are kept in `<work>/llmx-dsdev5-20261104/ucd16` and all four in `<work>/vllm1/ucd16`.
The header they give has SHA-256 `1beb875f4b8216f6959d8a81a0c8ba75eee313d9ff67d2b89ac5627be408c1bc` and 2797 runs, and the NFC tables `7e7be3e2626523394f3b694066f342eac22cf387e5ff9e3f1e2d18b568bdb851`, with 393 combining-class runs, 2081 decompositions, 961 compositions and 119 quick-check runs.
Canonical normalization of an assigned code point never changes between versions (the Unicode normalization stability policy), so `tests/tokenizer.py` holds NFC to `unicodedata` over the code points the running Python assigns.
Unicode 16.0 is the version the reference's regex engine reads (The deepseek41 tokenizer reference, above), while Python 3.12's `unicodedata` is at 15.0.0 and 3.13's at 15.1.0; between those and 16.0 no assigned code point changes its category group, and none changes its case, so `tests/tokenizer.py` holds the table to `unicodedata` with no exception listed.

#### The image decoding references

`tools/gen_baseline.py image-decode` (`tools/image_reference.py`) writes `tests/data/image_decode.json` and the image files under `tests/data/images` that `image-decode` reads ([VISION](VISION.md), section 2); it takes only `--output-dir` and is not part of `all`.
It runs in the qwen35 venv above, with its pinned torchvision and Pillow, and refuses another Pillow wheel or codec: the wheel tagged `cp312-cp312-manylinux_2_27_x86_64` and `manylinux_2_28_x86_64`, reporting libjpeg-turbo 3.2.0 and zlib 1.3.1, each recorded in the fixture (the coordinator's and the reviewer's decision of 2026-10-25).
It was generated on 2026-10-25 in a `python:3.12.13-slim` container on the Linux machine (an AMD EPYC 7262, which takes torch's AVX2 resize kernel).
It makes its own images: PNGs by a writer of the module over zlib, so every color type, bit depth, filter and interlace is reached, and JPEGs, GIF and WebP by Pillow.
The reference for each is transformers' `load_image` (Pillow's decoding, `exif_transpose` and conversion to RGB), then `Qwen2VLImageProcessor`'s smart_resize and torchvision resize at the Qwen 3.5 and 3.8 processor's settings; the fixture keeps the digests of those bytes, and the bytes themselves for images of 4096 pixels or fewer, so the suite needs neither Pillow nor torchvision.

`tools/inkling2_vision_reference.py --fit tests/data` writes `tests/data/inkling2_image_fit.json` and the `inkling-*.png` images under `tests/data/images`: transformers' `Inkling2ImageProcessor` (transformers 5.24.0, torch 2.15.0, torchvision 0.29.2, Pillow 13.0.0, each recorded in the fixture) on `ImageOps.exif_transpose(Image.open(path))` of 14 decode fixture PNGs and 25 made at the pad's edges and for each form of PNG transparency (and a gray tRNS of one byte, which Pillow refuses), its pixel_values reordered to llmx's patch layout and kept by SHA-256.
It was generated on 2026-11-23 in a `python:3.12.13-slim` container on the Linux machine.

`tools/inkling2_vision_reference.py --encode tests/data MMPROJ HF_CONFIG_DIR` writes `tests/data/vision/inkling2_file_exact_<sha12>.json` and its row files: transformers' `Inkling2VisionModel` from the checkpoint's `vision_config`, eager attention, holding Inkling-2-Mini's `mmproj-BF16.gguf` weights (sha256 2c165c78790e...), in float64 and float32, on five images of `tests/data/images`, with the bound frozen from the reference alone, twice HF float32's worst per-row error against float64.
It was generated on 2026-11-23 in the same container and environment as the fit fixture.

#### The vision encoder references

`tools/gen_baseline.py vision-tiny` (`tools/vision_reference.py`) builds a random-weight `Qwen3_5VisionModel` with HF's own code in the qwen35 venv above, two blocks 32 wide of two heads, an MLP of 64, a 4 by 4 learned grid and 48-wide rows at seed 20261025, writes it as `tests/data/vision/tiny-mmproj.gguf` the way the converter names and lays out its tensors, and keeps HF float32's rows with eager attention for three fixture images in `tests/data/baseline_vision_tiny.json`; it takes only `--output-dir` and is not part of `all`.
`tools/gen_baseline.py vision-file-exact --weights-gguf MMPROJ --checkpoint DIR` first holds every tensor of the mmproj to the checkpoint's `model.visual.*` bit for bit, which proves the name map, then keeps the rows of HF's float64 tower holding the mmproj's own weights, with eager attention, and HF float32's worst per-row error against them for each image; the bound is twice the worst of those over every image, frozen before any candidate's rows are compared (the reviewer's decision of 2026-10-25 11:50).
For the 0.8B mmproj (unsloth `Qwen3.5-0.8B-GGUF` revision `6ab46149`, SHA-256 `d312c4d0...`) against Qwen/Qwen3.5-0.8B at `2fc06364`, generated on 2026-10-25 on the Linux machine, the errors are 5.91e-5, 6.16e-6 and 1.69e-5 and the bound 1.18e-4; the rows are committed in `tests/data/vision/` as F32.
For Qwen4-35B-A3B's mmproj (unsloth `Qwen4-35B-A3B-GGUF` revision `3260a77d`, `mmproj-BF16.gguf`, SHA-256 `db3ccef7...`) against the `model.visual.*` tensors of Qwen/Qwen4-35B-A3B at `c93e56b8`, held to them bit for bit and run with `Qwen4MoeVisionModel` in the Qwen4 reference environment (Transformers 5.26.0.dev0, Torch 2.11.0+cpu) with torchvision 0.26.0+cpu and Pillow 13.0.0, generated on 2026-12-18 on the Linux machine, the errors are 1.47e-5, 1.49e-6 and 4.66e-6 and the bound 2.94e-5 (`tests/data/vision/file_exact_db3ccef72749.json`).
The checkpoint directory needs only the config, the index and the shards holding `model.visual.*`, 11 and 31 to 33 of 33.
`tools/gen_baseline.py image-tiny` (`tools/vision_reference.py`) builds HF's `Qwen3_5ForConditionalGeneration` in the same venv from tests/image.py's fixture, tests/qwen35.py's Hv = Hk text weights over a vocabulary of the bytes, the end of text and the three vision tokens with a context of 1024, beside a tiny tower seeded at 20261026 whose rows are the text width, writes the tower as `tests/data/vision/tiny-mmproj-image.gguf` and keeps, for one image and for two, the ids, every prompt row and 8 greedy ids of HF's token-by-token cached forward with its own image rows, positions and rope delta in `tests/data/baseline_image_tiny.json`; its full forward over each prompt must agree within 1e-4, and it takes only `--output-dir` and is not part of `all`.
`tools/gen_baseline.py image-qwen4exp` builds HF's `Qwen4ExpForConditionalGeneration` in the Qwen4-Exp reference's pinned environment (Torch 2.11.0+cpu, Transformers 5.16.1, NumPy 2.2.6, safetensors 0.8.0, its sources' hashes held) with torchvision 0.26.0+cpu and the image references' Pillow 13.0.0, from `tools/qwen4exp_reference.py`'s tiny config over tests/image.py's vocabulary with heads 16 wide, rope sections [2, 1, 1] and a context of 1024, initialized at its seed with every text matrix multiplied by 10 so the router and indexer scores are not tied, beside a tiny tower seeded at 20261026 whose rows are the text width.
It writes the text model and the tower as `tests/data/vision/tiny-qwen4exp-image.gguf` and `tests/data/vision/tiny-mmproj-qwen4exp.gguf` and keeps, for tests/image.py's cases, the ids from HF's processor, every prompt row of HF's full forward and 8 greedy ids of its cached forward in `tests/data/baseline_image_qwen4exp.json`, with both files' SHA-256 and the least router and indexer top-k margins, which must be at least 1e-5; it takes only `--output-dir` and is not part of `all`.
`tools/gen_baseline.py image-qwen4moe` writes the same for HF's `Qwen4MoeForConditionalGeneration` in the Qwen4 reference environment (Transformers 5.26.0.dev0, Torch 2.11.0+cpu) with the same torchvision and Pillow, from the `qwen4moe` tiny config over the same vocabulary and tower, as `tests/data/vision/tiny-qwen4moe-image.gguf`, `tests/data/vision/tiny-mmproj-qwen4moe.gguf` and `tests/data/baseline_image_qwen4moe.json`; its least margins are 1.9e-3 at the indexer and 6.8e-5 at the router.

`python -X utf8 tools/pixtral_vision_reference.py golden` writes `tests/data/pixtral_vision_reference.json` and the `pixtral-*.png` images under `tests/data/images` (an image already there is kept): `tests/fixture_pixtral.py`'s tiny mmproj and text file at its seed, their SHA-256, each image preprocessed as mistral_common 1.13's `ImageEncoder` calls Pillow and cv2, and the tower's block rows in float64 with torch float32's error beside them; the committed golden was written on Windows with torch 2.11.0, OpenCV 4.10.0, Pillow 12.1.1 and NumPy 2.4.3.

#### The tiny qwen35 references

`qwen35-tiny` writes `tests/data/baseline_qwen35.json` (73,812 bytes) for the tiny models of `tests/qwen35.py`, accepts only `--output-dir` and is not part of `all`.
It runs in the qwen35 venv above, offline (`HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, in a container without a network), with one thread.
Like every qwen35 reference it passes the one environment check of `tools/gen_baseline.py` (`qwen35_environment` over `QWEN35_ENV`): it refuses torch other than 2.5.1+cpu, transformers other than 5.17.0, the version `tools/gen_chat_baseline.py` pins for the chat renderer, and tokenizers other than 0.23.2, and an installed `kernels`, `fla` or `causal_conv1d` package, which HF's qwen3_5 code would run in place of its own torch functions.
The converter's tensor names and transforms have one owner, `tests/qwen35.py`, which the writer here and file-exact both read, and so has its tiled V-head order, which the layered reference's GGUF comparison reads too.

- **The models.** 37 wide, 4 layers alternating linear and full attention (`full_attention_interval` 2), FFN 19, vocabulary 257 and context 16.
  Full attention has 4 query and 2 KV heads of 40, with a rotary width of 8 at base 100 and sections [2, 1, 1, 0].
  Linear attention has 2 K heads of 12 and V heads of 10, a conv kernel of 4, and 2 V heads (`hv1`, tied head) or 6 (`hv3`, own head); `hv3-mtp` is `hv3` with one MTP block.
- **The weights.** They are made as HF holds them, each a multiple of 1/8192 scaled by a power of two, so every one is exact in float32.
  The writer in `tests/qwen35.py` applies the converter's transforms to write the GGUF: 1 + w for every norm but `ssm_norm`, `ssm_a` = -exp(A_log), the tiled V-head order on every tensor indexed by V head, the conv kernel with its middle axis dropped, and `attn_q` as HF holds it, each head's query rows then its gate rows.
- **Loading.** Each fixture's raw weights go to a temporary directory as `config.json` and `model.safetensors`, and `Qwen3_5ForCausalLM.from_pretrained` loads them from local files with `dtype=torch.float32` and eager attention.
  The generator refuses unused checkpoint keys other than `mtp.*` and `model.visual.*`, a missing or mismatched key, a parameter that is not float32, a loaded value other than the checkpoint's, and a rotary width other than 8.
- **The goldens** come from HF's token-by-token cached forward.
  Each text, window and greedy run starts from a cache that holds the zero conv rows and state a sequence starts from, so every step, the first included, runs HF's recurrent delta rule, the per-token recurrence llmx runs.
  Hooks on HF's recurrent and chunked delta-rule functions count that each step ran the recurrence once in every linear layer and the chunked form never: 152 steps for each of `hv1` and `hv3`.
  They hold all 257 logits at the last position of the five texts of `tests/f32.py`, the mean NLL of the longest in windows of 4 and 16 tokens, and six greedy tokens after `abcdefg` with the end-of-text token left out.
  `hv1`'s tied head repeats the prompt's last byte six times, and `hv3`'s six tokens all differ.
- **Recorded beside them:** the full forward's largest distance from the stepwise logits over the longest text, which runs HF's chunked form and must not be 0 (4.0e-7 for `hv1`, 4.9e-7 for `hv3`); the lowest log-decay a step read (-5.8 and -15.9); and the greedy steps' smallest gap between the top two logits, refused below 1e-4 (0.225 and 0.0080).
- **The MTP file.** HF leaves its 15 `mtp.*` keys unused and gives `hv3`'s stepwise and full-forward logits bit for bit, so it is held to `hv3`'s goldens.

Generation took 11 s on the Linux machine at a load average of 38 on 2026-09-26.
An independent float64 reading of each written GGUF, the forward pass of [QWEN35](QWEN35.md) run token by token on the stored tensors, matched the goldens within 7.9e-7 per logit and 5.5e-8 in NLL, with the greedy tokens equal.
The same reading with one misreading at a time missed `hv3`'s goldens by 0.11 to 1.31 in some logit and changed its greedy tokens: V heads read in HF's grouped order, 1 added again to the norms or to `ssm_norm`, exp applied to `ssm_a`, the conv taps reversed, the query and gate rows swapped, rope frequencies over the head width, the decay after the recall, and no query scale.
Put in the CLI's place, printing what `logits`, `perplexity` and `generate` print, the reading passed the whole `qwen35` component, with a largest logit error of 7.9e-7, in 81 s at a load average of 56 on 2026-09-27.
With V heads read in the grouped order it failed on `hv3` (0.30), after passing `hv1`, whose Hv = Hk cannot show the order, and with the decay after the recall it failed on `hv1` (0.012).

#### The assembled MTP reference

`qwen35-mtp` writes `tests/data/baseline_qwen35_mtp.json` (55,464 bytes) for the `hv3-mtp` fixture's MTP block as an embedded drafter (docs/SPECULATIVE.md, section 7, decision 7), accepts only `--output-dir` and is not part of `all`.
It is an assembled HF reference, not HF's own MTP, which HF does not have: `Qwen3_5ForCausalLM` drops `mtp.*`, so the generator builds the block around HF's own full-attention `Qwen3_5DecoderLayer`, with `mtp.fc` as a `Linear` without bias, `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden` and `mtp.norm` as HF's `Qwen3_5RMSNorm` (1 + w), and the target's `lm_head`, every `mtp.*` weight taken once and the layer loaded strictly.
It runs in the qwen35 venv through the same environment check, offline, with one thread, in float32 with eager attention.
- **The conventions it holds:** the token's embedding first in the concatenation; the target's row after its final norm (`last_hidden_state`), one cached step a token from a zero state through HF's recurrence; row j of the block at rotary position j, the target's; row 0 reading a zero row; and a draft step's row after `mtp.norm` as the next step's row.
- **The cases:** prompts of 1, 2, 5 and 12 tokens ("a", "ab", "hello", "the quick br"), so row 0's zero row and the first carried row are both reached; for each the target's greedy pick after the prompt and two draft steps, each with its drafted id and all 257 logits, the block run over every row from 0 causally with an explicit additive mask, the draft rows after the prompt's.
  Every draft row's top two logits stand at least 1e-4 apart (0.0031 at the least), so the drafted ids do not turn over under other rounding.
- Generated on the Linux machine on 2026-10-02 with torch 2.5.1+cpu and transformers 5.17.0; llmx matched it within 3.0e-7 on the CPU and 5.8e-7 on the Radeon VII, against the F32 bound of 2e-5, with every pick and drafted id equal.

`tests/data/qwen35_4b_dt_bias.json` holds the input of the hosted check of the writer's tiled order.

- **HF's side:** the 32 values of `model.language_model.layers.0.linear_attn.dt_bias` of `Qwen/Qwen3.5-4B` at commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, stored as bf16 and widened to float32.
  They were read by HTTP range requests, the safetensors header then the tensor's 64 bytes, from `model.safetensors-00002-of-00002.safetensors` (3,990,429,408 bytes, SHA-256 `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` as the Hub records it), with no other part of the file downloaded.
  The whole shard, downloaded since for the real-model references and matching that SHA-256, gives the same 32 values, and all 24 of its linear-attention layers map onto the GGUF's bit for bit in the tiled order and in none in HF's grouped order.
- **The GGUF's side:** the 32 values of `blk.0.ssm_dt.bias`, F32, of the Linux machine's `Qwen3.5-4B-Q4_K_M.gguf` (2,707,513,696 bytes, SHA-256 `25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c`), read with `tests/spec_decode.py`.
  That is the file of `lmstudio-community/Qwen3.5-4B-GGUF` at `f9f88ac3e234be915e23811a6d28ea287bdb927e`, whose LFS record gives the same SHA-256, pinned in `tests/data/fixtures.json` (The qwen35 real-model references, below); the tensor is F32, which quantization leaves as converted.
- `tests/reference_generator.py` requires the writer's tiled order with Hk = 16 and Hv = 32 to map the one onto the other bit for bit, and HF's own order not to.

#### The qwen35 real-model references

`qwen35 --model Qwen3.5-0.8B` or `--model Qwen3.5-4B` writes the real-model goldens of a pinned checkpoint into `tests/data/qwen35-0.8b` or `tests/data/qwen35-4b`, accepts only `--model`, `--output-dir` and `--threads` (six by default), and is not part of `all`.
It runs in the qwen35 venv above, offline, and passes the same environment check as the tiny references, which refuses another torch, transformers or tokenizers version and an installed `kernels`, `fla` or `causal_conv1d` package, which transformers would run in place of its torch forms.

- **The checkpoints** (`QWEN35_MODELS` in `tools/gen_baseline.py`), each file the reference reads refused unless it has its SHA-256:
  - Qwen3.5-0.8B: `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`, with `config.json` `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`, `model.safetensors.index.json` `d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e` and `model.safetensors-00001-of-00001.safetensors` `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`.
  - Qwen3.5-4B: `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, with `config.json` `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670`, `model.safetensors.index.json` `cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d`, `model.safetensors-00001-of-00002.safetensors` `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` and `model.safetensors-00002-of-00002.safetensors` `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`, and a `tokenizer.json` equal to the 0.8B's.
- **The files the goldens are for,** pinned in `tests/data/fixtures.json` with family `qwen35`, each named in every golden of its model:

  | file | repository at commit | bytes | SHA-256 | checked |
  |---|---|---:|---|---|
  | `Qwen3.5-0.8B-Q8_0.gguf` | `unsloth/Qwen3.5-0.8B-GGUF` at `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` | 811,843,840 | `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c` | hosted and in the gate, 512-token windows |
  | `Qwen3.5-0.8B-Q4_K_M.gguf` | the same | 532,517,120 | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` | hosted and in the gate, through its file-exact goldens and its own quality bounds (below) |
  | `Qwen3.5-4B-Q4_K_M.gguf` | `lmstudio-community/Qwen3.5-4B-GGUF` at `f9f88ac3e234be915e23811a6d28ea287bdb927e` | 2,707,513,696 | `25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c` | by hand, with bounds |

  The Hub's LFS records give these digests, and the Linux machine's `Qwen3.5-4B-Q4_K_M.gguf` has the 4B's, so that file is lmstudio-community's.
  The machine's own 0.8B Q4_K_M (527,502,816 bytes) is another build and is not pinned.
- **The model** is `Qwen3_5ForCausalLM.from_pretrained` on the checkpoint's directory with `dtype=torch.float32` and eager attention, which must take every parameter from the checkpoint and may leave unused only its `mtp.*` and `model.visual.*` keys.
- **The forward** of every golden is HF's full forward, whose linear-attention layers run transformers' chunked form, 64 rows a chunk in float32.
  A hook counts that form's calls and the run fails if it never ran, and transformers' token-by-token recurrence is refused.
- **The tokenizer** is the one the qwen35 tokenizer golden holds: the pinned `tokenizer.json` read with `tokenizers`, plus the 7 control tokens only `tokenizer_config.json` adds, one id each.
  transformers' own tokenizers of the 0.8B and the 4B give the same ids on all 12 texts the goldens tokenize: the six prompts, the four chat renders and the two excerpts.
- **The goldens** of each model, 11 KB for the 0.8B:
  - `baseline_logits.json`: HF's top 10 logits after each of the six prompts of `tests/data/baseline_logits.json`, with the prompts' ids.
  - `baseline_chat.json`: one turn with a system message, and two turns with an earlier reply that holds its reasoning, each rendered with a generation prompt by transformers 5.17.0's renderer (the reference of `tools/gen_chat_baseline.py`) under the chat template the model's files carry, taken by SHA-256 from `tests/data/baseline_chat_template.json`; each case keeps the render, its ids and HF's top 10 logits after it.
  - `baseline_perplexity.json`: the first 5,000 characters of `wiki.test.raw`, 1,216 tokens, scored whole and in windows of 512 tokens, which `tests/baseline.py` checks on a hosted file on disk; the hosted job downloads the file only once it joins the gate.
  - `baseline_perplexity_4096.json`: the first 20,000 characters, 4,575 tokens, scored whole and in windows of 4096 tokens, checked by hand.
  - The perplexity goldens keep the excerpt's length and the SHA-256 of its text and of its ids in place of the ids, and apply the head to 512 positions at a time.

| model | mean NLL, 1,216 tokens whole | windows of 512 | 4,575 tokens whole | windows of 4096 |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 2.275162124 | 3.167013051 | 2.760240642 | 2.813587394 |
| Qwen3.5-4B | 1.844163831 | 2.519526005 | 2.216166791 | 2.269156456 |

`tests/baseline_qwen35.py` pins every golden by SHA-256 and a file by its entry's, and finds a file's goldens by the files they name.
`tests/baseline.py` runs it on each file of the gate on disk at 512-token windows, and it runs by hand on any pinned file at either window (`docs/TESTS.md`).
Where llmx does not run the architecture, on a device whose backend lacks its ops, it runs the 52 id checks (42 tokenizer texts, the file's chat template, the two renders, the six prompts and the excerpt) and reports one skip line.
The chat checks hold the file to the template transformers rendered with and to the render's ids; the `chat-template` test holds llmx's own render of the two conversations to transformers', and the renderer to transformers' on that template over other conversations.
Each file's bounds come from llmx's first measurement on it, and a file without them is measured and fails.

llmx's first measurement, on the Linux machine's CPU in containers of six CPUs at one-minute load averages of 16 to 40 from other work, with the branch that runs qwen35 (`feat/qwen35-model`), gives the following; top-1 and top-5 are over the six prompts and the two chat renders, and each NLL delta is the largest of the excerpt scored in batched passes and per token:

| file | windows | cache | top-1 | top-5 overlap, lowest | NLL delta whole | NLL delta in windows | bounds: top-5, whole, windows |
|---|---:|---|---:|---:|---:|---:|---|
| 0.8B Q8_0 | 512 | f16 | 8 of 8 | 5 | 0.0044 | 0.0038 | 5, 0.02, 0.02 |
| 0.8B Q8_0 | 512 | f32 | 8 of 8 | 5 | 0.0053 | 0.0038 | |
| 0.8B Q8_0 | 4096 | f16 | 8 of 8 | 5 | 0.0083 | 0.0079 | |
| 0.8B Q4_K_M | 512 | f16 | 6 of 8 | 4 | 0.0088 | 0.0228 | 6 of 8 top-1, 4, 0.021, 0.025 |
| 0.8B Q4_K_M | 512 | f32 | 6 of 8 | 4 | 0.0097 | 0.0235 | |
| 0.8B Q4_K_M | 4096 | f16 | 6 of 8 | 4 | 0.0189 | 0.0187 | |
| 4B Q4_K_M | 512 | f16 | 8 of 8 | 4 | 0.0396 | 0.0475 | 4, 0.07, 0.08 |
| 4B Q4_K_M | 4096 | f16 | 8 of 8 | 4 | 0.0289 | 0.0282 | |

Each bound is the largest delta measured plus a margin, at least 0.011 on the Q8_0 and 0.03 on the 4B, and each top-5 bound the lowest overlap measured.
In that first measurement the Q8_0 per-token deltas were larger, 0.0044 against 0.0005 batched at 512 tokens, with CPU decode then using 8-bit activations; current CPU Q8_0 decode retains the original F32 inputs.
The 0.8B Q4_K_M ranks HF's second token first after `The capital of France is` and `In 1969, humans first walked on the`, where HF's margins are 0.32 and 0.11 logits, so those two checks fail at any bounds.
Against the goldens `file-exact` made from each 0.8B file's own weights (below), llmx gives HF's top-1 on all six prompts and a top-5 overlap of 5 with both files, with NLL deltas, batched and per token, of 4.3e-5 and 3.9e-3 whole and 1.7e-5 and 4.2e-3 in windows on the Q8_0, and 2.3e-5 and 7.6e-4 whole and 1e-6 and 1.3e-3 in windows on the Q4_K_M: the two flips are the Q4_K_M's own quantization.
The user decided on 2026-09-27 to gate that file as the MXFP4 file is: its correctness gate is its file-exact goldens, committed in `tests/data/qwen35-0.8b-q4_k_m-file-exact` and held to the Q8_0 file-exact bounds, and against its model's goldens it is held to its own quantization's cost, for its SHA-256 alone: top-1 on at least 6 of the 8 rankings, top-5 overlap 4, and NLL 0.021 whole and 0.025 in windows, the measured maxima plus 11 and 6 percent (`QWEN35_08B_Q4_K_M_QUALITY` in `tests/baseline_qwen35.py`).
Every other file must match every top-1.

`file-exact --weights-gguf FILE` with a pinned qwen35 file loads the checkpoint whose entry names the file, and gives HF the file's own tensors, decoded by `tests/spec_decode.py` with the converter's changes undone:

- every norm but `ssm_norm` less 1, and `A_log` as log(-`ssm_a`);
- the V heads taken back from the tiled order in the v rows of `attn_qkv`, the v channels of `ssm_conv1d` with its middle axis restored, the rows of `attn_gate`, `ssm_alpha` and `ssm_beta`, the entries of `ssm_a` and `ssm_dt.bias`, and the input columns of `ssm_out`;
- the MTP block left out, since HF has no module for it.

A file whose `dt_bias` does not come back as the checkpoint's is refused, since that F32 tensor matches bit for bit only in the tiled order.
It writes the logit, chat and 512-token perplexity goldens, and `tests/baseline_qwen35.py --file-exact DIR` holds the file to them at the Q8_0 file's bounds; until that file has bounds, the run measures every check and fails.
Undone and compared with the checkpoints tensor by tensor, the 0.8B and 4B Q4_K_M files give back every F32 tensor bit for bit except `A_log`, within 1.9e-8 relative from the rounding of -exp, and one value in each of three of the 4B's layer norms, a w under 4e-6 that float32(1 + w) rounds; the quantized tensors differ by their formats' loss, at most 0.0062 relative for Q8_0, 0.020 for Q6_K, 0.041 for Q5_K and 0.090 for Q4_K.
The Q4_K_M's are committed in `tests/data/qwen35-0.8b-q4_k_m-file-exact`, pinned by SHA-256 in `tests/baseline_qwen35.py` as its correctness gate (above), and a run of the tool at `feat/qwen35-model` in 119 s wrote them byte for byte as the earlier runs had, before file-exact wrote a chat golden, so that directory has none.
The Q8_0's, chat included, are committed in `tests/data/qwen35-0.8b-q8_0-file-exact` and pinned the same way, and the Q8_0 file runs them before its model's goldens (STATUS, int8 HF overruns): the file's quantization brings chat-00's 5th and 6th tokens, 332 and 9175, from 0.30 apart on the checkpoint to 0.04 apart, within `common.top5_overlap`'s tie margin.

| 0.8B file-exact goldens | mean NLL, 1,216 tokens whole | windows of 512 |
|---|---:|---:|
| Q8_0 | 2.275702628 | 3.166686977 |
| Q4_K_M | 2.283967299 | 3.189821103 |

They were made on 2026-09-27 on the Linux machine's CPU, in a container of 6 CPUs, with the load average beside each time:

- the 0.8B goldens in 510 s at a load of 35 to 42, peaking near 6 GiB, byte for byte a first run's;
- the 4B goldens in 2,246 s at a load of 18 to 66, started with 47 GiB available and no other heavy reference run holding memory, the float32 model holding 16 to 19 GiB after a 24 GiB peak while loading; a first run, stopped during its 4096-token part after the memory available fell to 4 GiB, gave the same logit, chat and 512-token goldens;
- the 0.8B files' file-exact goldens in 230 s (Q8_0) and 498 s (Q4_K_M) at a load of 41 to 59, the same as a first run's.

#### The Qwen3-8B reference (2026-09-20)

The local 8B GGUF is not an independent HF reference. On 2026-09-20, original
`Qwen/Qwen3-8B` weights/config at revision
`b968826d9c46dd6066d109eabc6255188de91218` were verified and used on the Linux machine
to generate separate CPU FP32 eager references. The official GGUF repository
declares that base model and its Q8 LFS digest matches the local file, but its
exact original conversion revision remains undocumented. The optional consumer
below uses predeclared bounds; reference generation alone does not establish
8B llmx correctness or broaden CI downloads.

The owned CPU-only `llmx-hf-reference` container uses six CPUs and a 40 GiB
memory cap with no extra swap. FP32 parameters occupy 30.513 GiB. Measured
cgroup accounting reached 40 GiB, including retained file cache, with 3,098
limit/reclaim events and zero OOM or OOM-kill events. All three modes exited
successfully; the container is now idle. The earlier loading estimate did not
bound retained cache accounting. Minimum sampled host available memory was
7.94 GiB. Future runs should use these measured figures.

| Independent 8B HF case | Targets | Mean NLL | Perplexity |
|---|---:|---:|---:|
| Continuous 247 tokens | 246 | 2.401654413 | 11.041428357 |
| Context 64, all windows | 243 | 3.090417353 | 21.986252097 |
| Context 64, two windows | 126 | 2.829422962 | 16.935685467 |
| Context 123, all windows | 244 | 2.670115355 | 14.441635018 |

Twenty tokenizer cases and six top-10 logit cases were also generated. This
is one generation, not a repeatability result. All three complete goldens,
commands, settings, provenance limits, hashes and memory evidence are in
[`benchmarks/hf-8b-reference-20260920.json`](benchmarks/hf-8b-reference-20260920.json).
Original weights and raw logs remain under `<pool>/llmx-hf-reference`; outputs
are in its `goldens/qwen3-8b-b968-20260920` directory. Existing small-model
fixtures and default CI downloads are unchanged.

#### The regenerated Qwen3-0.6B references (2026-09-19)

Validation on 2026-09-19 used cached original 0.6B weights with network access
disabled in the HF tooling. Two complete generations reproduced all numerical
fields. Compared with the committed fixtures:

| Regenerated reference check | Result |
|---|---:|
| Tokenizer cases identical | 20/20 |
| Ordered top-10 token ID lists identical | 6/6 prompts |
| Maximum rounded top-10 logit difference | 0.0001 |
| PPL token IDs identical | 247/247 |
| Continuous/windowed NLL values identical | 4/4 |
| Synthetic F32 fixture JSON | Exact |
| Windows required-HF suite components | 10/10 pass |
| Linux generator safeguard tests | 2/2 pass |

The small rounded-logit difference is an observation, not a new acceptance
bound; the old generator did not explicitly select the revision, eager
attention, no-cache execution or thread count. Existing goldens are preserved.
The Windows suite reused validated runtime 9cfe43f because no C++ source or
build setting changed. Full runtime Linux/native validation remains that
checkpoint's result; this tooling change adds the targeted Linux check above.
Commands, metadata, output hashes and comparison results are archived in
[`benchmarks/hf-reference-tools-20260919.json`](benchmarks/hf-reference-tools-20260919.json).

### Optional Qwen3-8B HF consumer

`tests/baseline_8b.py` consumes the three separate goldens in
`tests/data/qwen3-8b/`, generated from the pinned original HF revision above.
It requires the existing Q8_0 GGUF with SHA-256
`408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6`.
It verifies the fixture hashes after normalizing checkout line endings to LF.
No HF packages or network access are needed to run it.

The canonical Linux copy is:

```
/root/.cache/llmx-models/Qwen/Qwen3-8B-GGUF/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q8_0.gguf
```

The official download at that GGUF revision was verified as 8,709,518,112
bytes with the digest above. Its temporary staged duplicate was removed; the
original Windows model is preserved. In this transfer session, copying the
existing model plus verification took 59.17 seconds, versus 486.61 seconds for
download plus verification. These are operational I/O timings, not inference
benchmarks. Prefer an existing verified copy when it is faster, and verify the
destination's identity before use.

From the repository root, select the built executable and a new output path:

```
python -X utf8 tests/baseline_8b.py --exe build/Release/llmx.exe --model <home>/.lmstudio/models/Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf --output-dir hf-8b-review
```

For Linux use `--exe build/llmx` and the local model path. Existing output
directories are rejected. Missing/wrong models and failed commands fail the
run; there is no download or skip. Numerical commands use six workers and
ubatch 128. `report.json` records the executable hash/version, model/fixture
hashes, commands, bounds and check results. Per-command stdout/stderr and the
exact PPL excerpt remain beside it, including partial output on timeout.

The bounds were declared before the first llmx 8B comparison, prospectively
reusing the strict 0.6B Q8 budget, not calibrated from 8B results. The current
top-five comparison additionally uses the boundary rule below:

| Check | Acceptance |
|---|---|
| Tokenizer | All 20 cases, six logit prompt ID sequences and the PPL input IDs exact |
| Six short-prompt rankings | Top-1 exact; top-5 overlap 5/5 under the boundary rule below |
| Each top-10 output | Ten unique valid IDs; finite, nonincreasing logits; absolute magnitude <= 100; exact prompt count |
| Continuous 247-token mean NLL, batched and per token | Absolute HF delta <= 0.01 |
| Each of three windowed mean NLL cases, batched and per token | Absolute HF delta <= 0.02 |
| PPL accounting | Exact input/used/target/window/context counts; finite consistent NLL/PPL |

Since 2026-09-25, `common.top5_overlap` counts a boundary swap as agreement
when the reference puts the exchanged tokens within 0.1 logits of its fifth
value. It also forgives the reference's fifth and sixth trading places when
llmx puts that pair within 0.1 logits, even if the reference does not. This
is the rule described in `docs/TESTS.md`; overlap 5/5 need not mean identical sets.

The context-123 case omits its singleton tail: 246 used tokens, 244 targets and two windows.
Each NLL case runs twice, in batched passes (`ppl-NN`), the prompt path, and one token at a time with `--per-token` (`ppl-NN-per-token`), the decode path, as `tests/baseline.py` does; rankings exercise short batched prefill.
A run therefore has 41 checks: 20 tokenizer cases, six prompt-ID/ranking pairs, the PPL input IDs and eight NLL checks.
The per-token half was added on 2026-09-25 with the bounds unchanged; the runs below predate it and have 37.
A Windows CPU run of all 41 with the `e039b62` runtime passed that day, with NLL deltas per token of 0.003734 continuous and at most 0.002223 windowed, and batched of 0.001574 and at most 0.002255.
On one MI50 with the `a2b732f` runtime, all 41 passed with NLL deltas per token of 0.003624 continuous and at most 0.002515 windowed, and batched of 0.003464 and at most 0.004543, against bounds of 0.01 and 0.02.
These checks do not bound all logits or establish full-corpus, deep-context, lossless or performance parity.
The exact original revision used for the GGUF conversion remains undocumented.
Keep failures and investigate them without relaxing these bounds to fit observations.

The Windows and Linux consumers each pass all 37 checks with the validated
`bf122fd` runtime.
This includes 20 tokenizer cases, six prompt-ID/ranking pairs, PPL input IDs
and four numerical/counter checks. The printed NLL values and HF deltas are
identical on both platforms. The Linux ordinary suite also passes 11/11 with
`--no-perf-floor`; these results do not establish a hosted CI pass.

| Case | Windows / Linux llmx mean NLL | HF FP32 mean NLL | Absolute delta | Limit |
|---|---:|---:|---:|---:|
| Continuous | 2.400160 | 2.401654413 | 0.001494413 | 0.01 |
| Context 64, all | 3.090200 | 3.090417353 | 0.000217353 | 0.02 |
| Context 64, two | 2.829430 | 2.829422962 | 0.000007038 | 0.02 |
| Context 123, all | 2.667930 | 2.670115355 | 0.002185355 | 0.02 |

Values reflect the CLI's printed precision. The Windows executable was reused
after checking its hash and unchanged runtime source; its version records the
pre-checkpoint build (`ea1e727.dirty`). No runtime path changed in this consumer
feature, and these correctness runs are not throughput measurements.

`tests/reference_consumer.py` checks fixture tampering, token mismatch, malformed/nonfinite/duplicate/unsorted logits, damaged PPL counters/bounds and failed launches using the standard library.
The independent depth-only top-one classification (`common.hf_depth_top1`) is held to its separately named margin and top-two membership, with boundary and malformed-row checks. Its reference policy and reporting contract are in [PRECISION](PRECISION.md); these do not change the short-model or NLL rules here.
It also runs the consumer over simulated passing outputs and requires 41 checks, each NLL case scored in both modes.
It was the eleventh ordinary suite component when it was added.
The real 8B run is optional and separate; `--require-baseline` and `tools/fetch_test_models.py` cover the seven gate models, the five Qwen3-0.6B files and the two Qwen3.5-0.8B files, and `tools/fetch_test_models.py --all` every file `tests/data/fixtures.json` pins, never the 8B.

### Dense Qwen3 layered file-exact references

`tools/gen_layered_reference.py goldens --file-exact` also accepts a dense Qwen3 checkpoint and GGUF. It uses the Qwen3-MoE CPU reference environment below, the dense tensor names from `tests/f32.py`, and the independent decoder in `tests/spec_decode.py`. HF owns the complete forward, including masks and RoPE. Hooks load and release each module's weights around its call, so the whole F32 model need not fit in host memory.

The checkpoint config and tokenizer must already be cached at the requested revision. The tool reads weights from the supplied GGUF and records that file's hash and tensor types. This mode does not generate checkpoint-weight goldens. Tiny tied and untied Qwen3 models give exact whole-model versus layered logits for checkpoint and independently packed Q2_0 file loading at four prompt lengths; the evidence is in `docs/benchmarks/qwen3-layered-tiny-20261029.json`. This adapter check does not establish released-model correctness or change any acceptance bound.

### Qwen3-MoE file-exact references

`tools/gen_baseline.py file-exact` maps `qwen3moe` through the same expert/router
mapper as the tiny Q8 MoE reference. `tests/spec_decode.py` widens each stored
weight independently. Expert stacks give views of one decoded stack, without
copying a complete model into a second state dictionary.

For a large file, use `tools/gen_layered_reference.py goldens --file-exact` with
its pinned `--repo`, `--revision`, `--gguf` and `--output-dir`. Qwen3-MoE uses
CPU torch 2.5.1+cpu, transformers 4.55.2 and numpy 2.2.6, the existing tiny-MoE
reference versions. Other versions are refused. Config and tokenizer files must
already be cached at that revision; original checkpoint weights are not needed
for this file-exact path. No model asset is downloaded by the layered tool.
Its loads explicitly require cached files, including when the Hub was already
imported. Peak memory reporting uses the Windows lifetime working-set counter
or the platform's POSIX maximum-RSS units.

HF runs its own full forward. Temporary hooks load and release the embedding,
each decoder layer, final norm and head; global rotary buffers stay materialized.
Failure removes every hook and releases module weights. Each distinct input
sequence rereads the weights, trading extra reference-generation I/O for bounded
memory without reconstructing HF's masks or attention. The Qwen3.5 runner keeps
its existing layer-outer execution. Output metadata distinguishes decoded HF
parameter counts from the GGUF's source tensor counts: each expert stack yields
several parameters. All reference arithmetic remains float32 with eager
attention and no KV cache; this is not a literal-F16 reference.

`tests/reference_generator.py`, in the hosted reference-generator component,
checks mixed F32/BF16/Q8 expert order and router mapping plus version refusal,
offline loading and platform memory reporting.
`python tests/layered_moe_reference.py` is a separate hand check in the pinned
HF environment: complete tiny outputs must match full HF byte for byte, with
only the active layer resident, global rotary buffers present, and exact
recovery after an injected failure. It preserves the existing Q8 goldens and
checks their gated variant at its existing F32 bound; the near-tie variant stays
diagnostic. Hosted jobs do not provision this pinned HF environment, so they do
not run that hand check.

The pinned 30B UD file needs 113.741 GiB for all widened weights, or 2.321 GiB for
its largest decoder layer. One fixed 247-token independent F32 HF forward has completed, with its source, output hash, memory evidence and sampling limitation recorded in STATUS. Standard prompt and reset-window goldens have not been generated.
The historical CPU/device failures remain recorded, but their different activation
paths make them cross-policy diagnostics rather than half-storage acceptance.
The comparison consumer now refuses such pairs. Adding a reference generator
does not approve that file or alter any numerical bound.

### The layered qwen35 reference

From the 9B up, a qwen35 model's float32 forward does not fit the Linux host's free memory whole, so `tools/gen_layered_reference.py` runs HF's own modules one decoder layer at a time (docs/STATUS-2026-09.md, Qwen 3.5, 3.6 and 3.8, Decided 2).
It makes the calls of transformers' `Qwen3_5TextModel.forward` in its order: the embedding, the model's own rotary embedding and masks (`create_causal_mask`, `create_recurrent_attention_mask`), each decoder layer, the final norm and the head.
It builds `Qwen3_5ForCausalLM`, or `Qwen3_5MoeForCausalLM` when the checkpoint's config names the routed text model, on the meta device and gives each module its weights just before it runs, read from the checkpoint's safetensors and widened from bf16 to float32 as `from_pretrained` does, then drops them once the module has run every input.
The checkpoint's keys are renamed by transformers' own loading rules for the model, and the tool refuses a rule that would reshape a tensor, any key the model neither takes nor ignores (it ignores `mtp.*` and `model.visual.*`, the keys every qwen35 reference may leave unused), and any parameter no key gives other than a tied head.
The Qwen3.6-35B-A3B checkpoint stores each layer's experts already stacked, as `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` in the model's own shapes, so none of its keys is converted on load.
Every input runs alone, a batch of one, with eager attention and the torch fallbacks of the linear-attention layers, as HF's full forward runs it.
A routed model's experts run HF's default experts implementation, `grouped_mm`, which on this torch is transformers' own per-expert fallback, and the goldens and the equality record name it; the model `from_pretrained` builds runs the same one.
It runs offline from the HF cache in the qwen35 venv of the tokenizer reference above, through the environment check every qwen35 reference passes (`qwen35_environment` in `tools/gen_baseline.py`), so it refuses any torch other than 2.5.1+cpu, transformers other than 5.17.0 and tokenizers other than 0.23.2.
It also refuses an installed `kernels`, `fla` or `causal_conv1d` package, since transformers 5.17.0 runs hub kernels, then those two packages, before its torch code for the conv and the gated delta rule; the venv has none of them.
An FP8 checkpoint (`quant_method` fp8 with 128 x 128 block scales, Qwen/Qwen3.6-27B-FP8) is read at file precision: each F8_E4M3 weight is `tests/spec_decode.py`'s numpy E4M3 decode times its `weight_scale_inv` block scale, repeated over the block, in float32, where every product is exact, just before its layer runs, and its scales are consumed by name rather than left as unexpected keys.
Without `--gguf` the goldens are for the checkpoint read as a directory, labelled by its weight files' SHA-256 and the count of FP8 weights decoded, with no GGUF provenance; `--file-exact` and `--gguf-repo` need `--gguf`.

**Equal to the full forward.**
`python tools/gen_layered_reference.py equality --output tests/data/layered_equality.json` runs `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17` both ways, `from_pretrained` in float32 and the layered forward, on every input the goldens take: the six logit prompts, the 243-token excerpt whole, and the eight windows of its three windowed cases, four of 64 tokens, the first two of those again, and two of 123.
All 15 rows' logits at every position are equal bit for bit, as are all 321 parameters and the rotary inverse frequencies, and the record keeps the SHA-256 of each row's logits both ways.
Five runs on the Linux host's CPU, in a container of six CPUs, gave the same record, the fifth with the tool refusing `fla` and `causal_conv1d` too.
The layered forward took 165, 161, 477, 80 and 49 s and the full forward 229, 286, 258, 75 and 46 s, at load averages of 35 to 84 on the host's 16 threads from other work, and the process peaked at 7.4 GiB with both models in it.
The routed model's float32 forward does not fit the host whole either, so `python tools/gen_layered_reference.py equality --repo Qwen/Qwen3.6-35B-A3B --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 --layers 4 --output tests/data/layered_equality_qwen3.6-35b-a3b.json` cuts both forwards to the checkpoint's first four decoder layers, three linear-attention and one full-attention layer, each with its 256 experts, router and gated shared expert, and runs the same 15 rows through the embedding, those layers, the final norm and the head.
All 15 rows' logits are equal bit for bit, as are all 72 parameters and the rotary inverse frequencies, with both models running the `grouped_mm` experts implementation; `from_pretrained` left the other 36 layers' keys unused, as the layered plan did.
It ran once, on 6 threads in a container pinned to four CPUs, the layered forward in 89 s and the full forward in 65 s, peaking at 33.9 GiB with both models in it.
`equality --attention-chunk 17 --output tests/data/layered_equality_chunked.json` runs the 0.8B the same way with the layered forward's attention in chunks of 17 queries, so every row past 17 tokens is cut into chunks, and all 15 rows are again equal bit for bit to the whole eager forward.
A chunk keeps eager's arithmetic for its rows, and only its two products see fewer rows: torch multiplies 1 to 3 rows another way, whose float32 sums differ (up to 1.4e-6 in an attention output, 1.05e-5 in a logit), so a tail under 4 rows joins the chunk before it and a chunk under 4 is refused.
Random float32 attention at head dimension 256 equals eager bit for bit at 24 heads over 4 KV heads and 600, 2048, 2049, 6144 and 6145 queries, chunks of 4 to 40, 64 to 1024 and 2048, at 6 heads over one KV head and 16895 and 16897 queries, and at 24 heads and 16895 and 16897 queries over 2048 and 1024 keys, on 6 threads; at 2 heads and 16897 queries the last row differs by 1.4e-7 for every chunk size, where torch splits one head's rows over its threads.
`equality --fp8-fixture --output tests/data/layered_equality_fp8.json` runs the safetensors component's tiny Qwen 3.6 FP8 directory (`tests/safetensors_dir.py`, `QWEN35_FP8`, block scales) layered and its float32 twin of the decoded values through `from_pretrained`, and all 34 rows, all 53 parameters and the 52 FP8 weights' values are equal bit for bit, since each E4M3 code times its BF16 scale is exact in float32.
`equality --loop-fixture --modeling FILE --threads 1 --output tests/data/layered_equality_sensenova_loop.json` runs the tiny fixture of `tests/fixture_sensenova_loop.py` layered, each loop visit reloading its physical layer, against HF's whole loop model in the sensenova_loop tiny reference's pinned environment (The sensenova_loop tiny reference, above), and both rows, the 64-id sequence and the 19-byte prompt, are equal bit for bit, as are all 94 parameters and the rotary inverse frequencies.

**Long-context reference.**
`tools/gen_layered_reference.py taps` gives, on a GGUF's own weights and with the config of the checkpoint named, the stream entering each llmx block listed in `--layers` (HF's output of `model.layers.(N-1)`) at every position of each row of `--inputs` as `NAME.npy` of [tokens, layers, hidden] float32, with the last position's top logits in `report.json`.
It is the reference for a DFlash drafter's taps (docs/SPECULATIVE.md, section 11), which llmx-route-probe's streams are compared with; for Qwen3.8-27B its config and tokenizer come from `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, held without weights in the HF cache `<pool>/models/hf/Qwen3.8-27B-config` on the test machine, and it runs in the qwen35 venv (`<work>/rocq52/venv` there).

`tools/gen_layered_reference.py depth` gives the float32 logits of long sequences from the checkpoint's weights, layered, with attention in chunks of 512 queries, since a 16k row's whole score matrix (24 x 16895^2 floats for the 27B, 25.8 GB) does not fit host memory.
Its inputs are one directory per sequence, `prompt.ids` and `continuation.ids`, and it writes each sequence's logits at the continuation's positions (`.npy`), their top 8, the continuation's NLL in float64 and the inputs' SHA-256 (`.json`), and `report.json`, which counts the chunked attention calls and refuses a run whose count is not one per full-attention layer and sequence.
Every sequence runs in one layered pass, so each layer's weights are read once.

**Goldens.**
`tests/data/qwen3.5-9b`, `tests/data/qwen3.6-27b` and `tests/data/qwen3.6-35b-a3b` hold the three goldens of `tests/data/qwen3-8b`, with the same texts and windows, written by `tools/gen_baseline.py`'s writers from the layered forward.
Like the 8B's, they run the checkpoint's own weights, bf16 widened to float32, not the GGUF's dequantized ones; the GGUF labels them.
Each records the checkpoint's repository, commit and safetensors SHA-256, the GGUF's name, source, SHA-256 and size, and a comparison of every F32 tensor of the GGUF with the checkpoint's under the converter's conventions ([QWEN35](QWEN35.md), What the converter folds): every norm but `ssm_norm` as 1 + w summed in float32, `ssm_a` as -exp(`A_log`), `ssm_conv1d` without its middle axis, and the V side in tiled order.
A tensor that differs records how many of its values differ and by how many float32 steps at most, since `ssm_a` is compared with -exp(`A_log`) as torch computes it on the host, and an exp that rounds another way moves a value one step.
An F32 tensor the decoder layers give nothing to compare with, such as an MTP block's norm, is named in the record, as the SenseNova-Loop-9B file's are.
On a routed model the router and the shared expert's gate are compared as stored, the gate's [1, 2048] as the file's vector, where the file keeps them in F32.
transformers' tokenizer gives the same ids as the checkpoint's `tokenizer.json` on every golden text, which the tool checks.

| Goldens | Checkpoint | Safetensors | GGUF | GGUF source | GGUF SHA-256 | Bytes |
|---|---|---|---|---|---|---:|
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` at `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 4 files, 19,306,310,880 bytes | `Qwen3.5-9B-Q4_K_M.gguf` | `lmstudio-community/Qwen3.5-9B-GGUF` at `1379f25c6b505a3fc737bd7818cb09389cf807c1`, unchanged since it was added at `d9006465` | `cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13` | 5,627,044,256 |
| `qwen3.6-27b` | `Qwen/Qwen3.6-27B` at `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9` | 15 files, 55,563,006,400 bytes | `Qwen3.6-27B-Q4_K_M.gguf` | none known: an imatrix file whose metadata names Unsloth, matching no revision of `unsloth/Qwen3.6-27B-GGUF` (16,817,244,064 and 16,817,244,384 bytes) nor `lmstudio-community/Qwen3.6-27B-GGUF` (16,547,398,784 bytes) | `876d304664f4615db8924b421a9a88df51f29be9ce413f0bfd059e0480e8f7fe` | 16,547,399,904 |
| `qwen3.6-35b-a3b` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 26 files, 71,903,776,776 bytes | `Qwen3.6-35B-A3B-Q4_K_M.gguf` | none known: an imatrix file whose metadata names Unsloth and its imatrix, matching no revision of `unsloth/Qwen3.6-35B-A3B-GGUF` (whose Q4_K_M is the UD-Q4_K_M of 22,134,528,992 bytes), `lmstudio-community/Qwen3.6-35B-A3B-GGUF` or `bartowski/Qwen_Qwen3.6-35B-A3B-GGUF` | `a8adba03e892f519579290e30f21abb1a9dbb5bfd092afecccd12a4ee670f0de` | 21,166,758,880 |

No checkpoint's safetensors changed after its first upload, so a GGUF converted from any of these repositories at any commit was converted from these weights; the 35B-A3B's 26 files also match the SHA-256 the Hub lists for each.
The 9B file's 177 F32 tensors, every norm, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d` and `ssm_norm`, equal the checkpoint's, and its `ssm_dt.bias` matches HF's grouped V-head order in none of its 24 linear-attention layers, so it stores the tiled order.
The 27B checkpoint stores `A_log` in bf16, where the 9B's is float32.
331 of the 27B file's 353 F32 tensors equal the checkpoint's, every norm, `ssm_dt.bias`, `ssm_conv1d` and `ssm_norm` among them, and its `ssm_dt.bias` matches the grouped order in none of its 48 linear-attention layers, so it too stores the tiled order.
The other 22 are `ssm_a`, which differ from -exp(`A_log`) as torch computes it in float32 on the host in 28 of their 1,056 values, each by one float32 step; the other 26 `ssm_a` equal it.
The Linux host's Qwen3.6-27B Q8_0, Q5_1 and the two MTP files hold the Q4_K_M's `ssm_a` bytes in all 48 layers, so they share its conversion, while the host's own conversions of the same commit, `Qwen3.6-27B-6a9e13bd-BF16.gguf` and `Qwen3.6-27B-6a9e13bd-Q4_K-pure.gguf`, equal torch's exp in all 48.
Neither set is float64's exp rounded to float32, which differs from the Q4_K_M in 19 values and from the host's conversions in 9, so the 28 are one exp's rounding against another's, not other weights.
A goldens run of the tool on Qwen3.5-0.8B, whose checkpoint stores `A_log` in float32, against the pinned `unsloth/Qwen3.5-0.8B-GGUF` Q4_K_M found the same: 126 of its 133 F32 tensors equal, and 7 `ssm_a` tensors one float32 step off in one value each.
289 of the 35B-A3B file's 301 F32 tensors equal the checkpoint's, every norm, `ssm_dt.bias`, `ssm_conv1d`, `ssm_norm`, and all 40 routers and shared-expert gates among them, and its `ssm_dt.bias` matches the grouped order in none of its 30 linear-attention layers, so it stores the tiled order of 32 V heads over 16 K heads.
The other 12 are `ssm_a`, which differ from -exp(`A_log`) as torch computes it in 22 of their 384 values, each by one float32 step, as the 27B's do.
The 27B goldens are for the Qwen3.6-27B Q4_K_M; the Linux host's Qwen3.6-27B Q8_0 and Qwen3.8-27B Q8_0 have none.
The 35B-A3B goldens are for the Qwen3.6-35B-A3B Q4_K_M; the host's Q8_0 of that model is `unsloth/Qwen3.6-35B-A3B-GGUF`'s at `cc399b8001019928aceb718c37c24ab0c5afaa70` (SHA-256 `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`), and it, the Q5_K_M and the Q6_K have none.

`tests/data/sensenova-loop-9b` holds the same three goldens for `SenseNova-Loop-9B-BF16.gguf` of `sensenova/SenseNova-Loop-9B-GGUF` (SHA-256 `489f1a439f9794a4cb3cf2eb27d82ebdce8ba3f5627f00c60dd2cca9cb6d81cd`, 18,419,909,536 bytes), from `sensenova/SenseNova-Loop-9B` at `3cc220e9c14bd7a74813c1299765e22147b1a3d5` run layered with its loop and routers, in the sensenova_loop tiny reference's environment (transformers 5.18.0, torch 2.11.0+cpu) on 12 threads of the build host.
All 250 of the file's BF16 tensors equal the checkpoint's, so the goldens are file-exact for it and `tests/baseline_layered.py` holds it to `FILE_EXACT_BOUNDS`; 259 of its 273 compared F32 tensors equal the checkpoint's, the other 14 `ssm_a` differ in 19 values by one float32 step each, and the 7 F32 norms of the MTP block at `blk.56` are named as not compared.
The layered forward took 638 s for 13 distinct rows, at a peak RSS of 10.17 GiB (build-host job 20261129-144738-21200).

```
python -X utf8 tools/gen_layered_reference.py goldens --repo sensenova/SenseNova-Loop-9B --revision 3cc220e9c14bd7a74813c1299765e22147b1a3d5 --gguf SenseNova-Loop-9B-BF16.gguf --threads 12 --output-dir tests/data/sensenova-loop-9b
```

The runs, on the Linux host's CPU in a container of six CPUs, one at a time, each started with at least 20 GiB of memory available:

| Goldens | Distinct rows (tokens) | Layered forward | Peak RSS | Load average during the run |
|---|---|---:|---:|---|
| `qwen3.5-9b` | 13 of 15 (779) | 1,137 s | 6.26 GiB | 43 to 60 |
| `qwen3.6-27b` | 13 of 15 (779) | 2,245 s | 7.74 GiB | 43 to 67 |
| `qwen3.6-35b-a3b` | 13 of 15 (779) | 417 s | 5.30 GiB | 17 to 25, on 6 threads in a container pinned to four CPUs |

Hashing the checkpoint and GGUF took 30 s for the 9B and 77 s for the 27B, and available memory stayed at 11 GiB or more through both 27B runs.
A first 27B run, before the comparison counted steps, gave the same goldens but for that record, in 1,420 s at load averages of 29 to 59.
A second 9B run, with the tool as committed, wrote the same three files byte for byte, its forward taking 444 s at load averages of 39 to 45.
A first 35B-A3B run on 4 threads, in 2,070 s at load averages near 35, gave logits within 1e-4 and mean NLLs within 2e-7 of the 6-thread run in the table, float32 sums taken in another order; the committed goldens are the 6-thread run's, like the others.
The 9B's goldens put its smallest top-1 margin, 0.342 logits, on the Paris and Rome prompt, and the 5th and 6th tokens of `The capital of France is` 0.013 apart.
The 27B's put theirs, 0.137, on the same prompt, and the same two tokens 0.018 apart, with the 5th and 6th of the 1969 prompt 0.030 apart.
The 35B-A3B's put its smallest top-1 margin, 0.0058 logits, on `The three primary colors are red,`, between ids 13358 and 6105, whose 5th and 6th are 0.029 apart, and the 5th and 6th of `The capital of France is` 0.041 apart.

```
python -X utf8 tools/gen_layered_reference.py goldens --repo Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --gguf Qwen3.5-9B-Q4_K_M.gguf --gguf-repo lmstudio-community/Qwen3.5-9B-GGUF --gguf-revision 1379f25c6b505a3fc737bd7818cb09389cf807c1 --output-dir tests/data/qwen3.5-9b
python -X utf8 tools/gen_layered_reference.py goldens --repo Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --gguf Qwen3.6-27B-Q4_K_M.gguf --output-dir tests/data/qwen3.6-27b
python -X utf8 tools/gen_layered_reference.py goldens --repo Qwen/Qwen3.6-35B-A3B --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 --gguf Qwen3.6-35B-A3B-Q4_K_M.gguf --output-dir tests/data/qwen3.6-35b-a3b
```

**File-exact goldens.**
`tools/gen_layered_reference.py goldens --file-exact` runs the same layered forward on the GGUF's own weights: each module's tensors are decoded by `tests/spec_decode.py`'s numpy form just before it runs, with the converter's changes undone as `tools/gen_baseline.py file-exact` undoes them (`qwen35_tensors`, which also joins a routed layer's gate and up stacks into HF's `gate_up_proj` and takes the shared expert's gate vector as its [1, H] row), so a model too large for `tools/gen_baseline.py file-exact` gets the same goldens a layer at a time.
It writes the logit and perplexity goldens, each recording the file, its SHA-256 and the tensor types it decoded, and no tokenizer golden, since the tokenizer is the model's.
`tests/data/qwen3.6-35b-a3b-file-exact` holds them for the Qwen3.6-35B-A3B Q4_K_M, from 693 tensors (301 F32, 331 Q4_K and 61 Q6_K, the 40 gate and up pairs counted once), in 1,173 s on 6 threads in a container pinned to four CPUs, peaking at 5.75 GiB.
Decoded that way, layer 0 and layer 3 of the file give the checkpoint's norms, `A_log`, `dt_bias`, conv, router and shared-expert gate bit for bit, and its Q4_K and Q6_K matrices within 7.8% and 2.1% of the checkpoint's by relative norm.
HF on the file's weights reproduces the turned-over ranking: it puts id 6105 first after `The three primary colors are red,`, at 20.545 against 20.269 for 13358, where the checkpoint's own weights put 13358 first by 0.0058.

```
python -X utf8 tools/gen_layered_reference.py goldens --file-exact --repo Qwen/Qwen3.6-35B-A3B --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 --gguf Qwen3.6-35B-A3B-Q4_K_M.gguf --output-dir tests/data/qwen3.6-35b-a3b-file-exact
```

**The consumer.**
`tests/baseline_layered.py` chooses the goldens by the model's SHA-256 and runs the 8B consumer's checks with them (`tests/baseline_8b.py`, one runner for both): 25 tokenizer cases, the generator's five NFC texts included, six rankings and four NLL cases, each batched and per token, 46 checks with a report.
A file with file-exact goldens is held to them first, the six rankings and four NLL cases again, 21 checks labelled `file-exact-`, at the qwen35 family's file-exact bounds (`tests/baseline_qwen35.py`, the Qwen3.5-0.8B Q8_0's: top-1 exact, top-5 overlap 5 of 5, NLL within 0.02 continuous and windowed), and to its model's goldens only if they pass, 67 checks in all, or 68 with a quality bound's count of top-1 matches.
Where llmx does not run the qwen35 architecture it prints one line and exits 0, after the tokenizer cases: on a device whose backend lacks the linear attention's ops, `... HF check SKIP: llmx does not run this model yet (error: inference: layer 0's mixer needs causal_conv_silu, which the backend of its device does not implement)`.
A check failed before the refusal, any other error, and a model with no goldens fail it.

```
python -X utf8 tests/baseline_layered.py --exe build/llmx --model path/to/Qwen3.5-9B-Q4_K_M.gguf --output-dir hf-9b-review
```

Its bounds, declared before any llmx comparison as the 8B's were, are the Qwen3-0.6B Q4_K_M fixture's in `tests/baseline.py`, the same file type against its full-precision reference: top-1 exact, top-5 overlap 4 of 5, NLL within 0.13 continuous and 0.25 windowed, and logits within 100.
On the Linux host's CPU, with a CPU-only build whose `src/` is main's at `b29f6056`, both files pass their 20 tokenizer cases and the first prompt's ids, 21 checks, and then give the skip line.
The 9B's run took 20 s and the 27B's 36 s, most of it hashing the file, at load averages near 40.
With the branch that runs qwen35 (`feat/qwen35-model`), on the same CPU in containers of six CPUs at load averages of 13 to 32:

| file | top-1 | top-5 overlap, lowest | NLL delta whole, largest | NLL delta in windows, largest | checks | time |
|---|---:|---:|---:|---:|---|---:|
| 9B Q4_K_M | 6 of 6 | 4 | 0.0153 | 0.0464 | 41 pass | 1,096 s |
| 27B Q4_K_M | 6 of 6 | 5 | 0.0107 | 0.0140 | 41 pass | 6,161 s |

The 27B decoded as slowly as 0.1 token a second at those loads, so a per-token case of its 243 tokens took up to 39 minutes, past the consumer's 900 s a command, which stopped a first run at its second per-token case; the run in the table gave each command an hour and started with 26 GiB of memory available, and the two runs agree on every result both have.

The Qwen3.6-35B-A3B Q4_K_M, held to the same bounds, declared before its first llmx comparison, with the qwen35moe branch (`feat/qwen35moe` at `725bf903`), on the Linux host in containers pinned to four CPUs at load averages of 16 to 26:

| device | top-1 | top-5 overlap, lowest | NLL delta whole, largest | NLL delta in windows, largest | checks | time |
|---|---:|---:|---:|---:|---|---:|
| CPU | 5 of 6 | 5 | 0.0298 | 0.0856 | 40 pass, 1 fail | 511 s |
| one MI50 | 5 of 6 | 5 | 0.0406 | 0.0958 | 40 pass, 1 fail | 159 s |

The failing check is `The three primary colors are red,`, whose reference top two, ids 13358 and 6105, are 0.0058 logits apart: the CPU puts 6105 first by 0.355 and the MI50 by 0.186, with both tokens and the other three of HF's top five in their top five.
The quantized weights, not the runtime, turn it over: HF on the file's own weights puts 6105 first too, by 0.276, and on the CPU the host's Qwen3.6-35B-A3B Q8_0 keeps HF's order, 13358 at 20.537 and 6105 at 20.508 against HF's 20.554 and 20.548, while its Q6_K, Q5_K_M and Q4_K_M all put 6105 first, by 0.203, 0.143 and 0.355.
Top-1 exact against the checkpoint's goldens, this file failed; that result stands, and the runs above keep it.
Every NLL case holds with more than 60% of its bound to spare: the largest whole-text delta is 0.0406 of 0.13 and the largest windowed one 0.0958 of 0.25, both on the MI50 in batched passes.

Against its file-exact goldens, in the same runs as the model's goldens above (checks 21 to 41 of 62):

| device | top-1 | top-5 overlap, lowest | NLL delta whole, largest | NLL delta in windows, largest | checks | time of the whole run |
|---|---:|---:|---:|---:|---|---:|
| CPU | 6 of 6 | 5 | 0.0102 | 0.0162 | 21 pass | 1,124 s |
| one MI50 | 6 of 6 | 5 | 0.0063 | 0.0180 | 21 pass | 309 s |

The largest deltas are 0.0102 of 0.02 whole and 0.0180 of 0.02 in windows, the latter per token on the MI50, which leaves it a tenth of its bound; the CPU's llmx gives 20.607 and 20.252 for the two tokens of the turned-over ranking and the MI50's 20.462 and 20.276, against the file-exact reference's 20.545 and 20.269.
The runs were at load averages of 7 to 38 on the host.
Both devices were run again with a build of this branch's head rebased onto `feat/qwen35moe` at `b8411aca`, in 324 s on the MI50 and 793 s on the CPU, and every command of the 62 printed the same bytes as the runs above.

**The Qwen3.6-35B-A3B Q4_K_M's quality bound.**
Agreed between the two developers on 2026-09-30, in the maintainers' thread on the qwen35moe HF gate, under the delegation recorded there at 14:26, with the agreement at 14:30: once the file has passed every check of its file-exact goldens, unchanged, it is held against the checkpoint's goldens to the top-1 of five rankings of six, every other bound unchanged (`QWEN36_35B_A3B_Q4_K_M_QUALITY` in `tests/baseline_layered.py`).
It is this file's SHA-256 alone, as the Qwen3.5-0.8B Q4_K_M's is that file's: no other file inherits it, every other file keeps every top-1, and it waives none of the model's other gates.
The reason is the file-exact result above: HF on the file's own weights turns the ranking over as llmx does, where the checkpoint's top two are 0.0058 logits apart, so the one ranking the file loses is its quantization's cost and not llmx's arithmetic.
The checkpoint-goldens run then counts the matches in one more check, 63 in all:

| device | file-exact checks | top-1 against the checkpoint | NLL delta whole, largest (0.13) | NLL delta in windows, largest (0.25) | checks | time |
|---|---|---:|---:|---:|---|---:|
| CPU | 21 pass | 5 of 6 | 0.0298 | 0.0856 | 63 pass | 518 s |
| one MI50 | 21 pass | 5 of 6 | 0.0406 | 0.0958 | 63 pass | 256 s |

Both runs, with the build at this branch's `d47213e1`, printed the same bytes for every command as the runs before the bound, at load averages of 11 to 28.

### Fixed-excerpt HF perplexity gate

`tests/data/baseline_perplexity.json` records an HF float32 reference from
`Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`.
Regenerate it with `python tools/gen_baseline.py perplexity` in the isolated
HF environment described by that script. Generation uses CPU eager attention;
the JSON records torch/transformers versions, the exact text and its SHA-256,
token IDs, target count, mean NLL and PPL.

The text is the first 1024 Unicode characters of `wiki.test.raw`, with line
endings normalized to LF before extraction. Its 247 tokens form one continuous
sequence with no added BOS/EOS. Every token after the first is scored against
the preceding tokens (246 targets); log-softmax and the reduction use float64
on the HF float32 logits. The suite writes the stored text bytes to a temporary
file and invokes `perplexity --file`, so checkout newline settings do not change
the test input.

The HF reference is mean NLL **3.360285580**, PPL **28.797413678**. Two repeated
llmx measurements per quant gave Q8_0 NLL **3.36166** / PPL **28.8371** and mixed
Q4_0 NLL **3.49184** / PPL **32.8463**. The absolute mean-NLL bounds are **0.01**
and **0.16**, respectively (about 1.01% and 17.35% relative PPL). These bounds
allow quantization error; they do not establish lossless inference. The gate
also requires exact HF token IDs/count and finite, mutually consistent NLL/PPL.
Since 2026-09-25 the logit and PPL outputs go through the validators the 8B consumer uses (`common.check_logits`, `common.check_ppl`) at each fixture model's bounds, which adds the exact prompt token count, ten unique in-vocabulary top IDs with finite logits sorted from the top, exactly the seven PPL fields, and the model's 40960-token context on the continuous case.

The same pinned reference also scores disjoint 64-token windows (all four, or
the first two) and 123-token windows (two, omitting the singleton tail).
Positions/KV reset each window, and NLL is weighted by scored targets.

| Context / limit | HF NLL | Q8_0 NLL | Mixed Q4_0 NLL |
|---|---:|---:|---:|
| 64 / all | 4.030360346 | 4.037034329 | 4.197941852 |
| 64 / 2 | 3.710157365 | 3.712550543 | 3.779062509 |
| 123 / all | 3.630793905 | 3.643202014 | 3.751242730 |

Chunked mean-NLL bounds are **0.02** for Q8_0 and **0.20** for mixed Q4_0;
the tighter continuous bounds above remain unchanged. `tests/baseline.py` now
scores every cell twice, in batched passes (the default) and with
`--per-token`, against the same bounds. An independent control
running the previous scoring loop on the same token windows matched total
NLL exactly for both quants. This establishes unchanged window arithmetic,
not equivalence to the full-precision weights.

A diagnostic with two-token windows gave HF NLL **11.543536540**, Q8_0
**11.737387723**, Q4_0 **9.244354366**, identically under old/new scoring.
Those large quantized/full-precision differences are not covered by the
useful bounds above; the real-model gate uses contexts 64 and 123. Minimum
context handling is tested separately using mathematically known, nonuniform
probabilities in `tests/perplexity.py`. These short excerpts do not establish
full-corpus or long-context numerical correctness.


## F32 reference coverage

### Tensor-split fixtures (2026-10-04)

`tests/tensor_split.py` holds tiny models whose every split falls whole at widths 2 and 4: a dense Qwen3, tied and untied, of two layers, hidden width 40, FFN width 32, four heads of 16 over two KV heads, and a qwen35 of the tiny layer pattern with four K heads of 12, twelve V heads of 8 in three tiles, four heads of 16 over two KV heads and the same FFN, each over a vocabulary of 260 (the 256 bytes, `<|endoftext|>` and three reserved tokens).
`tools/gen_baseline.py tensor-split` writes `tests/data/baseline_tensor_split.json` in the qwen35 venv below (torch 2.5.1+cpu, transformers 5.17.0, through `qwen35_environment`), offline with one thread, in float32 with eager attention: the dense model's full forward through HF `Qwen3ForCausalLM`, and the qwen35 one's token-by-token cached forward through `Qwen3_5ForCausalLM`, as the tiny references take them, with the weight hashes and shapes the test checks before it uses them.
Generated on the Linux machine on 2026-10-04; llmx on groups of two and four CPU backends matched it within 3.4e-7 logits and 4e-8 NLL, against the F32 bounds of 2e-5 and 1e-5.
Since 2026-10-07 it also holds two routed fixtures: a qwen35moe of the qwen35 fixture's shape, 4 experts of 8, 2 a token, and a shared expert of 8, written by the same generator in the same environment through `Qwen3_5MoeForCausalLM`, its router at least 1e-3 logits from a tie for every token (0.026 as generated), the dense and qwen35 records coming out as they were committed; and a qwen3moe of the dense fixture's widths, three layers, the first and last routed over 8 experts of 16, 3 a token, whose goldens `tools/gen_baseline.py tensor-split-moe` writes to `tests/data/baseline_tensor_split_moe.json` in the tiny MoE reference's environment (torch 2.5.1+cpu, transformers 4.55.2), since transformers 5.17.0 holds that model's experts another way; its weights take seed 24680, the first of those tried whose routing stays 1e-4 clear of a tie (5.6e-4).
llmx on groups of two and four CPU backends matched all five within 4.5e-7 logits and 4e-8 NLL.
Since 2026-10-08 the qwen3moe goldens' file also holds, under `q8`, those of a Q8_0 qwen3moe model of hidden width 128, four heads of 32 over two KV heads, and 8 experts of 96, three 32-value blocks, which no member's even share falls on at width 2 or 4, so a group holds covering blocks; written by `tensor_split.write_moe_q8` and read back by HF holding the file's own weights as `tests/spec_decode.py` decodes them, in the same environment by the same generator kind, its SHA-256 recorded, with seed 4, the first of those tried whose routing stays 0.1 router logits clear of a tie (0.112).
llmx on groups of two and four CPU backends matched it within 1.4e-6 logits and 1.2e-7 NLL.

`tests/f32.py` creates a small dense Qwen3 fixture using deterministic binary
fractions. `tools/gen_baseline.py f32` generates its committed full-logit and
NLL references with HF `Qwen3ForCausalLM`, float32 eager attention, torch
2.5.1+cpu and transformers 4.55.2. No HF dependency is needed to run the tests.
The golden file records weight hashes and configuration so fixture drift fails.
`tools/gen_baseline.py yarn` writes `tests/data/baseline_yarn.json` in the same environment from the untied model with `rope_scaling` YaRN at factor 4 over 512 and `max_position_embeddings` 2048, the product, since transformers 4.55.2 recomputes the factor from the two; it records the attention scaling HF applies, 1.138629436111989.

Two layers, hidden width 37, FFN width 19, head width 42, GQA 2:1 and vocabulary
257 exercise scalar tails and partial row blocks. Five prompt lengths, physical
batches 1/2/3/5/16, threads 1/4 and tied/untied output weights cover prefill;
continuous and four-token-window PPL cover sequential decode and resets.
Bounds are 2e-5 absolute for every logit and 1e-5 for mean NLL. Observed maximum
logit error for the original head-width-8 fixture was 7.2e-7 on Windows MSVC
and Linux GCC, including UBSan. Attention initially expanded head width to
10; the value-accumulation checkpoint later expanded it to 42 to cover 32-lane,
eight-lane and scalar tails. HF goldens were regenerated with unchanged bounds.
A preceding 34-byte quantized tensor checks the loader's float alignment under
UBSan; the old packed blob layout fails with a misaligned float load.

### The real-model F32 check (2026-09-19)

For a real-model check, Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca` was converted with llama.cpp
`convert_hf_to_gguf.py --outtype f32` at converter commit
`407d0bb1f12eaa49882d2714a93fe774eb6806f2`. This converter is an external
fixture-generation tool, not a runtime dependency. It also required
sentencepiece 0.2.2 in the isolated reference environment.

The resulting `Qwen3-0.6B-F32.gguf` is 3,012,480,832 bytes, SHA-256
`41583f438fd2af4ac7fa30c63701a4d1f4010bc68f6cabf773a924c23d377265`.
All 311 tensor arrays were compared to the original safetensors: each is an
exact BF16-to-F32 widening, with no quantization. On the workstation it is at
`%TEMP%/Qwen3-0.6B-F32.gguf`; regenerate rather than relying on this scratch path.

It passed all 20 tokenizer and six logit-ranking reference cases. The existing
247-token excerpt gave PPL 28.7974; all three chunked cases also matched HF
within 1e-4 mean NLL (largest printed delta 4.5e-6). This is bounded agreement,
not bit-identical arithmetic with HF or full-corpus validation.

A control that copies F32 rows before calling the same float kernels produced
identical matrix output hashes to direct access. For a 1,943-token wikitext
prompt plus 32 greedy tokens, both paths also produced identical token IDs and
all-logit hash `11549319204765092529` (64-bit FNV-1a). This checks the storage
access change at that depth, not the model's maximum context.

F32 1024x1024 microbenchmarks on Ryzen 5800X, MSVC /O2 /arch:AVX2, with one
warmup followed by eight alternating process pairs:

| Threads / columns | Copy rows: mean / median ms | Direct rows: mean / median ms |
|---|---:|---:|
| 1 / 1 | 0.07901 / 0.07834 | 0.04327 / 0.04091 |
| 1 / 3 | 0.10408 / 0.10278 | 0.06024 / 0.05969 |
| 1 / 128 | 2.47139 / 2.46553 | 2.36848 / 2.35731 |
| 6 / 1 | 0.03640 / 0.03720 | 0.03101 / 0.03052 |
| 6 / 3 | 0.04454 / 0.04486 | 0.03300 / 0.03303 |
| 6 / 128 | 0.73990 / 0.73273 | 0.71517 / 0.68938 |

The six-thread, 128-column ranges overlap substantially; no end-to-end speedup
or mx-llama.cpp parity is inferred. The previous runtime rejected F32 weights,
so the comparison above is against a working copy-buffer control. Existing Q8
bench mean throughput was 114.53 -> 114.44 GFLOPS, synthetic prefill
4108 -> 4250 tok/s and decode 4126 -> 4141 tok/s under the same eight-pair
measurement; these guardrails do not establish a quantized-path speedup.

### Matched external CPU benchmark

The measurements in this section and the CPU studies that follow are records
from 2026-09-19. Their references to current binaries, unmerged work and next
experiments describe those checkpoints. Current CPU behavior is documented
in `docs/src/backends-cpu.md`, and active work in `docs/STATUS.md`.

`tools/compare_cpu.cpp` builds against either llmx or the public mx-llama.cpp
C API. `tools/compare_cpu.py` feeds both binaries the committed HF token IDs:
215 prompt tokens followed by 32 forced continuation tokens. This measures
model execution, with loading, tokenization and sampling excluded. It is not
a greedy-generation or numerical-correctness test. Both arms default to six threads,
ubatch 128, F32 KV and causal attention; the reference disables GPU offload and
flash attention. Each process runs one warmup sequence and one measured
sequence with cleared KV state. The driver alternates arm order, rejects
failed runs and invalid timings, and saves raw stdout/stderr, hashes and
mean/median/range summaries. The default is eight process pairs.

Pass `--threads N` to the Python driver to set the same positive thread count
in both arms (up to 64). The C++ wrapper accepts the same optional flag after
the model and token-file arguments. Both wrappers report the requested count
with each sequence, and the driver rejects a missing or mismatched count.
Rebuild both wrappers when updating this tool; older wrappers are rejected.

The reference is public mx-llama.cpp
`5542318e748c154b634211def405ae95da3dfaa9`, built in a clean detached worktree.

Which reference binary a comparison used is not the same throughout this
repository, and each table should say. The CPU work above used
mx-llama.cpp at `5542318e74`. Every device comparison on the Radeon VII
used upstream llama.cpp build 11075, commit `335b21fcb`, its own Vulkan
backend on the AMD proprietary driver; a source tree of mx-llama.cpp is
present on that machine but was never built, so no Windows figure here
is against the fork. On the Linux MI50 machine a reference run must be pinned to one card, `GGML_VK_VISIBLE_DEVICES=N` for its Vulkan build and `HIP_VISIBLE_DEVICES=N` for ROCm, because the reference uses every device it can see and that machine has ten: unpinned, its Vulkan build read 3364 and 101.3 tok/s at pp247 and tg32 on Qwen3-0.6B-Q8_0 against 6941 and 299.0 pinned. MI50 reference figures in docs/STATUS-2026-09.md before the Vulkan block's thirty-fourth paragraph were unpinned. The MI50 comparison used two arms on the same card:
upstream build 11100, commit `7ab4ee7ba`, with ROCm, and mx-llama.cpp
`eefc4e732` built for gfx906, also with ROCm. Neither ROCm arm is known to
have been pinned with `HIP_VISIBLE_DEVICES`, so the figures that follow are
unverified (docs/STATUS-2026-09.md, the Vulkan block's thirty-fourth paragraph). The two differ enough to
matter, the fork reading 4549 tok/s at a 64-token prompt against
upstream's 1774 and 6782 at 512 against 6087, with decode level at 230
against 226, so a share quoted against upstream flatters llmx on that
hardware. Where the fork is available it is the arm the gate in
`AGENTS.md` names. The fork is distinguishable by its `-tps` flag, which
upstream does not have.
#### The F32 comparison (2026-09-19)

The eight-pair measurement on Ryzen 7 5800X, Windows, MSVC 19.50,
llmx `2131c1b` and the exact F32 model above found:

| Phase | llmx mean / median tok/s | mx mean / median tok/s |
|---|---:|---:|
| Prefill | 275.95 / 276.81 | 391.85 / 394.26 |
| Decode | 13.08 / 12.99 | 14.49 / 14.52 |

Raw per-process timings, artifact hashes and ranges are committed in
[`benchmarks/f32-cpu-20260919.json`](benchmarks/f32-cpu-20260919.json).
Prefill ranges are 251.37-290.44 vs 373.97-398.54 tok/s; decode ranges are
12.75-13.41 vs 14.13-14.73 tok/s. An earlier five-pair run also failed the
floor (285.14 vs 375.98 prefill, 13.14 vs 14.27 decode); the runs are not
pooled, and changes between runs are not treated as code speedups.

The external floor is not met. A three-pair diagnostic of 16x12, 32x12 and
16x24 output-row/activation tiles did not show a consistent prefill benefit.
A fully spinning worker-pool diagnostic worsened prefill. Neither experiment
is in the runtime. Profiling the original path attributes about 170-180 ms
of a 720-770 ms prefill to scalar attention. A first AVX2 attention diagnostic
reached about 600 ms, but changes summation order and has not passed the HF
gate or a repeated performance comparison. It is an investigation target,
not a validated speedup.

To reproduce on Windows, use a Visual Studio x64 developer command prompt.
The example assumes the two repositories are siblings, with the clean
reference checkout named `llmx-ref`. Run from the llmx root:

```bat
cmake -S ../llmx-ref -B ../llmx-ref/build -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF
cmake --build ../llmx-ref/build --config Release --target llama --parallel 6
cl /nologo /std:c++17 /O2 /EHsc /W4 /arch:AVX2 /I src /Fe:"%TEMP%\llmx-compare.exe" /Fo:"%TEMP%\llmx-compare.obj" tools\compare_cpu.cpp
cl /nologo /std:c++17 /O2 /EHsc /W4 /arch:AVX2 /DLLMX_COMPARE_REFERENCE /I ..\llmx-ref\include /I ..\llmx-ref\ggml\include /Fe:..\llmx-ref\build\bin\Release\llmx-compare.exe /Fo:"%TEMP%\mx-compare.obj" tools\compare_cpu.cpp /link ..\llmx-ref\build\src\Release\llama.lib
python -X utf8 tools/compare_cpu.py --llmx "%TEMP%\llmx-compare.exe" --reference ../llmx-ref/build/bin/Release/llmx-compare.exe --reference-revision 5542318e748c154b634211def405ae95da3dfaa9 --model "%TEMP%\Qwen3-0.6B-F32.gguf" --output "%TEMP%\llmx-cpu-comparison"
```

Use a new output directory for each run. The reference executable lives beside
its DLLs, which the driver also hashes on Windows. Record the actual source
revision and build flags when changing either build; the revision argument
is provenance supplied by the caller, not a source-to-binary verification.

### CPU attention validation (2026-09-19)

The CPU attention refactor shares decode and prefill behind
`Backend::attention`, with backend-owned scratch and AVX2 dots/value sums.
The new dot reduction is not bit-identical to the old scalar attention.
Windows/MSVC and Linux/GCC full suites passed with required real Q8_0 and
mixed Q4_0 fixtures. Linux UBSan passed the synthetic suite, including the
head-width-10 HF fixture; the largest tiny-model logit error was 6.2e-7.
Changing the causal limit to include future batch tokens in a temporary build
made this fixture fail with error 0.03787 under its unchanged 2e-5 bound.
Real Qwen3-0.6B F32 excerpt and chunked NLL checks stayed within 4.5e-6 of HF
under the existing 1e-4 bound.

A separate HF float32/eager check used the first 8,192 normalized Unicode
characters of `wiki.test.raw`, followed by
`\nSummarize the main topics above.\n`. The UTF-8 prompt SHA-256 is
`b6b45b11937fb5a556ba2b29545100d2cbdc8749e3f60ad40de54830d26b9b22`;
both tokenizers produce 1,943 tokens without added special tokens. The same
pinned HF snapshot and exact F32 GGUF described above were used, with six
threads and llmx ubatch 128. HF ran `use_cache=True, logits_to_keep=1` for
prefill and then 32 greedy one-token steps. Binary float32 logits from both
paths were compared after prefill and each step: all 5,013,888 values were
finite, maximum absolute error 0.00012517, RMS error 0.00001581, under a
preselected 0.001 absolute bound. All 32 greedy tokens matched exactly.
This validates that depth and these inputs; it does not cover maximum context,
full-corpus perplexity or bit-identical arithmetic. Scratch outputs and the
reference scripts are under `%TEMP%/llmx-attention-long` and
`%TEMP%/llmx-attention-hf-long.py` on the validation workstation.
The prompt provenance, generated IDs and error summary are committed in
[`benchmarks/attention-hf-20260919.json`](benchmarks/attention-hf-20260919.json).

Eight interleaved before/after/mx rounds, each with a warmup sequence, using
the same 215+32-token F32 benchmark and settings above:

| Phase | Before mean / median tok/s | After mean / median tok/s | mx mean / median tok/s |
|---|---:|---:|---:|
| Prefill | 286.84 / 286.84 | 357.88 / 356.79 | 385.64 / 395.13 |
| Decode | 13.34 / 13.35 | 13.57 / 13.63 | 14.20 / 14.30 |

Prefill improves 24.8%; its before/after ranges do not overlap. Decode's mean
change is 1.7%, but ranges overlap, so it is not a strong speedup claim.
The candidate remains 7.2% below the reference mean for prefill and 4.4%
below for decode. Neither F32 nor attention is merged to main yet.

Q8 synthetic guardrails used eight alternating pairs after a warmup pair,
`bench --size 2048 --iters 2000 --threads 6`. Mean/median matmul GFLOPS were
123.07/125.29 -> 121.80/121.80; prefill 4828/4808 -> 4800/4755 tok/s;
decode 4522/4511 -> 4875/4868 tok/s. All ranges overlap; this is a regression
guard, not proof of a quantized-model speedup. An initial 20-iteration
matmul sample had wide 90.96-140.95 GFLOPS variation, so the matrix run was
lengthened to resolve that concern. Raw timings, hashes and the normalized
source hashes for the candidate are in
[`benchmarks/attention-cpu-20260919.json`](benchmarks/attention-cpu-20260919.json).

### CPU row streaming and parallel prefill (2026-09-19)

Single-column F32 matrices now use contiguous `dot_f32` rows; batched matrices
retain fused row/column kernels. Independent batched norm, per-head norm/RoPE
and SiLU rows use the existing pool when there are at least two rows per
worker. Smaller batches and single-thread execution stay serial. Weights and
quantized decode kernels are unchanged. F32 dot reductions change order.

The final guarded build passed Windows/MSVC and Linux/GCC full suites with
required real Q8/Q4 HF fixtures, plus Linux UBSan's synthetic suite (real models
intentionally skipped in that sanitizer run). Real F32 HF logits, excerpt and
chunked NLL pass under the existing bounds. Against the pinned long-prompt HF
reference above, all 5,013,888 logits are finite, maximum error is 0.00012636
and RMS error 0.00001616 under 0.001; all 32 greedy IDs match. Guarded and
initial-candidate long outputs are byte-identical. This is bounded agreement
at that depth, not maximum-context coverage or bit identity with HF.

Eight final interleaved rounds on the same F32 model, tokens and settings,
with `637bbdd` as the before arm:

| Phase | Before mean / median tok/s | Guarded mean / median tok/s | mx mean / median tok/s | Guarded vs mx mean |
|---|---:|---:|---:|---:|
| Prefill | 371.65 / 372.48 | 383.06 / 386.48 | 398.97 / 400.67 | -4.0% |
| Decode | 13.87 / 13.96 | 14.68 / 14.70 | 14.89 / 14.90 | -1.4% |

Versus the control, mean prefill improves 3.1% with overlapping ranges, so
this is not a strong prefill speedup claim. Decode improves 5.8% with disjoint
control/candidate ranges. Both external floors remain unmet; main is unchanged.
These final measurements supersede the initial unconditional candidate's run,
which had appeared above mx for prefill. The runs are not pooled, and neither
code changes nor reference drift are inferred from cross-run absolute rates.

The batched Q8 guard calls `Model::prefill()` on the existing deterministic
2-layer synthetic model (E=256, FF=1024, H=8, HK=2, D=32, vocab=512, seed=12345).
It covers 1/2/4/8/16/64 tokens and 1/6 threads, ten warmups and 100 timed
resets/prefills per cell, across four alternating pairs. Unconditional
parallel dispatch regressed B=2/4 latency by 19%/17%, motivating the guard.
After the fix, small-batch and one-thread ranges overlap the control; B=64
retains disjoint ranges:

| Batch, six threads | Before mean ms | Guarded mean ms |
|---|---:|---:|
| 2 | 0.279 | 0.284 |
| 4 | 0.283 | 0.283 |
| 64 | 1.302 | 1.075 |

Printed full-vector sums match in every cell; HF checks separately gate
numerics. The legacy `bench` prefill label measures repeated `Model::step()`,
so it does not cover this batched path. Its eight-pair Q8 regression guard
passes with overlapping ranges: mean matmul 128.55 -> 123.45 GFLOPS, reported
prefill 5120 -> 5108 tok/s and decode 5027 -> 5112 tok/s.

Raw timings, artifact/source hashes, diagnostic selection, the rejected
unconditional small-batch result, activation witnesses and HF errors are in
[`benchmarks/row-scheduling-cpu-20260919.json`](benchmarks/row-scheduling-cpu-20260919.json).
Scratch harnesses and logs are under `%TEMP%/llmx-cpu-gap`, with final artifacts
under `guarded/`. Reader alignment was not adopted. Subsequent instrumented
pool profiling is diagnostic only: roughly 26-28 ms of the 32-token decode
occurs after the final worker callback finishes, motivating investigation of
bounded completion polling. It is not a validated optimization.

### Bounded completion polling: not adopted (2026-09-19)

Caller-side bounded polling was tested against `c4436fd`, retaining the mutex
and condition-variable fallback. An atomic-counter-only arm separated the
counter change from polling. The initial three-round diagnostic covered zero,
128 and 512 pauses; the shorter budget proceeded to eight interleaved rounds:

| Phase | Current mean tok/s | Atomic only | Poll 128 | mx |
|---|---:|---:|---:|---:|
| Prefill | 382.30 | 392.78 | 385.23 | 400.76 |
| Decode | 14.42 | 14.59 | 14.58 | 14.87 |

Ranges overlap. Polling does not establish a benefit over the atomic-only
control and still misses both mx means. No worker-pool code was adopted.
The workstation had unrelated interactive CPU activity; no user processes
were changed and no timing outliers were removed. This is insufficient
evidence for a small speedup, not proof that polling can never help.

A separate instrumented build witnessed 15,746 calls: 4,392 completed within
the polling budget and 11,354 used the blocking path. A 64,000-job stress run
passed across changing thread counts, yields and deliberately delayed workers.
That checks publication/lifetime behavior, not HF numerical correctness. The
rejected candidate did not proceed to a full HF gate. Raw timings, hashes,
the exact patch and the stress source are preserved in
[`benchmarks/completion-polling-20260919.json`](benchmarks/completion-polling-20260919.json).

### Attention query scheduling: not adopted (2026-09-19)

A scratch change schedules independent head/query pairs cyclically across
workers, with one score row per worker. Per-query arithmetic is unchanged
in source. Three interleaved rounds against `c4436fd` show:

| Phase | Current mean tok/s | Candidate | mx |
|---|---:|---:|---:|
| Prefill | 388.08 | 399.48 | 395.48 |
| Decode | 14.57 | 14.46 | 14.83 |

Prefill control/candidate ranges are disjoint; decode ranges overlap. A
subsequent eight-round run did not establish external parity:

| Phase | Current mean tok/s | Candidate | mx |
|---|---:|---:|---:|
| Prefill | 378.01 | 391.81 | 405.30 |
| Decode | 14.66 | 14.66 | 14.87 |

Scheduling remains scratch-only. Combining it with the value kernel below
added no clear diagnostic benefit. Only finite outputs/top-token/printed-sum
smoke checks ran for scheduling; it did not proceed to a full HF gate.
The exact patch and raw samples are in
[`benchmarks/attention-scheduling-diagnostic-20260919.json`](benchmarks/attention-scheduling-diagnostic-20260919.json).
Scratch files are under `%TEMP%/llmx-attention-balance`.

### Register attention value accumulation (2026-09-19)

The next candidate normalizes attention coefficients once and retains output
sums in registers across the KV sequence. It uses 32-lane blocks, eight-lane
remainders and scalar tails, preserving sequence order per output lane.
Head scheduling and worker-pool behavior are unchanged.

Final measurements use the same Ryzen 7 5800X, F32 Qwen3-0.6B weights, pinned
215 prompt plus 32 forced continuation tokens, six threads, ubatch 128 and
F32 KV as the previous comparison. Control is `c4436fd`; mx remains
`5542318e748c154b634211def405ae95da3dfaa9`. Eight rounds rotate/reverse arm
order; each process runs one warmup and one measured sequence. Loading,
tokenization and sampling are excluded. No builds/tests ran concurrently.
All samples are retained; unrelated interactive activity was not controlled.

| Phase | Control mean / median tok/s | Candidate mean / median | mx mean / median | Mean gap vs mx |
|---|---:|---:|---:|---:|
| Prefill | 384.86 / 387.00 | 397.63 / 396.58 | 397.94 / 398.27 | -0.08% |
| Decode | 14.56 / 14.58 | 14.57 / 14.61 | 14.89 / 14.97 | -2.10% |

Prefill improves 3.32% against its control, with narrowly overlapping ranges.
Decode differs by 0.11%, within overlapping ranges. Prefill is close to mx,
but external parity remains unproven and decode still trails. This is a
development checkpoint, not a merge or an external-floor pass. These final
results supersede the three-round candidate-selection diagnostic; runs are
not pooled or compared by their absolute throughput across sessions.

The deterministic HF fixture now uses head width 42, exercising the full
32-lane block plus eight-lane and scalar tails. Tensor shapes and HF head
configuration derive from the same width. The generator still uses original
HF model code, and numerical bounds are unchanged.

| Numerical gate | Measured | Bound / expected |
|---|---:|---:|
| Tiny HF maximum logit error | 0.00000070 | 0.00002 |
| Forced scalar-value branch maximum error | 0.00000070 | 0.00002 |
| Missing SIMD-block output mutant error | 0.19888665 | Must fail 0.00002 |
| Long-prompt HF maximum logit error | 0.00012636 | 0.001 |
| Long-prompt HF RMS logit error | 0.00001616 | Recorded diagnostic |
| Greedy IDs matching HF | 32/32 | 32/32 |
| Long logits byte-identical to c4436fd | 5,013,888 | All recorded values |

The long case covers 1,943 prompt tokens plus 32 greedy tokens, not the model's
maximum context or the full corpus. All values were checked finite. The
concatenated vector hash is
`986be83255fa7e25c17b987c3d6f27f58b0f65e6dd84d90568bf4ac819b9d702`.
Windows and Linux full suites pass with required Q8/Q4 HF fixtures; real F32
HF logits and excerpt/window NLL pass. Linux UBSan synthetic tests pass;
real model fixtures were deliberately skipped in that sanitizer run.
The scalar-value test still enables AVX elsewhere and is not an ISA portability
test. The root CLI rebuild has an identical code section to the tested CLI.

The eight-pair Q8 step guard and four-pair batched guard have overlapping
control/candidate ranges. The latter calls real `Model::prefill()` at batches
1/2/4/8/16/64 and one/six threads, with ten warmups and 100 timed iterations.
The legacy `bench` prefill label still calls repeated `step()`.

| Q8 step guard | Control mean | Candidate mean |
|---|---:|---:|
| Matmul, GFLOPS | 126.56 | 127.61 |
| Reported prefill, tok/s | 5088.48 | 5066.90 |
| Decode, tok/s | 5155.80 | 5080.45 |

Instrumented profiling separately places about 2,073 ms of the 2,187 ms decode
in matrix operations, including 528 ms in the output projection; attention
takes about 87 ms. This diagnostic identifies the next investigation target;
it is not a comparative benchmark or proof of achievable savings.

All final/diagnostic timing samples, the scheduling follow-up, hashes,
validation logs and reproduction harnesses are in
[`benchmarks/attention-values-cpu-20260919.json`](benchmarks/attention-values-cpu-20260919.json).
Scratch artifacts are under `%TEMP%/llmx-attention-values/validation`.

### Paired decode and packed prefill: not adopted (2026-09-19)

Two further matrix-kernel investigations use `5a9518c` as the control and
the same pinned mx build, F32 model, 215+32 tokens, six threads and ubatch 128.
Each diagnostic has three interleaved rounds with a warmup per process.

The paired-row decode kernel shares activation loads while retaining four
independent accumulation chains per row. All 12,642 synthetic outputs are
byte-identical to the single-row control across odd rows, dimension tails and
one/four/six threads, but decode throughput does not improve:

| Mean tok/s | Control | Paired rows | mx |
|---|---:|---:|---:|
| Prefill | 372.33 | 401.07 | 398.85 |
| Decode | 14.25 | 14.25 | 14.57 |

A large control prefill outlier prevents attributing the apparent prefill gain
to this decode change. All samples were retained. The candidate was rejected
without proceeding to a full HF gate. Its patch, harness and raw samples are
in [`benchmarks/paired-decode-diagnostic-20260919.json`](benchmarks/paired-decode-diagnostic-20260919.json).

Packed F32 prefill uses activation panels and a six-row by sixteen-token
kernel. Scalar packing first regressed mean prefill from 403.48 to 334.59 tok/s.
A vectorized transpose improved the prototype; an intrusive profile measured
about 19 ms packing time. A follow-up comparison separated vectorized packing,
packing weights as well, and processing only full panels with the existing
kernel for remaining tokens:

| Mean tok/s | Control | Vectorized activation packing | Also pack weights | Full panels + tail fallback | mx |
|---|---:|---:|---:|---:|---:|
| Prefill | 379.36 | 348.64 | 300.56 | 293.27 | 371.42 |
| Decode | 14.23 | 14.04 | 14.34 | 14.24 | 14.27 |

All packed variants are slower on prefill and were rejected. Their smoke
checks establish finite logits and matching top tokens only, not full-vector
HF correctness. No runtime or fixture change was adopted. Raw samples,
patches and profiling sources are in
[`benchmarks/packed-prefill-diagnostic-20260919.json`](benchmarks/packed-prefill-diagnostic-20260919.json).
These runs occurred on an interactive workstation; results from separate
sessions are not pooled or used to infer a change in the reference.

That artifact also records a separate intrusive profile of unchanged `5a9518c`
arithmetic. During 2,237.50 ms decode, SiLU takes 7.45 ms caller wall time and
softmax takes 9.42 ms summed worker time. Softmax runs across workers, so its
sum is not elapsed time. These components are small relative to matrix work;
an approximate exponential was not implemented on this evidence.

### Q8 external floor on two model sizes (2026-09-19)

The validated `5a9518c` runtime was compared directly with public mx
`5542318e748c154b634211def405ae95da3dfaa9` on Qwen3-0.6B Q8_0 and the real
Qwen3-8B Q8_0 asset. Both arms receive the same pinned 215-token prompt and
32 forced continuation IDs used above, with six threads, ubatch 128 and F32
KV. The benchmark bypasses tokenization; the same token stream is reused
for both model sizes. Model loading and sampling are excluded. The reference
uses context 512, no GPU offload, no flash attention and no BLAS.
Three alternating pairs each run one warmup and one measured sequence;
no other agent builds/tests ran concurrently and no samples were removed.

| Q8_0 model / phase | llmx mean / median tok/s | mx mean / median | Mean gap vs mx |
|---|---:|---:|---:|
| Qwen3-0.6B prefill | 380.50 / 383.68 | 265.35 / 265.79 | +43.39% |
| Qwen3-0.6B decode | 42.73 / 42.86 | 46.81 / 47.06 | -8.71% |
| Qwen3-8B prefill | 25.94 / 26.21 | 20.07 / 20.03 | +29.27% |
| Qwen3-8B decode | 4.10 / 4.11 | 4.39 / 4.36 | -6.64% |

Each phase has disjoint llmx/mx sample ranges on each model. Prefill exceeds
the reference in these runs, while decode still misses the floor. This does
not establish parity for other models, quants or hardware. Historical 8B
stand-in measurements used different prompts/thread counts and are not
pooled with these runs. No throughput improvement is claimed from comparing
their absolute values.

The 0.6B model hash is the required HF Q8 fixture digest recorded above.
The 8B file is 8,709,518,112 bytes, SHA-256
`408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6`.
Source/fixture/benchmark hashes still match the validated `5a9518c` artifact.
Its Windows/Linux required HF fixture checks cover 0.6B; the 8B timing smoke
check does not add an independent 8B HF correctness baseline.

At the pinned reference revision, CPU Q8 type traits select activation
conversion through `quantize_row_q8_0` and an integer Q8-by-Q8 dot. llmx's
current fused dot consumes float activations. This source difference
motivates an experiment, not a claim that activation quantization will close
the gap or preserve quality. Any such candidate needs a measured numerical
cost bound in addition to performance validation.

Raw output, samples, hashes, flags and reproduction scripts are in
[`benchmarks/q8-external-floor-20260919.json`](benchmarks/q8-external-floor-20260919.json).
Scratch artifacts are under `%TEMP%/llmx-q8-floor`.

### Integer activation experiments: not adopted on the CPU (2026-09-19)

The Vulkan backend later adopted the 16-bit form for its decode row
kernel, on this section's numerical finding and its own measurements
(`VULKAN.md`, sub-step 8), and the 8-bit form for its integer-dot prefill
tile on devices whose profile prefers the integer dot, gated per type on
the device HF suite. The CPU prototype below was not adopted at that
checkpoint. The CPU backend later gained quantized-activation decode dots
and prompt dots for selected wide K-quant matrices; its current paths are
described in `docs/src/backends-cpu.md`.

Scratch AVX2 kernels consume the existing Q8_0 weights with quantized
activations, using either signed 8-bit or signed 16-bit activation values and
F32 block scales. Activation conversion happens once per matrix. Invalid or
too-small activation ranges use the existing float path. The 16-bit scratch
layout is internal to the CPU kernel and does not add a GGUF weight format.

Scalar activation packing erased the initial integer-dot benefit. Vectorized
packing produced a modest gain; unrolling the dot added no further benefit.
The 16-bit representation performed similarly to 8-bit activations while
retaining much closer excerpt numerics. Final diagnostic comparisons use the
same `5a9518c` control, pinned mx build, models and 215+32 tokens as above,
six threads, ubatch 128 and F32 KV. Each has three interleaved rounds with
per-process warmup; all samples are retained and no builds/tests compete.

| Q8_0 model / phase | Control mean tok/s | Q16 activation candidate | mx | Candidate vs mx |
|---|---:|---:|---:|---:|
| Qwen3-0.6B prefill | 417.79 | 412.84 | 275.50 | +49.85% |
| Qwen3-0.6B decode | 43.79 | 45.01 | 47.44 | -5.12% |
| Qwen3-8B prefill | 28.65 | 28.31 | 21.25 | +33.23% |
| Qwen3-8B decode | 4.29 | 4.47 | 4.52 | -1.21% |

Decode improves 2.79% / 4.06% against the respective controls, with disjoint
control/candidate ranges. Prefill control/candidate ranges overlap. Neither
decode comparison establishes the external floor; no candidate is adopted.
Absolute rates from other sessions are not pooled with these runs.

Independent scalar packing and signed-product controls match 5,504 activation
values and 2,352 outputs exactly for each precision. Cases include -128 weight
bytes, half subnormal scales, zero and extreme-sign blocks, one/four/six
threads, and nonfinite/tiny-input fallbacks. Test compilation exposes private
members in a copied header only; production APIs are unchanged. A separately
instrumented model run witnesses 197 / 253 packed calls on 0.6B / 8B, with no
fallback calls, for the one-token `hello` prompt.

Existing Windows HF tokenizer, ranking, continuous NLL and chunked NLL checks
pass for both activation precisions without changing tolerances. This is not
a full platform-suite certification. The continuous excerpt shows:

| Absolute NLL error versus HF | Measured | Existing bound |
|---|---:|---:|
| Current float activations | 0.001374 | 0.010 |
| Q8 activations, vectorized packing | 0.009316 | 0.010 |
| Q16 activations, vectorized packing | 0.001354 | 0.010 |

A path-controlled comparison uses identical weights, token IDs and scoring
for current llmx, a control that reconstructs Q16 activations and calls the
original float dot, and the Q16 integer kernel. Over four continuous/chunked
excerpt cases:

| Maximum absolute NLL shift | Measured |
|---|---:|
| Activation conversion with the original float dot | 0.00003266 |
| Integer kernel versus that control | 0.00005188 |
| Complete candidate versus current llmx | 0.00003155 |

These are whole-model effects: later activations can diverge, so this is not
an isolated per-layer rounding decomposition. They do not prove full-corpus
quality or losslessness.

The longer Q8 test feeds identical 1,943 prompt tokens and 32 forced HF
continuation tokens to every arm. Prompt IDs were independently checked
against the pinned HF tokenizer. All 33 full vectors (5,013,888 finite logits)
were compared, including the prefill output:

| Comparison | Maximum absolute logit error | RMS error | Top token agrees |
|---|---:|---:|---:|
| Current Q8 llmx vs original HF | 0.999404 | 0.110809 | 33/33 |
| Reconstructed-Q16 float control vs HF | 0.998318 | 0.110775 | 33/33 |
| Q16 integer candidate vs HF | 0.999252 | 0.110796 | 33/33 |
| Q16 candidate vs current Q8 llmx | 0.002213 | 0.000263 | 33/33 |

The candidate's maximum and RMS distance to HF are slightly smaller in this
case, but its added precision change is nonzero. No new global acceptance
bound is inferred from the result. Full-corpus, independent 8B HF,
maximum-context and cross-platform validation are still unproven.

All prototype patches, raw samples, numerical controls, activation witnesses,
vector hashes and reproduction sources are in
[`benchmarks/q8-integer-activation-20260919.json`](benchmarks/q8-integer-activation-20260919.json).
Scratch artifacts are under `%TEMP%/llmx-q8-integer`. Runtime remains the
validated `5a9518c` code; the next investigation targets projection dispatch
while preserving its float arithmetic.

## Grouped CPU projections checkpoint (2026-09-19)

The selected implementation groups independent Q/K/V and FFN gate/up decode
projections into one pool dispatch. Existing native F32/Q8_0/Q4_K row kernels
and per-matrix partitions are preserved; other types, batches and small jobs
use sequential matmul. The scratch both-phase experiment offered no advantage.
No integer activation quantization or TLS dispatcher is included.

Final matched Qwen3-0.6B comparison, Ryzen 7 5800X / MSVC AVX2, six threads,
ubatch 128, F32 KV, the same 215 HF prompt IDs and 32 forced continuation IDs.
Each process warms up; an outer warmup round is also discarded, followed by
eight interleaved rounds. Loading, tokenization and sampling are excluded.
All samples, including outliers, are retained.

| Model / phase, tok/s | Previous mean | Grouped mean | mx mean | Previous median | Grouped median | mx median |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 prefill | 418.59 | 419.06 | 267.76 | 419.13 | 422.01 | 266.69 |
| Q8_0 decode | 43.92 | 45.18 | 48.34 | 44.02 | 45.43 | 48.88 |
| F32 prefill | 397.41 | 394.25 | 390.07 | 399.12 | 396.92 | 390.94 |
| F32 decode | 14.47 | 14.64 | 14.86 | 14.59 | 14.70 | 14.89 |

The Q8 decode mean improves, but remains below mx; the F32 decode floor is
also unmet. F32 control/candidate ranges overlap. This checkpoint is unmerged.
The follow-up grouped 8B comparison is recorded below; its decode floor also
remains unmet.

| Validation | F32 | Q8_0 |
|---|---:|---:|
| Exact excerpt/window NLL cases vs previous runtime | 4/4 | 4/4 |
| Long-prompt full logits byte-identical vs previous | 5,013,888 | 5,013,888 |
| Maximum added logit difference | 0 | 0 |

Long checks use the previously pinned 1,943-token prompt and 32 continuation
steps. F32 greedy output matches HF; Q8 uses forced HF continuation for matched
inputs. F32 maximum error vs HF remains 0.00012636 under 0.001. These are scoped
checks, not full-corpus or maximum-context proof. Independent HF tests remain
mandatory; equality against llmx alone would not establish correctness.

Windows/Linux full suites pass with required real Q8/Q4 HF fixtures, and the
real F32 HF gate passes. UBSan synthetic suite and backend CTest pass; UBSan
intentionally skips real-model fixtures. Backend CTest checks 540 cases and
141,750 outputs on each platform, including mixed formats, uneven rows,
batches, single/empty groups, output boundaries and invalid types. A missing-row
mutant fails. Instrumented Q8 model execution observes 3,584 groups and 5,376
avoided dispatches across warmup plus measurement; its timings are not used.

Synthetic matmul median is 129.78 -> 129.51 GFLOPS with overlapping ranges;
step-based synthetic prefill/decode means improve 4998/4928 -> 6861/6921 tok/s.
The separate batched guard has overlapping ranges except its faster
six-thread single-token case (0.232 -> 0.173 ms). No test tolerance changed.

Evidence, raw samples, prototype patches, source/binary hashes, controls and
reproduction harnesses are in
[`benchmarks/grouped-projections-cpu-20260919.json`](benchmarks/grouped-projections-cpu-20260919.json).
Scratch artifacts: `%TEMP%/llmx-grouped-projections/validation`. Comparator source
is `tools/compare_cpu.cpp`; reference remains public mx commit `5542318e74`.
Run `ctest --test-dir build -C Release --output-on-failure` after a CMake build
for the new backend tests. CI runs them on each configured CPU job; hosted CI
for this unmerged checkpoint has not run.

## Grouped projections on Qwen3-8B (2026-09-19)

Same Q8_0 model and pinned 215+32 token IDs, six threads, ubatch 128 and F32 KV.
Three measured interleaved rounds after outer and per-process warmups; loading
is excluded. These are diagnostics, not proof of a sub-percent speedup.

| Qwen3-8B Q8_0, mean tok/s | Previous 5a9518c | Grouped b6a890f | mx |
|---|---:|---:|---:|
| Prefill | 29.12 | 29.25 | 21.20 |
| Decode | 4.31 | 4.33 | 4.49 |

Control/group ranges overlap; the external decode floor remains open. A
separate harness loads the same weight object once and runs the previous and
current implementations on identical histories, comparing every full vector.

| Equality check vs previous llmx | Result |
|---|---:|
| Prompt tokens | 215 |
| Forced continuation tokens | 32 |
| Full vectors compared | 33 |
| Finite logits byte-identical | 5,013,888 |
| Maximum added error | 0 |

This is same-weight equality, not an independent 8B HF reference or a
maximum-context test. The binary hash, output hash, raw timing samples and
reproduction sources are in
[`benchmarks/grouped-projections-8b-20260919.json`](benchmarks/grouped-projections-8b-20260919.json).
Scratch: `%TEMP%/llmx-grouped-projections/validation/eight-b-*`.

## Q8 scale/load scheduling (2026-09-19)

The selected native Q8 row kernel broadcasts the stored half scale directly
from memory and loads signed byte groups directly into widening instructions.
It preserves float activations and the existing per-lane FMA/reduction order.
Assembly and a real-model activation witness confirm the intended path. Feature
specialization is excluded: its decode median was similar and prefill lower.

Matched comparisons use the same models, reference commit, settings and token
histories documented above. These are final interleaved means after outer and
per-process warmups; loading, tokenization and sampling are excluded.

| Qwen3-0.6B mean tok/s | Before b6a890f | Candidate | mx |
|---|---:|---:|---:|
| Q8 prefill | 422.99 | 418.43 | 273.51 |
| Q8 decode | 45.30 | 46.54 | 48.35 |
| F32 prefill | 398.17 | 395.23 | 394.92 |
| F32 decode | 14.70 | 14.77 | 14.98 |

| Comparison scope | Result |
|---|---:|
| Measured rounds per arm/model | 8 |
| Q8 decode mean improvement vs before | 2.74% |
| Q8 decode mean gap vs mx | -3.73% |
| F32 decode mean gap vs mx | -1.39% |

Q8 prefill and F32 timing ranges overlap. No external decode parity is claimed.
All outliers are retained; do not pool absolute rates across separate sessions.

| Numerical check | Observed | Bound / requirement |
|---|---:|---:|
| Tiny F32 HF maximum logit error | 0.00000070 | 0.00002 |
| Long F32 HF maximum logit error | 0.00012636 | 0.001 |
| Long F32 HF greedy IDs | 32/32 | 32/32 |
| Long F32 values byte-identical to b6a890f | 5,013,888 | All compared values |
| Long Q8 values byte-identical to b6a890f | 5,013,888 | All compared values |
| Excerpt/window NLL cases identical, per format | 4/4 | 4/4 |
| 8B Q8 values byte-identical to b6a890f | 5,013,888 | All compared values |
| Finite half-scale/signed-weight exact cases | 253,952 | All cases |

The long smaller-model histories, NLL scopes and HF references are as above.
The larger-model equality case uses the pinned comparison history and compares
full vectors with explicit old/new backend objects sharing the same weights.
It is not an independent HF 8B reference or a full-corpus/max-context claim.
The scale regression rejects a wrong-half-offset mutant. Windows and Linux
full suites require the real Q8/Q4 HF fixtures; real F32 HF checks pass. Backend
CTest passes on both platforms. UBSan synthetic/backend tests pass, with real
fixtures intentionally skipped in that sanitizer configuration. Production
comparator and root CLI code hashes match the measured/validated binaries.

The larger-model diagnostic uses the same settings with fewer measured rounds:

| Qwen3-8B Q8 mean tok/s | Before b6a890f | Candidate | mx |
|---|---:|---:|---:|
| Prefill | 28.97 | 29.04 | 21.13 |
| Decode | 4.29 | 4.45 | 4.49 |

| Diagnostic scope | Value |
|---|---:|
| Measured rounds per arm | 3 |
| Decode mean improvement vs before | 3.65% |
| Decode mean gap vs mx | -0.94% |

Before/candidate decode ranges are disjoint, while candidate/mx ranges overlap.
This short diagnostic does not establish external parity.

The synthetic hot-path guard improves the Q8 matrix-vector kernel; the CLI
labels it "matmul" but it calls `matvec_q8_0`. Its "prefill" is repeated
`step()`, so the separate batched guard remains necessary.

| Synthetic guard, mean | Before | Candidate |
|---|---:|---:|
| Q8 matrix-vector GFLOPS | 128.52 | 158.98 |
| Repeated-step prefill tok/s | 6919.28 | 7165.46 |
| Decode tok/s | 7077.54 | 7528.79 |

The short batched guard initially showed disjoint slower ranges in the
threaded single-token case. A longer follow-up retains all samples and shows
substantial overlap, with paired differences in both directions. The higher
threaded candidate means remain recorded; this does not prove zero slowdown.

| Longer synthetic prefill, mean ms | Before | Candidate |
|---|---:|---:|
| 1 thread, 1 token | 0.16995 | 0.12580 |
| 1 thread, 2 tokens | 0.23972 | 0.23734 |
| 6 threads, 1 token | 0.15864 | 0.16167 |
| 6 threads, 2 tokens | 0.23358 | 0.23651 |

| Follow-up settings | Value |
|---|---:|
| Interleaved measured pairs | 8 |
| Discarded outer warmup pairs | 1 |
| Warmup iterations per case | 200 |
| Timed iterations per case | 2000 |
| Six-thread single-token mean latency change | +1.91% |
| Six-thread single-token paired change range | -5.18% to +7.86% |

Raw samples from both guards, model timings, exact-output hashes, HF logs,
platform results, prototype patches, assembly and reproduction scripts are in
[`benchmarks/q8-scale-load-cpu-20260919.json`](benchmarks/q8-scale-load-cpu-20260919.json).
Scratch: `%TEMP%/llmx-q8-scale-load/validation`. The checkpoint is unmerged;
external performance floors and hosted CI remain open.

## Q8 row instruction studies (2026-09-19)

Control is `475f312`, with native memory-scale broadcasts and direct signed
byte loads already selected. These scratch experiments retain per-row float
arithmetic and accumulator order. None is adopted.

Paired rows share each activation load while processing adjacent weight rows.
Assembly confirms that sharing and no inner-loop accumulator spills. Decode
regresses with disjoint ranges in the initial matched model diagnostic.

| Paired-row study, mean tok/s | Control | Paired | mx |
|---|---:|---:|---:|
| Qwen3-0.6B Q8 prefill | 416.65 | 403.09 | 271.13 |
| Qwen3-0.6B Q8 decode | 46.00 | 43.81 | 48.31 |

Direct pointer increments remove repeated block-address multiplication from
the native loop. They do not rescue paired-row decode. The longer single-row
comparison does not establish a decode gain; its prefill ranges overlap.

| Pointer study, mean tok/s | Control | Pointer | Paired + pointer | mx |
|---|---:|---:|---:|---:|
| Initial prefill | 413.38 | 421.58 | 420.93 | 272.19 |
| Initial decode | 45.91 | 46.10 | 44.41 | 47.79 |
| Longer prefill | 413.06 | 419.71 | Not retested | 273.86 |
| Longer decode | 46.22 | 45.86 | Not retested | 48.22 |

Explicit inlining removes all assembly calls to the native Q8 row helper but
increases code size and does not establish a model decode gain. Adding pointer
increments to that variant also fails to establish a gain.

| Inlining study, mean tok/s | Control | Inline | Inline + pointer | mx |
|---|---:|---:|---:|---:|
| Prefill | 418.15 | 416.33 | 418.29 | 271.44 |
| Decode | 46.56 | 46.04 | 46.38 | 48.46 |

| Comparator code / scoped checks | Control | Each applicable prototype |
|---|---:|---:|
| Q8 row-helper calls in assembly | 3 | 0 with explicit inlining |
| Comparator virtual code bytes | 316,008 | 320,392 with explicit inlining |
| Exact matrix cases per prototype | Reference | 504 passed |
| Exact matrix outputs per prototype | Reference | 14,328 matched |
| Finite scale/weight output checks per prototype | Expected products | 507,904 passed |
| Grouped backend cases, paired prototype | Double oracle / separate calls | 540 passed |

The direct paired-scale test checks both rows, all finite half scales and
signed extremes with one-hot activations. Matrix cases include zero/odd row
counts, varied block lengths, output sentinels and different thread counts.
Native AVX2/F16C, forced software-half SIMD and forced scalar paths are checked
on AVX2 hardware; this does not prove a non-AVX binary target. A passing printed
model sum is only diagnostic, not a model-level numerical gate. These rejected
prototypes were not promoted to cross-platform, full HF, long-context or
larger-model validation.

| Measurement setting | Value |
|---|---:|
| Short-study measured rounds per arm | 3 |
| Longer pointer-study measured rounds per arm | 8 |
| Discarded outer warmup rounds | 1 |
| Per-process warmup sequences | 1 |
| Threads | 6 |
| Ubatch | 128 |
| Prompt / forced decode tokens | 215 / 32 |

Model, token hashes and mx reference are unchanged from the preceding study.
All samples are retained; loading, tokenization and sampling are excluded.
Do not combine absolute rates across these separate sessions. Evidence is in
[`benchmarks/q8-row-instructions-20260919.json`](benchmarks/q8-row-instructions-20260919.json),
including patches, assembly extracts, source/binary hashes, raw samples and
reproduction scripts. Scratch: `%TEMP%/llmx-q8-paired`. Runtime remains `475f312`.

## Matched thread scaling and projection shapes (2026-09-19)

The shared comparator and runner now accept `--threads`; both arms use the
requested value for prefill and decode, report it per sequence, and the runner
rejects missing or mismatched values. The default is unchanged. Windows llmx
and mx wrappers build, as does the Linux llmx wrapper. Invalid argument checks,
thread-metadata rejection checks and a real-model runner smoke pass. Both
runtime sources are unchanged; llmx remains `475f312`, with the same pinned mx
revision and model/token hashes used above.

| Measurement setting | Value |
|---|---:|
| Default threads | 6 |
| Accepted thread range | 1-64 |
| Measured rounds per model/count/arm | 3 |
| Discarded outer warmups per setting | 1 |
| Per-process warmup sequences | 1 |
| Prompt / forced decode tokens | 215 / 32 |
| Ubatch | 128 |

Both models use F32 KV and the prior reference flags. Arm order alternates and
thread-setting order rotates. Default C++ argument handling is exercised in
outer warmups at the default count. All samples, including the slower F32
samples, are retained. These are scaling diagnostics, not a universal parity
claim or a reason to discard the established external floor.

| Qwen3-0.6B Q8_0, mean tok/s | llmx prefill | mx prefill | llmx decode | mx decode |
|---|---:|---:|---:|---:|
| Threads 1 | 105.54 | 83.95 | 25.82 | 29.87 |
| Threads 2 | 189.88 | 161.61 | 39.93 | 44.53 |
| Threads 4 | 311.32 | 249.15 | 47.47 | 47.92 |
| Threads 6 | 423.46 | 274.01 | 45.84 | 48.65 |
| Threads 8 | 428.27 | 328.42 | 46.50 | 48.04 |
| Threads 16 | 513.28 | 453.54 | 45.15 | 43.46 |

| Qwen3-0.6B F32, mean tok/s | llmx prefill | mx prefill | llmx decode | mx decode |
|---|---:|---:|---:|---:|
| Threads 1 | 102.51 | 106.38 | 12.28 | 12.22 |
| Threads 2 | 189.22 | 202.10 | 14.93 | 14.95 |
| Threads 4 | 301.86 | 321.55 | 14.61 | 15.33 |
| Threads 6 | 383.07 | 390.20 | 13.99 | 14.63 |
| Threads 8 | 371.79 | 430.43 | 14.10 | 14.15 |
| Threads 16 | 496.01 | 497.88 | 13.99 | 13.73 |

Decode saturates earlier than prefill, and the best observed count differs
between workloads. Selecting a favorable setting does not establish the floor
at other counts. Runtime defaults and scheduling have not changed.

Correctness was checked separately from timing using the same prompt and
forced continuation. Every full output vector matches the default-count
control byte for byte. Continuous-excerpt NLL is exactly unchanged from the
prior validated runtime and passes the independently generated HF fixture.

| Numerical check | F32 | Q8_0 |
|---|---:|---:|
| Thread settings checked | 6 | 6 |
| Counts checked | 1, 2, 4, 6, 8, 16 | 1, 2, 4, 6, 8, 16 |
| Full vectors per setting | 33 | 33 |
| Finite values per setting | 5,013,888 | 5,013,888 |
| Added error across counts | 0 | 0 |
| HF excerpt NLL absolute error | 0.000000078466 | 0.001378187469 |
| Existing HF NLL bound | 0.0001 | 0.010 |

These full-precision NLL errors differ slightly from older CLI-rounded
summaries. The HF check here is excerpt NLL; vector equality across thread
counts is a separate consistency check. Earlier independent long F32 HF
validation remains documented above. No full-corpus, maximum-context or new
independent larger-model correctness claim is made.

Instrumented projections and attention use the existing runtime backend,
with timing around each top-level operation. Nested fallback calls are not
double-counted. These timings include pool dispatch/wait within an operation;
total time also includes instrumentation and is excluded from benchmark data.

| Instrumented decode, mean ms, 6 threads | F32 | Q8_0 |
|---|---:|---:|
| Attention | 87.86 | 76.22 |
| Q/K/V projections | 408.31 | 115.93 |
| FFN gate/up | 600.66 | 169.35 |
| Attention output projection | 210.91 | 63.52 |
| FFN down | 308.13 | 89.06 |
| Vocabulary output | 534.59 | 138.06 |
| Total including instrumentation | 2172.73 | 673.69 |

The matrix probes cycle through each layer's actual weights with fixed
synthetic activations. Q/K/V and gate/up use grouped projections in llmx and
a shared CPU graph in mx. The reference reuses a ggml threadpool state object
and preallocated tensor outputs/workspace. The pinned Windows DLL uses OpenMP
workers and barriers; the custom ggml polling path is not active. Q8 activation
conversion is timed.
Loading and graph construction are excluded. These probes isolate kernel and
dispatch costs, not full-model quality or throughput.

| Matrix/group, mean ms, 6 threads | F32 llmx | F32 mx | Q8 llmx | Q8 mx |
|---|---:|---:|---:|---:|
| Q/K/V | 0.45645 | 0.45001 | 0.12258 | 0.10952 |
| Attention output | 0.22749 | 0.22488 | 0.05409 | 0.04372 |
| FFN gate/up | 0.67401 | 0.67320 | 0.18083 | 0.17291 |
| FFN down | 0.33850 | 0.34063 | 0.08395 | 0.07811 |
| Vocabulary output | 16.30322 | 16.98024 | 4.16707 | 3.99393 |

| Matrix-probe scope | Value |
|---|---:|
| Thread counts | 1, 4, 6, 16 |
| Interleaved process pairs per model/count | 3 |
| Warmup cycles per matrix case | 4 |
| Timed cycles per matrix case | 64 |
| Layer jobs per cycle | 28 |
| Vocabulary-output jobs per cycle | 1 |

At the recorded default count, F32 arm ranges overlap for every matrix case;
Q8 llmx is slower with disjoint ranges. This makes more F32 dot-instruction
changes a lower-priority hypothesis. Attention still has measurable cost in
both models. Source inspection shows token-major K/V storage makes successive
positions of a head strided across token records. A contiguous per-head cache
is the next bounded layout experiment; this is a hypothesis, not a measured
win. Capacity must grow with used context rather than allocating the model's
full maximum context up front. Preserve arithmetic order and validate growth,
reset, batched prefill, full vectors and independent HF outputs before adoption.

Raw samples, wrapper/DLL/model hashes, exact-vector hashes, HF checks,
projection profiles, matrix ranges and reproduction sources are in
[`benchmarks/cpu-thread-scaling-20260919.json`](benchmarks/cpu-thread-scaling-20260919.json).
Scratch: `%TEMP%/llmx-cpu-scaling`. The measurement checkpoint does not merge
or publish the unlanded runtime stack; external performance floors remain open.

## Initial head-major KV diagnostic (2026-09-19)

Scratch `%TEMP%/llmx-kv-head-major` compares control `342960a` (runtime
`475f312`), a concrete host-cache helper with contiguous history per head,
and the same public mx reference used above. No runtime code was adopted at
that initial checkpoint.
There is an outer warmup round and a warmup sequence in every process; three
measured rounds rotate arm order. Same pinned model, tokens, six threads,
ubatch 128, F32 KV and inference-only timing. All samples, including the slower
Q8 candidate decode sample, are retained.

| Mean tok/s | Current | Scratch KV candidate | mx |
|---|---:|---:|---:|
| Q8 prefill | 423.69 | 461.67 | 289.01 |
| Q8 decode | 47.08 | 48.51 | 50.24 |
| F32 prefill | 403.41 | 427.26 | 430.29 |
| F32 decode | 15.20 | 15.33 | 15.32 |

Q8 prefill arm ranges are disjoint; decode ranges overlap and the candidate
mean still trails mx. F32 ranges overlap for both phases. This short diagnostic
does not establish the external floors. Growth/reset/mixed-history outputs
match the control exactly across all 229,758 values, including multiple KV
heads and tail widths. Tiny independent HF fixtures pass at maximum logit
error 7e-7. Real-model HF, long-context and platform gates remain pending.
The investigation paused for the follow-up chat correctness fix, then resumed
with the validation and selection recorded below.

[`benchmarks/head-major-kv-initial-20260919.json`](benchmarks/head-major-kv-initial-20260919.json)
contains all samples, hashes, prototype sources, harnesses and initial checks.

## Head-major KV validation and selection (2026-09-19)

The selected layout centralizes CPU storage in `model/host_kv_cache.hpp` and
passes an explicit head stride to backend attention. It grows with used
context, preserving each layer/head prefix, and retains capacity across resets.
The logical sequence length remains in `Model`. No arithmetic order changes.
The source headers adopted into the repository are byte-identical to the
validated candidate; the final MSVC build also has the same `.text` hash.

The longer matched run uses the same pinned weights, token IDs, public mx
revision and CPU settings as the initial run: six threads, ubatch 128, F32 KV,
prompt 215 plus 32 forced continuation IDs. Nine measured rounds rotate the
three arms, with an outer warmup round and a warmup sequence in each process.
Loading, tokenization and sampling are excluded. No validation/build work
overlaps timing, and all outliers are retained. These sessions are not pooled
with the earlier short run.

| Mean tok/s | Control 475f312 | Head-major KV | mx | Change vs control | Gap vs mx |
|---|---:|---:|---:|---:|---:|
| Q8 prefill | 366.46 | 416.37 | 262.34 | +13.62% | +58.72% |
| Q8 decode | 42.36 | 44.41 | 45.51 | +4.82% | -2.42% |
| F32 prefill | 345.42 | 361.38 | 362.44 | +4.62% | -0.29% |
| F32 decode | 13.06 | 13.47 | 13.27 | +3.16% | +1.55% |

Control/candidate ranges overlap. Paired candidate wins are respectively
9/9, 7/9, 7/9 and 8/9. Q8 decode and F32 prefill still trail mx in the means;
selection is an incremental improvement, not closure of the external floor.
The previous table remains a separate diagnostic, not a substitute for these
longer-run results.

A separate eight-pair synthetic comparison uses `bench --size 2048 --iters 10
--threads 6 --p 64 --n 64`, with an outer warmup pair. Its legacy prefill
metric is repeated `step()`, not batched prefill. All ranges overlap, and
the lower candidate decode mean remains a limitation rather than evidence
of universal non-regression.

| Synthetic mean | Control | Head-major KV |
|---|---:|---:|
| Matmul GFLOPS | 116.34 | 117.22 |
| Step-prefill tok/s | 5994.64 | 6005.85 |
| Decode tok/s | 6314.19 | 6132.35 |

| Correctness / integration | Result | Scope |
|---|---:|---|
| F32 long logits byte-identical to control | 5,013,888 | Prompt 1943 + 32 decode steps |
| Q8 long logits byte-identical to control | 5,013,888 | Same prompt + forced HF continuation |
| NLL cases identical, per format | 4 / 4 | Continuous and disjoint windows |
| F32 maximum error vs independent HF | 0.00012636185 | Bound 0.001 |
| F32 greedy IDs matching HF | 32 / 32 | Long prompt |
| Mixed-history values identical, per platform | 229,758 | Windows / Linux, distinct KV heads |
| Direct storage relocation mutant | Rejected | Wrong head copied on growth |

Windows/Linux full suites pass with required real-model HF fixtures. Linux
UBSan native/synthetic suites pass, and the separate Linux mixed-history
harness uses nonrecovering UBSan. The final CTest integration includes the
direct `kv-cache` oracle alongside backend and chat-template tests. All pass;
the Windows oracle also passes. The long gate is not a full-corpus or
maximum-context claim. Growth keeps old and replacement allocations alive
together until successful completion, so future memory budgets must account
for that temporary peak.

All samples, ranges, hashes, compiler commands, platform logs, exact-vector
hashes and reproduction harnesses are in
[`benchmarks/head-major-kv-cpu-20260919.json`](benchmarks/head-major-kv-cpu-20260919.json).
Scratch lives at `%TEMP%/llmx-kv-head-major`, including `validation/` and
`bench-nine/`. The validated runtime stack remains unmerged until its external
performance requirements are met.

## Follow-up chat fixtures (2026-09-19)

`tests/data/baseline_chat.json` uses the same deterministic untied tiny weights as the F32 gate.
`tools/gen_chat_baseline.py` generates greedy replies with HF Qwen3ForCausalLM in float32/eager mode, recomputing the complete transcript at each turn.
Since 2026-09-26 transformers' own chat template renderer (`render_jinja_template`, which `apply_chat_template` calls) renders each transcript, and each reply joins the history whole, as `chat` keeps it under these templates, none of which reads `reasoning_content`.
Byte tokens map directly to IDs, including generated bytes outside ASCII.

`tests/chat.py` checks follow-up replies with appendable, rewritten, shortened
and identical prompts, templates without generation suffixes, stop strings,
EOS and token-limit endings. A separate malformed-empty-prompt case checks
the error path. Reintroducing token-count-only cache reuse changes a reply in
the `rewrite-longer` fixture and is rejected. The original binary also crashes
on the template without a generation suffix.

`tests/data/baseline_chat_template.json` holds 20 real templates, each pinned by its SHA-256 with where it comes from, and every case rendered by transformers' renderer.
Each origin names a public repository, its revision and the file holding the template; the GGUF files found on the two machines that carry no such record are left out.
They are seven Qwen3 templates (the official repositories', the official GGUF repositories', unsloth's and lmstudio-community's, Qwen3-4B-Instruct-2507, Qwen3-30B-A3B-Instruct-2507 and Qwen3-Coder-30B-A3B-Instruct), the Qwen2.5 one, and the eight distinct Qwen 3.5, 3.6 and 3.8 templates: the official ones of Qwen3.5-0.8B and 2B, of Qwen3.5-4B and larger, of Qwen3.6 and of Qwen3.8, and four GGUF editions that add a developer role, merged system messages or tool fixes, or invert the thinking default; then Inkling-2-Mini's, Qwen4's, Mistral 5 Nano's, as `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` at revision `5b23cecc099385045e5a93341377e3996b42a536` carries it in its MXFP4 file, and DeepSeek-V4.1-Flash-1214's, the `chat_template.jinja` of `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `8108c1f477ea07125394e8be834696f6f9b13cfe` (17077 bytes, SHA-256 `fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910`), which a 1214 GGUF file carries.
`tests/data/deepseek41-1214` holds that file and the release's `encoding/tests/test_input_1.json` to `test_input_5.json` with `test_output_1.txt` to `test_output_5.txt` as downloaded, the cases DeepSeek's `encoding/test_encoding.py` holds `encoding/encoding.py` to, which the release's card calls the authoritative prompt format; under transformers 5.17.0 the template renders each case as encoding.py writes it, given the generation prompt and its calls' arguments as objects, since the template refuses arguments given as JSON text.
Each template takes the same 42 conversations, among them: the twelve the Qwen3 fixture held before, replies with their reasoning inline and split, tool turns, tools with text beyond ASCII and nested objects, tool calls with their arguments as a dict and as a string, content given as parts, conversations the Qwen 3.5 templates raise on, text that JSON or whitespace handling could change, and the reasoning efforts low, max, xhigh and off; 84 of the 840 cases are failures the reference raises, which llmx must raise too.
Each also records the tool-call format it writes (`tool_format`, `json`, `xml`, `segment`, `dsml`, `bracket` or `none`), read from Jinja's own parse of its text and string constants, and takes seven conversations as an OpenAI client sends them after tool calls (`server_cases`): calls with their arguments as JSON text and as an object, content null beside them, tool results naming their call, a loop of two rounds of calls, numbers written whole, as fractions and with exponents, and arguments that are not an object; the generator renders them as the server hands them on, a text holding a JSON object read as that object, and 9 of the 140 cases are failures the reference raises.
Each also records whether `chat::ChatFormat` keeps an assistant turn split under it, read from Jinja's own parse of the template, how transformers' renders say a turn should be kept where they decide it, and the renders of a two-turn conversation with seven replies kept that way: split under the two Qwen 3.8 templates, Inkling-2-Mini's, Qwen4's, Mistral 5 Nano's and DeepSeek-V4.1-Flash-1214's, whole under the others.
Beside them are 43 small feature templates over three conversations each, 33 templates llmx refuses (16 of which Jinja itself does not compile), and 11 texts split as the Qwen templates split an assistant turn.
CTest's `chat-template` test checks each case byte for byte.
In its first form, on the Qwen3 template alone, it caught both double-consumed block terminators and the first-keyword-argument parsing bug affecting Qwen's namespace state and old reasoning removal.

Regeneration uses the second isolated venv the qwen35 references share (the qwen35 tokenizer reference, above), which keeps the 4.55.2 goldens reproducible, with MarkupSafe 3.0.3 beside its packages; `tools/gen_chat_baseline.py` lists them and holds transformers and Jinja2 to their versions.
The committed fixtures were written with Python 3.12.13 on Linux, and a Python 3.12.1 venv of the same packages on Windows writes the same bytes; the DeepSeek-V4.1-Flash-1214 template and the `dict` features were added on 2026-12-14 in such a Windows venv (transformers 5.17.0, Jinja2 3.1.6), every earlier entry of the fixture unchanged.
`python tools/gen_chat_baseline.py` regenerates both fixtures from the committed templates, which it first holds to their pins, and `--add` pins another template.
Running tests requires neither torch, transformers nor Jinja2.
These chat fixtures prove transcript/reply behavior; the existing full-logit and NLL gates remain the numerical runtime tests.

Regenerated with transformers' renderer on 2026-09-26, the old goldens held: all 25 turns of the nine `baseline_chat.json` cases kept their prompt and reply IDs, only the source line and the transformers version changing, and the twelve Qwen3-0.6B cases rendered the Jinja2 goldens byte for byte.
The renderer before this change got every Qwen 3.5 and later template wrong without an error, and renders 144 of the fixture's 652 template and feature cases as the reference does.

`--extract` lists the distinct templates of every GGUF file under a directory with the standard library alone, and `--scan` renders them for `llmx-chat-template-test` to check.
On 2026-09-26 the Linux MI50 machine's model directories held 205 GGUF files, counted through their links, with 21 distinct templates: DeepSeek V4 and V4.1, Gemma 4, gpt-oss, MiMo, MiniMax, Qwen2.5, Qwen3, Qwen 3.5, 3.6 and 3.8, and the Qwen 3.8 drafters.
The workstation held 7848 GGUF files, in its HF cache, llmx's own cache, LM Studio's models and every project and temporary directory, most of them the vocabulary files of test trees, with 16 distinct templates, 9 of them not on the MI50 machine: Qwen2, Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B-Instruct, unsloth's Qwen 3.5, an early Qwen3 one, and the Command R, Gemma 4, Phi-3 and Qwen2 templates of test vocabularies.
None of the 30 was refused, and all 1377 cases of the scan, 1020 over the 30 templates with 94 failures the templates raise, their 240 two-turn renders, the 108 feature cases and the 9 limit checks, rendered byte for byte on Linux and on Windows, gpt-oss's `strftime_now` date read in the time zone the reference rendered in.
Under the rule read from Jinja's parse, `chat` keeps a turn split under the DeepSeek V4 and V4.1, Gemma 4 and Qwen 3.8 templates and whole under the rest; transformers' renders decide it for the Qwen templates that know reasoning, MiniMax and MiMo, and agree with the rule on each, while the others show no reasoning passed apart in a probe conversation, so their renders leave it open.

Windows and Linux full suites pass with required real Q8/Q4 HF fixtures;
Linux UBSan native and synthetic suites pass (real-model fixtures intentionally
skipped for the sanitizer run). The standalone renderer test passes on MSVC
and GCC. The initial GCC compile failure exposed a missing `<cmath>` include
in the renderer header; it was fixed before the passing run. Numerical kernels
and model forward paths are unchanged. Validation logs, fixture/source hashes,
commands and the rejected reuse mutant are in
[`benchmarks/chat-followup-validation-20260919.json`](benchmarks/chat-followup-validation-20260919.json).

## Wiki text location

The wikitext corpus used for corpus-level perplexity is committed to the test
data directory:

```
tests\data\wiki.test.raw
```

This is the wikitext-2-raw test split (~1.28 MB). It is a plain
text dump - the `@-@` split tokens are present, matching the wikitext corpus
format expected by the path-controlled perplexity gate in `docs/ROADMAP.md`.

Wikitext-2 (Merity, Xiong, Bradbury and Socher, "Pointer Sentinel Mixture Models", 2016) is drawn from Wikipedia and licensed CC BY-SA 3.0; the file and the slice of it in `tests/data/drafting/hard.txt` keep that license and this attribution.

`llmx.exe perplexity <model.gguf> --file tests/data/wiki.test.raw --ctx-size 512`
reads UTF-8 text and scores disjoint 512-token windows. Add `--chunks 4` to
evaluate only the first four windows. See `docs/CLI.md` for target selection;
line endings are preserved, so use identical bytes and scoring policies for
both arms of a comparison.

## CPU worker exception checkpoint (2026-09-19)

Branch `fix/cpu-worker-errors`, control `3a82284`. Evidence:
[`worker-errors-cpu-20260919.json`](benchmarks/worker-errors-cpu-20260919.json).
The archive includes exact commands, source hashes/patch, fault tests, numerical
harnesses, full logs and every timing sample. Scratch: `%TEMP%/llmx-worker-errors`.

Dispatch waits for all participants before propagating caller/worker exceptions;
partial startup joins already-created threads. Failed outputs are not rolled
back. Windows/Linux full suites with required real-model HF fixtures pass;
Windows/Linux native checks and Linux UBSan native tests pass. Allocation fault
sweeps cover construction/reconfiguration; OS thread exhaustion is not separately
forced. The original pool terminates in both initial task and final startup
regressions. Final test allocator suppresses a GCC inlining false positive;
the final Windows/Linux/UBSan fault tests were rebuilt and rerun afterwards.

| Correctness | Observed | Requirement |
|---|---:|---:|
| Long F32 max absolute logit error vs HF | 0.0001263618469 | <= 0.001 |
| Long F32 greedy continuation IDs | 32/32 | 32/32 |
| F32 full values identical to control | 5,013,888 | Exact |
| Q8 full values identical to control | 5,013,888 | Exact |
| F32 continuous/window NLL cases | 4/4 exact | Exact |
| Q8 continuous/window NLL cases | 4/4 exact | Exact |

Matched Ryzen 7 5800X Windows CPU run: same pinned Qwen3-0.6B F32/Q8 models,
215 prompt tokens + 32 forced tokens, six threads, ubatch 128, F32 KV,
mx commit `5542318e748c154b634211def405ae95da3dfaa9`. Nine measured rounds,
rotating arm order, one excluded outer warmup and each process's warmup sequence.
Model loading/tokenization are excluded. No build/test work overlaps timing.

| Mean tok/s | Control | Candidate | mx | Candidate vs control |
|---|---:|---:|---:|---:|
| Q8 prefill | 408.39 | 386.18 | 263.80 | -5.44% |
| Q8 decode | 43.88 | 43.94 | 45.81 | +0.14% |
| F32 prefill | 362.85 | 377.11 | 370.26 | +3.93% |
| F32 decode | 13.91 | 14.06 | 13.69 | +1.10% |

All candidate/control ranges overlap, but Q8 prefill loses eight of nine paired
rounds: a performance concern investigated in the post-reboot studies below.
Q8 decode remains 4.09% below mx. F32 means lead in this session; this is
not an equivalence test or proof of all-workload parity. The feature branch is
kept as a branch, but no main merge or GitHub publication has occurred; root
`llmx.exe` stays on the previous KV build.

Separate eight-pair synthetic `bench --size 2048 --iters 10 --threads 6 --p 64
--n 64`, alternating order with outer warmup excluded:

| Mean synthetic metric | Control | Candidate |
|---|---:|---:|
| Matmul GFLOPS | 90.12 | 91.45 |
| Step-prefill tok/s | 5,165.91 | 4,999.78 |
| Decode tok/s | 5,283.41 | 5,142.40 |

Synthetic ranges overlap and all outliers are retained. The legacy prefill
metric repeatedly calls step; it is not batched real-model prefill.

## Worker caller invocation study after reboot (2026-09-19)

Evidence: [`worker-invocation-cpu-20260919.json`](benchmarks/worker-invocation-cpu-20260919.json).
Production source remains `c072af2`; the scratch-only `fn(0)` to `job(0)` change
is not adopted. Post-reboot unchanged-binary controls and an exploratory run
precede the full gate; their separate sessions are archived, not pooled.

The stored-call candidate passes real F32 long HF logits (max absolute error
0.0001263618469 <= 0.001), exact F32/Q8 long vectors and four NLL cases each,
Windows/Linux full suites with real HF fixtures required, and Linux UBSan native
checks. MSVC allocation/task fault and grouped-kernel tests pass. NLL controls
reuse the archived c072af2 results with identical pinned weights and token IDs;
candidate NLL is freshly computed. Long coverage remains 1943 prompt tokens
plus 32 continuation steps, not full corpus or maximum context.

| Mean tok/s, nine rounds | 3a82284 | c072af2 | Stored-call candidate | mx |
|---|---:|---:|---:|---:|
| Q8 prefill | 422.70 | 406.76 | 404.32 | 262.84 |
| Q8 decode | 44.69 | 44.93 | 44.53 | 46.32 |
| F32 prefill | 354.95 | 346.77 | 343.63 | 369.07 |
| F32 decode | 13.44 | 13.43 | 13.30 | 13.33 |

Same Ryzen 7 5800X, pinned 0.6B models, six threads, ubatch 128, F32 KV,
215 prompt plus 32 forced tokens, mx 5542318e748c154b634211def405ae95da3dfaa9.
Four rotating arms, one outer warmup and each process's warmup; all samples
retained, and no build/test overlap. Candidate/control ranges overlap, but
candidate Q8 prefill loses all pairs against 3a82284. No mean beats c072af2.
The early five-round apparent win did not hold in the longer comparison.

| Separate synthetic mean, nine rounds | 3a82284 | c072af2 | Stored call |
|---|---:|---:|---:|
| Matmul GFLOPS | 118.89 | 112.27 | 105.32 |
| Step-prefill tok/s | 6270.34 | 6171.41 | 6097.43 |
| Decode tok/s | 6441.56 | 6007.77 | 6313.81 |

Synthetic ranges overlap and outliers remain in the archive. Prefill here is
repeated step rather than batched model prefill. The follow-up below moved
exception_ptr construction/destruction off successful dispatches: the installed
MSVC 14.50.35717 `include/exception` confirms calls to __ExceptionPtrCreate and
__ExceptionPtrDestroy even for empty exception_ptr objects. That source fact
identifies removable work; it does not by itself quantify performance impact.

## Worker dispatch follow-up studies (2026-09-19)

Two scratch variants remain unadopted. Evidence includes source patches,
initial MSVC allocation/task-fault and grouped-kernel checks, build commands,
hashes and all samples:
[Failure-only bookkeeping](benchmarks/worker-cold-errors-cpu-20260919.json),
[shared dispatch](benchmarks/worker-shared-dispatch-cpu-20260919.json).
Neither proceeded to full HF/platform gates. Production stays at c072af2.

Each study has five measured rotating four-arm rounds plus excluded outer and
per-process warmup, matched Qwen3-0.6B Q8, 215 prompt and 32 forced tokens,
six threads, ubatch 128, F32 KV on Ryzen 7 5800X. The reference is mx
5542318e748c154b634211def405ae95da3dfaa9. No builds/tests overlap timing.
Keep the separate sessions separate; all outliers remain in the artifacts.

| Study / mean tok/s | Before errors (3a82284) | Existing fix (c072af2) | Variant | mx |
|---|---:|---:|---:|---:|
| Failure-only / Q8 prefill | 391.48 | 377.07 | 381.29 | 259.18 |
| Failure-only / Q8 decode | 41.35 | 42.66 | 41.51 | 43.59 |
| Shared dispatch / Q8 prefill | 378.79 | 349.13 | 375.20 | 260.25 |
| Shared dispatch / Q8 decode | 41.03 | 41.42 | 41.18 | 41.41 |

Failure-only bookkeeping loses every decode pair to c072af2. Shared dispatch
improves exploratory prefill but shows no decode gain. Five rounds with
variable timings do not establish sustained external parity or identify a
compiler cause. Retain the simpler existing implementation, consistent with
the user's request to avoid overcomplication. Further runtime changes require
profiling evidence; no additional dispatch variants are planned. Merge and
GitHub publication remain authorized once the project requirements pass.

## CLI thread controls checkpoint (2026-09-19)

Evidence: [cli-threads-20260919.json](benchmarks/cli-threads-20260919.json).
Source base is 05fce2c (runtime c072af2). Generate/chat now restore the resolved
CPU decode count after prefill, including auto selection and follow-up turns;
bench zero/omitted threads preserves backend auto selection. Verbose output
reports actual phase counts. Kernel arithmetic and the worker pool are unchanged.

| Validation | Windows MSVC | Linux GCC |
|---|---:|---:|
| Generation/chat thread configurations | 32 pass | 32 pass |
| Benchmark thread settings | 4 pass | 4 pass |
| HF-golden replies in thread checks | 64 match | 64 match |
| Tiny HF maximum logit error (bound 0.00002) | 0.00000070 | 0.00000070 |
| Required real Q8/Q4 HF checks | Pass | Pass |
| Native CTest | Unchanged; prior checkpoint evidence | 4/4 pass |

Three MSVC mutants reintroduce missing auto-decode restoration, ignored chat
batch count and serial bench auto; all fail the new actual-count assertions.
Windows full suite passes. Linux's first suite fails only the synthetic prefill
floor: 777.7 tok/s against 1000 with auto threads. The previous benchmark default
silently used one worker. `tests/perf.py` now explicitly uses one worker to
preserve its established workload and unchanged floors; targeted reruns pass
on both platforms (7851/8241 prefill tok/s respectively). Other Linux suite
components passed before this test-command correction and were not repeated.
No new sanitizer run or hosted CI run is claimed for this CLI-only checkpoint.

Separate five-round alternating synthetic pairs use explicit counts, size 2048,
10 iterations, 64 step-prefill/64 decode tokens and one excluded warmup pair.
All samples remain; no builds/tests overlap timing. These are not batched real
model measurements and do not establish external performance parity.

| Mean metric | Before, 1 thread | After, 1 thread | Before, 6 threads | After, 6 threads |
|---|---:|---:|---:|---:|
| Matmul GFLOPS | 41.51 | 38.82 | 108.99 | 112.75 |
| Step-prefill tok/s | 7863.96 | 7819.64 | 6094.68 | 6460.92 |
| Decode tok/s | 7461.92 | 7378.54 | 5942.72 | 6559.86 |

All respective ranges overlap; no speedup or universal non-regression is claimed.
The rebuilt matched-model comparator has identical .text SHA-256 to c072af2:
`5ed1addb00f9038153f958f38340a6d9b0acde23ca0f5a3c26fce1dcb6eb19d7`.
Thus the prior external comparisons remain the evidence for that unchanged
benchmark path; the CLI fix does not close the existing external floor.

## Build identification and documentation checkpoint (2026-09-19)

Evidence: [build-version-20260919.json](benchmarks/build-version-20260919.json).
Base is 62223a4. Builds now report release plus Git revision, with tracked-dirty
state and an unknown fallback. Build identifiers are refreshed by CMake's
build dependency and by the plain Windows build; the runtime has no Git call.
Integration fixtures use isolated repositories, including directories with
spaces. Their test commit IDs are fixture provenance, not llmx release commits.

| Integration case | Windows build.bat | Windows CMake | Linux CMake |
|---|---|---|---|
| Clean checkout, including ignored untracked files | Pass | Pass | Pass |
| Tracked change produces dirty marker | Pass | Pass | Pass |
| Commit refresh without reconfiguration | Pass | Pass | Pass |
| Archive nested inside another repo stays unknown | Pass | Pass | Not repeated |
| No-op rebuild avoids recompilation | Always compiles | Pass | Not repeated |

The separate CMake metadata script also passes with Git discovery disabled.
The actual project build reports `62223a4d81ce.dirty` before this checkpoint's
commit. A first Windows trial exposed for/f splitting an unquoted --short=12;
quoting the argument fixed it, and the complete isolated matrix then passed.
The failed trial is retained in the evidence rather than omitted.

Windows full required-HF suite passes all nine components, including the new
--version/banner check, thread controls, chat and real Q8/Q4 fixtures. Linux
build and the version check pass; unchanged inference checks retain the prior
CLI checkpoint's evidence. No new arithmetic or throughput claim is made.

README was reviewed against the roadmap and now separates current CPU support
from planned GPU/device/cluster/server/HF work. All 25 Markdown files were
reviewed, links checked, and source/comments/docs normalized to ASCII. Unicode
fixture data remains intact. Existing commit history was not rewritten; new
commit messages follow the ASCII rule. Live token delivery and reusable loading
progress are recorded as the next requested feature, not claimed implemented.

## Live generation and reusable loading progress (2026-09-19)

`benchmarks/live-generation-20260919.json` records callback/CLI changes over
8226e17, Windows/Linux full required-HF suites, final native 7/7 checks on both
platforms, and four deliberately broken variants rejected by the new tests.
The late-seek completion fix was followed by final native tests and Linux
HF-backed chat/version checks; it changes notification ordering, not tensor
bytes or inference arithmetic. Broad model validation remains scoped as above.

| Qwen3-0.6B Q8_0, 64 greedy tokens, 6 workers, stdout pipe | Before | Streaming |
|---|---:|---:|
| First visible text, median seconds from process start | 2.663 | 0.662 |
| Total elapsed, median seconds | 2.738 | 2.741 |
| CLI generation, median tok/s | 31.48 | 31.77 |

Three alternating measured pairs follow one excluded warmup pair. Both arms use
--think; every response byte is identical. The first-text measurement includes
loading/prefill and the parent's pipe-read scheduling. This demonstrates live
output, not an inference-kernel speedup or external performance-floor pass.
Legacy reasoning filters remain buffered to preserve retroactive filtering.

## CPU worker operation profile (2026-09-19)

`benchmarks/cpu-worker-profile-20260919.json` compares pre-error 3a82284 with
retained runtime 9cfe43f through the same instrumented backend wrapper. Pinned
Qwen3-0.6B Q8_0/F32, 215 HF prompt IDs plus 32 forced IDs, ubatch128 and one/six
workers are checked in three alternating process pairs. Each process uses one
uninstrumented warmup and two instrumented sequences. No competing build/test
or user inference ran during admitted samples.

| Mean instrumented milliseconds | Before, 1 worker | Current, 1 worker | Before, 6 workers | Current, 6 workers |
|---|---:|---:|---:|---:|
| Q8 prefill | 2009.89 | 2017.30 | 562.43 | 573.38 |
| Q8 decode, 32 steps | 1261.32 | 1271.89 | 764.09 | 762.44 |
| F32 prefill | 2105.09 | 2059.57 | 617.72 | 626.08 |
| F32 decode, 32 steps | 2941.53 | 2881.95 | 2443.77 | 2431.62 |

Most of the mean prefill difference lies inside Q/K/V and gate/up projections,
which include their worker scheduling and completion waits. For Q8, medians
reverse the six-worker mean ordering (569.89 vs565.93 ms). These diagnostics do
not prove a stable regression magnitude or a runtime speedup. Per-operation
means, phase medians, process ranges and every sample are in the artifact.

The instrument's initial total-time assertion caught double-counting of
attention and its nested parallel_for. The rejected sample/source is retained;
the corrected probe excludes nested operations. Final-vector FNV64 hashes
match the uninstrumented warmup, across source arms and thread counts. This
is a harness consistency witness, not an independent HF gate. The next probe
separates worker-entry delays, callback spans and completion waits.

The pinned reference DLL uses OpenMP: Release defines GGML_USE_OPENMP and the
DLL imports VCOMP140.DLL, _vcomp_fork, _vcomp_barrier and OpenMP thread functions.
Its SHA256 ac7f8ef50edc9d4d729930b669c81ddefdb56dff7e2c0121d559a02a830035d2
matches the original cpu-thread-scaling artifact. The original samples and
harness code remain intact with a dated interpretation correction appended.

Root llmx.exe is now the validated streaming build 9cfe43f after the user's
first-text delay report. The old executable is backed up in
%TEMP%/llmx-live-generation/root-before-streaming.exe; the root replacement's
hash and version verification are recorded in the profile artifact. No main
merge or GitHub publication occurred.

## CPU worker participant spans (2026-09-19)

The follow-up scratch probe independently instruments the worker pools from
3a82284 and 9cfe43f. It records publication, entry/exit for the caller and five
background workers, and an internal return boundary. Pinned Qwen3-0.6B Q8_0/F32,
the same 215 prompt plus 32 forced HF IDs, six participants, ubatch 128 and F32
KV are used throughout. Three alternating pairs interleave plain/instrumented
builds for each source arm: 24 processes, each with one warmup and one measured
sequence. No loading, tokenization, sampling or output writing is timed.

| Mean phase ms | Before plain | Retained plain | Before instrumented | Retained instrumented |
|---|---:|---:|---:|---:|
| Q8 prefill | 632.945 | 567.707 | 591.131 | 574.741 |
| Q8 decode | 803.943 | 762.698 | 779.716 | 783.178 |
| F32 prefill | 638.665 | 627.730 | 645.636 | 635.732 |
| F32 decode | 2463.925 | 2479.028 | 2458.478 | 2562.645 |

Instrumentation changes the comparison materially. Q8 decode reverses arm
ordering; F32 decode differs by +0.61% in plain builds and +4.24% instrumented.
Observed plain/instrumented differences include noise, ordering and code/cache
layout effects; they cannot be subtracted as a calibrated clock overhead.
No mx run or external-floor claim belongs to this probe.

For each dispatch, the exact decomposition selects the participant whose
callback exits last. Its entry delay, callback span and remaining completion
interval add to publication-to-return without overlapping. Mean phase sums, ms:

| Phase / arm | Last finisher entry | Last finisher callback | Final completion |
|---|---:|---:|---:|
| Q8 prefill / before | 6.002 | 572.383 | 2.836 |
| Q8 prefill / retained | 5.985 | 555.590 | 2.940 |
| Q8 decode / before | 46.909 | 689.583 | 19.104 |
| Q8 decode / retained | 47.775 | 689.672 | 19.879 |
| F32 prefill / before | 8.809 | 623.372 | 3.315 |
| F32 prefill / retained | 6.209 | 615.108 | 3.374 |
| F32 decode / before | 61.491 | 2346.495 | 21.489 |
| F32 decode / retained | 116.025 | 2385.459 | 27.653 |

Publication is sampled inside the existing mutex before unlock/notify. Entry
therefore includes wakeup and locking; callback elapsed time includes stalls.
Exit precedes worker completion bookkeeping. The return scope guard runs after
existing caller cleanup, before the function epilogue. Last-background-worker
exit to return can include remaining caller computation; the archive reports
that interval separately from last-participant completion. Summing callbacks
across participants would double-count concurrent work. Preallocated records
and distinct padded participant fields use the existing synchronous completion
ordering; no additional worker barrier or logging is introduced.

All 24 processes pass. Each model's 151,936 finite final logits are byte-identical
across all 12 processes, with matching warmup hashes. Every instrumented trace
has 673 prefill and 4512 decode dispatches, ordered timestamps, no overflow and
sequential dispatch totals fitting its phase time. A focused instrumented-current
check preserves caller error priority, completion and reuse after task failures.
These are instrumentation controls; independent HF, maximum-context and corpus
gates were not rerun. No competing agent build/test/timing ran, and every
before/after user llmx.exe check was empty; OS background work is not excluded.

The original probe did not label operations. The offline analysis below now
resolves whole decode-operation labels; members inside groups remain unresolved.
Retain the current implementation; this evidence
does not justify another rejected dispatch variant or establish a stable worker
regression. Complete process distributions, per-participant timing summaries,
decompositions, source patches, scripts, build logs, tokens, artifact hashes and
limitations are in
[`benchmarks/cpu-worker-spans-20260919.json`](benchmarks/cpu-worker-spans-20260919.json).
Full dispatch arrays and final vectors remain under `%TEMP%/llmx-worker-spans`
with hashes in the archive. Model digests reuse the pinned asset records; no
large model was rehashed. No production source or executable changed.

## Ordered prefill accumulator reductions (2026-09-20)

The four-row/three-column float prefill kernel now reduces its accumulators
explicitly in the original lane order. Both versions keep the FMA loop in
registers. MSVC control assembly stores all 12 accumulators afterward and
builds a pointer table; the candidate leaves one post-loop spill/reload.
The tradeoff is a larger function: 1,119 -> 2,931 bytes. This changes neither
the per-lane FMA sequence nor the scalar tails. Decode kernels are unchanged.

Fixed nine-round comparisons use control `ea1e727`, candidate from
`feat/prefill-ordered-reduction`, and the pinned mx reference above. Each
process warms up; an additional outer warmup round is discarded. Both models
use the same 215 prompt plus 32 forced HF token IDs, six threads, ubatch 128
and F32 KV. Local timing runs had no overlapping builds/tests/user inference.
All llmx warmup/final full-vector hashes agree across arms and rounds.

| Initial session, mean tok/s | Control | Candidate | mx | Change vs control |
|---|---:|---:|---:|---:|
| Q8 prefill | 394.772 | 412.872 | 260.000 | +4.59% |
| Q8 decode | 44.054 | 43.256 | 43.612 | -1.81% |
| F32 prefill | 357.852 | 382.921 | 364.721 | +7.01% |
| F32 decode | 13.747 | 13.735 | 13.524 | -0.09% |

Prefill wins 8/9 Q8 and 9/9 F32 pairs. The Q8 decode dip prompted a separate
fixed nine-round Q8 follow-up with identical binaries and workload:

| Follow-up session, mean tok/s | Control | Candidate | mx | Change vs control |
|---|---:|---:|---:|---:|
| Q8 prefill | 368.050 | 391.063 | 261.877 | +6.25% |
| Q8 decode | 41.840 | 42.137 | 40.513 | +0.71% |

Prefill wins 9/9 follow-up pairs; decode wins 6/9. The initial decode decrease
does not repeat, so these samples do not establish a stable decode regression.
Both sessions remain separate. The first still misses the Q8 decode mx floor;
these results do not clear the broader external gate or historical 8B gap.
The consistent prefill improvement supports retaining this feature checkpoint.

| Numerical check | Result | Acceptance |
|---|---:|---:|
| Ordered scalar-FMA oracle | 1,824 exact outputs per arm | Byte equality |
| F32 long full logits vs control | 5,013,888 exact values | Byte equality |
| Q8 long full logits vs control | 5,013,888 exact values | Byte equality |
| F32 maximum full-logit error vs HF | 0.000126362 | <= 0.001 |
| F32 prefixed continuation NLL delta vs HF | 0.000000645 | <= 0.0001 |
| Q8 prefixed continuation NLL delta vs HF | 0.007011817 | <= 0.01 |
| Swapped final lane additions mutant | Rejected | Required rejection |

The long case prefills 1,943 tokens and compares 32 continuation steps. Its
F32 greedy IDs match all 32 HF IDs. Four fresh serial-step continuous/windowed
NLL cases also equal control and pass the existing independent HF bounds;
those serial cases alone do not exercise the changed prefill kernel. This is
not full-corpus, maximum-context or independent 8B llmx coverage.

Windows native tests pass 7/7 and the required-HF Python suite passes 10/10.
Linux candidate/control native tests pass 7/7; the candidate required-HF suite
passes 10/10 with both real quantized fixtures. Linux synthetic timings are
diagnostic only (`--no-perf-floor`). The Windows perf smoke changes from
34.04 to 41.61 GFLOPS, 7,180 to 7,713 prefill tok/s and 6,960 to 7,393 decode
tok/s; these single samples do not establish causal speedups.

Both GCC arms also match the new scalar-FMA oracle. Separate Linux real-F32
checks pass 20 tokenizer cases, six logit rankings and all four NLL cases;
maximum NLL error at CLI precision is 0.000004420 <= 0.0001. Linux did not run
the long full-vector comparison, which remains the Windows result above.

Raw timing samples from both sessions, summaries, commands, harness sources,
assembly evidence, numerical results, logs and hashes are archived in
[`benchmarks/prefill-ordered-reduction-20260920.json`](benchmarks/prefill-ordered-reduction-20260920.json).
No API, model format, worker behavior or default CI fixture changes.

## Current Q8 external floor follow-up (2026-09-20)

A fresh comparison measures the unchanged validated `bf122fd` runtime against
mx-llama.cpp `5542318e748c154b634211def405ae95da3dfaa9` on the same Windows CPU.
Each Qwen3 Q8_0 model has nine measured alternating pairs after one discarded
warmup pair. All 40 processes completed successfully. Both arms use six workers,
ubatch 128, F32 KV, 215 prompt tokens and 32 forced continuation tokens. Model
loading is excluded; each process also warms up. No builds, tests, transfers
or other inference overlap the timing. These samples are not pooled with any
historical session.

| Model / phase | Current mean tok/s | mx mean tok/s | Current median tok/s | mx median tok/s | Mean vs mx | Paired wins |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B prefill | 440.479 | 274.766 | 448.159 | 277.473 | +60.31% | 9/9 |
| 0.6B decode | 47.280 | 47.589 | 47.362 | 48.315 | -0.65% | 3/9 |
| 8B prefill | 30.170 | 22.124 | 30.481 | 21.994 | +36.37% | 9/9 |
| 8B decode | 4.403 | 4.440 | 4.465 | 4.501 | -0.82% | 2/9 |

Decode means and medians remain below mx for both models; the median deficits
are 1.97% for 0.6B and 0.80% for 8B. The external performance gate remains open.
The smaller gaps do not establish parity or justify selecting favorable rounds.
Full-vector warmup/final hashes are stable within each model/arm across rounds;
this supports repeatability, not independent HF correctness or cross-arm equality.
The separate HF results above retain their stated scope. Raw samples, ranges,
paired ratios, commands, source/binary identity and process exits are archived in
[`benchmarks/q8-current-floor-20260920.json`](benchmarks/q8-current-floor-20260920.json).

The separate grouped Q16 scratch candidate has preliminary synthetic validation:
MSVC and GCC ordinary/witness builds each pass 611,192 scalar/control output
comparisons, with shared-pack, separate-pack, failure and reuse witness checks.
The refined oracle checks dispatch without pre-seeding packing state and sweeps
all 63,488 finite half patterns with signed weight extremes and unaligned input.
Grouped and standalone stale-packing mutants compile and fail the expected
unseeded numerical comparisons.
Windows real-model activation witnesses also pass on both 0.6B and 8B: a
16-token prefill uses one standalone final-vocabulary pack, while decode,
one-token prefill and a 129-token prefill at ubatch 128 exercise both grouped
and standalone paths. All tested phases produce finite logits with zero float
fallback rows. These checks do not establish HF numerical cost, losslessness
or performance, and no Q16 code is adopted.
Evidence is tracked in
[`benchmarks/q16-group-validation-20260920.json`](benchmarks/q16-group-validation-20260920.json).

### Grouped Q16 rejected by the existing native accuracy contract

The unchanged native suite rejects this candidate on both platforms:

| Release native CTest | Control | Q16 candidate | Failing check |
|---|---:|---:|---|
| Windows MSVC | 7/7 pass | 6/7 pass | `backend-group` double-precision dot oracle |
| Linux GCC | 7/7 pass | 6/7 pass | `backend-group` double-precision dot oracle |

Both candidate builds succeed, but `backend-group` reports
`output differs from double-precision dot oracle`. Tests, tolerances and
candidate source remain unchanged. The earlier 611,192-output oracle passes
check the proposed integer arithmetic, including its fallbacks; they do not
establish compliance with the existing float-activation accuracy contract.
The route witnesses likewise establish activation, not numerical acceptance.

No model/HF numerical-cost or performance comparison was run for this grouped
candidate; validation stopped at the mandatory native failure. Prepared bounds
are unexecuted research criteria; they neither override the failed contract nor
authorize adopting a precision-changing implementation as lossless. Q16 remains
rejected and outside production. Build commands, source/binary hashes, raw logs
and terminal exits are in
[`benchmarks/q16-group-native-rejection-20260920.json`](benchmarks/q16-group-native-rejection-20260920.json).

## Exact Q8 reduction validation (2026-09-20)

An isolated candidate replaces the two horizontal additions at the end of
`dot_row_impl` with a shuffle/add sequence preserving the contributing
addition order. Weights, activation precision, FMA chains, other quant types
and worker behavior are unchanged. MSVC emits the intended different epilogue.
At the validation checkpoint, the candidate remained outside production while
matched timing was in progress. The completed rejection is recorded below.

| Correctness check | Control | Candidate |
|---|---:|---:|
| Windows MSVC native CTest | 7/7 | 7/7 |
| Linux GCC native CTest | 7/7 | 7/7 |
| Windows required-HF suite | 11/11 | 11/11 |
| Linux required-HF suite | 11/11 | 11/11 |
| MSVC finite scalar/control bit comparisons | Reference | 612,267 pass |
| MSVC nonfinite classification checks | Reference | 1,939 pass |
| Windows 8B HF consumer | Prior validated runtime | 37/37 |
| Windows long-prompt logits | Two identical runs | 5,013,888 bit-identical |
| Windows serial NLL cases | Two identical runs | 4/4 exactly equal |

The independent scalar oracle implements half conversion, signed-byte decoding,
four scalar FMA chains and the original rounded addition tree. It covers all
63,488 finite half patterns, unaligned inputs, signed zero, block tails, grouped
and standalone dispatch, F16C/software conversion and forced scalar fallback.
A deliberately wrong shuffle compiles and is rejected numerically. NaN payload
identity and alternate rounding modes are outside the claim.

The long comparison uses 1,943 prompt tokens and 32 forced HF continuation
tokens at ubatch 128. All 33 full vectors match the repeated control. Q8 mean
continuation NLL is 0.211345796380 versus HF 0.204333978960: absolute difference
0.007011817420 is within the unchanged 0.01 bound. The four serial excerpt
cases also pass the existing HF continuous/window bounds. This is scoped
prompt/excerpt coverage, not a full-corpus or maximum-context claim.

Windows 8B NLL differences are 0.001494412682 for the continuous excerpt and
0.000217353359 / 0.000007038207 / 0.002185355474 for the three window cases,
within the existing 0.01 / 0.02 bounds. The verified model files are reused.

The separate local perf smoke floors pass for both arms; all samples are
retained. They do not establish an optimization benefit. The fixed external
comparison was still running at that validation checkpoint, with one discarded
warmup and nine measured control/candidate/mx rounds on each Q8 model. No
partial-result verdict or main/GitHub publication was justified at that point. Source hashes, commands, raw logs,
independent reviews, numerical records and limits are archived in
[`benchmarks/q8-exact-reduction-validation-20260920.json`](benchmarks/q8-exact-reduction-validation-20260920.json).


### Exact Q8 reduction rejected after complete timing

The fixed session completed all 60 processes: one discarded warmup and nine
measured rounds per arm/model. Each process has an internal warmup; only its
second iteration contributes to these rates. All arms use six workers, ubatch
128, F32 KV and identical 215+32 token IDs. No builds/tests/model validation
competed with timing. All samples remain, without pooling historical sessions.

| Mean tok/s | Current | Candidate | mx | Candidate/current | Candidate/mx |
|---|---:|---:|---:|---:|---:|
| 0.6B prefill | 473.669 | 453.120 | 277.206 | -4.34% | +63.46% |
| 0.6B decode | 48.966 | 48.723 | 49.969 | -0.50% | -2.49% |
| 8B prefill | 29.646 | 29.936 | 21.348 | +0.98% | +40.23% |
| 8B decode | 4.579 | 4.549 | 4.610 | -0.65% | -1.31% |

| Median tok/s | Current | Candidate | mx | Candidate wins/current | Candidate wins/mx |
|---|---:|---:|---:|---:|---:|
| 0.6B prefill | 476.152 | 471.589 | 275.085 | 2/9 | 9/9 |
| 0.6B decode | 49.307 | 48.794 | 50.018 | 3/9 | 0/9 |
| 8B prefill | 29.624 | 29.760 | 21.384 | 8/9 | 9/9 |
| 8B decode | 4.582 | 4.576 | 4.613 | 3/9 | 0/9 |

The candidate establishes no decode benefit and loses every paired decode
comparison to mx on both models. It is rejected; production and the native
regression test stay unchanged. The low 0.6B prefill sample (357.111 tok/s)
remains included, with the median shown separately. Do not interpret its effect
on the mean as a universal causal slowdown or discard it to favor the candidate.

The local three-round micro smoke also retains every sample. Its matmul means
are 43.05/39.97 GFLOPS for current/candidate, synthetic prefill 7,862.67/8,030.33
tok/s and decode 7,612.00/7,749.67 tok/s. These short variable samples pass the
smoke floors but do not override the matched real-model rejection.

The current runtime still trails mx decode in this session by 2.01%/0.67% mean
on 0.6B/8B; both medians trail mx too. This does not replace the separate prior
session's numbers with pooled rates. Full samples, raw output, hashes, commands,
independent audit and rejection scope are in
[`benchmarks/q8-exact-reduction-performance-20260920.json`](benchmarks/q8-exact-reduction-performance-20260920.json).
The preceding validation artifact is preserved unchanged. Main/GitHub remains
gated on external decode performance.


### Native Q8 block scheduling rejected at codegen gate

A scratch two-block schedule retains the native float-activation arithmetic,
original HADD reduction and odd-block tail. It changes only the block loop to
call a captured accumulator lambda twice per iteration. No production source
or tests are changed.

| Independent oracle | MSVC | GCC |
|---|---:|---:|
| Finite bit comparisons | 612,267 pass | 612,267 pass |
| Nonfinite classifications | 1,939 pass | 1,939 pass |

A deliberately repeated-block mutant compiles successfully and fails the
numerical oracle. The existing oracle includes unaligned inputs, empty/odd/even
block counts, grouped and standalone dispatch, F16C/software-half conversion
and scalar fallback. NaN payload bits and alternate rounding modes are outside
its claim.

MSVC comparator assembly contains eight unconditional 32-byte accumulator
stores per two-block iteration, including on the hardware F16C path. Software
half conversion also becomes out-of-line. The formulation fails the planned
no-spill codegen gate and is rejected before model timing or HF validation.
This does not establish a measured performance regression or prove that every
possible native unrolling formulation would fail. Production remains unchanged;
the two external decode cases remain open. Source patch, assembly, compiler
commands, oracle source and raw results are archived in
[`benchmarks/q8-native-block-scheduling-rejection-20260920.json`](benchmarks/q8-native-block-scheduling-rejection-20260920.json).


### Bounded native Q8 inner-loop follow-up rejected

The separate follow-up keeps the original body in an ordinary two-trip inner
loop with local accumulators. MSVC emits two bodies without the lambda's stack
stores, but fails the second gate: useful instruction scheduling.

| F16C path per two blocks | Current | Follow-up |
|---|---:|---:|
| Executed instructions | 54 | 55 |
| FMA instructions | 8 | 8 |
| Feature tests / conditional branches | 2 / 2 | 2 / 2 |
| Termination comparisons / branches | 2 / 2 | 2 / 2 |
| Accumulator loop stack accesses | 0 | 0 |

The extra instruction reloads the F16C flag inside the paired loop. The second
body remains after the first block's final FMA and termination check. One
backedge becomes a forward exit branch, but control count is unchanged. These
are static path instruction counts, not micro-ops or measured latency. Reject
this formulation and stop this unrolling exploration; no numerical/model/HF or
performance runs were performed for the follow-up, and no production code was
changed. The earlier lambda oracle passes do not validate this new source.
Commands, source manifest, exact patch, assembly and independent review are in
[`benchmarks/q8-bounded-inner-loop-rejection-20260920.json`](benchmarks/q8-bounded-inner-loop-rejection-20260920.json).


### Archived decode worker spans labeled by operation

The saved worker-span session can be decoded without rerunning its workloads.
For its 0.6B models and six workers, each step dispatches QKV, attention,
attention output, gate/up and FFN down for each of 28 layers, then vocabulary
output. Source, matrix shapes and guards establish 141 records per token.
All 12 traces contain 4,512 ordered records for 32 decode steps: 54,144 total.
The original traces and binaries match the committed archive.

| Historical Q8 instrumented current, ms/token | Last-finisher entry | Callback | Final completion | Dispatch total |
|---|---:|---:|---:|---:|
| QKV | 0.30118 | 3.85901 | 0.12856 | 4.28875 |
| Attention | 0.27566 | 2.08291 | 0.13509 | 2.49366 |
| Attention output | 0.30408 | 1.86238 | 0.11660 | 2.28306 |
| Gate/up | 0.28816 | 5.75930 | 0.12129 | 6.16876 |
| FFN down | 0.31246 | 2.82346 | 0.11390 | 3.24982 |
| Vocabulary output | 0.01143 | 5.16518 | 0.00578 | 5.18239 |

Values are three-run means across all layers per token. Each dispatch is
partitioned using its last-finishing participant: time from publication to that
participant's entry, its callback, then time to return. The parts sum exactly
before display rounding; overlapping participant spans are not added together.
The 737 tied last-exit timestamps use the lowest participant index. Entry can
include time overlapping other workers' computation; callback intervals can
include descheduling, so neither isolates scheduler cost or kernel compute.
Dispatches total 23.66644 ms/token within 24.47431 ms/token instrumented phase
time. The remaining 0.80787 ms/token is outside the recorded dispatch spans.
These parts are descriptive and are not all necessarily recoverable overhead.

Gate/up and vocabulary output are 26.07% and 21.90% of dispatch time. All five
layer-operation control/current differences change sign across the three
pairs. Vocabulary output is slower in all three current-arm pairs, but this
instrumented comparison does not isolate its cause. Original plain/spans
ordering reversals remain relevant; no worker change is justified by this
analysis alone.

This is historical `3a82284`/`9cfe43f` data, not a fresh `bf122fd` performance
measurement. The current model/decode source is unchanged, but prefill code
and potentially compiler layout differ. Labels identify whole grouped calls,
not individual Q/K/V or gate/up projections. Original trace provenance is in
[`benchmarks/cpu-worker-spans-20260919.json`](benchmarks/cpu-worker-spans-20260919.json).
All 12 original raw outputs are now preserved as losslessly compressed records,
with SHA256 checks and standard-library decode instructions. These records,
verified mapping, analysis source, exact breakdowns and review are in
[`benchmarks/worker-decode-operation-attribution-20260920.json`](benchmarks/worker-decode-operation-attribution-20260920.json).


### Current 8B worker-span diagnostic

A fresh `bf122fd` runtime snapshot compares plain and instrumented builds on
verified Qwen3-8B Q8_0, six workers, ubatch 128, F32 KV and pinned 215+32 token
IDs. The fixed session completed all eight processes: one discarded outer
warmup pair and three alternating measured pairs. Every process also warms up
internally. All builds and fault tests finished before isolated timing; every
measured sample is retained. This is not an mx comparison or an HF gate.

| Phase time, ms | Plain mean | Plain median | Spans mean | Spans median | Mean change |
|---|---:|---:|---:|---:|---:|
| Prefill, 215 tokens | 7224.912 | 7215.189 | 7188.779 | 7186.463 | -0.50% |
| Decode, 32 tokens | 6955.863 | 6934.154 | 6887.725 | 6864.781 | -0.98% |

Instrumented/plain paired time changes are -0.676%, -1.815%, +1.016% for
prefill and -2.522%, +0.126%, -0.516% for decode. The signs vary, so lower means
do not establish a speedup caused by instrumentation. Do not pool these samples
with the earlier 0.6B traces or external-floor measurements.

All eight saved final vectors have 151,936 finite floats and match exactly as
bytes. Internal warmup equivalence uses FNV64 rather than saved byte comparison.
The instrumented fault check retains caller error priority, completion and
worker reuse. Each of four instrumented invocations has 865 prefill and 5,792
decode records, valid timestamps and no overflow. Decode has five dispatches
per layer across 36 layers plus vocabulary projection: 181 per token.

| Instrumented decode, ms/token | Entry | Callback | Completion | Dispatch | Dispatch share |
|---|---:|---:|---:|---:|---:|
| QKV | 0.31670 | 24.80917 | 0.14641 | 25.27228 | 11.85% |
| Attention | 0.34743 | 2.57661 | 0.18305 | 3.10709 | 1.46% |
| Attention output | 0.29727 | 16.59627 | 0.13086 | 17.02441 | 7.98% |
| Gate/up | 0.26121 | 99.45746 | 0.12008 | 99.83874 | 46.82% |
| FFN down | 0.32646 | 50.20885 | 0.12887 | 50.66418 | 23.76% |
| Vocabulary | 0.00836 | 17.30919 | 0.00635 | 17.32390 | 8.12% |

These are three-run means across all layers per token. The exact last-finisher
partition sums to 213.23060 ms/token dispatch within 215.24142 ms/token phase
time. Entry can overlap other workers' computation; callback intervals can
include descheduling. The 149 tied final exits select the lowest participant
index. Do not interpret this partition as scheduler-versus-kernel cost or as entirely
recoverable overhead. Members within grouped calls remain unseparated.

Matrix projections account for 98.54% of recorded decode dispatch time. Gate/up
and FFN down together account for 70.58%, directing the next investigation to
large matrix costs. This does not select an implementation or establish a
causal regression; prior kernel and worker nulls still apply. Production source,
tests and the user executable are unchanged. Source identities, commands, raw
outputs, exact-vector identity, reviews and scope are in
[`benchmarks/current-8b-worker-spans-20260920.json`](benchmarks/current-8b-worker-spans-20260920.json).


### Separate Q8 scale/payload storage screened out

A scratch layout separates each block's original two half-scale bytes from its
32 signed weight bytes, aligning payload rows to 32 bytes. It preserves weight
bits, float products, four FMA chains and the HADD reduction. Each packed matrix
requests its original byte count plus 47 bytes of alignment/load padding. The
diagnostic retains the original matrix as well; it does not change GGUF or
introduce a production backend/model interface.

| Correctness check | MSVC | GCC |
|---|---:|---:|
| Finite bit comparisons | 612,267 pass | 612,267 pass |
| Nonfinite classifications | 1,939 pass | 1,939 pass |
| Packing cases | 141 pass | 141 pass |
| Packing bytes round-tripped | 2,789,224 | 2,789,224 |
| Explicit grouped / standalone path calls | 132 / 132 | 132 / 132 |

Packing checks include all 65,536 half patterns, all signed weight bytes, odd
and empty block counts, unaligned input, aligned rows and overflow rejection.
The unchanged scalar oracle retains its original arithmetic coverage and
F16C/software-half/scalar modes. Its adapter packs one row per dot only for
correctness; that adapter is never timed. The matrix harness prepares persistent
packed rows once. A scale-bit mutant compiles and is rejected numerically.
Nonfinite payload identity, alternate rounding modes and model/HF validation
are outside the claim.

MSVC assembly preserves four FMA chains and the original reduction without
accumulator loop spills. The matrix harness uses the existing six-worker pool
and per-matrix partitions, including two matrices in one grouped dispatch.
Its free row kernels use a scratch calling convention, not the production
method; split entry's extra argument loads remain included in timing.

| Shape (input width, rows, matrices) | Original mean ms/call | Split mean ms/call | Mean change | Median change | Split wins |
|---|---:|---:|---:|---:|---:|
| 1024, 3072, 1 | 0.047025 | 0.047276 | +0.53% | -0.51% | 4/7 |
| 1024, 3072, 2 | 0.078415 | 0.078916 | +0.64% | +0.69% | 1/7 |
| 3072, 1024, 1 | 0.042013 | 0.041720 | -0.70% | -1.84% | 3/7 |
| 4096, 12288, 1 | 0.865281 | 0.844761 | -2.37% | -6.07% | 5/7 |
| 4096, 12288, 2 | 2.406585 | 2.359071 | -1.97% | -2.83% | 6/7 |
| 12288, 4096, 1 | 0.859395 | 0.850048 | -1.09% | -0.20% | 3/7 |

Each shape uses one discarded timed warmup pair and seven fixed alternating
pairs. Small cases repeat 256 calls per sample; large cases repeat 64. All 96
samples remain archived and every timed result matches its baseline bytes.
This is a short synthetic matrix screen, with small weights fitting cache;
these are not whole-model rates or an external mx comparison.

Before timing, advancement required at least 3% lower mean and median latency
and 5/7 paired wins for every large case, without small-case mean/median
regression above 3%. All three large means miss that threshold. The study is
screened out without changing the rule; no model integration is justified by
this result. Numerical validity is retained as scoped evidence.

| Packing, including allocation/initialization | Time ms | Original bytes | Packed buffer bytes |
|---|---:|---:|---:|
| Small up | 0.577 | 3,342,336 | 3,342,383 |
| Small gate/up | 1.231 | 6,684,672 | 6,684,766 |
| Small down | 0.528 | 3,342,336 | 3,342,383 |
| Large up | 8.962 | 53,477,376 | 53,477,423 |
| Large gate/up | 19.038 | 106,954,752 | 106,954,846 |
| Large down | 9.092 | 53,477,376 | 53,477,423 |

Packing timings are single observations outside matrix timing, not model-load
measurements. Both original and packed buffers remain resident; an additional
original-sized unpack vector exists transiently during round-trip validation.
Requested buffer bytes exclude vector/allocator overhead and are not peak RSS.
Production source, tests and executable remain unchanged. Exact sources,
commands, oracle/mutant logs, assembly, prospective plan and every raw sample
are archived in
[`benchmarks/q8-split-storage-screening-20260920.json`](benchmarks/q8-split-storage-screening-20260920.json).


## Exact Q8 decode SwiGLU callback fusion screening (2026-09-20)

Scratch branch `research/q8-swiglu-fusion` starts at research checkpoint
`248ed64`, with unchanged production source `bf122fd`. Source/history review
found that each Q8 gate/up worker owns the same row interval for both matrices.
It can run the original SwiGLU expression after its two projection loops and
before synchronous completion, without another dispatch or cross-worker reads.
Existing prefill SiLU parallelism did not implement this decode fusion.

The scratch helper preserves gate, up and output buffers, gate-then-up order,
original CPU dot arithmetic and `g = gate / (1 + exp(-gate)); out = g * up`.
Both timed arms use the same concrete helper; only the location of this final
loop differs. The production generic dispatcher is not timed here. No model,
Backend API, quant format or root executable changes were made.

| Synthetic numerical check, per compiler | MSVC | GCC |
|---|---:|---:|
| Matrix arm comparisons | 1,440 pass | 1,440 pass |
| Finite bit comparisons | 126,990 pass | 126,990 pass |
| Nonfinite classifications | 27,054 pass | 27,054 pass |
| Fused row witnesses in separate copy | 16,920 pass | 16,920 pass |

The reference calls actual unchanged `matmul_group` and an independently
written original expression. It checks both scratch arms and a separate atomic
row witness with one/six workers, zero/tiny/uneven/eligible partitions, changing
inputs, unaligned weights/activations and output guards. An elementwise grid
covers 441 pairs per thread count, including signed zero, subnormal/normal
extremes, infinities and NaNs. Finite values require identical bits; nonfinite
values require matching classification and infinity sign. All run in round to
nearest with FTZ/DAZ disabled; cross-libm, NaN payload and alternate rounding
claims are excluded. Dot arithmetic itself is unchanged, not independently
re-proven by this study. A separately compiled mutant adds one to the output;
it exits 1 on a numerical mismatch. MSVC/GCC builds and normal runs exit 0.
Build logs retain nonfatal vcvars diagnostics and pre-existing GCC warnings.

MSVC `/std:c++17 /O2 /arch:AVX2 /EHsc` assembly confirms original dots and
scalar `expf`, add, divide, multiply. Source snapshots and immutable identities
are archived. All correctness/build jobs are terminal before timing; Windows
process guards before/after are empty and WSL was separately inspected.

One isolated Windows process uses six workers and completes both shapes. Small
is 1024 inputs x 3072 rows per matrix, 512 calls/sample; large is 4096 x 12288,
64 calls/sample. Each shape has one discarded warmup pair and nine alternating
measured pairs, for 40 raw samples plus two shape headers. The timed interval
includes both projections, SwiGLU and complete worker return. Allocation,
fixture setup and exact gate/up/output checks are outside the clock. Every
sample is retained; only the predeclared warmup pair is excluded from statistics.

| Synthetic shape | Serial mean ms/call | Fused mean ms/call | Mean change | Serial median ms/call | Fused median ms/call | Median change | Fused wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small gate/up + SwiGLU | 0.089504 | 0.085051 | -4.98% | 0.089841 | 0.084535 | -5.91% | 7/9 |
| Large gate/up + SwiGLU | 2.442995 | 2.383465 | -2.44% | 2.399619 | 2.405680 | +0.25% | 7/9 |

**Screened out.** The prospectively frozen rule requires lower mean AND median
in both shapes, with at least 6/9 paired wins each, and at least one shape with
at least 2% lower mean AND median. The large median fails even though both means
improve and each shape has seven wins. The rule is not changed after observing
results. This is insufficient evidence to advance under that screen, not proof
of a model-level slowdown. No model integration or HF/mx run follows.

The diagnostic repeats synthetic weights and does not reproduce a full model's
working set. The prior 8B outside-dispatch interval includes all serial work;
it is not a measured SwiGLU cost or a promised recoverable speedup. Existing
external decode deficits and prior model correctness evidence are unchanged.
Commands, source, raw logs, fixed plan, results and independent reviews:
[`benchmarks/q8-swiglu-fusion-screening-20260920.json`](benchmarks/q8-swiglu-fusion-screening-20260920.json).


## Topology-derived CPU worker placement (2026-09-20)

Scratch branch `research/cpu-worker-placement` starts at checkpoint `dce1066`
with unchanged production source `bf122fd`. A source/history review across
44 prior artifacts found no explicit worker-affinity measurement; older SMT
claims came from thread-count sweeps. The Windows query identifies eight
physical cores, each with two logical processors, under one processor group.

One immutable MSVC `/std:c++17 /O2 /arch:AVX2 /EHsc` model harness compares
scheduler-selected placement and a single fixed mapping. Each owned child
queries physical core masks and its permitted process mask, sorts eligible
cores by lowest allowed logical processor, and chooses one processor from each
of the first six distinct cores. The observed mapping is 0/2/4/6/8/10, including
caller worker zero. Every invocation reports the same topology and `0xffff`
process mask; no preferred-core ranking or alternate mapping search is used.

The helper changes only its own calling/pool threads through the existing
synchronous pool. It saves previous thread masks and checks each setter return,
current mask, actual group/processor and worker identity. Separate snapshots
preserve placement before model execution, after execution and after restoring
original masks. The scheduler arm makes no mask changes. Normal explicit
restoration is checked; destructor cleanup on unwinding is best effort if an
OS API itself fails. No production flag, Backend API or kernel changes exist.

| Scratch helper check | Result |
|---|---|
| Fixed/scheduler placement and explicit restoration | Pass |
| Injected apply failure after caller zero / worker three | Both restore before rethrow |
| Body-exception destructor restoration / pool reuse | Pass |
| Grouped Q8 exact value comparisons | 1,818 pass (9 vectors x 202) |
| Corrupted placement report checks | 11 rejected |
| Immutable source snapshot | 17 files match production source |

Tests cover the observed single-group topology and reject a five-participant
session. Other processor-group layouts and OS cleanup failures are not executed.
The runner parser tests compose synthetic snapshots and expected verification
counts from the helper logs; these are parser fixtures, not measured model
records. Independent preflight caught and resolved lost active-placement reports
and insufficient process-name prefix matching before timing.

The fixed real-model run uses the existing verified 0.6B/8B Q8_0 models,
215 pinned prompt IDs plus 32 forced decode IDs, six workers, ubatch 128 and F32
KV. There is one discarded outer pair plus five measured pairs per model,
with model order and scheduler/fixed order reversed on odd pairs. Each process
also performs one internal warmup before its measured iteration. All 24
invocations and both internal records are retained; no samples are dropped.
All builds/checks are terminal before timing, WSL was separately inspected and
named Windows process guards are empty before/after each model invocation.

Weights, model and pool are created before placement is applied. Apply,
witnesses, final-vector checks and restoration are outside the clocks; model
reset is also outside the clock. Prefill and the subsequent 32 forced steps
are timed directly. The same executable/kernel/data/thread count is used in
both modes. Pinning also affects caller work and warmup KV/scratch first-touch,
so this measures whole-execution placement, not isolated worker wakeup cost.

| Model / phase | Scheduler mean tok/s | Fixed mean tok/s | Mean change | Scheduler median tok/s | Fixed median tok/s | Median change | Fixed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B prefill | 479.071849 | 541.704220 | +13.07% | 480.110046 | 535.723941 | +11.58% | 5/5 |
| 0.6B decode | 49.314603 | 47.022156 | -4.65% | 49.455816 | 46.638018 | -5.70% | 0/5 |
| 8B prefill | 30.183415 | 40.902861 | +35.51% | 30.196669 | 40.982961 | +35.72% | 5/5 |
| 8B decode | 4.564495 | 4.649338 | +1.86% | 4.553530 | 4.644439 | +2.00% | 5/5 |

**The all-phase candidate is screened out.** The prospective rule requires
at least 0.5% higher decode mean AND median with at least 4/5 wins in BOTH
models, and no prefill mean/median regression above 3%. Small-model decode
fails all its advancement conditions despite the other improvements. The
mapping and rule are not changed after observing results. Scheduler-selected
production behavior remains unchanged.

All 24 invocations pass placement/mask restoration checks. Each compares its
full final warmup/measured vector byte-for-byte. All twelve saved vectors per
model are independently identical, with 151,936 finite floats each; the archive
stores one common full vector per model and each invocation's hash. This
covers the final position only. It is neither independent HF validation nor a
large-context/full-corpus losslessness claim. No mx comparator ran, so do not
compare these absolute rates with historical mx numbers or mark a floor passed.

The consistent prefill benefit supports reviewing prefill-only placement as a
distinct future experiment, restoring normal scheduling before decode and
including transition costs in timing. It is not implemented or validated by
this all-phase run. No claim is made about migration versus SMT contention,
reserved cores, other mappings, machines or production multi-user scheduling.
Source, commands, raw logs, exact final vectors and independent reviews:
[`benchmarks/cpu-worker-placement-20260920.json`](benchmarks/cpu-worker-placement-20260920.json).


## Prefill-only CPU placement (2026-09-20)

Scratch branch `research/cpu-prefill-placement` starts at `248f658`, using
unchanged runtime source `bf122fd`. This is a separate hypothesis and frozen
run from the rejected all-phase placement experiment above. It uses the same
queried physical-core mapping but restores each participant's original mask
before decode. No production source, public API, CLI flag or executable changed.

The Windows Ryzen 7 5800X comparison uses MSVC /O2 /arch:AVX2, Qwen3-0.6B
and Qwen3-8B Q8_0, six threads, ubatch 128, F32 KV, 215 prompt tokens and
32 forced continuation tokens. The same executable runs both modes. All 24
invocations are retained: a discarded outer pair and five measured pairs per
model, with alternating model/arm order and an internal warmup per process.
Means and medians use individual throughput samples; no outliers are removed.
The original all-phase samples are not pooled into this result.

A fresh candidate Session is constructed for each prefill. Its entire lifecycle
(topology discovery, apply, verification, restoration, report serialization and
destruction) is inside the prefill clock. Common unbound observers check worker
identities and masks before/after phases outside both clocks. Those dispatches
can influence subsequent scheduling, so this diagnostic harness is not the
production performance-floor comparator. Mask restoration does not reset cache,
boost or scheduling state, and does not prove restored decode CPU residency.

The prospective advancement rule requires both models' prefill mean and median
throughput to improve at least 5%, with at least 4/5 paired wins. Both decode
means and medians must remain at least 99.5% of control. All conditions pass:

| Model / phase | Scheduler mean tok/s | Prefill-only mean tok/s | Mean change | Scheduler median tok/s | Prefill-only median tok/s | Median change | Candidate wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6b / pp | 467.836623 | 535.466490 | +14.46% | 476.035277 | 532.833577 | +11.93% | 5/5 |
| 0.6b / tg | 49.293600 | 49.418118 | +0.25% | 49.599945 | 49.793156 | +0.39% | 3/5 |
| 8b / pp | 29.521998 | 40.948992 | +38.71% | 29.230321 | 41.027020 | +40.36% | 5/5 |
| 8b / tg | 4.594650 | 4.623768 | +0.63% | 4.643793 | 4.629796 | -0.30% | 3/5 |

The independent lifecycle checks cover 18 comparisons of 202 Q8 outputs
(3,636 exact values), seven fresh iterations, body failure while pinned,
application failure at caller zero and worker three, and successful same-pool
reuse after each failure. Every changed mask is checked after restoration.
The report parser accepts seven actual lifecycle records and rejects fifteen
corruptions. Real-model execution checks 48 internal records and byte identity
of all 12 finite final vectors per model (151,936 logits each), including
internal warmup/measured equality. This is self-consistency, not HF proof or
full-context logit coverage. OS-level restoration failure is not injected.

The screening pass supports further integration work; it does not justify a
public affinity policy, heterogeneous-core or multi-group support, arbitrary
thread counts, thread-pool recreation, or concurrent model execution. A lean
implementation still needs phase/thread lifecycle coverage without diagnostic
observer overhead, independent HF gates and fresh matched mx timing. Both
external decode requirements remain open; historical mx rates cannot be
compared against this session to close them.

Full sources, frozen plan, identities, lifecycle/parser checks, raw timings,
placement witnesses and exact final vectors are archived in
[`benchmarks/cpu-prefill-placement-20260920.json`](benchmarks/cpu-prefill-placement-20260920.json).


## Observer-free prefill CPU placement (2026-09-20)

Branch `research/cpu-prefill-observer-free` starts at `9769833`, using unchanged
runtime source `bf122fd` and the same placement helper. It removes the shared
observer dispatches from the preceding diagnostic. No production source, CLI,
Backend API, tests or root executable changed.

The same binary runs scheduler and prefill-only modes. Scheduler constructs
no placement Session or observer. Candidate construction/topology, apply and
its verification, prefill, final active verification and checked restoration
are inside prefill timing. Decode starts immediately at the prefill clock
boundary with no intervening dispatch or reporting. Candidate JSON is emitted
after decode from stored apply/verify/restore fields. The restored destructor
performs no affinity/pool call; diagnostic formatting and inert disposal are
outside both clocks. These are pre-decode witnesses, not observations made
throughout or after decode. Scheduler mask state is not separately observed.

The prospective plan retains Windows Ryzen 7 5800X, MSVC /O2 /arch:AVX2,
Qwen3-0.6B and Qwen3-8B Q8_0, six threads, ubatch 128, F32 KV, 215 prompt
and 32 forced continuation tokens. All 24 processes and 48 internal records
are retained: one discarded outer pair and five measured pairs per model,
alternating model/arm order, plus internal warmup per process. No samples are
removed, rerun or pooled with earlier sessions. Means and medians use each
measured process's throughput, not inverse mean latency.

The unchanged prospective screen requires each model's prefill mean and median
throughput to improve at least 5%, with at least 4/5 paired wins, and both
decode means and medians to remain at least 99.5% of scheduler. All pass:

| Model / phase | Scheduler mean tok/s | Prefill-only mean tok/s | Mean change | Scheduler median tok/s | Prefill-only median tok/s | Median change | Candidate wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6b / pp | 479.228537 | 529.632147 | +10.52% | 476.660380 | 529.184136 | +11.02% | 5/5 |
| 0.6b / tg | 49.518222 | 49.633298 | +0.23% | 49.557314 | 49.609096 | +0.10% | 3/5 |
| 8b / pp | 29.027817 | 40.985134 | +41.19% | 29.063798 | 40.774485 | +40.29% | 5/5 |
| 8b / tg | 4.581855 | 4.600768 | +0.41% | 4.568602 | 4.604604 | +0.79% | 4/5 |

Fresh validation includes the MSVC build, independent boundary review, seven
accepted archived lifecycle records, 34 rejected report corruptions and six
acceptance-rule boundary cases. The unchanged helper's prior 3,636 exact Q8
value checks and failure/reuse cases are reused evidence, not freshly run.
All 48 frozen identities are checked. Each model's 12 saved finite vectors
(151,936 final logits each) match byte-for-byte, and each process checks its
internal warmup/measured identity. This remains self-consistency rather than
independent HF or full-context proof. No OS restore failure is injected.

The result supports a distinct implementation experiment: CPU-local placement
inside existing nonempty parallel batched-matmul callbacks, preserving the
Backend interface and model layer. It has not been implemented. Per-operation
apply/restore would recur thousands of times and omit attention, serial work,
one-token/tail-one operations and final vocabulary projection. Its costs and
activation cannot inherit this phase-wide result. Restricted masks, fallback,
exceptions, pool recreation, short prompts and follow-up generation also need
coverage before adoption. No new independent HF/mx gate passes here; both
external decode requirements remain open.

The archive retains the source, frozen inputs, reused lifecycle provenance,
fresh checks, raw results, stored witnesses and common exact vectors:
[`benchmarks/cpu-prefill-observer-free-20260920.json`](benchmarks/cpu-prefill-observer-free-20260920.json).


## CPU-local batched-matmul placement (2026-09-20)

Branch `research/cpu-matmul-placement` starts at `88eed5f`. This distinct scratch
prototype keeps all placement code inside the CPU backend: the existing parallel
batched-matmul callback applies and restores its own thread mask around row work.
The Backend interface, model graph, kernels, row partitions and pool protocol
are unchanged. The production source tree, tests, build configuration and root
executable are unchanged; the prototype lives in the archived source snapshot.

Initial eligibility is Q8_0, nbatch > 1, six threads, nonempty parallel row ranges,
and homogeneous single-group topology with at least six allowed physical cores.
A fresh map queries topology for each eligible operation. It selects each core's
lowest allowed logical processor, sorts those IDs and takes the first six cores.
There is no cache or hardcoded CPU-ID map. Unsupported/query/apply cases fall
back, respecting pre-existing thread restrictions. Serial/tiny/single-column
work, other formats, attention/model-side work and final vocabulary projection
stay unbound. Every topology/query/apply/restore cost is part of model timing.

Allocation failure while building the map propagates before dispatch or affinity
changes. A task exception triggers checked restoration before propagation; if
both task and restoration fail, the cleanup failure may replace the task payload.
Normal restore failures are visible, and the destructor attempts best-effort
cleanup. Persistent OS refusal cannot be claimed as recovered: the synthetic
oracle detects the pinned state and uses explicit test-only rescue afterward.

| Validation | Result / scope |
|---|---|
| Windows lifecycle/activation oracle | 41 cases, 11,849 exact float comparisons |
| Windows native backend-group, each arm | 540 cases, 141,750 outputs against separate calls/double dots |
| Windows native scale/reduction oracles, each arm | 253,952 exact finite Q8 scale/weight cases; 1,824 ordered reductions |
| Linux GCC backend-group / backend-errors | Both pass; Windows placement is a no-op |
| Linux standalone helper | 20 no-op checks pass |
| Fresh model and witness builds | MSVC pass |
| Timing runner AST checks | Sample/iteration/order checks and eight threshold boundary cases pass |

The lifecycle oracle covers actual callback activation/caller participation,
excluded routes with no affinity calls, empty ranges, restricted caller masks,
thread counts 1 -> 6 -> 4 -> 6, query/apply fallbacks, caller/worker body errors,
one-time restore failure/retry and persistent refusal. These are synthetic
contracts, not HF proof or multi-user scheduling support.

Both unchanged `tests/perf.py` one-thread smoke checks pass. Placement is inactive
at one thread, and these single smoke invocations are not a statistical timing
comparison or evidence about the six-thread policy:

| Smoke metric | Disabled prototype | Enabled-default CLI |
|---|---:|---:|
| Matmul GFLOPS | 43.36 | 38.00 |
| Synthetic prefill tok/s | 7,804 | 7,838 |
| Synthetic decode tok/s | 7,566 | 7,532 |

A separate instrumented model executable intercepts affinity setters to verify
actual CPU/mask, original masks, paired restoration, caller participation and
no setters outside prefill. All four processes pass, with two internal iterations
each; their timing fields are ignored:

| Model / mode | Applies | Restores | Caller applies | Final vector vs prior control |
|---|---:|---:|---:|---|
| 0.6B disabled | 0 | 0 | 0 | Exact |
| 0.6B enabled | 4,704 | 4,704 | 784 | Exact |
| 8B disabled | 0 | 0 | 0 | Exact |
| 8B enabled | 6,048 | 6,048 | 1,008 | Exact |

Each enabled witness has six equally populated target-CPU counters and no
errors, active scopes after decode or setters outside prefill. Counts derive
from two iterations, two multi-token chunks, seven projections per layer,
six workers and 28/36 layers. The normal timing binary excludes instrumentation:
its measurements include permitted fallback, and do not prove that every timed
callback pinned. The exact executed witness plan is retained; a later limits-only
addition documents this distinction without changing inputs, order or thresholds.

The fixed comparison uses Windows Ryzen 7 5800X, MSVC /O2 /arch:AVX2, the same
Qwen3-0.6B/8B Q8_0 files and 247 IDs, six threads, ubatch 128, F32 KV,
215 prompt tokens and 32 forced decode steps. Both arms use the same prototype
binary with a concrete scratch switch disabled/enabled. Disabled control includes
inert callback scaffolding and is not the exact production binary. All 24
processes and 48 internal records are retained: discarded outer pair -1 and
five measured alternating pairs per model, plus internal warmup. No pooling,
retry or sample removal. Means and medians use individual throughput samples.

| Model / phase | Disabled mean tok/s | Enabled mean tok/s | Mean change | Disabled median tok/s | Enabled median tok/s | Median change | Enabled wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6b / pp | 471.700388 | 504.994000 | +7.06% | 470.245799 | 511.307992 | +8.73% | 4/5 |
| 0.6b / tg | 49.597335 | 48.299841 | -2.62% | 49.513507 | 48.166628 | -2.72% | 1/5 |
| 8b / pp | 30.040204 | 40.211011 | +33.86% | 30.027637 | 40.269777 | +34.11% | 5/5 |
| 8b / tg | 4.502460 | 4.575066 | +1.61% | 4.495369 | 4.567486 | +1.60% | 5/5 |

The prospective rule requires both prefill means/medians >=5% faster with at
least 4/5 wins, and both decode means/medians >=99.5% of disabled control.
Prefill passes in both models; **0.6B decode fails both limits**. The candidate
is rejected despite 8B gains. No outlier is removed and no rerun is used to
rescue it. These observations do not identify the cause of the decode regression.

Every saved final vector is finite and equals the corresponding prior runtime
control (151,936 floats per vector), with internal warmup identity checked too.
All 130 frozen identities are verified. Independent active-path HF and fresh
mx gates were not run for this rejected candidate. A conditional HF plan records
that default auto-thread/F32 tests may miss the new path, while serial PPL never
activates it; that plan is not completed validation. Both external decode floor
requirements remain open. The prior observer-free phase-wide result is separate
and does not authorize this operation-local implementation or a new Backend API.

Sources, build logs, native/synthetic checks, instrumented witness, frozen plans,
raw timing and common vectors with witness aliases are archived in
[`benchmarks/cpu-matmul-placement-20260920.json`](benchmarks/cpu-matmul-placement-20260920.json).

## Synchronous CPU prefill placement callback (2026-09-20)

Branch `research/cpu-prefill-callback` starts at `731dd5c`, with production
runtime source still `bf122fd`. Scratch is
`%TEMP%/llmx-cpu-prefill-callback`. This is the one bounded callback integration
specified after the smaller operation-local candidate failed. It is rejected;
production Backend/Model/CPU, tests, build files and root executable are unchanged.

The scratch Backend adds a synchronous `run_prefill` callback. Model calls it
once around scratch-buffer preparation and all forward chunks, including the
final vocabulary projection. CPU owns topology, original worker masks and
checked cleanup; successful supported execution uses one apply and one restore
pool dispatch. Work executes once on the caller between completed dispatches.
The concrete scratch switch defaults off; a separate CLI include overlay changes
only that default for conditional validation. No production flag or API is added.

Eligibility is six workers on homogeneous single-group Windows topology with
at least six allowed physical cores. Query the process mask, sort the lowest allowed LP
per physical core, and choose the first six. Per-thread restrictions must also
permit the target. Unsupported or partially applied setup restores every changed
participant before unbound fallback. Each restore checks the original owner and
mask. Nested scopes and effective thread-count changes reject; same-count calls
are no-ops. Cleanup retries once but propagates its first failure, which may
replace a body exception. Persistent OS restore refusal is reported and only
the synthetic test performs manual rescue; no safe-reuse claim follows. Linux
is pass-through. This is not an async/GPU or concurrent-session contract.

Fresh Windows native checks pass 7/7. Callback/tiny tied/untied F32 model checks
pass 17 cases/4,626 exact values, including empty, one-token, tail-one and
follow-up behavior. Windows mask/lifecycle checks pass 27 cases/1,176 exact
values with 241 setter events audited, including partial setup, body and cleanup
failures. Setup allocation failure is injected through the topology wrapper,
not a global allocator sweep. The executed Windows test recipe retains a
nonfatal `vswhere.exe` setup diagnostic; both builds and runs exit 0, with no
compiler warning or rerun. Linux unchanged backend-group/backend-errors and
callback/no-op guards pass; platform binding is not claimed there.

Both unchanged one-thread `tests/perf.py` smoke floors pass; placement is inactive
at one thread. Control/candidate matmul is 37.86/38.46 GFLOPS, synthetic prefill
7,858/7,757 tok/s and decode 7,498/7,593 tok/s. These single smoke invocations
are not a statistical placement comparison.

All 18 separate real-model witness processes exit 0: both pinned Q8_0 models,
initial 215-token prompt, one-token suffix after a 214-token prefix, and nine-token
suffix after a 206-token prefix, with production/disabled/enabled arms. Each
process runs two internal iterations and 32 forced decode tokens after the
suffix. Enabled primary witnesses record 12 applies and 12 restores; follow-up
witnesses record 24 and 24 because both prefix and suffix have scopes. Each of
six queried LPs and the caller participates equally. Disabled counts are zero;
production is uninstrumented. No setters occur during decode. All six final
vector groups are finite and exact against fresh production; primary also matches
historical unchanged controls. Instrumented times are ignored. The output's
caller identity is an opaque C++ thread-ID hash, not a Win32 thread ID; actual
owner/caller identity is checked separately by lifecycle and mask witnesses.

Before timing, independent preflight passes 103 AST/data checks. An exact
threshold-rounding bug was corrected prospectively: decisions compare rates
with control * 1.05 or control * 0.995; percentages are reporting only. This
preserves equality at the original bounds without adding tolerance. The final
runner also checks terminal witness rows, plan and binary identities and strict
prior-workload identity/status prerequisites. A 216-file manifest freezes the
complete pre-timing source/binary/evidence set. All other compute is terminal;
Windows guards and a pre-launch WSL inspection establish isolation.

Primary timing session 67199 completes all 36 invocations with exit 0 on the
Ryzen 7 5800X, six workers, ubatch 128, F32 KV, 215 prompt plus 32 forced decode
tokens. One outer triplet per model and each process's internal first iteration
are designated warmups; the remaining five triplets per model are retained in
full. Arm order rotates and reverses prospectively. Clocks cover all Model
prefill callback/topology/apply/restore costs and immediately following decode;
model loading is outside clocks. All 36 final vectors exactly match their
fresh-production witness controls. Normal timing has no activation counters,
so it measures the enabled policy including permitted fallback.

| Model / phase | Production mean tok/s | Disabled mean tok/s | Enabled mean tok/s | Mean vs production | Mean vs disabled | Median vs disabled |
|---|---:|---:|---:|---:|---:|---:|
| 0.6b / pp | 474.695274 | 472.415155 | 548.326819 | +15.511% | +16.069% | +17.878% |
| 0.6b / tg | 48.835786 | 50.004903 | 50.342125 | +3.084% | +0.674% | +0.222% |
| 8b / pp | 30.392742 | 30.891701 | 41.452967 | +36.391% | +34.188% | +34.854% |
| 8b / tg | 4.628661 | 4.649671 | 4.622986 | -0.123% | -0.574% | +0.004% |

The frozen screen requires enabled primary prefill mean and median >=5% higher
than BOTH controls, with at least 4/5 paired wins against each; decode mean and
median must be >=99.5% of BOTH controls. Both prefill cases pass with 5/5 wins.
The single failed rule is 8B decode mean against disabled prototype:
4.622985950 versus 4.649671131 tok/s, or -0.573915446%, beyond -0.5%.
Its median is +0.003835% against disabled; production comparison is -0.122610%
mean and +0.706814% median. These do not override the failed required rule.

Under the original rule, this integration was rejected and adoption stopped.
All samples and the cutoff failure are retained. The user later clarified that
large gains should be weighed against minor losses, reopening this candidate
for further validation. Conditional one/nine-token follow-up timing was not
run after the original primary failure; numerical witnesses do not establish
short-prompt performance. The unchanged-bound HF
validation plan is retained but not run for this rejected candidate. No fresh
HF/mx acceptance, main merge or GitHub publication is claimed. Prior external
decode requirements remain open, and no regression cause is established.

Independent timing/archive audit and the full 25-file Markdown review are
complete. Rebuild sources, recipes, logs, all timing results, six model/workload
full-vector groups with witness/timing aliases and independent reviews are preserved in
[`benchmarks/cpu-prefill-callback-20260920.json`](benchmarks/cpu-prefill-callback-20260920.json).


### Current decode caller attribution and native sampling capability (2026-09-20)

This scratch diagnostic starts at research checkpoint `4be2872`, with runtime
source unchanged from `bf122fd`. It follows the stopped placement studies.
The previous 2.010823 ms/token residual mixed model work, backend preparation
and observation; it was not an isolated serial cost or a recoverable saving.

The three fresh arms are unchanged production, archived worker-span observers,
and those same worker observers plus caller attribution. Legacy probes cover
measured prefill and decode in both probed arms. Added caller markers cover
only measured decode; warmup is untraced. No arithmetic, weight layout, worker
protocol, affinity, public API or production source is changed.

The fixed plan runs 12 processes: one discarded outer triplet, then three
rotated measured triplets. Each process has an internal warmup and measured
iteration. The pinned Qwen3-8B Q8_0 model uses six workers, ubatch 128, F32 KV,
215 prompt IDs and 32 forced decode IDs. All samples are retained. Model loading
and output-file writes are outside clocks. The original
`logits = model.step(...)` assignment remains inside the decode clock.

Session 21493 terminates with exit 0 and all 12 invocations passing. All 93
frozen source/binary/plan identities recheck unchanged. All 24 warmup/measured
full vectors are finite, 151,936 floats each, and byte-identical to the pinned
unchanged-runtime vector. Each of four attributed traces records exactly 32
step envelopes, 5,792 outer primitive/dispatch pairs and 37,152 caller events.
Per-step interleaved marker/primitive order, one observer per dispatch,
publication after probe setup and all nesting/worker boundaries are checked.

| 8B phase, mean elapsed ms | Plain | Legacy spans | Added caller attribution |
|---|---:|---:|---:|
| Prefill, 215 tokens | 6957.927567 | 6839.615500 | 6915.812233 |
| Decode, 32 tokens | 6884.288267 | 6903.010467 | 7031.672633 |

Decode elapsed changes are +0.271955% for legacy spans versus plain,
+2.140880% for added attribution versus plain and +1.863856% for added
attribution versus legacy spans. The last comparison's paired changes are
+4.207462%, +2.092283% and -0.676599%; all are retained. These are elapsed-time
ratios in one diagnostic session, not performance gains or an mx comparison.

| Added attribution, observed ms/token | Mean | Median |
|---|---:|---:|
| Gross dispatch intervals | 217.602291 | 216.097138 |
| Model-side work | 1.972685 | 1.897919 |
| Backend caller preparation/return | 0.080984 | 0.079369 |
| Harness remainder | 0.015842 | 0.003122 |
| Explicit caller-observer brackets | 0.067954 | 0.067009 |

The integer partition is exact before rounding. Outer timer fringe is reported
separately (mean 0.000014 ms/token); inner partition plus fringe equals the full
outer decode interval. Dispatch includes worker observation. Model-side means
outside selected dispatch-bearing primitive envelopes and includes serial
backend norms/RoPE. It is not exclusive C++ model-layer instruction time.
Within that model-side total, SwiGLU is 1.157311 ms/token mean and 1.140116
median; it is not an additional row to sum into total elapsed time.

Timestamp/store brackets cannot enclose all observer effects, including code
layout, register pressure, cache changes and scheduling. One prospective
10,000 clock-pair then 10,000 empty-marker calibration reports mean 18.15 ns
per clock pair and 36.32 ns outer elapsed per marker. Median adjacent clock
and bracket durations are zero at this timer's resolution. Calibration is
retained, never subtracted as a correction to production timing. In this
session total perturbation/variation is comparable to or larger than residual
regions. No recoverable production cost is proved: stop this outside-kernel
optimization direction without tuning the probe, repeating the screen or
selecting an implementation. No external HF/mx gate is closed.

Validation includes successful MSVC builds, unchanged backend-group checks
(540 cases, 141,750 outputs, 253,952 exact finite Q8 scale/weight cases and
1,824 ordered reductions), unchanged backend-error checks, and six active-probe
exception/reuse dispatches. Pure accounting checks cover three exact partitions,
14 malformed interval rejections and overflow; independent Python checks cover
250 interval trials and five adversarial malformed traces. Final-vector equality
is a diagnostic regression check, not an independent HF correctness claim.

Separately, installed Visual Studio CPU sampling is usable without elevating
this owned test process. The first collector call reports an error despite
exit code 0 and creates no session; the minimal Base-config call explicitly
reports Running then Stopped and produces a recording. A Python smoke yields
6,605 target samples. A native optimized smoke with local PDBs yields 6,221:
3,393 resolve to `sample_integer_mix`, 2,812 to `sample_rotate_mix`, and 16 are
other target-attributed locations. This proves function sampling capability,
not model hotspots, complete call stacks, memory-stall causes or model
elapsed-time costs. No model was sampled in this earlier capability study. Only owned-target sampled events are archived;
raw ETL/system dumps stay local. xperf text uses the local Windows ANSI code
page 1257; the extraction script decodes that format before retaining ASCII
owned-target rows.

Independent terminal audit rehashes all 93 identities, verifies all 12 raw
process results and 24 vectors, and reproduces all 148,608 caller events with
an independent interval sweep. Every category, region and timer fringe agrees.

Production source, tests, build/CI and root executable remain unchanged. Main
and GitHub remain unchanged. Rebuild sources, commands, raw diagnostics, shared
full-vector payload, target-only sampled events and reviews are preserved in
[`benchmarks/cpu-decode-caller-cost-20260920.json`](benchmarks/cpu-decode-caller-cost-20260920.json).

## Native CPU decode sampling (2026-09-20)

This diagnostic uses unchanged runtime source with optimized local PDBs and
one fixed executable for plain and sampled runs. Qwen3-8B Q8_0 uses six CPU
threads, ubatch 128, F32 KV, 215 prompt IDs and 32 forced decode IDs. Eight
invocations comprise one prospectively discarded pair and three measured
pairs; each process has its own internal warmup. Both arms use the same
10-second ready and 5-second done holds outside model clocks. Collector
attachment/stop and actual target holds must meet the frozen bounds.

The first session completes the discarded pair and saves a zero-loss trace,
then fails parsing unquoted commas inside xperf C++ symbol fields. Separate
recovery files preserve all 41 original identities and the complete failure.
The corrected reader requires an unambiguous split between two module symbols,
retains unknown locations and agrees with an independent raw-line parser.
A separately frozen 51-entry recovery manifest precedes exactly the remaining
six invocations; no model run is repeated. Continuation session 21434 exits 0.

| Mean elapsed ms | Plain | Sampled | Sampled/plain change |
|---|---:|---:|---:|
| Prefill, 215 tokens | 7060.177800 | 7022.348833 | -0.535808% |
| Decode, 32 tokens | 6970.996900 | 7034.000533 | +0.903797% |

Paired decode changes are +2.915900%, -0.611112% and +0.453332%; all samples
are retained. These differences combine profiler/handshake/state effects and
ordinary variation, not an isolated profiler-overhead measurement.

All 16 finite full vectors (151,936 floats each) equal the pinned historical
runtime vector byte-for-byte. Independent audit verifies both manifests,
records, phase clocks, hold bounds, owned collector Running/Stopped states,
and every target row against the raw export. Trace counts are 39,209 for the
discarded preflight, then 40,115, 39,733 and 39,571 measured. Every trace reports
zero lost events/buffers and resolves all application samples to named local
symbols. Unknown and system-module samples remain in the denominator.

Of 119,419 measured target samples, 116,184 (97.291051%) resolve to
`backend::CpuBackend::dot_row_impl`. These are sampled executing locations,
including gate bookkeeping around decode, not exclusive operation times,
complete call stacks or evidence of DRAM/cache stalls. No runtime optimization
or external HF/mx acceptance follows from this diagnostic. Production source,
tests, build/CI, main and GitHub remain unchanged.

Offline instruction mapping uses the exact executable, PDB and MAP, plus
recorded per-process image bases. All 345 instructions and 1,476 bytes in the
dot function match executable bytes; PE exception ranges bound the function
and exclude padding. Every retained dot sample maps to an instruction start.
The archive keeps per-run instruction/mnemonic/region counts and caller/other
thread groups, with the discarded pair separate and non-dot samples retained.
A high count at an instruction is not its exclusive latency: for example,
`mov rax,r11` accounts for 18,694 measured samples. Sampling delivery and
instruction overlap prevent interpreting this as time spent on that move.
No new optimization is selected and earlier rejected studies remain closed.

Full plan, failed parser and recovery, commands, exact source, byte-verified
assembly, target-only samples, vectors and reviews are preserved in
[`benchmarks/cpu-native-decode-sampling-20260920.json`](benchmarks/cpu-native-decode-sampling-20260920.json).
Raw system-containing traces/exports and binaries stay local with recorded
hashes; compressed target samples preserve their complete original bytes.

## JSON parsing and output validation (2026-09-20)

The existing JSON reader truncated escaped Unicode and accepted malformed
numbers/literals/escapes. Strict syntax checks now decode valid UTF-8 and
paired UTF-16 escapes, use classic-locale finite-double conversion, and limit
container nesting to 256. Ordered duplicate members and first-match lookup
remain unchanged. These are documented parser policies, not tensor-schema
or arbitrary-precision number support.

The new CLI round-trip test exposed another existing bug: dequantize emitted
Windows paths and tensor names without JSON escaping. A small core string
helper now quotes those two fields. Tests check the decoded source path and
tensor names containing BMP/supplementary Unicode, quotes, backslash and newline
with Python's independent JSON reader, for both Q8_0 and Q4_0.

| Final validation | Windows MSVC | Linux GCC |
|---|---:|---:|
| CMake build | Pass | Pass |
| Native tests | 8/8 | 8/8 |
| JSON checks | 1,033 | 1,033 |
| Required-HF Python suite | 11/11 | 11/11 |
| JSON AddressSanitizer + UBSan | Not run | Pass |

The native count includes repeated nesting assertions, not 1,033 independent
documents. A custom comma-decimal C++ locale is checked on both platforms;
an installed comma-decimal C locale is checked on Windows and unavailable in
the Linux environment. The saved old parser fails the new Unicode-key check,
and the unchanged root CLI fails the escaped-name round trip. Initial Linux
full validation passed; initial Windows validation failed at the newly exposed
writer bug. All initial results are retained. One later Linux launch stopped
before build/test because the previous temporary build directory was absent;
final validation reconfigured a persistent owned directory.

No inference arithmetic changes. The existing HF bounds pass unchanged; suite
benchmark timings are diagnostic and do not close the external mx floor.
Source hashes, commands, successful/failed logs and review are archived in
[`benchmarks/json-validation-20260920.json`](benchmarks/json-validation-20260920.json).

The user's subsequent performance preference also reopens the earlier CPU
prefill-placement candidate for validation. Its original 0.5% per-case screen
still failed by its recorded rule; that is not proof the tiny observed decode
loss exceeds noise, nor an automatic reason to discard large prefill gains.
The historical table and samples remain unchanged. Further HF, short-follow-up
and matched mx checks are required before adoption.

## Monitored prefill comparison (2026-09-20)

The completed archive contains 580 raw records and identities for all 162 local
final vectors. Archive SHA-256 is
`7e0dcfc4e89d4101617cfe43633244c05f510349a5b87bcc66c3e1025e166431`.
Independent timing, source-integration and Markdown reviews are retained.
The placement experiment remains separate from the CI/version fixes published
on main at `b266650` and `9511a4a`.

Current runtime source `291ce2c` and its four-file placement candidate are
compared with pinned mx `5542318e74` on the same Windows Ryzen 5800X. Shared
Qwen3 Q8_0 model files, six threads, ubatch 128 and F32 KV are fixed. The
primary workload is 215 prompt tokens plus 32 forced decode tokens; follow-up
workloads reuse a fixed prefix and time one or nine suffix tokens plus the
same decode. Loading and prefix setup are outside the phase clocks. This is
token-prefix reuse, not a new interactive chat-template test.

The user explicitly permits normal PC use during timing. One-second CPU,
disk and GPU monitoring records every arm. The prospectively reviewed plan
runs one outer warmup and eight measured rounds, rotating workloads/models
and rotating/reversing the three arms. All 54 blocks/162 processes finish,
including all 48 measured blocks/144 processes. Each process has an internal
warmup; only its second iteration enters the results. No activity-based
exclusion, retry or replacement occurs. All vectors pass and all 66 frozen
manifest files rehash unchanged. Prior stopped preflights remain separate.

Mean throughput below is the arithmetic mean of each round's token rate,
not token count divided by mean time. All eight rounds contribute equally.
Percentage comparisons use the paired per-round ratios reported below;
dividing these mean-rate columns can give a different percentage.

| Model / workload / phase | Production tok/s | Placement tok/s | mx tok/s |
|---|---:|---:|---:|
| 0.6B / primary / pp | 363.042 | 409.215 | 252.223 |
| 0.6B / primary / tg | 39.912 | 40.173 | 39.179 |
| 0.6B / followup1 / pp | 41.231 | 37.796 | 39.679 |
| 0.6B / followup1 / tg | 39.003 | 39.971 | 40.146 |
| 0.6B / followup9 / pp | 201.778 | 167.184 | 155.061 |
| 0.6B / followup9 / tg | 39.818 | 38.294 | 38.191 |
| 8B / primary / pp | 26.810 | 33.740 | 19.213 |
| 8B / primary / tg | 3.823 | 3.741 | 3.609 |
| 8B / followup1 / pp | 3.781 | 3.675 | 3.972 |
| 8B / followup1 / tg | 3.664 | 3.737 | 3.850 |
| 8B / followup9 / pp | 17.535 | 19.795 | 14.106 |
| 8B / followup9 / tg | 3.663 | 3.771 | 3.826 |

The combined interval adds measured prefill and decode. It excludes loading
and prefix setup and does not predict every chat workload or output length.

| Model / workload | Production mean ms | Placement mean ms | mx mean ms |
|---|---:|---:|---:|
| 0.6B / primary | 1411.122 | 1348.866 | 1683.668 |
| 0.6B / followup1 | 870.745 | 833.162 | 833.346 |
| 0.6B / followup9 | 860.384 | 925.716 | 981.805 |
| 8B / primary | 16489.038 | 15437.571 | 20572.681 |
| 8B / followup1 | 9269.490 | 8904.251 | 8654.993 |
| 8B / followup9 | 9401.944 | 9037.245 | 9083.933 |

Paired speed change is `(baseline_ms / candidate_ms - 1) * 100` per round.
Approximate 95% intervals use the paired sample standard deviation and a
Student-t multiplier for seven degrees of freedom. They are descriptive,
unadjusted for multiple comparisons, and do not eliminate systematic bias.

| Model / workload / phase | Placement vs production | Approx. 95% interval | Placement vs mx | Approx. 95% interval |
|---|---:|---:|---:|---:|
| 0.6B / primary / pp | +12.378% | [+1.349, +23.407]% | +61.288% | [+40.684, +81.892]% |
| 0.6B / primary / tg | +0.689% | [-2.752, +4.129]% | +2.863% | [-1.711, +7.438]% |
| 0.6B / primary / whole | +5.090% | [+0.207, +9.973]% | +25.763% | [+18.776, +32.750]% |
| 0.6B / followup1 / pp | -4.955% | [-31.881, +21.971]% | -3.703% | [-20.795, +13.389]% |
| 0.6B / followup1 / tg | +5.314% | [-13.806, +24.433]% | +0.141% | [-5.855, +6.137]% |
| 0.6B / followup1 / whole | +4.930% | [-14.414, +24.275]% | -0.056% | [-6.105, +5.993]% |
| 0.6B / followup9 / pp | -14.125% | [-37.239, +8.989]% | +16.470% | [-24.091, +57.032]% |
| 0.6B / followup9 / tg | -4.283% | [-12.998, +4.433]% | +6.143% | [-22.345, +34.631]% |
| 0.6B / followup9 / whole | -5.330% | [-13.986, +3.326]% | +6.369% | [-22.556, +35.294]% |
| 8B / primary / pp | +25.216% | [+5.807, +44.625]% | +75.863% | [+47.500, +104.226]% |
| 8B / primary / tg | -2.243% | [-5.121, +0.636]% | +5.356% | [-5.337, +16.048]% |
| 8B / primary / whole | +8.860% | [-1.061, +18.781]% | +34.678% | [+19.777, +49.579]% |
| 8B / followup1 / pp | -2.827% | [-12.111, +6.458]% | -7.811% | [-15.425, -0.198]% |
| 8B / followup1 / tg | +4.131% | [-9.955, +18.217]% | -2.707% | [-5.493, +0.080]% |
| 8B / followup1 / whole | +3.871% | [-9.765, +17.507]% | -2.893% | [-5.488, -0.297]% |
| 8B / followup9 / pp | +12.208% | [-3.033, +27.449]% | +38.914% | [+17.544, +60.283]% |
| 8B / followup9 / tg | +3.559% | [-2.650, +9.767]% | -1.321% | [-4.385, +1.742]% |
| 8B / followup9 / whole | +3.820% | [-1.521, +9.161]% | +0.583% | [-2.294, +3.459]% |

Every measured block is activity-flagged. Whole-interval background CPU means
below are percentages of one logical CPU, so 400% means approximately four
logical CPUs. These means weight samples by interval overlap within each arm,
then weight the eight rounds equally. They do not measure DRAM bandwidth.
Adjacent counter brackets can overlap; summed weights can exceed elapsed
duration and are not an exact coverage measure or subsecond CPU attribution.

| Model / workload | Production background CPU | Placement background CPU | mx background CPU |
|---|---:|---:|---:|
| 0.6B / primary | 390.20% | 360.46% | 368.28% |
| 0.6B / followup1 | 389.70% | 417.49% | 380.22% |
| 0.6B / followup9 | 377.98% | 428.19% | 429.51% |
| 8B / primary | 356.68% | 429.44% | 457.98% |
| 8B / followup1 | 502.73% | 488.87% | 489.37% |
| 8B / followup9 | 488.38% | 495.28% | 523.50% |

Protocol deviation: six MSVC builds were later disclosed, approximately 57
sixteen-thread generation invocations and two suites around 13:33-13:52:07
+0300. The original disclosure said 14:00; the correction uses artifact
timestamps, not exact process logs. Both are retained. These jobs violated
the no-competing-agent-work plan; permission for ordinary PC use did not
authorize them. Named compiler/model processes appear in 144 distinct saved
sample/process observations across ten blocks, including warmup. This count
does not identify every affected phase or every missed short process.

Some differences strongly co-vary with load imbalance. For example, paired
combined placement/production speed versus baseline-minus-candidate CPU has
Pearson r=0.971 for the small nine-token follow-up and r=0.926 for the large
primary workload (eight pairs each). These associations are not causal
corrections. No quiet subset is substituted for the complete matrix. Invalid
GPU samples, inaccessible/new processes, unresolved CPU and observer CPU are
retained in the analysis. One-second sampling is coarse for short suffixes;
unknown activity is not zero, and observer cost is not separately bounded.

Assessment: the primary-prefill gains support advancing the small placement
delta to production integration and final-source validation. A minor loss
does not trigger the old isolated 0.5% veto. Follow-up and decode tradeoffs
remain explicit: the candidate's 8B one-token combined interval trails mx by
2.893% in paired mean speed, while primary combined speed exceeds mx by
25.763%/34.678%. This is not universal per-phase parity, a causal gain estimate
or a completed adoption/merge. Placement is still scratch at this checkpoint.

The [analysis and manifest](benchmarks/prefill-monitored-20260920.json) retain
all mean/median rates and elapsed times, paired ranges/deviations/intervals,
load associations, phase activity/unknown counts, vector hashes and both
workload disclosures. The [compressed raw archive](benchmarks/prefill-monitored-20260920-raw.raw-archive.json)
preserves original state, telemetry, stdout/stderr, plans, scripts and the
two current-source stopped preflights; its per-file hashes are in the manifest.
Executable/model/vector payloads remain local with recorded hashes. Existing
HF, long-continuation and callback correctness evidence is linked from STATUS.

## Final prefill placement comparison (2026-09-20)

Final integration `250846a` is compared with published main `bf3b5ea` and pinned
mx-llama.cpp `5542318e74` on the same Windows Ryzen 7 5800X host. All arms use
six workers, ubatch 128, F32 KV and the same 215 prompt IDs plus 32 forced
decode IDs. Follow-up cases restore the prefix outside the clock, then time
1 or 9 new prompt tokens plus 32 decode steps. Model loading is outside the
clock. Candidate timing includes topology queries, placement, all prefill
buffer preparation/microbatches and checked affinity restoration.

The prospective Q8 plan completed all 24 blocks / 72 processes: one outer
warmup and three measured rounds across two models and three workloads.
The separate F32 primary guardrail completed all 4 blocks / 12 processes.
Each process contains an internal warmup and measured record; only the latter
enters the summary. Each measured arm occupies each order position once per
cell. Odd model-order imbalance is disclosed in the plans. All 84 processes
completed and all finite final vectors matched exactly between llmx arms and
across rounds in the same workload. mx has a separate numerical identity.
Both runs rechecked all 79 frozen artifact identities unchanged.

**Protocol deviation:** the other developer disclosed roughly eleven builds
and about 150 model invocations from 16:39 through 17:07 local time, despite
the compute reservation. Q8 ran from 16:46 to 17:18, so this overlaps much of
its warmup and first two measured rounds. The windows are approximate artifact
mtimes, not exact process lifetimes; no PIDs were supplied. The full disclosure
and timestamp correction are retained in the evidence. No sample was removed,
replaced, pooled with the earlier eight-round study, or adjusted for activity.
F32 ran afterward, following the reported stop. Ordinary user activity continued.

Mean rates describe each arm. Percentage comparisons below use equal-weight
paired per-round ratios `(baseline_ms / candidate_ms - 1) * 100`; dividing the
mean-rate columns can give different percentages. Descriptive 95% intervals use
2 degrees of freedom and t=4.30265273, without multiplicity correction. They
do not remove systematic bias or establish parity when they cross zero.

| Model / workload | Phase | Main tok/s | Placement tok/s | mx tok/s |
|---|---|---:|---:|---:|
| 0.6B Q8 / 215+32 | pp | 375.630 | 472.252 | 239.975 |
| 0.6B Q8 / 215+32 | tg | 35.848 | 43.758 | 44.352 |
| 0.6B Q8 / follow-up 1+32 | pp | 46.770 | 39.726 | 46.715 |
| 0.6B Q8 / follow-up 1+32 | tg | 43.162 | 42.675 | 44.891 |
| 0.6B Q8 / follow-up 9+32 | pp | 232.504 | 243.056 | 168.231 |
| 0.6B Q8 / follow-up 9+32 | tg | 45.562 | 43.902 | 41.812 |
| 8B Q8 / 215+32 | pp | 28.411 | 37.737 | 20.630 |
| 8B Q8 / 215+32 | tg | 4.217 | 4.180 | 4.232 |
| 8B Q8 / follow-up 1+32 | pp | 4.117 | 3.264 | 4.296 |
| 8B Q8 / follow-up 1+32 | tg | 4.130 | 3.974 | 4.112 |
| 8B Q8 / follow-up 9+32 | pp | 20.976 | 22.727 | 14.902 |
| 8B Q8 / follow-up 9+32 | tg | 4.136 | 4.164 | 4.390 |
| 0.6B F32 / 215+32 | pp | 423.787 | 481.760 | 390.042 |
| 0.6B F32 / 215+32 | tg | 14.812 | 14.625 | 14.827 |

| Model / workload | Phase | Placement vs main, 95% interval | Placement vs mx, 95% interval |
|---|---|---:|---:|
| 0.6B Q8 / 215+32 | pp | +26.40% [+0.91, +51.89] | +101.31% [+0.54, +202.08] |
| 0.6B Q8 / 215+32 | tg | +29.79% [-67.33, +126.91] | -1.39% [-12.26, +9.49] |
| 0.6B Q8 / 215+32 | whole | +28.81% [-40.46, +98.09] | +37.49% [+9.53, +65.46] |
| 0.6B Q8 / follow-up 1+32 | pp | -15.56% [-66.78, +35.66] | -15.82% [-61.12, +29.48] |
| 0.6B Q8 / follow-up 1+32 | tg | -1.52% [-23.17, +20.12] | -5.34% [-26.23, +15.56] |
| 0.6B Q8 / follow-up 1+32 | whole | -2.03% [-24.89, +20.83] | -5.72% [-27.60, +16.17] |
| 0.6B Q8 / follow-up 9+32 | pp | +5.35% [-10.93, +21.63] | +45.19% [+31.00, +59.38] |
| 0.6B Q8 / follow-up 9+32 | tg | -3.60% [-11.89, +4.68] | +6.43% [-22.78, +35.63] |
| 0.6B Q8 / follow-up 9+32 | whole | -3.16% [-11.50, +5.19] | +8.30% [-20.49, +37.09] |
| 8B Q8 / 215+32 | pp | +32.84% [+28.47, +37.20] | +83.13% [+65.98, +100.27] |
| 8B Q8 / 215+32 | tg | -0.79% [-9.69, +8.11] | -1.10% [-11.02, +8.82] |
| 8B Q8 / 215+32 | whole | +13.56% [+7.05, +20.06] | +34.84% [+24.76, +44.91] |
| 8B Q8 / follow-up 1+32 | pp | -21.83% [-68.72, +25.06] | -24.29% [-83.88, +35.30] |
| 8B Q8 / follow-up 1+32 | tg | -3.59% [-20.31, +13.13] | -3.33% [-20.72, +14.06] |
| 8B Q8 / follow-up 1+32 | whole | -4.39% [-20.63, +11.86] | -4.24% [-22.45, +13.97] |
| 8B Q8 / follow-up 9+32 | pp | +9.16% [-33.03, +51.35] | +52.39% [+8.04, +96.74] |
| 8B Q8 / follow-up 9+32 | tg | +1.04% [-29.33, +31.41] | -5.24% [-24.98, +14.50] |
| 8B Q8 / follow-up 9+32 | whole | +1.44% [-29.52, +32.40] | -2.42% [-23.17, +18.33] |
| 0.6B F32 / 215+32 | pp | +13.70% [+7.92, +19.49] | +23.57% [+15.71, +31.42] |
| 0.6B F32 / 215+32 | tg | -1.26% [-2.90, +0.37] | -1.36% [-3.06, +0.34] |
| 0.6B F32 / 215+32 | whole | +1.27% [+0.34, +2.20] | +2.86% [+1.66, +4.06] |

The combined measurement is prefill plus the fixed 32-token decode, excluding
loading and prefix setup. It does not predict arbitrary chat lengths. Absolute
mean times expose short-prefill overhead that percentages alone can exaggerate.

| Model / workload | Main pp ms | Placement pp ms | Main combined ms | Placement combined ms | mx combined ms |
|---|---:|---:|---:|---:|---:|
| 0.6B Q8 / 215+32 | 576.463 | 455.719 | 1537.278 | 1188.787 | 1637.004 |
| 0.6B Q8 / follow-up 1+32 | 21.433 | 26.795 | 765.915 | 790.309 | 736.897 |
| 0.6B Q8 / follow-up 9+32 | 39.927 | 37.672 | 745.861 | 770.278 | 839.571 |
| 8B Q8 / 215+32 | 7567.917 | 5697.504 | 15161.500 | 13352.868 | 18006.134 |
| 8B Q8 / follow-up 1+32 | 244.091 | 328.296 | 8059.176 | 8443.623 | 8053.161 |
| 8B Q8 / follow-up 9+32 | 433.275 | 400.492 | 8206.856 | 8144.138 | 7898.228 |
| 0.6B F32 / 215+32 | 507.426 | 446.293 | 2667.866 | 2634.445 | 2709.722 |

All measured runs carry at least one activity flag. Observed unrelated CPU
is in percent of one logical CPU (100% = one CPU), not whole-machine percent.
The recorder is excluded by identity. Accessible process sums can be incomplete;
missing or failed CPU providers are represented as unknown, not zero. System
minus observed process CPU is a residual, not attributable background work.

| Model / workload | Main observed CPU | Placement observed CPU | mx observed CPU | Known competing runs, main/placement/mx |
|---|---:|---:|---:|---|
| 0.6B Q8 / 215+32 | 427.6% | 290.1% | 357.0% | 1/1/1 |
| 0.6B Q8 / follow-up 1+32 | 365.8% | 298.6% | 427.4% | 0/0/0 |
| 0.6B Q8 / follow-up 9+32 | 350.2% | 349.1% | 273.6% | 0/0/0 |
| 8B Q8 / 215+32 | 238.9% | 268.9% | 214.3% | 0/0/1 |
| 8B Q8 / follow-up 1+32 | 348.1% | 509.5% | 426.3% | 0/1/0 |
| 8B Q8 / follow-up 9+32 | 348.4% | 343.6% | 252.8% | 1/0/0 |
| 0.6B F32 / 215+32 | 243.9% | 267.4% | 246.8% | 0/0/0 |

The analyzer found 26 known competing-process sample observations in four Q8
blocks, and none in F32. This is not a complete count of the disclosed work:
coarse one-second sampling misses short processes and the name list is finite.
CPU, disk, GPU, recorder and per-phase unknown/flag details remain in the raw
archive and JSON. Interval-overlap weights can overlap each other, so their
sum is not exact temporal coverage. Three-point correlations are descriptive
associations only; they neither correct timings nor establish causation.

The required `tests/perf.py` single-worker smoke passed on both binaries.
Placement is inactive with one worker. These are one-pair diagnostics with
coarse monitoring, not a precise no-regression claim or the real-model gate.

| Single-worker smoke | Main | Placement |
|---|---:|---:|
| Matmul GFLOPS | 42.73 | 38.78 |
| Prefill tok/s | 7816.70 | 7809.50 |
| Decode tok/s | 7561.50 | 7497.00 |

**Assessment: accepted for main under the performance tradeoff policy.**
Primary-prefill gains appear in all three rounds for Q8 and F32. The 8B primary
combined gain versus main is +13.56% [+7.05%, +20.06%]; F32 combined is +1.27%
[+0.34%, +2.20%], including its observed -1.26% decode cost. Q8 follow-up combined
means range from -4.39% to +1.44% versus main and from -5.72% to +8.30% versus mx.
Their wide intervals and workload imbalance remain explicit; they are not
proven upper bounds on cost. The load-confounded 0.6B primary combined gain is
not treated as a precise feature effect. The earlier separate eight-round study
also observed primary-prefill gains, without being pooled into this confirmation.
Independent review found no evidence-integrity or required-correctness blocker.
This scoped decision does not establish universal per-phase parity with mx or
causality free of contention. No token-count cutoff has been inferred.

Final correctness is recorded in
[`prefill-final-validation-20260920.json`](benchmarks/prefill-final-validation-20260920.json):
Windows native 12/12, Linux 11/11, required-HF suites 11/11 each, active-path HF
28/28, six exact follow-up vector pairs and 33-vector F32/Q8 long continuations.
F32 maximum HF logit error is 0.000126362 against 0.001; mean NLL difference is
0.0000006453 against 0.0001. Q8 mean NLL difference is 0.00701182 against 0.01.
Those long checks cover 1,943 prompt tokens plus 32 forced steps on 0.6B, not
full corpus, maximum context or long 8B behavior.

Full final summaries and the disclosed overlap are in
[`prefill-final-20260920.json`](benchmarks/prefill-final-20260920.json).
The [raw archive](benchmarks/prefill-final-20260920-raw.raw-archive.json) retains plans,
runner/analyzer sources, stdout/stderr, activity records, source snapshots and
vector identities. Large model/binary/vector payloads remain local; their hashes
are retained for reproduction. The earlier eight-round archive stays separate.

The raw archive contains 351 records and 84 local vector identities, with every
archived record hash rechecked. Size: 21,327,663 bytes. SHA-256:
`40d5f8330b74a850f652f4d11351319b74818fe38f815f4e2395df4293f0193b`.
Independent review checked all 84 outputs/vectors (12,762,624 finite values),
252 phase activity summaries and 1,092 statistical comparisons. It independently
rehashed 78 unique non-model manifest files; full model rehashes were performed
by each runner. These integrity checks do not remove the disclosed contention.

## Native HF pull checkpoint (2026-09-20)

The `feat/hf-pull` implementation is based on published main `3a61d2b`.
It adds native C++ Hub metadata/quant selection, pinned downloads, verified
cache reuse, bounded parallel byte ranges and aggregate GGUF shard loading.
It changes no model/backend/quant arithmetic. This is a feature checkpoint,
not evidence of all roadmap HF formats or GPU kernels being implemented.

| Check | Windows MSVC | Linux GCC 13.3 |
|---|---:|---:|
| Full native tests | 16/16 | 15/15 with UBSan |
| Required-HF Python components | 12/12 | 12/12 with UBSan |
| Shard/Unicode native fixture checks | 66/66 | 66/66 with ASan/UBSan |
| Native curl transport checks | 58/58 | 58/58 |
| Sharded synthetic HF full-logit cases | 20/20 | 20/20 |
| Maximum sharded HF logit error | 0.00000070 | 0.00000070 |

The sharded HF consumer covers tied/untied weights, one/four workers, all 257
logits, metadata-only first shards, chunked NLL and missing-shard CLI rejection.
The full required suites also retain both real Q8/Q4 tokenizer/logit/PPL gates.
Synthetic perf timings were collected during concurrent validation and are
diagnostic only; they are not a new inference comparison against mx-llama.cpp.

Real public Hub acquisition used `Qwen/Qwen3-0.6B-GGUF:Q8_0`, pinned revision
`23749fefcc72300e3a2ad315e1317431b06b590a`, and four streams. The 639,446,688-byte
file independently matches Python SHA256
`9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`.
A subsequent invocation refreshed metadata, verified and reused the cached file.
Observed command times were 18.00 seconds for acquisition and 2.62 seconds for
reuse, including metadata and hashing. These are single-run diagnostics, not
a serial-versus-parallel speed claim. Ordinary machine/network activity was not
controlled for those timings.

The [checkpoint report](benchmarks/hf-pull-checkpoint-20260920.json) records
commands, terminal exits and source identities. Raw logs, native review reports
and downloaded model remain in the local temporary directory
`llmx-hf-pull-20260920`. Local Windows plain build also passes. All 28 Markdown
files were reviewed, including ASCII and local-link checks. macOS hosted
execution and live gated-repository/controlled credential-redirect checks are
not covered by these local results.

The single-file loader comparison uses identical MSVC C++17 `/O2 /arch:AVX2`
harnesses and the same downloaded model. One planned warmup pair precedes five
measured pairs in alternating AB/BA order; the odd measured count has a 3/2
first-position split. Input hashing warms the filesystem cache. Only
`read_gguf` is timed; complete payload, tensor and metadata SHA256 fingerprints
are computed afterward. All 12 processes match, and all 56 frozen small-file
identities plus the separate model identity pass before and after the run.

| Repeated warm-cache loading | Main headers | Candidate headers |
|---|---:|---:|
| Mean time | 427.246 ms | 428.494 ms |
| Median time | 427.363 ms | 428.079 ms |

Mean observed cost is +1.248 ms. Mean paired speed difference is -0.283%, with
a descriptive 95% interval of [-3.706%, +3.140%]; candidate wins 2/5 pairs.
This small study does not resolve the tiny difference or prove zero overhead.
Six measured runs carry activity flags; every sample is retained. One-second
telemetry can miss bursts during subsecond loads, and disk activity includes
the loader itself. No competing developer workload was identified by the
monitor, which is not proof that every external process was observable.

The [raw archive](benchmarks/hf-pull-checkpoint-20260920-raw.raw-archive.json) contains
139 records, including plans, harness/source snapshots, test logs and activity.
Its 1,165,130 bytes have SHA256
`30edc384b192ab35f7963bac42ae7660a3ad7ab3b4de6092da8e2d676002fb86`.
Every archived record was rehashed after writing. Model/executable payloads
remain local; identities are retained. Root independently recomputed all five
paired statistics and all 12 loaded-model fingerprint comparisons.

## IQ4_XS CPU reconciliation (2026-10-20)

At this 2026-10-20 reconciliation checkpoint, IQ4_XS had read-only CPU decoding and Vulkan kernels in development. The independent native/raw-format checks covered six-bit subscales, lookup codes, finite binary16 scales and signed zero; released-file, raw/chat 16K and final landing qualification were still pending at that dated checkpoint. Whole-block split fixtures and independently frozen narrower-policy budgets were added in the reference checkpoint below. Later local qualification and the approved exact-fixture split-F32 requalification are recorded in the current integration STATUS. The failed historical BF16 qualification and its unapproved budgets are not imported.

`tests/data/baseline_iq4_xs.json` holds freshly generated dense untied, dense tied and MoE references from `python tools/gen_baseline.py iq4-xs --output-dir DIR`, using torch 2.5.1+cpu, transformers 4.55.2 and numpy 2.2.6, one CPU thread, float32 eager attention and independently spec-decoded raw weights. Its SHA-256 is `2758bf587712ace40f5c672087e930a0ec44feb7eaa31b58ad12488c8dd9f6be`.

The shared `tests/block_fixture.py` builder takes block size from the independent type metadata. Its existing 32-value layouts, deterministic draws and packed/decoded hashes remain unchanged; IQ4_XS uses width 256, intermediate width 768, two query heads, one KV head of width 128 and vocabulary 257 so every quantized row contains whole 256-value blocks. Two layers cover embeddings, attention, dense/expert projections and the tied or untied output head, while norms and routers stay F32. The MoE has four experts and selects two; reference generation retains the shared routing-gap refusal.

The `iq4-xs` consumer verifies the packed and decoded hashes before 150 full-vocabulary final-logit comparisons and 12 reset-window NLL checks. Explicit F32 passes on the CPU and Radeon VII: maximum logit errors are 9.41e-6 and 7.80e-6 against 2e-5, and maximum NLL error is 3.48e-6 on both against 1e-5. This is tiny ordinary F32 coverage, not original-weight quality or a released-file gate. The common bound owner now uses the independently frozen `iq4-xs` family data for narrower executed paths. Tensor groups select the separate whole-block fixtures; non-F32 KV requests still report SKIP. Split and narrower-policy candidate qualification remain in progress.

## IQ4_NL CPU fixtures

`tests/data/baseline_iq4_nl.json` holds dense tied/untied and MoE raw-block fixtures generated by `python tools/gen_baseline.py iq4-nl` with torch 2.5.1+cpu, transformers 4.55.2 and numpy 2.2.6, one CPU thread, original F32 weights and eager attention without a KV cache.
The decoded weights come from the independent spec decoder; packed and decoded hashes are checked before the runtime comparison.
`tests/block_fixture.py` owns the tensor layout, deterministic draw order, F32 norms/router and GGUF writer shared by MXFP4, Q5_1, IQ4_NL and IQ4_XS; storage-specific blocks stay in their consumers.
MXFP4's existing fixture API, packed/decoded hashes and golden bytes remain unchanged.

The models have two layers, width 96, intermediate width 160 and vocabulary 257; the MoE uses four experts and selects two.
IQ4_NL covers the embedding, attention, feed-forward/expert matrices and head, with signed ordinary, zero and subnormal scales.
The minimum HF routing gap is 0.0032257649, above the generator's existing 0.0001 requirement.
The consumer checks all 257 final logits for five prompt lengths at five microbatch sizes and two thread counts, plus NLL with reset contexts 4/16: 150 logit cases and 12 NLL checks per policy.
F32 execution paths keep the existing 2e-5 logit and 1e-5 NLL bounds; other policies use only their already frozen completed-path budgets.
The CPU auto and F32 checks both passed with worst reported logit and NLL errors 1.28e-6 and 3.92e-6; this does not qualify real IQ4_NL files or Vulkan.
Evidence is in `docs/benchmarks/iq4-nl-tiny-hf-20261003.json`.

The real 0.6B IQ4_NL file above, SHA-256 `f1b14e28a6de64f21672ddf2c8f24736c389da4c64ebf024b1204f4f43a4fd71`, separately passes the unchanged file-exact consumer on the CPU: 15 calls, 14 completed matrix-path witnesses, all six top-one/top-five orders and all 247 tokenizer IDs match.
The eight NLL checks cover batched/per-token continuous execution and reset windows; maximum deltas are 0.000165150549 / 0.01 continuous and 0.000229428447 / 0.02 windowed.
This historical run uses auto dtype, F16 KV and auto loading, with the tested dirty development executable whose runtime matches checkpoint `d9e8a393`.
It validates the file's own weights, not quantization quality against original HF weights, and changes no acceptance bound.
The initial CPU native-benchmark screen retained all eight calls but used different llmx/reference token histories, warmup and context policies, so it is not the matched performance gate.
Both evidence records and their limitations remain in `docs/benchmarks/iq4-nl-real-cpu-20261003.json`.
The unchanged file-exact references are committed in `tests/data/iq4-nl-file-exact/` and can be checked with the existing consumer:

```
python -X utf8 tests/baseline.py --file-exact tests/data/iq4-nl-file-exact --model FILE --exe EXE --device cpu
```

This retains the file-exact bounds; it does not apply the still-unapproved original-weight quality proposal.
The separate explicit-BF16 tiny check uses the frozen BF16 completed-path budgets, and the native row-class and real-file six-turn prefix-reuse checks are recorded in `docs/benchmarks/iq4-nl-row-classes-20261003.json`.
The same real file passes `tools/server_mix_check.py` on CPU6 with `--fresh-phases --logprobs`, auto dtype, F16 KV, 16 requests and four CLI comparisons.
All completed concurrent/skewed replies and the repeat match standalone IDs, log-probabilities and top-five values exactly; CLI generated text also matches, and four clients leave successfully.
The 32,768-token pool needs no prefix reuse or pause, and every phase and owned child drains.
Commands, full result hashes and limits are in `docs/benchmarks/iq4-nl-server-mix-20261003.json`; this adds concurrency correctness coverage, not a speed or format-release claim.


### IQ4_NL CPU comparison fixture

The comparison fixture is `unsloth/Qwen3-8B-GGUF` / `Qwen3-8B-IQ4_NL.gguf` at revision `a6adef130ffb23ddaf1a62fec9dced968c9bc482`. The file is 4,793,624,384 bytes with SHA-256 `07ffccc29bbbf5e11c608d82269bff77a2580ef3a6d60e84707a9f5af6b2e833`.
This file has no independent IQ4 8B HF or quantization-quality qualification and is not a required hosted download.

`docs/benchmarks/iq4-nl-linux-cpu-20261003.json` retains the calls, commands, source/model/reference identities, activity records and raw-artifact hashes. Both models use four CPU workers, F16 KV, pp512/tg128 and matched seeded histories; decode resets independently rather than continuing the measured prefill. The mx-llama.cpp reference runs its native CPU repack/quantized-activation path, whereas llmx IQ4 products retain F32 activations; physical cache backing also differs despite equal logical capacity. The separate SIMD expansion experiment is excluded from the implementation. Current precision bounds and the pending original-weight quality proposal are unchanged.


## MXFP4 CPU fixtures

`tests/data/baseline_mxfp4.json` pins tiny dense tied/untied and routed raw-block models. `baseline_mxfp4_prompt.json` keeps the same weights with a 128-token context and 39/40/41- and 63/64/65-token texts, covering both measured narrow GPU tile thresholds. The same generator command writes both files; the old short reference must reproduce unchanged. The prompt checks use microbatches 1/3/65 and NLL windows 40/64/128, with the same completed-path bounds. `tools/gen_baseline.py mxfp4` independently decodes their packed weights with the spec decoder before pinned HF computes the logits and NLL. Packed and decoded hashes are checked by the consumer. The original-F32 CPU control keeps the 2e-5 logit bound. Production MXFP4 logits and NLL use the completed execution paths and frozen dtype budgets in `tests/common.py`; all-F32 paths keep 2e-5 logits and 1e-5 NLL. The former 2e-4 weight-based allowance is historical. The server checks its first-token values by strict agreement with a witnessed CLI row independently checked against HF, then compares those logprobs with HF at twice the witnessed logit bound.

`tests/baseline_mxfp4.py --model FILE` checks the pinned 0.6B writer output (SHA-256 `84de98ed82dbcd8ee077731a03806b6861839684916b468569e65e8b26ddce45`) first against file-exact HF, then against original-fp32 model quality: 5/6 top-1, at least 2/5 top-five overlap, mean-NLL differences at most 0.21 continuous and 0.35 windowed. These are the existing file-specific approvals, not relaxed runtime correctness: [approval record](benchmarks/mxfp4-approved-gates-20260927.json). Other models do not inherit them.

The manual file-exact fixtures are `tests/data/mxfp4-file-exact/` and `tests/data/mxfp4-8b-file-exact/`; the latter pins the 8B file with SHA-256 `ebfb5ea2edd1cd6ba5c08a0f31d6c40bb0984a360fe1f694adacb21adfb4d807`. `tests/baseline.py --file-exact DIR --model FILE` consumes them. Neither real file is a hosted download. The separate GPU MoE ranking failure is not waived by this CPU implementation.

## Q5_1 development reference (2026-10-20)

`tests/data/baseline_q5_1.json` holds tiny dense tied/untied and MoE outputs from independently packed and spec-decoded Q5_1 weights. `tests/block_fixture.py` owns the shared fixture layout used by Q5_1, IQ4_NL and MXFP4; the format-specific packers remain in their consumers. Generate with `python tools/gen_baseline.py q5-1 --output-dir tests/data` under torch 2.5.1+cpu, transformers 4.55.2 and numpy 2.2.6. The recorded generation used Python 3.12.13, eager F32 attention and one torch thread, with no GPU or network. The MoE routing-gap guard passed before any candidate comparison.

The same command writes `tests/data/baseline_q5_1_split.json` for tensor groups:
260 vocabulary entries, hidden width 128, four query/two KV heads of width 32
and feed-forward width 256, dense tied/untied and MoE. These shapes split whole
at widths two and four. Ordinary reference values and all packed/decoded hashes
remain unchanged. The split MoE uses all four experts, preventing a rounding-induced
change of selected experts; its minimum routing gap is null because no expert is excluded.
The consumer requests the full reference vocabulary, including reserved entries.

The consumer checks packed/decoded hashes and 150 full-logit plus 12 NLL cases against the frozen Q5_1 family budgets selected by the completed matrix paths; F32-only paths retain the strict F32 bounds. Calibration records 30 measurements per dtype across ordinary/split shapes, three variants and five seeds, with routing changes refused and retained in the record. This is file-exact runtime evidence, not an original-weight quantization-quality approval or released-model qualification. The [dated development record](benchmarks/q5-1-development-20261020.json) preserves the original golden and binary identities and that checkpoint's scoped validation; long-context qualification is recorded separately.

The Qwen3-0.6B Q5_1 GGUF, SHA-256 `10a55cebb3d4d17c89d570de9aab45cb5577584a2deb73cce9f60a5351ef4460`, has its own pinned file-exact HF fixtures in `tests/data/q5-1-file-exact/`. Generation used `tools/gen_baseline.py` from revision `7e26a5ed9af71d9abb349f34a798a02bf80c8d83`, with `python -X utf8 tools/gen_baseline.py file-exact --repo Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --weights-gguf Qwen3-0.6B-Q5_1.gguf --output-dir tests/data/q5-1-file-exact --threads 2`; that revision includes the tied-head fix needed for this redundant-head file. The combined tree includes the published tied-head fix through `b4c381c8d`. CPU and Radeon VII consumers use `python -X utf8 tests/baseline.py --file-exact tests/data/q5-1-file-exact --model Qwen3-0.6B-Q5_1.gguf --exe build-quant-stack/Release/llmx.exe --device cpu` and the same command with `--device vulkan:0`. Both passed all six rankings (top-1 6/6, top-5 set overlap of at least 5 of 5 on each prompt, and identical top-5 order 6/6) and eight NLL checks: maximum absolute NLL deltas are 0.000173 on CPU and 0.000183 on Radeon VII, within the existing 0.01 continuous and 0.02 short-window limits. The [file-exact record](benchmarks/q5-1-file-exact-20261020.json) pins the model, HF snapshot, fixtures, binary identities and logs. HF uses the GGUF's own tensors, so this establishes runtime agreement for that file, not quantization quality against original F32 weights. The [completed 16K raw/chat checks](benchmarks/quant-recovery-depth-20261020.json) meet the existing rule, and fixed-runtime captures retain the passing saved output bytes. No budgets change.

## IQ4_NL split reference (2026-10-20)

`python tools/gen_baseline.py iq4-nl --output-dir DIR` also writes `baseline_iq4_nl_split.json`, using the shared Q5 split layout above: 260 vocabulary entries, hidden width 128, four query/two KV heads and an all-four-expert MoE. The IQ4 consumer selects it for tensor widths above one and retains its existing completed-path bounds. The generator's ordinary/split loop now has one owner for Q5_1 and IQ4_NL.

Generation uses the same pinned CPU HF environment as Q5. Both Q5 reference files reproduce exactly. The ordinary IQ4 reference differs from the historical file by at most 4.77e-7 logits and 4.23e-8 NLL, with identical packed/decoded weights; the previous and shared generator produce byte-identical ordinary output in this environment, so the refactor did not cause that difference. The checked-in ordinary IQ4 reference is preserved. Only the new split file is added; no precision budget changes.

## IQ4_XS split reference and precision calibration (2026-10-20)

`tests/data/baseline_iq4_xs_split.json` holds the same three variants at embedding and intermediate width 1024, four query heads, two KV heads of width 256 and vocabulary 260. Tensor widths two and four preserve whole 256-value quant blocks; the MoE selects all four experts. The ordinary golden and all existing families are unchanged.

The pinned HF environment measures each new family precision on ordinary and split shapes at seeds 12345, 0, 1, 2 and 3, before candidate execution. F16 and BF16 keep 30 stable cases each; int8 keeps 28, with ordinary MoE seeds 1 and 3 retained as refused routing turnovers. The fixed 2x margin gives logit/NLL limits of 0.0585652/0.00599106 for F16, 0.486957/0.0639013 for BF16 and 1.04758/0.175938 for int8. These describe these synthetic fixtures, not released-model error limits. Existing budgets and F32 bounds are unchanged. Exact values, identities and provenance are in [the calibration record](benchmarks/iq4-xs-calibration-20261020.json).

IQ1_S and IQ1_M use a shared ternary dictionary and separate scale/shift
field layouts ([format owner](src/quant-iq1.md)). Read-only CPU/Vulkan inference is supported. Released-file short and raw/chat 16K checks, split, integration, timing and hosted evidence are recorded in [STATUS](STATUS.md).

IQ2_XXS and IQ2_XS have published read-only CPU/Vulkan inference support.
Completed qualification is recorded in [STATUS](STATUS.md); their format owners
are [IQ2_XXS](src/quant-iq2-xxs.md) and [IQ2_XS](src/quant-iq2-xs.md).
