# Continuous integration

The dedicated `Chat workspace` workflow runs the standalone companion and
existing dashboard checks on Windows and Linux, plus the search tools and
deployment checks (`python -X utf8 docker/deploy/test_stack.py`), the dead-code analyzer
and its planted regressions. It requires the real-browser
check with `LLMX_CHAT_REQUIRE_BROWSER=1`; local runs may explicitly skip it if
Chrome/Chromium and Node are absent. The tests use local HTTP fixtures and
temporary storage, not inference or external tools. The workflow runs for the
companion, the deployment's `docker/deploy/`, `docker/compose.yaml`, `docker/compose.build.yaml` and `docker/up.sh`, the release tag names in `docker/release/images.sh`, and dashboard paths and changes to `tests/dead_code.py` on main, pull requests and temporary
`ci/chat-workspace-*` qualification branches. This keeps standalone workspace
qualification independent of the inference build matrix. See the
[companion documentation](../tools/chat_ui/README.md) for commands and the manual
Docker isolation check, which uses an installed image rather than a hosted model.

## Choosing checks by impact

For documentation-only and static dashboard pushes outside the companion scope below, after their focused checks pass, include `[skip ci]` in the commit message to avoid starting the unrelated inference matrix. Do not use this for runtime, API, test or workflow changes. This uses [GitHub's commit-message skip mechanism](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs); it changes no workflow configuration.

On a push to main, the native workflow compares the trees before and after
the entire push. When at least one path under `tools/chat_ui/` or `docker/deploy/`, or `docker/compose.yaml`, `docker/compose.build.yaml`, `docker/up.sh` or `docker/README.md`, changes and
every other changed path is `CHANGELOG.md`, `docs/STATUS.md` or `docs/TESTS.md`, the Chat
workspace workflow checks the companion on Windows and Linux. The native
workflow builds only the CLI and runs the docs and dead-code checks.
Use a regular commit message so both workflows run. A rename across this
boundary, a mixed change, an empty diff or an unavailable base selects all
seventeen native jobs. Gate branches, pull requests and manual runs also select
all seventeen jobs.

During development, select checks by the behavior and inputs touched, and avoid rerunning unrelated gates merely because a commit or rebase changed Git metadata. Carry prior evidence only when the relevant source, tests, fixtures, configuration and build inputs are unchanged; record its tested revision, binary identity and the exact delta. See [AGENTS.md, Merge gates](../AGENTS.md#merge-gates) for landing policy.

A static dashboard presentation change confined to browser HTML, CSS and JavaScript gets syntax checks and focused browser checks for the changed states and responsive layout, plus the `docs` and `dead-code` components. It does not require HF, CPU/device numerical correctness, inference performance gates, or waiting for unrelated hosted inference jobs. A standalone Python collector change gets focused collection, schema and security tests; run protocol integration checks when its health contract changes. It does not require runtime CTest or HF/GPU inference gates. Changes to the health API, server, scheduler or llmx runtime retain applicable host CTest, CPU/server/thread and hosted checks. Model, kernel, device, loader or placement changes retain their correctness and performance gates. Test-only changes rerun the affected tests and checks for changed coverage.

`.github/workflows/ci.yml` runs on pull requests, pushes to `main`, pushes to `gate/<name>` branches, and manual dispatch.
The Vulkan job has a 90-minute whole-job limit for its release build and tests. The linked dead-code check, a second whole build without optimization, is a job of its own beside it with a 60-minute limit, since the two builds in one job reached 90 minutes on a slow runner (Job runs and time limits, below).
`.github/workflows/release.yml` runs only on a version tag and when a release is published; it builds the release's downloads and images ([RELEASE](RELEASE.md)).
`.github/workflows/nightly.yml` runs on every push to `main` on GitHub and rebuilds the `nightly` pre-release in place, a newer push cancelling an older build; a manual run on another branch builds without publishing ([RELEASE](RELEASE.md#the-nightly-channel)).
Both call `.github/workflows/release-build.yml`, which holds the build jobs once: the Linux tarball, the Windows zip, the four images pushed by digest and signed, and the signed `SHA256SUMS`.
A stack of branches about to merge is pushed as `gate/<name>` so these checks run before the merge, and that branch is deleted after it.
Branches are merged locally, so no pull request reaches the workflow, and the gates a branch passes before it merges are run locally and recorded in `docs/STATUS.md`.
A pull request's newer push cancels its older run; every other run has a concurrency group of its own, so each push to `main` keeps its run as the record of that merge and each push to a `gate/<name>` branch keeps its run as the check before it.
Builds and CTest use `--parallel 4`, the hosted runners' core count.
A CTest's time limit (`cmake/tests.cmake`) is at least three times its longest hosted run beside three other tests (Time limits of single tests, below).
The full native run contains eighteen checks:

| Check | Timeout (min) | Coverage |
|---|---:|---|
| CPU (ubuntu-24.04, ctests) and CPU (ubuntu-24.04, suite) | 75 each | GCC, CMake Release; `ctests` builds the target `llmx-outside-suite`, every CTest program and every program the target `llmx-suite` leaves out (`cmake/tests.cmake`), and runs CTest, and first byte-compiles every file in `tests/` and `tools/` and runs every Python tool's `--help`, so a tool broken by a change to the CLI or the tests fails here rather than when it is next run by hand; `suite` builds `llmx-suite` and runs the synthetic tests and benchmark smoke, so the two jobs together compile every program |
| CPU (windows-2022, ctests), CPU (windows-2022, suite) and CPU (windows-2022, plain) | 120 each | MSVC, CMake Release, the first two as on Ubuntu; `plain` builds with `build.bat`, runs the synthetic tests and benchmark smoke on that binary without the components that never run llmx, and holds its version to that of a CMake build of `llmx` |
| CPU (macos-15-intel, ctests), CPU (macos-15-intel, suite) and CPU (macos-15-intel, deepseek4) | 180 each | Apple Clang, CMake Release, as on Ubuntu, the suite without the components that never run llmx; `deepseek4` builds `llmx` and that component's test program and runs the component, about half of the suite's time there, and `suite` runs the others |
| CPU (Linux UBSan, ctests) and CPU (Linux UBSan, suite) | 90 each | GCC 14 undefined-behavior checks, including mixed-tensor float alignment, in two jobs beside each other: one builds the CTest programs (target `llmx-ctests`, `cmake/tests.cmake`) and runs CTest, the other builds the binary and the programs the Python suite runs beside it (target `llmx-suite`) and runs the suite with `--require-tools`; GCC 14 is the compiler of `docker/Dockerfile`'s image, beside the runner's default GCC 13 in the ubuntu job |
| CPU (Linux TSan) | 75 | GCC 14 with ThreadSanitizer, address randomization off as its memory layout needs on the runner's kernel: the `http` test, whose listener is closed from another thread while its accept loop runs, `notes`, whose lines one thread queues and another writes, `backend-errors`, whose CPU workers come late to jobs their caller has finished, `server-passes-cpu`, the scheduler's passes in flight over CPU stages, `server-spec --flash-only`, whose disk case fails when two threads record on one device, and `arch-deepseek4 --held-room`, a pass formed while a held pass's rows are laid on another thread; the six binaries run without CTest, whose timeouts are set for uninstrumented builds, and a report fails the job |
| Vulkan backend (build, Linux) | 90 | The backend and every shader compiled with `-DLLMX_HAS_BACKEND_VULKAN=ON`, the headers and `glslc` from the LunarG repository, pinned there since the distribution's compiler is older than the shader extensions the kernels use and has not been retried; CTest with `vulkan-float-controls`, which checks float-control metadata without a device, plus `backend-vulkan`, `mxfp4-vulkan`, `q2-k-vulkan`, `q3-k-vulkan`, `vulkan-lifetime` and `vulkan-quantization`, which skip without a device; `vulkan-float-controls-device` also skips without a device and submits each intercepted module's exact words to real `vkCreateShaderModule`, then destroys the created module while retaining fake pipeline/teardown checks; this checks module creation, not pipeline acceptance or numerical execution; `vulkan-buffer`, whose fake device supplies every Vulkan call, needs no loader and runs; then the Python suite with `--require-tools` on the CPU path (`--device cpu`) of the Vulkan-enabled binary, the build Linux GPU users make |
| Dead code in the linked binaries (Linux) | 60 | `tests/dead_code.py --linked`: every target built at -O0 with the Vulkan backend, the headers and `glslc` from the LunarG repository as in the Vulkan job, and the functions the executables keep held to `tests/data/known_findings.txt` |
| ROCm backend (build only, Linux, ctests) and ROCm backend (build only, Linux, suite) | 150 each | The backend and its kernels compiled with `-DLLMX_HAS_BACKEND_ROCM=ON`, in two jobs that share the programs as on Ubuntu (`llmx-outside-suite` and `llmx-suite`) and the GPU targets of the Linux default list, each target in one job (The Linux ROCm build cut in two, below), the headers and the compiler from AMD's apt repository pinned at ROCm 7.2.1 (`hip-dev`, `rocm-device-libs`), the release the backend is checked with on an MI50; in `ctests` the CTest `hip-first-call` runs over a runtime library without a device and `rocm-watches` over a model of the runtime's list, and no other test runs, since no hosted runner has a ROCm device, and `rocm-runtime` and `backend-rocm` are the hand check (docs/STATUS.md); in `suite` the `docs` and `dead-code` components run over that build; 27 and 35 minutes in the first run with both |
| ROCm backend (build only, Windows) | 120 | The ROCm backend compiled on Windows; no test runs, since no hosted runner has a ROCm device |
| HF reference (CPU, gate) and HF reference (CPU, suite) | 120 each | Linux build of `llmx-suite` plus the seven pinned gate models, the five Qwen3-0.6B files and the two Qwen3.5-0.8B files: tokenizer, logits, continuous/chunked PPL, and the real-model server checks on the Qwen3-0.6B Q8_0 (limits, uncapped requests pausing, a prompt paused while prefilling, prefix reuse over a conversation, clients leaving, a chat turn, the tokenize routes against `llmx tokenize` and `llmx detokenize` on the tokenizer golden's texts and `messages` against the chat template goldens); the suite's HF chat and thread replies run here as in every CPU job. `gate` runs the `baseline` component (`--only baseline`), then the same again with f32 caches, `llmx-split-check` on the Q8_0 over two CPU backends, and many users through the server on the Q8_0; `suite` runs every other component (`--skip baseline`), so none is left out by both. No CTest: the Ubuntu job runs it on the same sources |

The `dead-code` and `docs` components read the tree and `reference-generator` tests the Python reference tools; none of them runs llmx, so the macOS job and the Windows job's `build.bat` pass leave the three out (`run_tests.py --skip`).
Every other job that runs the Python suite starts it with the dead-code and stale-docs checks, and every build makes an unused function of one translation unit, or an unused local, a compile error (AGENTS.md, Dead code and stale docs).
Every build also refuses a narrowing conversion in braces, which GCC and MSVC alone only warn of, so a Linux or Windows build finds it before the macOS job does.

The native `half-weights` test checks CPU F16/BF16 storage widening and products against independent finite-value decoding and F32 controls, under F32, F16, BF16 and int8 activation policies. The Python component compares 24 dense/MoE, tied/untied and storage/microbatch combinations through full-vocabulary captures and 64 greedy tokens with exactly widened F32 models. Its tool uses auto activation dtype and auto loading with F32 KV; incompatible requested dtype/load-mode settings and unavailable device weight kernels are explicit skips. The Vulkan native test checks finite half embeddings and products against widened F32 controls; device qualification is tracked in STATUS. These checks do not qualify real-model speed or replace the independent HF components.

The `q2-k` Python component creates synthetic dense/tied and MoE fixtures from independent raw Q2_K blocks and compares them against committed HF references. Reference generation is separate; the consumer needs no HF packages. The native `q2-k` CTest checks field-level decoding, embedding, row and tile products, wider-F32/BF16 execution paths, and bit identity for Q2_K matmul and routed products at extents assigned to the same backend row class. It also checks shared attention row-class identity. CPU and Vulkan row-class checks have completed; the optional `q2-k-vulkan` test reports actual row/tile dispatch witnesses and skips only without a device. Q2_K has no writer.

The `nvfp4` component uses shared independent raw-block dense tied/untied and MoE HF fixtures, in ordinary and whole-block split shapes. Alongside the existing 300 full-logit/24 NLL short-fixture checks, it adds 216 logits/24 NLL comparisons per selected topology at prompt lengths 63, 64, 65, 127, 128 and 129, with 64- and 129-token windows, over ordinary and split fixtures; `tools/gen_baseline.py nvfp4 --output-dir DIR` generates both reference sets, retaining seed 12345's routing refusal and using stable seed 12346. F32-only matrix paths remain strict; the unchanged prospective NVFP4 F16 family budget applies only when completed `matrix-paths` diagnostics witness `f16`, not merely because the device supports that path. The scaled cases exactly repack the same effective weights with `.scale` sidecars; they do not establish scaled released-file support; native `nvfp4`/`nvfp4-vulkan` coverage and qualification status are recorded in [the checkpoint](benchmarks/nvfp4-first-checkpoint-20261025.json), with CPU F32 and Radeon F16 prompt checks recorded in [the prompt checkpoint](benchmarks/nvfp4-prompt-crossover-20261026.json); GPU split execution of this consumer remains pending.

The `tq1-0` and `tq2-0` components use paired raw-block dense tied/untied and MoE fixtures through the shared tiny-HF owner, selecting whole-block split references for tensor groups. `tools/gen_baseline.py tq --output-dir DIR` prepares both formats and shapes. Pinned HF generation is complete for all twelve fixtures. The F16/BF16 family budgets were frozen from 120 independent reference rows before narrowed candidate comparisons. Ordinary CPU and Radeon VII F32, auto, BF16 and int8-request fallback comparisons pass. CPU tensor-split HF checks pass at widths 2 and 4. TQ1_0 and TQ2_0 landed at 55a115a05. STATUS records the completed Vulkan split, released-file and MI50 checks, including the approved one-position baseline exception for the two pinned default-chat files. Hosted runners do not execute GPU kernels. Existing F32 bounds apply to F32 paths, and narrowed paths use their frozen completed-path budgets. Neither format has a runtime quantize writer.

The `low-bits` native test checks the Q1_0 and Q2_0 CPU decoders against independent packed-field oracles across finite binary16 scales, then checks their generic CPU products. `low-bits-vulkan` adds embedding and row/tile dispatch checks when a Vulkan device is available. The Python component compares dense tied/untied and MoE fixtures for both types against independent HF references through the shared block-fixture consumer, with 150 full-logit cases and 12 NLL checks per type. `python tools/gen_baseline.py q1-0 --output-dir DIR` and `q2-0` prepare separate ordinary and split references; `raw-blocks` and `roundtrip` consume independent Q1/Q2 block decoders. Neither type has a quantize writer. Q2 current-main qualification is complete; historical released-file evidence retains its original source and binary pins. Exact fixture allowances are in PRECISION; Q1 and Q2 qualification are tracked separately in [STATUS](STATUS.md).

The `q3-k` Python component compares synthetic dense/tied and MoE fixtures against an independent HF reference. `tools/gen_baseline.py q3-k` produces the reference artifacts; the consumer reads their recorded outputs and metadata without HF packages. The native `q3-k` CTest checks every finite F16 scale decode, embedding and the six matrix-call forms against independent oracles, fallback witnesses, and Q3_K matmul/routed row-class identity; optional `q3-k-vulkan` checks actual F32, block-int16 and BF16 row/tile dispatch when available and skips without a device. Those focused components are part of the qualification evidence, but do not by themselves establish released-file quality or performance. Q3_K is read-only. On Vulkan integer-dot profiles, F16/int8 rows and eligible prompt tiles use the existing block-int16 activation twin; other profiles retain wider F32. Explicit F32 retains original inputs, and BF16 rounds inputs through the existing precision owner. The 16-token Python fixtures reach the packed rows but do not qualify the integer prompt tile; longer retained released references and native threshold checks cover that tile separately. The Qwen3-0.6B Q2_K file contains both Q2_K and Q3_K tensors, and the published qualification covers that mixed file; detailed checks and limits are in [STATUS](STATUS.md). The separate Q3_K_S file is not in the hosted gate.

The `iq4-xs` component checks CPU and Vulkan IQ4_XS support through the shared IQ4 decoder and matrix owners. Local format/native, policy, split, released-file and depth qualification is complete; exact-head hosted CI passed and the format is published read-only. The narrowly approved F32 exception applies only to the exact split-MoE fixture identity with all F32 matrix-path witnesses; it does not change other F32 limits. IQ4_XS has no writer. Combined Q2/Q3 validation remains separately tracked in STATUS.
The linked dead-code job builds every target at -O0 with every inline function emitted and links each executable with `--gc-sections`, so the functions only tests keep show; it runs beside the Vulkan job and reports whatever that job gives.
A finding fails its job unless `tests/data/known_findings.txt` lists it, with how often it occurs and a reason, and a listed finding that no longer occurs, or occurs another number of times, fails it too.
Every CTest a CPU build registers runs in every job's "Backend tests" step but the HF jobs', which build the suite's programs alone, so the KV cache, placement, HTTP layer, server UTF-8 repair, prefill-scope, log-probabilities, server-resume (as its three tests), server-passes, job-threads and server-passes-cpu (as its four parts) checks are covered on all three platforms and under UBSan.
`http`, `notes`, `backend-errors`, `server-passes-cpu`, `server-spec` (its `--flash-only` cases) and `arch-deepseek4` (its `--held-room` cases) also run under ThreadSanitizer in the TSan job, which builds only those six.
The Vulkan-only CTests run in the Vulkan job alone, where `backend-vulkan`, `mxfp4-vulkan`, `vulkan-lifetime` and `vulkan-quantization` skip without a device.
`vulkan-offsets` and `vulkan-placed-bindings` bring a recording driver of their own there, and `vulkan-placed` runs on Mesa's software device, which the job installs; a step of its own runs that test once more, since CTest takes its skip for no failure and the step does not.
That job then runs the Python suite on the CPU through the Vulkan-enabled binary, where the `cli` component finds no device and checks that a Vulkan device is refused rather than run on the CPU.
The Python suite's `server` component starts `llmx serve` on the synthetic dense and MoE models in every CPU job, the MoE model's prompts alone against four at a time and the dense model's tokenize routes against `llmx tokenize` and `llmx detokenize` on text beyond ASCII, special tokens' text and an empty text, and on the real Q8_0 fixture in the HF job.
What no hosted job establishes is device behaviour: the Vulkan job proves the tree compiles, and the kernel tests run by hand on the MI50s and, for Vulkan device code, the Radeon VII, recorded in `docs/STATUS.md`. On a device a landing checks one real file against HF, the Qwen3-0.6B Q8_0 under ROCm, beside tiny fixtures; the performance floors and the other files' HF checks are run only where a change's record says so (Known gaps, below).
No self-hosted runner is planned: the Linux machine runs other work, and the gates on the cards stay by hand on both platforms.
On that machine, `docker/Dockerfile` carries the driver and the compiler and takes the cards through `/dev/dri`, and inside it the whole CTest suite, `backend-vulkan` included, passes on an MI50.

The layer split is covered on the CPU.
The `placement` CTest, in every job that runs CTest, splits a model over two and three CPU backends, among them a pipelined prompt of five chunks, which reuses pass slots and handoff buffers, its rollback when a backend on the last stage fails, and a history recomputed by class as a paused request's resume recomputes it.
It also runs passes of different sequences in flight through the pass API over two, three and four CPU backends at S, S + 1 and 2S pass slots for S stages, in random order and with a failed pass, against each sequence run alone.
The Python suite's `split` component, in every job that runs the suite, runs `llmx-split-check` 126 times against one CPU backend, at ubatch 1, 3 and 16 with f16 and f32 caches: on the tiny F32 models, tied and untied, over two CPU backends, the tiny MoE model over two and three, the three tiny models of each of MXFP4, IQ4_NL and IQ4_XS over two, the tiny qwen35 models of Hv = Hk and Hv = 3 Hk over two and four, a layer a stage, whose first and third stages keep only a recurrent state, and a synthetic Q8_0 model over two, its decode steps also recomputed by class, the Q8_0 model's histories long enough that each run also recomputes from a fork at a block, which the component requires; the tool keeps no checkpoint for a model that keeps a state, so it recomputes that model without a fork.
Its `decode-probe` component runs `llmx-decode-probe` on the tiny F32 model and on a model of four tokens: the greedy path and a step off it, malformed fixtures refused by entry, and a vocabulary smaller than the five ids the tool lists.
The `device-reference` component runs `llmx-model-logits` to capture full logits for the shared numerical criterion (Device versus CPU numerical checks, below).
CMake builds all three tools in every configuration with tests (the default), and those jobs pass `--require-tools`, so a tool missing beside the executable fails the job rather than skipping.
The Windows job's second run, on the `build.bat` binary, which has no tools beside it, leaves the flag off.
The HF `gate` job also runs `llmx-split-check <Q8_0> <excerpt> cpu cpu,cpu 8 64` on the real Qwen3-0.6B Q8_0 over the 247-token perplexity excerpt: every position through the prompt path, the prefill in four 64-token chunks pipelined over two CPU stages, 8 greedy steps, the prompt and steps recomputed by class, whole and from a fork at a block, a decoding sequence beside a fresh prompt, and passes in flight at two, three and four slots, bit for bit against one backend.
Splits over GPUs are run by hand on the Radeon VII and the MI50s.

The HF `gate` job ends with `tools/server_mix_check.py` on the Qwen3-0.6B Q8_0 on the CPU, `--requests 8 --cli 2`, prompts cut from `tests/data/wiki.test.raw`: eight requests of 120 to 12000 characters each give their ids alone, then all at once, then skewed, the long prompts landing while others decode and every fourth client leaving mid-stream, and the first two give the same text through `generate --temp 0`.
It is the only hosted check of long prompts landing on a real model's server while others decode, with clients leaving mid-stream among them.

The CPU backend currently uses x86 intrinsics, and CMake enables AVX2/FMA/F16C.
The kernels use them with no runtime check, so that binary does not run on older CPUs.
Intel macOS is intentional; ARM and a portable scalar build are not covered.

The Vulkan backend has its build job above; a job that runs its kernels
needs a device, which hosted runners do not have. Actual GPU numerical and
performance results require the corresponding hardware; compilation alone
does not establish backend correctness.

HF acquisition adds four offline native targets: Hub manifest/hash,
Hub cache/multi-stream assembly, curl child-process/response handling, and GGUF
shards. It also runs a sharded synthetic F32 consumer against committed HF
logits/NLL in the Python suite. These require no internet access or real curl
installation; the native transport test supplies a fake child executable.
Live downloads still require curl 8.4+ and separate network integration checks.

Each HF job runs `tools/fetch_test_models.py`, a standard-library downloader that takes the entries of `tests/data/fixtures.json` marked `gate`, by their revisions and SHA-256 digests.
Downloads are verified before entering the HF snapshot cache.
The HF jobs cache those snapshots between runs, with a key `tools/fetch_test_models.py --key` derives from the pins of the models it downloads alone, so a change to a check or a bound in `tests/baseline.py`, or a model pinned ahead of the gate, keeps the cache.
Both HF jobs restore the cache before the fetch and, when the key missed, `gate` saves it right after its fetch, once every file is verified, so a run that fails later still keeps its downloads.
Restored files are still SHA-256 checked on every run.
Cold or invalid cache entries are downloaded from the pinned revision.

The downloader makes at most five attempts for HTTP 408/429/500/502/503/504
and transient connection/read failures. Backoff is 30/60/120/240 seconds;
valid `Retry-After` and HF `RateLimit` reset headers can extend each wait to
at most 300 seconds. A longer server wait fails with a clear diagnostic,
rather than retrying early. Permanent HTTP failures, local file errors and
SHA-256 mismatches fail immediately. Failed attempts remove temporary files;
only a complete verified download replaces the destination.

The three `ctests` CPU jobs, both UBSan jobs and both HF jobs also run `python -X utf8 tests/fetch_models.py`: seventeen offline tests cover throttling, reset headers, retry exhaustion, interrupted reads, cache reuse/replacement, checksum rejection and permanent failures, and which pins a run downloads and hashes into the cache key.
These tests use tiny independent bytes and simulated network responses; they do not download models or replace the real HF reference checks.
At `b266650` all fifteen passed on Linux, including a real HTTP response parser test for premature EOF, and the downloader before it reproduced the single-request 429 failure.

`--require-baseline` makes
missing fixtures fatal, preventing a green numerical job made entirely of
skips. Test execution does not install torch, transformers or HF packages.
The ordinary CPU jobs can skip real-model checks because their fixtures are
absent; the separate HF job supplies that coverage.
The qwen35 pretokenizer is held to HF in every job all the same, with no model: the `tokenizer` component writes a file from `tests/data/baseline_tokenizer_qwen35.json` and requires HF's ids for its 42 texts and one id for each of the 7 control tokens only the GGUF files add.

For device coverage, `run_tests.py --require-device-types Q8_0,Q4_K` makes a selected backend's refusal of any named weight type fail its component instead of being skipped.
Names are the case-sensitive storage names in `tests/spec_decode.py`, comma separated; empty or unknown names are usage errors.
The shared `device_lacks_kernel` helper owns this policy, for both early model refusals and backend matrix/embedding refusals.
Without this option, unsupported device types still skip; types not named keep that behavior too.
Naming a type does not prove a component exercised it, require missing model files, change architecture or cache skips, or change native CTest's driverless skips.
Use it with `--device`, the components that exercise the required types and `--require-baseline` when real fixtures are required.

The Python suite also checks reference-generator argument safeguards and that the requested commit, float32 dtype and eager attention reach the HF loader.
The dtype calibration tests check that matrix inputs are rounded then widened, routers and norms are excluded, hooks are removed on failure, the torch/transformers pins are enforced, and an existing output is preserved. They use test doubles; reproducing the frozen budget uses the separate pinned HF environment described in `docs/PRECISION.md`.
It checks that the qwen35 tokenizer golden keeps every merge its texts reach and gives the added tokens the files' types, that a tokenizer file with another SHA-256 is refused, and that the committed golden holds the generator's texts, commit and digests.
Every qwen35 reference passes one check of its environment, whose doubles refuse another torch, transformers or tokenizers version and the packages HF would run in place of its torch functions.
For the tiny qwen35 goldens it checks that the generator loads in float32 with eager attention from local files and refuses unused keys other than `mtp.*` and `model.visual.*` and any missing key; and it maps the committed Qwen3.5-4B `dt_bias` values onto the 4B GGUF's through the tiled order `tests/qwen35.py` owns for the writer and both references, bit for bit.
For the layered qwen35 reference it checks the tool's arguments, that it runs in that environment check, its refusal of checkpoint keys it cannot map one to one onto the model, its float32 step count, that the committed Qwen3.5-0.8B whole-model and Qwen3.6-35B-A3B four-layer records show every input's logits and every parameter equal to HF's full forward at the same depth, and that the 9B, 27B and 35B-A3B goldens hold the generator's texts, windows, versions and routed experts implementation; `reference-consumer` runs their consumer over simulated passing, refused and failing outputs.
These use standard-library test doubles; CI does not generate new HF goldens or download larger models.
The `qwen35` component holds the tiny qwen35 and qwen35moe files to HF on the CPU in every job, and reports SKIP, not PASS, only on a device whose backend refuses the architecture's ops, or when `--cache-type` asks for a type other than f32.
The ordinary suite includes `q2-k`, `q3-k`, `q5-0`, `q5-1`, `half-weights`, `bf16-tile`, `iq4-nl`, `iq4-xs`, `dead-code` and `docs`, the source and Markdown checks, `arch-boundary`, which holds the runtime to naming no architecture or tensor, `qwen35`, `raw-blocks`, the spec decoders' checks, `server-load`, the load tool's self-test, `tensor-split`, the tensor split against its HF fixtures, and `reference-consumer` rejection tests for 8B fixture tampering, malformed or out-of-bound numerical output, wrong model identity and failed launches, and a passing 8B run over simulated outputs that must have 41 checks with each NLL case scored in both modes.
These tests use small committed JSON fixtures and doubles, without 8B inference.
Default real-model downloads are the five pinned 0.6B GGUFs, Q8_0, Q4_0, Q5_K_M, Q4_K_M and UD-Q8_K_XL, and the two pinned Qwen3.5-0.8B files, Q8_0 and Q4_K_M.
Five additional Qwen3-0.6B fixtures have `gate` false: BF16, IQ4_NL, IQ4_XS, Q2_K and Q3_K_S. BF16, IQ4_NL, IQ4_XS, Q2_K and Q3_K have read-only inference implementations, but these additional files are not part of the hosted gate. BF16 has a local comparison against the independent F32 file; IQ4_NL and IQ4_XS have local released-file checks. Q2_K/Q3_K release qualification is complete, including the mixed-file checks; see STATUS for scope and limits. Hosted download-gate inclusion and broad original-weight quality approval remain separate.
The mixed Q2_K file contains 84 Q3_K tensors and passed file-exact, server, default/F32 raw/chat 16K depth and selected split checks; final landing qualification is recorded in STATUS. Q3_K_S is not marked `hosted`; adding it requires an explicit download-gate change. The supported BF16, IQ4_NL and IQ4_XS files remain outside the hosted gate.
The job downloads and requires every gate model, so `tests/baseline.py` refuses a gate model not marked `hosted`; adding any file to the gate must preserve that contract.
Three qwen35 files are pinned too, each naming the `qwen35` family: the two Qwen3.5-0.8B files marked `hosted` (Q8_0 and Q4_K_M, 1.34 GB), and the Qwen3.5-4B Q4_K_M, checked by hand with its bounds.
Both 0.8B files are in the gate with their bounds in `tests/baseline_qwen35.py`, so the HF job downloads and requires them and checks them at 512-token windows in both of its passes.
The Q4_K_M's own quantization moves HF's top-1 on two of its eight rankings, so it is held first to its committed file-exact goldens at the Q8_0 file-exact bounds and then to its own quality bounds against its model, which the user approved for its SHA-256 alone (`docs/STATUS-2026-09.md`).
The `baseline` component checks the qwen35 files of the gate, reports one as skipped when it is absent and as one skip line on a device whose backend lacks the architecture's ops, and leaves the files outside the gate to be run by hand.
Every entry names its family. The cache key follows the fixture pins; the F16/Q8 mixed UD-Q8_K_XL fixture joins the four existing Qwen3-0.6B files and the two Qwen3.5-0.8B files, so the HF job downloads and requires seven gate files.

The separate 8B consumer requires an existing model and a new output directory:

```
python -X utf8 tests/baseline_8b.py --exe build/llmx --model path/to/Qwen3-8B-Q8_0.gguf --output-dir hf-8b-review
```

Use `--exe build/Release/llmx.exe` for MSVC.
It verifies model/fixture hashes, records executable identity, commands and failures in `report.json`, saves raw output beside it, and never downloads or skips a missing model.
Frozen bounds require exact token IDs, top-1 agreement and top-5 overlap 5/5, counting the boundary swaps the HF baseline rule of `docs/TESTS.md` allows, with absolute NLL deltas <= 0.01 continuous and <= 0.02 windowed.
Each NLL case is scored twice, in batched passes and with `--per-token`, as in `tests/baseline.py`, so a run has 41 checks.
Top-10 output must be finite, sorted, unique-ID and within absolute magnitude 100; `tests/baseline.py` holds the 0.6B outputs to the same validators at its own bounds.
This optional run is outside default CI; see [ASSETS](ASSETS.md#optional-qwen3-8b-hf-consumer) for reference provenance, the verified Linux cache path and the limits of short-excerpt coverage.

Every job checks that `--version` and the usage banner agree with the release version, then runs the small F32 HF fixture without downloads.
Its deterministic weights are generated locally; committed HF float32 logits/NLL cover tied and untied embeddings, matrix tails, multiple physical batches and thread counts.
The same fixture checks that `logits --file` prints what the inline prompt does, and holds the rows `logits --last` and `--then-ids` print to its HF bound at their positions.
Those rows are printed once each, and the ones printed over passes of five tokens or after a head continued by `--then-ids` are the bytes the same positions print in one pass.
`bench --model` with `--seqs 2` runs on it and reports the token counts of its prompt and batched decode tests: two sequences need two cache blocks where the model's context fills one.
The `cli` component checks that the builds without the Vulkan backend, and the Vulkan job's build, which finds no device, refuse a Vulkan device rather than run on the CPU, and that `info` lists a synthetic model's architecture, layer count and tensors.
It also checks that the CLI's usage errors exit with status 2 and the command's page on stderr, before any model file is opened.
It shows every help page without a model, and checks that each command takes every flag its page lists, refuses a second value for it in any of its spellings, takes a switch given twice, and refuses the flags its page does not.
The UBSan jobs make misaligned in-memory tensors a test failure.
The three `ctests` CPU jobs and the UBSan job for CTest also run CTest for JSON syntax/Unicode/numeric boundaries and string escaping, GGUF structure, custom alignment and loading failures, Qwen model configuration and required tensor/storage layouts, grouped kernels, the qwen35 layers' CPU ops and the qwen35 module's refusals, plan and state rules (`arch-qwen35`, and `arch-qwen35-fit` for its fit cases), worker failures, chat rendering against transformers' own renderer, sampling, log-probabilities, KV storage, the automatic worker count's reading of the CPU quota and the available host memory's reading of the memory limits, plus the Python HF follow-up fixtures and CLI thread-control checks, which hold the automatic count to the one the test reads itself.
The Python suite's `roundtrip` component in these jobs checks the Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS and MXFP4 decoders bit for bit against the spec decoders of `tests/spec_decode.py`, each on raw blocks that reach every scale, min, high bit and nibble, Q8_0's and Q4_0's under the negative scales quantize never writes, so those readers are covered without a real model.
The native `iq4-nl` test adds independent IQ4_NL/IQ4_XS finite-scale/code decoding and exact CPU products against widened F32 controls. Vulkan-enabled builds also register `iq4-nl-vulkan`, independent finite-scale embedding and product checks with actual integer/wider-path witnesses and row-class identity; it skips with status 77 without a device. The Python `iq4-nl` component also runs in the existing suite jobs, comparing dense tied/untied and MoE models with committed independent HF references at the existing witnessed-path bounds. It needs no HF packages or model download in CI; a device without the type skips unless IQ4_NL is required. The reference-generator component holds all 24 model variants in the eight existing MXFP4, Q5_0, Q5_1 and IQ4_NL ordinary/prompt/split reference files to their packed and decoded golden hashes after extension of the shared builder. These registrations do not add IQ4_NL real files to the hosted HF download gate. The locally qualified released-file evidence and the separate original-weight quality proposal are recorded in STATUS.
The `iq4-xs` component covers dense tied/untied and MoE raw-block fixtures in ordinary and tensor-split shapes, with whole 256-value blocks in each shard at widths two and four. It shares the deterministic builder and pinned HF generator with the existing block formats. Full-vocabulary logits and reset-window NLL use the F32 bounds of 2e-5 and 1e-5 when completed matrix paths are F32, subject only to the exact IQ4_XS split-MoE fixture-identity exception documented in PRECISION. The IQ4_XS CLI fixture consumer passes its golden identity; device-reference and raw-capture consumers remain strict for IQ4_XS. Narrower paths use the independently frozen `iq4-xs` family budget. Non-F32 KV requests skip. Current qualification status is recorded in STATUS. No hosted job regenerates the HF JSON.
Its `raw-blocks` component checks the spec decoders themselves, those of F16, BF16, IQ4_NL, IQ2_S, IQ3_S, IQ4_XS, MXFP4, Q2_K and Q3_K included, against values computed from each format's fields and the sign each zero takes.
Every job that runs the suite with `--require-tools` installs numpy 2.4.3 first, so raw-blocks also holds the spec decoders' numpy form, which makes the file-exact references and the MXFP4 fixture, to the pure form, and fails rather than skips without numpy.
Those jobs install jinja2 3.1.6 and the markupsafe 3.0.3 it needs beside it, with which `reference-consumer` renders a chat template through `tools/chat_depth_input.py`; without jinja2 that one test is skipped, or fails under the flag.
The suite itself needs only the standard library, and without numpy and that flag raw-blocks skips those checks and says so.
The combined five-job workflow first ran on published runtime `08351b0`.
[Run 35512421834](https://github.com/mxxm-t/llmx/actions/runs/35512421834)
passed ordinary Ubuntu and required HF, but exposed three portability issues:
Windows short-path spelling in a test, UBSan scalar-tail contraction in an
exact oracle, and macOS subnormal-number conversion in the JSON parser.
Repair `851d375` resolves those issues. Its [complete hosted run](https://github.com/mxxm-t/llmx/actions/runs/35512954742)
passes all five jobs, including the full required-HF suite and the actual macOS
and Windows runners. The initial four-job result above covers the older tree.
The historical reconciled release `08351b0` passes all ten native tests, all fifteen downloader cases
and all eleven required-HF Python components on Windows MSVC and WSL GCC 13.3.

Hosted jobs pass `--no-perf-floor`: `bench` must still run and report finite,
positive throughput, but the workstation-specific floors are disabled.
The synthetic regression test pins one CPU worker to preserve the workload
used to establish its local floors; automatic counts are tested separately.
Hosted timings are diagnostic. The performance gate against mx-llama.cpp
still requires matched hardware, model, quant and workload; see ROADMAP #8.

To reproduce locally:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
python -X utf8 -m compileall -q tests tools
python -X utf8 tests/fetch_models.py
python -X utf8 tests/run_tests.py --exe build/llmx --no-perf-floor --require-tools
python -X utf8 tools/fetch_test_models.py
python -X utf8 tests/run_tests.py --exe build/llmx --no-perf-floor --require-tools --require-baseline
python -X utf8 tests/run_tests.py --exe build/llmx --require-baseline --cache-type f32 --only baseline
python -X utf8 tests/dead_code.py --linked build-linked
build/llmx-split-check <Q8_0 fixture> <excerpt> cpu cpu,cpu 8 64
python -X utf8 tools/server_mix_check.py --exe build/llmx --model <Q8_0 fixture> --text tests/data/wiki.test.raw --requests 8 --cli 2
```

The Ubuntu job also runs each `tools/*.py` with `--help`.
The Vulkan job runs the suite with `--device cpu` on its build, `-DLLMX_HAS_BACKEND_VULKAN=ON`.
The linked dead-code check, a job of its own, needs Linux, GCC, GNU ld, binutils, CMake, the Vulkan headers and glslc.
The Q8_0 fixture is `baseline.find_fixture(baseline.BASELINE_MODELS[0])`, under `~/.cache/huggingface/hub`, and the excerpt is the `text` of `tests/data/baseline_perplexity.json` written to a file as it is, which the HF job's "Q8_0 fixture path and perplexity excerpt" step does.

For MSVC, use `--exe build/Release/llmx.exe` and `build/Release/llmx-split-check.exe`.
Omitting `--no-perf-floor` preserves the existing local timing floors.
`build.bat` still builds the root `llmx.exe`, which remains the Windows test runner's default.

Actions are pinned to commit SHAs, checkout credentials are not persisted,
and workflow permissions are read-only. Jobs run on hosted machines; this
workflow does not expose the GPU machines to pull-request jobs.

After the hosted runs succeed, the stable check names above can be
required for `main`. Branch protection is a separate repository setting;
adding this workflow does not enable it automatically.

CTest also covers synchronous text delivery before the next model step and split UTF-8 bytes, plus loader progress, truncated reads and consumer exceptions.
`cli-output` observes flushing through the actual CLI emitter with a controlled stream buffer, without wall-clock timing assertions.
It also runs the CLI's number readers and token id lists over every malformed form they refuse.
Python chat checks keep progress on stderr and compare follow-up replies to the HF goldens with progress enabled and disabled. Quiet chat must print exactly one dtype record on stderr, and server health must report the dtype requested by the test command, including suite overrides.

The reported [run at d6e00e0](https://github.com/mxxm-t/llmx/actions/runs/35498190148)
failed while fetching the Q8_0 fixture with HTTP 429, before HF tests ran.
Retry/cache handling addresses that download failure; persistent service
throttling can still exhaust the bounded retry policy and fail the job. The
[updated hosted run](https://github.com/mxxm-t/llmx/actions/runs/35510681421)
passed all four jobs, including fixture downloads and required HF checks.

The independent build-identification release at `9511a4a` also passed its
[four-job hosted run](https://github.com/mxxm-t/llmx/actions/runs/35511296680).
These public releases are merged into the published runtime without removing
its native, HF or UBSan checks. The three `ctests` CPU jobs, both UBSan jobs and both HF jobs run the
offline downloader checks.

## Landing gates

`tools/landing_gate.py` runs a landing's gates on a built tree, and fails unless every step it was given passes.
It runs where it is started: the containers, cards, locks and models are the caller's, and one start takes the steps one image and set of cards can run.
The build directory must hold `llmx` and all its tools, and the binary must report `--revision` from a clean tree.
`cuda-sass` reads only the targets a build compiles, and a kernel may spill on one of them alone, so `ctest:ctest-cuda` refuses a build without sm_86 or without sm_120, the targets of the cards llmx is timed on.
The step `docs` and a suite step that runs it need a full clone: without git history, or with a shallow one, a check that compares commits can pass on nothing, so the gate fails (docs/TESTS.md, The skip rule).
The image needs Python with numpy and jinja2, git that reads the tree (`safe.directory` where it is mounted), and CTest 3.21 or later for the steps that run it.

| Step | Device | What it runs |
|---|---|---|
| `ctest:ctest-cpu`, `ctest:ctest-rocm`, `ctest:ctest-vulkan` | none, four ROCm devices, one or more Vulkan devices | the build's whole CTest under the skip rule (docs/TESTS.md, The skip rule) |
| `ctest:ctest-cuda` | none | the CUDA checks that need no card, on a build whose `LLMX_CUDA_ARCHS` names 86 and 120 |
| `suite:cpu` | none | the suite, with every tool |
| `suite:rocm` | `rocm:0` | the suite |
| `suite:rocm-int8` | `rocm:0` | the suite with `--dtype int8` |
| `suite:rocm-pair` | `rocm:0,rocm:1` | `qwen35`, `deepseek4` and `inkling2` over two devices at width 1 |
| `suite:rocm-width2` | `rocm:0,rocm:1` | the suite at tensor width 2 |
| `suite:vulkan-server` | `vulkan:0` | the suite's `server` component |
| `repeat:BINARY` | the binary's | a test binary `--repeat` more times |
| `ids` | each cell's | the outputs of `--main` against the candidate's, per `--cell`; nothing to compare is a failure, and a difference keeps both outputs |
| `docs` | none | the `docs` and `dead-code` components |

A `--cell` is `"MODEL DEVICE[,DEVICE...] DTYPE [kinds=KIND,...] [--flag ...]"`, and both arms take its flags, such as `--tensor-width 2 --kv-tokens 4k`.
A kind is `logits`, `per-token`, `generate`, `lookup`, `shortN` (the logits after the prompt's first N words) or `idlN` and `idpN` (the logits after the ids of `--ids-dir`'s file `idsN`, in batches and one by one, for files whose tokenizer reads no text); without `kinds=` a cell compares all but the last two.
A generation is compared by its whole text and its ids, a logits listing by every line but the timed ones.
`--shards N` runs each suite step as N `run_tests.py --shard K/N` processes at once on the step's devices (docs/TESTS.md, The skip rule): each writes `STEP.K.txt`, the step's log gathers each part's exit status, verdicts and gate report, and the step passes only if every part does.
A width-2 suite (`suite:rocm-width2`) is refused with `--shards` above 1 and runs as one part, since the parts start tensor groups on the same cards at once and their sums give up waiting for their peers.
`--machine CLASS --machine-skips FILE` names the machine's class and the file outside the tree that has the `may` lines of that class (docs/TESTS.md, The skip rule).
The suite gates that run `baseline` need `LLMX_BASELINE_GGUF` to name an existing `Qwen3-0.6B-Q8_0.gguf`, and the ROCm ones of those a Hub cache with the two `mmproj-BF16.gguf` files of the `vision` component.

Off unless a landing that touches prompt, cache or attention code names them: `--long-prompts 2048,16384`, which adds generations from prompts of those lengths to each `ids` cell, and the step `long-context`, which runs `tools/long_context_check.py` on one model and device.
That step is a device-against-CPU check: it holds a device to its own repeat and its tokens to llmx on the CPU, and is no comparison with HF.
Timing, the speed matrix and builds are not part of it.

A landing that must leave compiled kernels as they are compares them with main's by `tools/code_compare.py`, `shaders` for Vulkan and `cuda` for CUDA (docs/TESTS.md, Compiled-code compare).
The kernels a change means to alter are named before the compile and judged by their code.
Any other kernel is GREEN, or is RED for a text of changed source and passes its device gate on every target with such a row; every other RED and a VOID stop the landing.

## Mirror runs

The owner's mirror server (`admin/llmx`) has one act_runner, Linux only that serves the Ubuntu 24.04 label, so a Windows or macOS job there would queue forever.
Each job of `ci.yml` and `chat-workspace.yml` therefore carries `github.server_url == 'https://github.com' || github.event_name != 'push'` in its `if:`, and the `scope` job also requires the GitHub server URL.
On the mirror a push starts no job, a pull request or a manual run starts them, and the `cpu` matrix (`ci.yml`) and the `workspace` matrix (`chat-workspace.yml`) hold their Ubuntu entry alone, chosen by `fromJSON` on the same server URL.
On GitHub the server URL is `https://github.com`, so every job keeps its previous condition and both matrices keep all their entries.
`release.yml` is unchanged: its tags are pushed to GitHub only.

Each HF job's limit is 120 minutes: run 46466684373 was ended at 90 in its last step with every step before it passing, when the two were one job.
Each macOS job's limit is 180 minutes: run 49036314913 was ended at 120 in the suite's last components with every check before them passing.

## Known gaps

What neither the hosted jobs nor the landing gates run by themselves:

- No device kernel runs in a hosted job: the Vulkan tests find no device, the ROCm jobs run no CTest, and CUDA is not built there.
- No gate compares a 16k sequence with file-exact HF: Qwen4-35B-A3B's check, `tools/depth_gate.py`, is run by hand (docs/TESTS.md, Real-model checks by hand). `tools/long_context_check.py` is a device-against-CPU check. For the 27B Q8_0 the tree has no such check: `tests/baseline_qwen35.py` ends at 4096-token windows, and `tools/gen_layered_reference.py depth` runs the checkpoint's weights rather than the GGUF's and nothing compares llmx with what it writes (`hf_depth_top1` in `tests/common.py` is the rule). For Inkling `tools/inkling2_file_reference.py run` and `compare` exist and are run by hand, but a row whose router ties HF does not follow is no valid comparison: on the chat 16k row HF in float32 and float16 already differ by 0.0224 in mean NLL, against the 0.02 bound.
- The hosted suites' checkout is shallow, where a file's last commit is the oldest one fetched, so a check that compares commits cannot tell there: the `docs` component's table check prints that it was not checked, which fails no hosted job.
- A test that checks nothing but prints a line passes, whatever time it takes: many real tests take 0.00 to 0.02 s, so only silence, an unlisted skip line or a missing test is a fault.
- No gate runs the suite with `--dtype bf16`, or a whole suite on a Vulkan device.
- Speculative decoding on real weights is checked with `--drafter lookup` on the 0.6B and 0.8B files alone; embedded, DSpark, DFlash and DFly2 drafting are checked on tiny files.
- `rocm-isa` needs no card, and no hosted job runs it.
- `backend-cuda` and the CUDA tiles run only on a card started by hand.
- The `vision` component runs the encoder on the CPU when the suite has a device list, so at tensor width 2 no encoder runs on a device.
- Tensor widths 3 and 4 and layer splits over GPUs are compared with main's ids at most, not with a reference.
- The `perf` floor and the timing tables are enforced by no hosted job.
- The 27B, 35B, Inkling, MiniMax, DeepSeek and vision files have no HF check on a device in a gate.
- README's `Illegal instruction` and `http: bind to` cases are in no test, and `llmx pull` meets only a stand-in for curl.
- The server's startup, exit and disk-keep checks skip on Windows, which has no SIGTERM.
- On a tensor group the `chat` component takes its expected reply from its own first run, and `split`, `tensor-split` and identity cells compare llmx with llmx, so an error both sides share passes.

## Reading hosted failures

Use the run's `head_sha` to identify the tested commit, then list its jobs and read the failed job's log:

```
gh api repos/mxxm-t/llmx/actions/runs/RUN/jobs
gh api --allow-escape-sequences repos/mxxm-t/llmx/actions/jobs/JOB/logs
```

Capture the second command's output and strip terminal control sequences before displaying excerpts. Without that flag, `gh` can refuse a readable log because it contains escape sequences; that refusal does not establish a GitHub permission failure. Annotations from steps without a failure-output helper may identify a failed step only by exit status; even bounded CTest excerpts do not replace the full log.

### Reading a failed job without a login

The log needs a login, the check run's annotations do not.
After each non-cancelled `Backend tests` step, the CPU and Vulkan jobs and the UBSan job for CTest run `tools/ci_annotations.py build --outcome <step outcome>`. On failure it reads names from `Testing/Temporary/LastTestsFailed.log` and adds a bounded tail excerpt from each matching `Output:` block in `LastTest.log`. It skips the CTest `Command` and `Directory` headers; captured test output itself is passed through. Output is capped at 2,200 characters per test, eight failures and 8 MiB of log input. Missing, malformed or truncated logs produce a diagnostic annotation only when CTest failed; on success, a missing failure list is normal.
The helper also preserves the `::notice title=CTest times::` annotation with times of `cache-scenario`, `server-resume` and `arch-qwen35-fit` (by name prefix) from `CTestCostData.txt`, and gives one `::warning title=CTest near its time limit::` line with the tests that took 70% of their limit or more, the limits read from the build's `CTestTestfile.cmake`, or a `::notice title=CTest time limits::` line when it read no limit there. It uses `continue-on-error`, so its result cannot change the CTest step's outcome.
The suite runs with `--annotate` and prints one `::error title=Suite components failed::` line naming the components that failed.
When a component raises an exception, its traceback appears under the component name in the test output. The runner continues with the remaining components.
The focused `tests/test_ci_annotations.py` fixture test covers success with no failure list, malformed lists, multiple output blocks, missing logs, bounded excerpts, tests at, over and under 70% of their limits, the indented lines of a Visual Studio build, a build without readable limits and workflow-command escaping.
The annotations are read without a credential:

```
curl -s https://api.github.com/repos/mxxm-t/llmx/commits/SHA/check-runs
curl -s https://api.github.com/repos/mxxm-t/llmx/check-runs/ID/annotations
```

The first lists the commit's check runs with their conclusions and `id`s, the second gives a check run's annotations, whose `title` and `message` carry the names and, for CTest failures, bounded output excerpts. Other annotations may only identify a failed step and its exit status; they do not replace the log.

Use an existing authenticated `gh` session, or supply an existing Git credential as `GH_TOKEN` only in the child process environment. Do not print the credential, put it in command arguments or save it in the evidence. A successful read of one run does not establish that a different commit passed.

## macOS Intel timeout (2026-10-03)

The [half-weight job at 325479c9](https://github.com/mxxm-t/llmx/actions/runs/37112245232/job/111172258256) was cancelled during the Python suite. Its check annotation says "The job has exceeded the maximum execution time of 25m0s"; the build and all 38 native tests had passed, with no observed test assertion failure. The [preceding main job at d9c37b07](https://github.com/mxxm-t/llmx/actions/runs/37109015725/job/111163128251) passed in 14m15s.

| Stage | Previous main | Half-weight head |
|---|---:|---:|
| Build | 3m56s | 15m08s |
| Native checks | 3m21s, 37 passed | 6m28s, 38 passed |
| Python suite | 6m13s, passed | Cancelled after 2m42s |

Both jobs used macos-15 image 20260824.0482.1 and AppleClang 17.0.0.17000013 on different hosted runners. The added half-weight native test took 5.32s. Common native tests rose from 200.69s to 382.12s, while dead-code rose from 18.8s to 35.4s and docs from 15.0s to 22.4s. Broad runner slowness is plausible, but no machine telemetry establishes its cause or excludes additional build cost.

The finite 40-minute macOS limit allows for the observed 21m36s build/native work plus about 11m50s if the earlier complete Python suite takes the common-native 1.90x time. Setup and cleanup bring that estimate to about 35 minutes, leaving roughly five minutes of margin. This is a scheduling estimate, not a measured completed run. Windows remains at 20 minutes and ordinary Linux CPU at 15; no test, assertion, individual test timeout or retry policy changes. The cancelled attempt remains incomplete. The timeout correction at [59d7e14b](https://github.com/mxxm-t/llmx/commit/59d7e14b75364dd11cd520d21dfcc49ea801484e) passed all seven jobs in [CI 37115070878](https://github.com/mxxm-t/llmx/actions/runs/37115070878) and is published on both main refs; that run validates the workflow correction, not the cancelled half-weight integration.

The full logs, check annotations and all native durations remain in `.tmp-half-release-20261003/ci/macos-cancelled-111172258256/`. The annotation JSON has SHA-256 `3a05e83d61338ae9fd58df8f5e814dcb5ffa89488591351d500909b901ba0794`; the full stage/native comparison JSON has SHA-256 `ab8a4014b35eec691b8cc03279fb973a844bca88fc7cc38d9e77df590fd72c06`.

## Exact reduction test compilation

Every target, the CLI and the tests alike, is built without implicit floating-point contraction on GCC/Clang, including AppleClang (`-ffp-contract=off`, docs/BUILD.md).
Explicit SIMD FMA and `std::fma` calls remain fused, and nothing else is.
The `backend-group` test's bitwise oracle for the prompt's three-, two- and one-column float dots takes every product, the tail's included, as an explicit FMA, so a kernel matches it only if the kernel's tail is written as FMAs too.
That is the rule the kernels keep (`docs/src/backends-cpu.md`): a tail written as `v += a * b` rounds its product alone, and before the build turned contraction off, GCC 14 under UBSan fused it in one column kernel and not in another, which gave a prompt row different bits by its place in the batch.

The reference-generator path test checks an absolute path and filesystem
identity, so Windows short names such as `RUNNER~1` and their long names are
accepted as aliases. A real short-name regression checks this when available.
JSON parsing accepts a fully consumed finite nonzero result with absolute magnitude at or below
minimum normal even when the standard library sets failbit for underflow.
Malformed input, overflow and underflow to zero still fail; boundary cases run
in the native JSON test on every platform.

## Prefill scope coverage

CTest includes `prefill-scope` on all platforms. It checks synchronous caller
ownership, stable pool participants, error draining/reuse, and allocation plus
microbatch boundaries with generated tied/untied F32 fixtures. Windows also
runs `prefill-placement`: active real topology when available, real fallback
otherwise, and synthetic topology/failure cases even on small hosted runners.
These checks do not require a real model or establish performance.

CMake registers the native tests; `ctest --test-dir build -N` lists the configured build's set. Windows additionally registers `prefill-placement`, and a build with `LLMX_HAS_BACKEND_VULKAN=ON` adds `backend-vulkan`, `vulkan-buffer`, `vulkan-lifetime` and `vulkan-quantization`.
The buffer test runs on a fake device that supplies every Vulkan call, so it needs no loader; the lifetime test opens a device and intercepts transfers for ownership checks, including failed padded-cache invalidation.
It also substitutes five kernel creation failures to check cleanup/retry, and runs two real diagnostic-query cases for failed creation and idle-before-destruction.
Query cases skip on a device without diagnostic timestamps.
None replaces the kernel or HF gate.
At placement release `3c5d4b9`, Windows 12/12 and Linux 11/11 passed locally.
That release also passed all five hosted jobs in [run 35516912422](https://github.com/mxxm-t/llmx/actions/runs/35516912422), including the new native targets on Windows, macOS Intel, Linux and Linux UBSan, plus the required HF job.
The earlier `851d375` pass predates these added tests.

## Device versus CPU numerical checks

`tools/check_device.py` applies the quantization plan's shared CPU/device criterion, implemented beside `top5_overlap` in `tests/common.py`.
Before comparing storage, it requires matching actual matrix-path sets in every phase. Missing or invalid witnesses and cross-activation-policy captures are refused, including control calibration; differing device counts or selected dtype names are allowed when the executed path sets agree. A cross-policy diagnostic does not qualify storage correctness.
It supplements the independent HF gate; it does not measure quantization loss against original weights.
Choose an existing weight type on the same model or architecture as the control before measuring the candidate:

```
python tools/check_device.py --exe build/llmx --model candidate.gguf --control existing-type.gguf --device vulkan:0 --output device-check
```

The new output directory retains model, binary and fixture hashes, command lines, exit codes, complete raw logits and `report.json`, including failures.
The control and candidate must be different model files of the same architecture; each is run on CPU and the selected device with the same cache type and ubatch.
Their metadata includes the actual storage types, so the control's existing-type provenance can be checked against its pinned file.
The control runs first and supplies the maximum full-logit gap separately for the batched and per-token paths; the candidate may not exceed those limits.
The control measures those limits: its ranking, NLL and greedy disagreements are retained in the report, but are not extra candidate acceptance requirements. Both captures must still be complete, finite and internally valid.
Every acceptance check below applies to the candidate; calibration is an internal caller role, not a user-selectable waiver.
Both paths compare every position of the pinned HF excerpt: top-1 agrees wherever the CPU top-two gap exceeds the existing 0.1 margin, top-5 agrees with that margin, and mean NLL differs by at most 0.01.
NLL scores each next token, leaving the final row unscored; that final row still participates in ranking and full-logit checks.
Both models also take 64 argmax steps after one prefill, without stopping at EOS; CPU and device IDs must agree before the first CPU near-tie.
After that point their histories may differ, so later logits are retained and checked for finite values and correct argmax IDs, but not compared numerically across histories.

`--cache-type` chooses f16 (default) or f32 for both sides; `--ubatch` defaults to 512.
`--n-cpu-moe` offloads that many expert layers beside the device, or all with -1; CPU reference calls always use 0.
The capture uses six CPU threads and accepts a device list through the normal placement owner.
There are no unsupported-device skips and no automatic downloads.
Naming a file as the control is not independent evidence of its prior HF validation; the gate record must retain that evidence too.

The caller uses `llmx-model-logits` beside the CLI, built by CMake with tests.
Its arguments are `MODEL IDS OUTPUT_PREFIX DEVICE CACHE UBATCH CPU_EXPERTS [SHARES]`; the optional final comma-separated whole-number proportions pin the layer split through the loader, for example `1,1` for two equal shares. Omitting them keeps automatic placement.
It writes native binary32 rows in token-ID order for the batched excerpt, the per-token excerpt and the greedy continuation, plus metadata on stdout.
It calls the existing loader and model APIs; it implements no loading, placement or numerical policy.
The `device-reference` suite component checks the shared criterion with planted numerical faults and malformed rows, then checks the capture against the independent tiny F32 HF fixture, Unicode paths, malformed IDs, cache/ubatch/share refusals, explicit-share capture equivalence, incomplete captures, a full comparison and a damaged logit outside the top ten.
A missing tool fails with `--require-tools`, and otherwise the component reports SKIP after its criterion tests.
These tests use the CPU and tiny models; passing them does not establish large-model or GPU correctness.

## CPU MXFP4 coverage

Hosted CPU jobs run the native `mxfp4` test and the Python `mxfp4` component against committed independent HF fixtures, including its original-F32 activation control. `roundtrip` checks raw MXFP4 decoding against the spec decoder, `split` adds dense tied/untied and routed fixtures, and `server` checks their first-token HF log-probabilities and concurrent/streamed consistency. Real MXFP4 files are manual checks; hosted jobs do not download them. Vulkan builds add native F32/BF16 and direct F16 row/tile checks and can run the independent HF fixtures when the device has the required optional properties. The MXFP4 component also checks committed 39/40/41- and 63/64/65-token prompt references across microbatches, so its dense cases cross both measured narrow prompt-tile thresholds. Unsupported devices still refuse at load and skip explicitly unless the type is required. STATUS records the released dtype qualification, its hosted run and the separate device evidence; hosted runners provide no GPU execution gate.

### Dtype dispatch witnesses

The raw-logit tool now writes `dtype` and `matrix_paths` beside its captures. Each of the batched, decode and greedy phases records one activation-path list per participating backend, consumed after that phase completes. The current capture test uses those lists through `tests/common.py`'s `hf_bounds`; F32-only work keeps the original logit and NLL bounds even when the selected policy is narrower. Missing evidence, an unknown path, block-int8, or a path incompatible with the selected policy is refused. The real-model acceptance bounds are unchanged. The capture reader accepts old metadata for retained historical comparisons, but such metadata cannot select a calibrated tiny-fixture bound.

The native dtype test checks evidence against its distinguishing F32/BF16/block-int16 arithmetic and over K-quant widths 3840, 4096 and 4352 in dense, grouped and routed calls. The Vulkan test checks all six matrix operations against a unit-weight row with inputs whose float, 8-bit and 16-bit results differ. Each measurement clears the evidence before the next. The shared tiny-fixture consumers now use the completed CLI witness, including dense, MoE, MXFP4, sharded and Qwen3.5 checks. Server MXFP4 checks compare the served values with the witnessed CLI row before applying its HF allowance; health alone supplies no execution witness. The legacy MXFP4 bound is removed. The dtype implementation is released; model/depth qualification and measured performance tradeoffs are recorded in STATUS.

## Time limits of single tests (2026-12-13)

CTest ran one test at a time until 2026-12-13 and runs four at a time since.
The [trial run](https://github.com/mxxm-t/llmx/actions/runs/49072200535) of that change, all jobs passing, against the gate run of the same code before it ([49051205778](https://github.com/mxxm-t/llmx/actions/runs/49051205778)), in minutes:

| Check | CTest before | CTest after | Build before | Build after | Job before | Job after |
|---|---:|---:|---:|---:|---:|---:|
| CPU (ubuntu-24.04) | 13.7 | 3.7 | 20.7 | 18.9 | 45.9 | 33.1 |
| CPU (windows-2022) | 23.3 | 7.8 | 21.4 | 27.4 | 84.8 | 77.2 |
| CPU (Linux UBSan) | 16.2 | 7.1 | 37.2 | 47.3 | 66.3 | 73.0 |
| CPU (macos-15-intel) | 24.4 | 11.1 | 25.2 | 31.3 | 95.2 | 83.1 |
| Vulkan backend (build, Linux) | 13.8 | 3.8 | 23.1 | 22.2 | 61.2 | 49.5 |

The builds differ by the runner alone, up to 10 minutes between the two runs.
The macOS suite took 39.3 minutes in place of 44.3 without the three components that never run llmx, and the Windows job's second pass 13.3 in place of 15.1.

A test beside three others takes longer, so each limit below three times the longest time of the trial rose to at least that:

| Test | Longest in the trial (s) | Where | Limit before (s) | Limit now (s) |
|---|---:|---|---:|---:|
| server-passes-cpu | 452 | macOS | 600 | 1500 |
| server-resume | 241 | macOS | 300 | 900 |
| server-spec | 230 | Windows | 300 | 900 |
| server-resume-cache | 205 | Windows | 300 | 900 |
| cache-scenario | 133 | macOS | 300 | 420 |
| shard | 62 | macOS | 120 | 240 |
| placement | 56 | macOS | 120 | 240 |
| file-reader | 49 | macOS | 60 | 180 |
| arch-deepseek4 | 37 | macOS | 90 | 180 |

Every other test ended within a third of the limit it had, and none of those changed.

## Job runs and time limits, history (to 2026-11-23)

The original four jobs passed in the [initial hosted run](https://github.com/mxxm-t/llmx/actions/runs/35440893448) at `ec74308`.
Local Windows MSVC and WSL Linux GCC CMake builds of `ec74308` also passed the suite with both HF fixtures it then had required.
Workflow lint and negative checks for corrupt downloads, missing fixtures and invalid throughput passed at that commit.
The Linux job ran 19 min 48 s of its 20 on the landing run of main 185e64592 (run 39103232546: build 5.8 minutes, native tests 11.4, suite 2.3) and was then ended at 20 minutes in the suite on a branch that adds three seconds to its native tests, every step before passing (run 39106474409, fix/host-give-back-line: build 6.1, native tests 11.4, the suite cut after 2.4); 30 leaves that run half its time again, and no test or check changes. Before that it ran 14 min 36 s of its former 15 on main 758ef1394 (run 37957020622) and 14 min 25 s and 14 min 18 s on main dbe150cc4 and edc5dc766 (runs 37965132739 and 37965776970), within a minute of its limit on all three, and was then ended at 15 minutes in the suite, every step before passing, on a branch whose tests add a minute to CTest (run 37956141135). The Windows job ran 23 min 46 s and 24 min 5 s on main a0922bb62 and 07c21c6ee (runs 37778710464 and 37743681404), and was then ended at its 25 minutes twice on a branch that added no time to it, every step passing, the second time after its last step (runs 37778848475 and 37785016981); its build takes 6 minutes, the native tests 9 and the suite 6 and a half, and no test or check changes. Its 35 minutes then ended it on the gate branch of the cache audit's fix set at 90e20b26d (run 38993523741, 2026-10-17), every step before passing: the native tests took 19 min 17 s and the suite 7 min 35 s, and the plain build and test was cut after 49 s; 60 leaves that run, about 40 minutes whole, half its time again, and no test or check changes.
On 2026-10-24 the ordinary Ubuntu CPU job budget rises from 30 to 45 minutes. The [prior completed run](https://github.com/mxxm-t/llmx/actions/runs/40007693183) took 26 min 46 s: build 7 min 2 s, native tests 13 min 57 s and Python tests 5 min 17 s. The [IQ1 gate attempt](https://github.com/mxxm-t/llmx/actions/runs/40024496810/job/120657137840) then exhausted the 30-minute job budget after its build and native tests passed in 9 min 53 s and 13 min 59 s; Python tests were cancelled after 5 min 59 s. GitHub explicitly reported the whole-job maximum, not an individual test timeout. The extra 15 minutes leaves headroom for that workload without changing checks or per-test limits; the full cancelled suite duration is unknown. The [dated record](benchmarks/ci-ubuntu-job-budget-20261024.json) preserves both attempts; the earlier 15-, 20- and 30-minute limits above remain historical.
The macOS job's limit was 120 minutes until 2026-12-13. Its earlier 60-minute budget was based on the following observations. Its 40 minutes came from the retained [timeout comparison](#macos-intel-timeout-2026-10-03). On 2026-10-12 it ran 30.8 and 34.4 minutes on two branches an hour apart (runs 38302937657 and 38302937729), with builds of 5.1 and 7.3 minutes, native tests of 15.6 and 15.3 and suites of 9.5 and 11.3. In the same hour a third run (38302937599) drew a runner whose build took 12.3 minutes, and was ended at 40 minutes in the suite, about a minute from its end, every line it had printed a pass. That job would have taken about 41.5 minutes, so 60 leaves the slowest run seen close to half its time again. Individual test timeouts and checks are unchanged.
On 2026-10-24 the macOS whole-job budget rises from 60 to 90 minutes. The [prior completed job](https://github.com/mxxm-t/llmx/actions/runs/40007693183/job/120599714432) passed in 58 min 10 s. The [IQ1 gate attempt](https://github.com/mxxm-t/llmx/actions/runs/40024496810/job/120657137828) passed its build in 12 min 49 s and native tests in 22 min 48 s, then reached GitHub's explicit one-hour whole-job maximum during the Python suite after 23 min 21 s. Its final job duration was 60 min 6 s including cancellation and cleanup. Ninety minutes adds headroom without changing checks, retries or individual test timeouts; the unfinished Python results remain unknown. Other job budgets are unchanged by this amendment. The [dated record](benchmarks/ci-macos-job-budget-20261024.json) preserves both attempts; earlier macOS budgets remain historical.
On 2026-11-17 the macOS whole-job budget rises from 90 to 120 minutes, as Windows has, and the HF job's from 75 to 90. The [prior completed run](https://github.com/mxxm-t/llmx/actions/runs/43877585932) took 77 minutes on macOS (build 17, backend tests 23, suite 36) and 69 on the HF job. On the landing run [43946188789](https://github.com/mxxm-t/llmx/actions/runs/43946188789) macOS was ended at 90 minutes twice in its suite with every printed line a pass, after a 26-minute build and 25 minutes of backend tests, and the HF job was ended at 75 minutes in its last step on the first attempt and passed in 48 on the second. No check, retry or individual test timeout changes.
The TSan job's limit was 40 minutes until 2026-12-23: the cache stack of 2026-10-19 adds piece-time's cases to `server-passes-cpu`, and its thread tests reached the 25-minute limit on gate run 39300438326 with every other job passing; no test or check changes.
On 2026-12-23 the TSan job's limit rises from 40 to 75 minutes, as the ordinary Linux job has. Runs of that day took 21 to 40 minutes on runners of different speed, and gate run 51431637918 was ended at 40 with `server-passes-cpu` still going on, its requests about 1.35 times as slow as in run 51417790821, which passed in 32.
The UBSan job became two on 2026-12-24, 90 minutes each. As one job it built 109 programs and was ended at 90 minutes in its suite in runs 51450069030 and 51484880892, with builds of 61 minutes and CTest of 7 to 8; run 51476150236 passed in 74, with 49 for the build, 7 for CTest and 18 for the suite. In run 51484880892's log the programs CTest's job builds are 85% of the compile time and those of the suite's job 24%, four of them built in both. In their first run as two jobs, 51505137208, the CTest job took 43 minutes and the suite job 26. A CTest whose program is not built fails as not run, and `--require-tools` fails the suite on a missing program. `llmx-shape-bench`, which no test runs, is no longer compiled with UBSan; the other CPU builds still compile it.
The one job's limit was 90 minutes. It ran 18.0 to 24.0 minutes at 4c7736793 and 7edbf78c1 (hosted runs of 2026-10-12; 24.0 at 4c7736793, run 38254255342, and 18.0 on main at 7edbf78c1), a spread of six minutes between runners on nearly the same tree, and was ended at 25 on a branch under review with every step before the last passing (run 38283130152); 40 leaves the slowest of those runs two thirds of its time again. Before that the limit was 25 minutes: its instrumented build and tests ran 14 min 36 s on main 235375a9, and the disk tier's tests then ended it at 15 minutes in the suite's last components, every step before passing, twice in a row (runs 37227214118 and 37235049535); the margin is the instrumented build's, and no test or check changes.
On 2026-10-24 the UBSan whole-job budget rises from 40 to 60 minutes. The [prior completed run](https://github.com/mxxm-t/llmx/actions/runs/40007693183/job/120599714037) took 35 min 9 s: build 12 min 51 s, native tests 16 min 23 s and Python tests 5 min 41 s. The [IQ1 gate attempt](https://github.com/mxxm-t/llmx/actions/runs/40024496810/job/120657137518) passed its build in 16 min 1 s and native tests in 16 min 59 s, then exhausted GitHub's explicit 40-minute whole-job maximum during Python tests, which were cancelled after 7 min 3 s. This is not an observed sanitizer finding or individual test timeout; the remaining Python results are unknown. Sixty minutes leaves about half again over the exhausted budget. TSan stays at 40 minutes, and every check and per-test timeout is unchanged. The [dated record](benchmarks/ci-ubsan-job-budget-20261024.json) retains both attempts; earlier UBSan budgets above remain historical.
On 2026-12-25 the linked dead-code check leaves the Vulkan job for one of its own with 60 minutes. Gate run 51688488306 was ended at 90 minutes on a slow runner in that check, its last step, 24.6 minutes in, with the build at 41.9 minutes, the backend tests at 5.9 and the test on the CPU at 17.3, all passed. Four earlier runs of that night and the day before it took 58 to 89 minutes in all, the check 16.2 to 25.2 of them. Without it those five runs leave the Vulkan job at 42 to 66 minutes of its 90 (calculated). The same check runs under the same conditions, and no test changes.
On 2026-12-29 the Linux ROCm build job's limit rises from 90 to 150 minutes. Gate run 52422407721 was ended at 90 minutes in its build step, 89.6 minutes in, with nothing failed. The same step took 55, 56, 58, 58, 59, 84 and 86 minutes in the seven CI runs before it; about the same code took 56 on one runner and 84 to 86 on others, so the spread is the runners'. No step, test or check changes.
The Vulkan job's limit is 90 minutes. Its former 25-minute limit ended the landing run of main 185e64592 (run 39103232546) at 25 min 3 s with every step already passed: the build 6.7 minutes, the backend tests 11.2, the test on the CPU 2.3 and the linked dead-code check 4.5; the later 40-minute limit left that run about half its time again, and no test or check changed. Before that the limit was 25 minutes: it ran 14 min 17 s on main 235375a9 and 14 min 46 s on a2f32b8f, and the disk tier's read-back tests then ended it at 15 minutes in its linked dead-code step, every step before passing (run 37246868334); no test or check changes.
The HF job limit was raised from 30 to 60 minutes when two Qwen3.5-0.8B files joined the gate. The original estimate used about 19 minutes for the job before those files and 10.5 minutes for the F16-cache baseline pass plus 8.6 minutes for the F32-cache pass on six loaded CPUs; that estimate is historical. In CI run 40050997649, the required-fixture pass took 31m47s, the F32-cache pass 13m50s, and the two-CPU layer split 49s. The final server check began after 56m15s of job time and was cancelled by the 60-minute platform limit after running 4m01s, so its completion time is unknown. Earlier IQ1 runs completed this job in 57m47s and 39m34s. The longer completed run left only 2m13s under the old limit. The current 75-minute budget changes no steps or inner timeouts. The cited 60-minute run did not establish its headroom. See the [job-budget evidence](benchmarks/hf-ci-job-budget-20261024.json).
The first hosted run with the Vulkan job's suite and the HF job's added steps, at `73f4f78`, took 15 min 13 s for the HF job, 3 min 54 s for macOS, 2 min 58 s for Windows, 2 min 6 s for the Vulkan build and its suite, 1 min 54 s for UBSan and 1 min 5 s for Linux.
The HF job kept its 30-minute limit then, about twice its time; its limit became 90 minutes, following the two Qwen3.5-0.8B files and the job-budget corrections (above).

The CPU jobs of Ubuntu, Windows and macOS became two or three each on 2026-12-27, since run 52066607623, which passed, was near their limits:

| Job | Build (s) | CTest (s) | Suite (s) | `build.bat` and its suite (s) | Whole job (min) | Limit (min) |
|---|---|---|---|---|---|---|
| CPU (ubuntu-24.04) | 2271 | 395 | 1372 | - | 68 | 75 |
| CPU (windows-2022) | 2166 | 691 | 2327 | 879 | 102 | 120 |
| CPU (macos-15-intel) | 2329 | 839 | 3809 | - | 117 | 180 |

The longest component was `deepseek4`: 516 s on Ubuntu, 841 s on Windows and 1717 s on the Mac, 1269 s of that in its six held parts, the longest 291 s of the 600 s a run of the program has.
Each part of `--gguf` and `--held` prints the seconds of each of its cases, by which the parts are cut.
Every check still runs on each system; the `suite` and `plain` jobs compile again only the programs they run.

## The HF and macOS jobs cut into parts (2026-12-30)

Until then one HF job built every program, 113 of them, though its steps run the 14 of `llmx-suite` alone, and then ran the suite and the f32 gate one after another.
On the Mac the `ctests` job compiled the `suite` job's programs a second time, and `deepseek4` took 1626 of the suite's 3317 seconds.
Eight runs of 28 and 29 December (52373336154, 52388865202, 52422407721, 52450700225, 52554169285, 52562622836, 52581431430 and 52604036441) give the minutes before.
The minutes after are those of the first two whole hosted runs with the parts (52644948554 and 52656553178, landing K), in which every job passed.

| Job | Before, run 52604036441 (min) | Before, eight runs (min) | After, run 52644948554 (min) | After, run 52656553178 (min) |
|---|---|---|---|---|
| HF reference | 111 | 74 to 118 | `gate` 47, `suite` 40 | `gate` 48, `suite` 48 |
| macOS `suite` | 73 | 63 to 79 | `suite` 47, `deepseek4` 33 | `suite` 34, `deepseek4` 35 |
| macOS `ctests` | 65 | 54 to 65 | 56 | 58 |

The longest jobs are now the Linux ROCm build (67 and 83 minutes in those two runs, 59 to 90 in the eight before), then the Vulkan one (58 and 57, 49 to 74 before) and the macOS `ctests`.

A compiler cache kept between runs was looked at and not added: over eleven pushes to `main` from 27 to 29 December, in nine of them only 18 to 31 of the 118 or 119 test sources had neither themselves nor an included header changed, and 63 or 64 of them include `config.hpp`, through which the build gives them its revision.
A lower optimization level was not taken either, since these jobs check the shipped build's numbers.

## The Linux ROCm build cut in two (2026-12-31)

One job compiled every program and every kernel module for the 13 GPU targets of the Linux default list (`CMakeLists.txt`), and it ended last in most runs (issue 3925).
Whole job in ten hosted runs that passed, 29 to 31 December, measured: 60 to 94 minutes.
In the last of them, 52861733553, it took 94 minutes, 89 of them the build and 4 the `docs` and `dead-code` components, and the next longest job 62.

The two jobs run beside each other:

| Job | Programs | GPU targets | Then |
|---|---|---|---|
| `ctests` | `llmx-outside-suite` | gfx906, gfx1201 | `hip-first-call`, `rocm-watches` |
| `suite` | `llmx-suite` | the other eleven | `docs`, `dead-code` |

- gfx906 and gfx1201 together have every kernel module: the 16-bit dot modules and the kernel set are gfx906's, and the 64-lane module is gfx12's.
- `.github/test_ci_scope.py` fails when a target of the default list is in neither job or in both, when the two jobs do not build `llmx-outside-suite` and `llmx-suite`, and when a step asks for a part the job does not have or a part has no step of its own.
- The `suite` job is also the one hosted build of a target list without gfx906.
- No job of this workflow links one binary that holds all 13 targets, so none does so on a hosted runner before a landing; the modules are linked as bytes (`cmake/embed_modules.cmake`), a landing's own build makes that binary, and the nightly build after the landing does too (`docker/release/build-linux.sh`).

Measured in hosted run 53003815624 (31 December, all 18 jobs green), the first with the two jobs:

| Job | Whole job | Build | Then |
|---|---|---|---|
| `ctests` | 26 min 35 s | 25 min 45 s | 3 s |
| `suite` | 35 min 4 s | 30 min 44 s | 3 min 13 s |

- The halves are 8.5 minutes apart, so the targets stay where they are and so does the limit of 150 minutes.
- The two builds together took 56 minutes, about as long as the one job's build on the fastest runners. Calculated, not measured: on a runner where the one job's build takes 89 minutes, the `suite` job takes about 53.
- The run's longest job is now the Vulkan one with 78 minutes, then the TSan job with 64.
