# DeepSeek-V4.1-Flash-1017 support: design record (2026-10-27)

This page is the design record for running DeepSeek-V4.1-Flash-1017 in llmx (GGUF architecture `deepseek41`), which is built; the [README](../README.md) model table says which backends run it.
DeepSeek-V4-Flash (the April and 0731 releases) was dropped from the plan on 2026-11-24 because V4.1 supersedes it; the V4 notes below are history.
It replaces the plan of 2026-09-26, which the owner decided on that day and which was kept outside the tree; its decisions still hold and are carried in section 1.3, and only what 1017 and llmx's growth since then change is new here.
The owner decided its questions on 2026-10-27 (section 9).
It was written at main dd4163407 and revised on 2026-11-04 at main 840b96ec7 for the owner's requirements of that day (section 0), with that revision's review folded in the same day (section 10).

## 0. What the revision of 2026-11-04 changes

The owner's requirements of 2026-11-04 override the plan where they differ:
1. **Our architecture, as every model is:** one module under `src/model/arch/` on the shared runtime, chosen by the registry, built in the order and held to the gates of [ADDING-AN-ARCHITECTURE](ADDING-AN-ARCHITECTURE.md); the runtime names no architecture; one owner per concern, no second path. The plan already had this; section 4.1 now names every owner on main as it is.
2. **Engram reuses Qwen3.8-Flash-Next's PLE**: the n-gram hash, the table rows through `WeightRows` and its hot-row store, and the gate (`group_rms_norm`, `signed_sqrt_gate`, the add into the streams). Where Engram differs, the shared piece is generalized in its owner and both modules call it; nothing is written twice. Section 4.4 is rewritten for it, and steps 4a and 4b are new.
3. **Every backend: CPU, Vulkan and ROCm.** Section 4.9 and steps 9a and 9b are new, step 10 runs both device backends; ROCm's Flash-Next work (`feat/rocm-types`) supplies the ops the two models share.
4. **Whole-machine windows from midnight** under the announced-window rule: production is stopped cleanly and restarted after, with `/v1/health` answering before the window ends, only for steps that need the cards. The coordinator confirmed on 2026-11-04 that the owner opened renderD128 and renderD131, so a window has all ten MI50s and the plan's ten-card steps (0, 10, 11, 13) run in it as planned.

Changed sections: 0 (new), 1.1, 2.2, 2.5, 4.1, 4.2's Engram row, 4.4, 4.8, 4.9 (new), 5.5, 6, 7 and 9.
The reviewer's review of the revision (20:16) then changed 1.3, 2.2, 4.1, 4.2's Engram row, 4.4, 4.9, 5.1, 7 (steps 2, 4a, 4b, 5, 6 and 9, which splits into 9a and 9b) and the provenance; section 10 gives each disposition.

## 1. Goals

### 1.1 What a user gets

- `llmx generate`, `chat`, `logits`, `perplexity` and `serve` run DeepSeek-V4.1-Flash-1017 from its GGUF files, text only, on the CPU, on Vulkan devices and on ROCm devices (revision of 2026-11-04), on one device where it fits and as a layer split where it does not, with the Engram tables read from the file through a bounded hot-row store in host memory.
- DSpark drafting through the one speculative system, with output identical to drafting off.
- Any hardware: the fit decides the placement from the devices' and the host's memory; the 10-MI50 machine is the test bed, not the target.
- Image input on the `-vl` files and their `deepseek41v` mmproj came after this plan, on the image-input design ([VISION](VISION.md), section 11).
- Out of scope here: V4-Pro. The server reads the 1214 files' DSML tool calls ([SERVER](SERVER.md), Tool calls); the 1017 files' converter template writes V4's unspaced DSML tags, which it does not read, so it refuses their tools (issue 1232).

### 1.2 What it is held to

- **Correctness:** the owner's gate revision of 2026-09-26 (section 5): tiny models built by DeepSeek's own inference code with a CPU port of its kernels, and a layered full-model reference on the real file's weights.
- **Batch invariance and exact reuse,** as for every model (ADDING-AN-ARCHITECTURE.md, Rules): the server equals the CLI equals each request alone, and a reused row or state is one the CLI would have computed the same way.
- **Speed, the owner's targets:** way over the fork. At least 2x the fork's layer-split server and 1.5x its tensor split at 16 to 64 users with p99 no worse, and single-stream prefill and decode clearly above the fork's layer split, the number proposed after the first measurement (section 6).

### 1.3 Decisions of 2026-09-26 that still hold

The owner approved every recommendation of the earlier plan on 2026-09-26:
- the reference is DeepSeek's official inference code with a CPU replacement of its kernels, in a third isolated environment, pinned by SHA-256; since 2026-11-04 the code is read from the local checkpoint `<pool>/models/DeepSeek-V4.1-Flash-1017`, read-only, and pinned by the digests the provenance lists, nothing fetched from the Hub (the owner and the coordinator), with the environment on the root pool at `<work>/llmx-dsdev2-env`;
- the model-defined cache formats (the FP8 window, the FP4 index keys, the FP4 entries) are emulated exactly as model math; the engine's FP8 activations, BF16 activations and BF16 index scores are not;
- bring-up runs on the published files, and a lossless V4.1 file is decided once V4.1 runs;
- a V4 file without its YaRN keys is refused by name, and V4 is gated on a copy with the keys;
- no single-card or other-runtime Vulkan gate; the Radeon VII runs the tiny suites and its figures are recorded only;
- the exact V4.1 prefill skip is a branch of its own, gated by bitwise equality, with no user flag;
- DSpark is a proposer of the unified speculative system, embedded or from a sidecar;
- the default context is what the fit admits, printed at load;
- a cache type `native` (`--cache-type-k native --cache-type-v native`), the default for these architectures, with `f32` giving identical outputs and `f16` refused; by the reviewer's review it means "the architecture's declared cache format", one meaning for every model, refused where a model declares none, as the owner's one-rule-per-flag of 2026-10-05 asks;
  the owner approved on 2026-11-05 that the packed bytes of `native` are a step of their own between 9b and 10 (9c), `native` becoming the default once it exists, the outcome unchanged; step 9c built it, so a plan with an entries layer takes `native` by default, `f32` when given, and refuses `f16` and two different sides by the flags' names;
- work starts step by step as prerequisites land;
- thresholds are proposed after a first measurement, for the owner's OK;
- the gate revision: a layered full-model reference from GGUFs on the host, V4 through transformers' `deepseek_v4` one layer at a time on the exact UD-Q8_K_XL weights, V4.1 through the official code with the CPU kernel port on the published file's decoded weights (file-exact); the fork is a side check.

## 2. Measured facts (2026-10-27)

### 2.1 What DeepSeek-V4.1-Flash-1017 is

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) at revision 1bae0e1088993b9b82de08f59de5be5a34e42170 (created 2026-10-17) is, in its own card's words, "a minor update to DeepSeek-V4.1-Flash", compared through the Hub's file hashes against [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) at dba1be0a40aa (the earlier plan's pin) and at 314113f8a7da (its head, 2026-10-16):

| | 1017 against the earlier pin |
|---|---|
| `config.json`, `inference/config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors.index.json` | identical: same architecture, shapes, dtypes and tensor names |
| `inference/kernel.py`, `inference/engram.py`, `convert.py` | identical |
| the 48 weight shards | every one has a new SHA-256: new weights |
| `inference/model.py` | two changes, both also on V4.1-Flash's head (commits 8b3cec70, the index-key fix, and 4dd75a8b, of 2026-10-12) |
| `requirements.txt` | TileLang 0.1.12 in place of 0.1.8 |
| `encoding/encoding.py` | content given as blocks, a user message holding only tool results no longer starts a turn, image checks before merging |
| chat template | none: "This release does not include a Jinja-format chat template"; V4.1-Flash's head gained an official `chat_template.jinja` of 15348 bytes |

The two `model.py` changes:
- **Index keys in decode.** A layer that owns index keys (2, 8, 14 and 20) now publishes its key cache on every step, not only when its compression group completes (`model.py:536-549` at 1bae0e10). Before, in a decode step where a ratio-2 source's group was incomplete, its readers scored against the previous source's keys; DeepSeek's discussion #12 gives a random-weight test where this moved logits by up to 1.99. It is a fix of the reference, not of the model: the earlier plan already defined each layer as reading its latest source's keys, so its design is unchanged and only the reference pin moves.
- **FP8 of the attention output.** `act_quant(o)`, FP8 with an E8M0 scale per 32, now runs before the grouped output projection, in the trunk and in the DSpark block (`model.py:787` and `model.py:1073` at 1bae0e10). It brings the reference in line with what deployments run (FlashMLA ends its fused kernel in an FP8 cast). It is the engine's activation precision, the same as the `act_quant` before every FP8 GEMM, so under decision 1.3 it is not emulated (question 7).

So 1017 needs nothing the earlier V4.1 design lacked: the architecture is V4.1's.

### 2.2 The 1017 files on the test machine

The other project converted 1017 on 2026-10-26 with its September converter and staged it for its Hub repository; its files are in `<pool>/models/DeepSeek-V4.1-Flash-1017-GGUF/`.
I read their GGUF headers only (provenance at the end of this page).

- **Main file:** 12 shards, 1006 tensors, 375.79 GiB, `general.architecture = deepseek41`, `general.version = 1017`: the same tensor set, types and metadata keys as the earlier V4.1 conversion the 2026-09-26 plan surveyed.
  - MXFP4 routed experts (exact from the checkpoint's FP4), Q8_0 for every FP8 linear (lossy, relative L2 about 0.0055), BF16 router, compressors, indexer projection, `engram_q`/`engram_k`, embedding and head, F32 norms, sinks and hyper-connection tensors.
  - Engram: `blk.1.engram_embed.weight` [256, 384006168] and `blk.14.engram_embed.weight` [256, 384016682], MXFP4 at 136 bytes a row, 48.6 GiB each, alone in shards 9 and 11; the checkpoint holds them as FP8 with E8M0 scales, and the other project's own verification log gives relative L2 0.12 for the requantization.
  - Sizes: experts 268.95 GiB, a layer 6.891 to 7.062 GiB without Engram, embedding and head 1.23 GiB each, Engram 97.28 GiB.
  - The file carries the converter's chat template (6945 bytes), not DeepSeek's.
- **DSpark sidecar:** `DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf`, `general.architecture = dflash`, 3 stages of 128 experts at top 3, `target_layers` [37, 38, 39], block 5, 7.42 GiB.
  The first build took its experts from the trunk again (the fork's F14 repeated, kept as `BAD-trunk-experts.gguf`); the file in the GGUF folder is the corrected one.
- **The earlier V4.1 and V4 GGUFs are no longer in `<pool>/models`.** The V4-Flash-0731 MXFP4 (156.4 GB) and UD-Q8_K_XL (161.9 GB) files survive on the backup share `/mnt/external-data1<pool>/models/`; no V4 or earlier V4.1 file is on the pools.
- **Capacity, 2026-10-27:** `<pool>` 610 GB free, the NVMe root pool 299 GB; host memory 62 GiB; production holds GPUs 0-3, so 6 MI50s (4-9) are free beside it.
- **Capacity, 2026-11-04:** `<pool>` 299 GiB free, at the 300 GiB reserve, so no step may write large files there until space is freed; development has six MI50s (renderD128, 129, 130, 131, 134 and 135), shared with other developers through the card lock, so V4 (145.6 GiB) fits them for its own step and V4.1 develops on truncated files; a whole-machine window adds production's four (renderD132, 133, 136 and 137), ten in all.
  At 20:17 rig time `<pool>` read 295 GiB free, below the reserve; the reference environment goes on the NVMe root pool at `<work>/llmx-dsdev2-env`, and only small files go to the work directories on `<pool>`.
- **The checkpoint on the test machine:** `<pool>/models/DeepSeek-V4.1-Flash-1017` holds the 48 weight shards with the inference code (`model.py`, `kernel.py`, `engram.py`, `convert.py`, `encoding.py`, `generate.py`), `config.json` and the tokenizer files; the reference reads a copy of the code, configuration and tokenizer checked against the digests of the provenance, and never writes there.
- **The Engram tensors of the fork layout, read from the headers on 2026-11-04:** `blk.N.engram_wkv.weight` Q8_0 [6144, 25600] for N = 1 and 14, the 24 heads of 256 (three n-gram orders of 8 heads) projected to a 20480-wide key (4 streams of 5120) and a 5120-wide value in one tensor; `blk.N.engram_q.weight` and `blk.N.engram_k.weight` BF16 [5120, 4], the per-stream norm weights of the stream and of the key; the tables `blk.N.engram_embed.weight` MXFP4 [256, rows]; no convolution tensor.
  The metadata: `engram.layer_ids` [1, 14], `n_heads` 8, `head_dim` 256, `max_ngram_size` 4, `pad_token_id` 2, `compressed_vocab_size` 99092, `token_map` of 129280 ids, `multipliers` of 8 (4 a layer), `primes` and `offsets` of 48 (24 a layer, each layer's offsets from 0 into its own table), `num_embeddings` a layer.

### 2.3 The other `deepseek41` layout

Upstream's converter (llama.cpp #31086, merged 2026-10-25) writes a different layout under the same architecture name, which Unsloth's published 1017 files use ([unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) at 60ad3651; headers read by range requests, no tensor data):
- metadata renamed: `attention.kv_source_layers`, `attention.indexer.source_layers`, `attention.indexer.candidate_*`, and the Engram parameters as `ple.layers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `ple.layer_multipliers`; DSpark's parameters in the main file (`dspark.*`);
- one Engram table for both layers, `per_layer_token_embd.weight` [256, 768022850], the offsets of layer 14's heads continuing after layer 1's;
- the table in GGML type 43, MXFP8 (E4M3 with an E8M0 scale per 32), 202.8 GB: the checkpoint's own bytes, lossless; swappable for Q6_K, Q5_K or IQ4_NL shards;
- `engram_gate.weight` F32 [5120, 4] in place of `engram_q`/`engram_k`, `engram_kv`, `indexer.attn_k`, `indexer.k_norm`, and `exp_probs_b_vl.bias` for image tokens;
- in UD-Q8_K_XL every FP8 linear is BF16 and the router F32: 473.46 GiB in all, 284.6 GiB without the table, 508.4 GB on disk, value-exact by construction as V4's UD file was (BF16 holds an FP8 value times a power-of-two scale while the scale stays in range), not yet checked against the checkpoint;
- llmx has no MXFP8 decoder.

### 2.4 DeepSeek-V4 (dropped on 2026-11-24)

- [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (April, 60d8d707) and [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (7872f01b) have the same trunk configuration and kernels; 0731 adds the DSpark drafter (`dspark_*` keys, three MTP layers) and a few type and call-signature edits in `model.py`. The plan's V4 variant is dropped.
- transformers has `deepseek_v4` (since 5.8.0) and no `deepseek_v41` at 5.21.

### 2.5 What llmx has now that the 2026-09-26 plan waited for

| Needed | llmx at dd4163407 |
|---|---|
| MXFP4, BF16 and I32 tensors | read (`src/quant/types.hpp`, `src/quant/mxfp4.hpp`) |
| several residual streams | `ModelPlan::residual` holds four streams for qwen4exp |
| lookup tables read from the file | `LayerPlan::lookup`, `WeightRows`, `--lookup-storage`, the hot-row store and the read ahead (CACHE-PLAN.md section 9, steps 1 and 2 in flight) |
| token ids in a layer | `LayerPlan::token_history`, today only on one layer that keeps a state |
| per-position side rows and pooled groups | `LayerPlan::kv_aux`, `LayerPlan::kv_pool`, `Backend::pool_kv` |
| fixed per-sequence state, checkpoints, marks | qwen35's state slots, checkpoint slots, mark and retract |
| a drafter | the drafter hooks and `normalize_drafter` |
| splits | layer split, tensor groups of 2 to 4, staged groups; the pass API with passes in flight |
| precision | `--dtype auto|f16|bf16|f32|int8` (PRECISION.md) |

At main 840b96ec7 (revision of 2026-11-04):

| Needed | llmx at 840b96ec7 |
|---|---|
| the hot-row store | landed: `WeightRows` keeps a table's hot rows under `--host-cache-bytes` (CACHE-PLAN.md section 9, step 1) |
| one table read by two layers | the loader makes one `WeightRows` a tensor and every lookup of that tensor shares it (`load.hpp:385 at 840b96ec7`), and the store counts each table once (`Model::lookup_store_bytes`) |
| several lookups | `Model` keeps a lookup per layer that declares one; only the token history is limited to one layer (`token_width_` and `token_stage_`, `runtime.hpp:432-435 at 840b96ec7`) |
| the PLE math | `ngram_rows` (the hash, over `Config::ple_hash`, a `NgramHash`) and `ngram_gate` (projections, `group_rms_norm`, `signed_sqrt_gate`) in `src/model/arch/blocks.hpp` since step 4a; `ple` (that gate, then the norm and convolution) and `ple_recur` in `src/model/arch/qwen4exp.hpp`, and the module's `lookup_ids` |
| ROCm | a backend on main: Qwen3 dense, the requested dtypes, tensor groups through its peer-write collective, `norm_rope_partial`; the Flash-Next ops, the K-quants, BF16 and routed experts are a developer's work on `feat/rocm-types` ([ROCM](ROCM.md), Flash-Next on ROCm); no MXFP4 on ROCm |
| YaRN | still none |

Still missing, all named in section 4: the `joyai-llm` pretokenizer (llmx treats every byte from 0x80 as a letter, and the Unicode classes it needs are not in the tree), YaRN, the mHC Sinkhorn mix, the compressor, DeepSeek's indexer (FP4 keys, top-512, candidate blocks), attention with a sink over a window and selected entries, the grouped output projection, sqrt-softplus and hash routing, the SwiGLU clamp, the model's FP8 and FP4 encoders, a layer that keeps paged entries and a fixed state, token history on two layers that may sit on different stages, and an MXFP8 decoder for the upstream layout.
qwen4exp's `select_kv` and `sparse_attention` are not DeepSeek's math (mean-pooled F32 keys, attention over full-resolution K/V), and its `mix_streams` and `inject_streams` have no Sinkhorn step; they are reused only where the math is the same (section 4.2).
Its PLE is Engram's math with a convolution after the gate, so Engram reuses it whole (section 4.4).

### 2.6 How the big runtimes run it

From a survey of the code at pinned commits (vLLM 5d35ce39, SGLang 2b36c718, TensorRT-LLM 35cfb8cd, FlashMLA 395cb3af, DeepGEMM 5081f851, DeepEP f6aa38fe, llama.cpp 74bca395) and of their documents, techniques only, no code taken:

| Topic | What they do | What llmx takes |
|---|---|---|
| support | vLLM since #56214 (V4.1, 2026-09-11), SGLang with Engram since #39666, TensorRT-LLM since #19727 (Blackwell only), upstream llama.cpp since #31086 (2026-10-25, with the V4.1 indexer and candidate blocks, which the fork lacks); vLLM calls 1017 a weights-only update | the architecture is settled; 1017 is a file |
| cache rows | FlashMLA and TensorRT-LLM: 288 B FP4 entries with E4M3 scales per 16, 68 B MXFP4 index keys, 890 B a token in all; 528 B FP8 window rows | the same row formats (section 4.3) |
| compressor tail under drafting | vLLM and SGLang keep a ring of the open group's rows sized for the drafts and overwrite rejected slots; TensorRT-LLM recomputes incomplete groups | a ring with k_max headroom, restored by length |
| top-k | the reference leaves ties undefined; vLLM's decode top-k admits approximate boundary bins; TensorRT-LLM's radix top-k is exact but not deterministic; upstream llama.cpp sorts the picks before the gather for determinism | one total order (score, then lower index) on every backend |
| mHC | fused kernels in every engine; upstream llama.cpp keeps the mix in F32 because the mixes are near-tie sensitive | F32, one op per stage of the mix |
| prefix reuse | all three serving engines adopt DeepSeek's "SWA bounded replay", which their own docs say is not bit-exact; SGLang refuses deterministic inference for V4.1 and vLLM's batch-invariant list stops at V3.1 | not taken: exact checkpoints only |
| Engram | vLLM: pinned host tables read by the GPU over UVA, prefetched on a side stream, huge pages, heads sharded over ranks; SGLang: tables sharded in HBM over TP, host gather during the previous forward; TensorRT-LLM: pinned host only; DeepEP: an experimental RDMA engram buffer; none has a disk tier or a hot-row cache, and none publishes an overhead figure | the file with a hot-row store (CACHE-PLAN.md section 9), rows read ahead since ids depend only on tokens |
| MoE | DeepGEMM's fused EP dispatch with FP8 x FP4 GEMMs, EPLB in vLLM | experts as today; expert parallelism stays MULTI-DEVICE's |

### 2.7 The fork today

The fork's last DeepSeek commit is c4d12e2c00 (2026-10-15), which turns on prompt checkpoints for V4 and V4.1; restored turns are not bit-exact (log-probabilities differ by up to 0.21).
It still has no V4.1 indexer, top-512 or candidate blocks: V4.1 attends densely to every compressed entry.
No run of 1017 is recorded.
Its latest V4.1 figures (the earlier weights, MXFP4, 10 MI50s, Engram shards on NVMe, 2026-10-15): layer split decode 24.5 tok/s, prefill 323 tok/s at 3.3k and 328 at 15k (293 with checkpoints); tensor split `-tps 2` decode 19.8, prefill about 226 warm; with DSpark at `-tps 2` decode 23.0 at acceptance 0.49.
No server or concurrency figure exists for either model.
Pitfalls since the earlier plan's F1 to F18: F19 a BF16 matrix past 512 MiB written with the wrong row stride in multi-row products (single-token decode correct, perplexity 2.5M), F20 too many views per tensor-split container, F21 the DSpark trunk-experts bug again, F22 the Engram tables requantized to relative L2 0.12, F23 two incompatible `deepseek41` layouts under one name, F24 top-k picks in no fixed order, F25 inexact checkpoint restore and 1.2 s a prompt to save one.

## 3. Does V4.1-1017 support cover DeepSeek-V4?

No, and it will not: V4-Flash was dropped on 2026-11-24, so a V4 file stays refused.
The table below is what the plan's V4 variant would have differed in.

**What differs** (DeepSeek's two `model.py` files, as the earlier plan read them):

| | V4-Flash | V4.1-Flash(-1017) |
|---|---|---|
| shape | d 4096, 43 layers, 256 experts top 6 | d 5120, 40 layers, 384 experts top 6 |
| compressed layers | ratio 4 (overlapping groups with a learned position term `ape`) on 21 layers and ratio 128 on 20, each layer its own | ratio 2 on layers 2, 8, 14 and ratio 1 on layer 20; the other layers read those (CSA2 sharing) |
| indexer | 64 heads, a 128-point Hadamard before FP4, on every ratio-4 layer | 32 heads, no Hadamard, on 8 layers; candidate blocks on layer 20 reused by 24 to 36 |
| window format | FP8 over dims 0-447 in blocks of 64, the 64 rope dims unquantized | FP8 over all 512 dims in blocks of 32 |
| stored entries | FP8, 711 B | FP4 with E4M3 scales, 288 B |
| query | a per-head RMS norm without weight | none |
| routing | layers 0-2 by `tid2eid[token]` (hash), the rest by score | by score everywhere |
| mHC | two passes per sublayer, `hc_head` before the output | one pass, carrying `pre` to the next sublayer; no `hc_head` |
| eps | 1e-6 | 1e-20, and +1e-20 in the routing normalization |
| Engram | none | layers 1 and 14 |
| DSpark | taps at the outputs of layers 40-42, 256 experts top 6 | taps at the inputs of layers 37-39, 128 experts top 3 |
| empty attention row | NaN in its kernel | zeros |

**Shared:** the tokenizer and pretokenizer, YaRN, the 512-wide single-vector attention with a sink, the grouped output projection, the mHC coefficient and mix ops (with an order flag), sqrt-softplus routing with bias, the clamp, the FP4-E8M0 index keys, top-k, the compressor's pooling, the sidecar drafter, and every runtime addition of section 4.3.

**One registry entry:** `deepseek41` reaches `src/model/arch/deepseek4/` (the directory keeps its name); nothing is inferred from which tensors a file holds.

**What V4 would have cost on top of V4.1** (estimate, not built): a quarter to a third of V4.1's model work, no runtime additions; dropped on 2026-11-24.

## 4. Design

### 4.1 Where the pieces live

| Concern | Owner |
|---|---|
| keys, refusals, tensor roles, layer kinds, the variant, both `deepseek41` layouts, the math | the module `src/model/arch/deepseek4/`, a directory since it passed about 1,000 lines |
| which file runs it | `src/model/arch/registry.hpp`: `deepseek41`, declared dtype BF16, `dflash` drafters paired through `normalize_drafter` |
| the YaRN tables | the shared rope owner, `src/model/rope.hpp` (`rope::resolve`, `rope::fill`), in model.py's double arithmetic without an attention factor (`rope::Arithmetic::f64_once`, `rope::Attention::none`) |
| the model's FP8 and FP4 encoders and scale rules | one C++ owner under `src/quant/` and its GLSL twin (a developer's area) |
| the MXFP8 decoder (upstream layout) | `src/quant/`, beside MXFP4 (a developer's area) |
| the Engram hash and gate | the n-gram lookup of the shared graph pieces (`src/model/arch/blocks.hpp`), moved there from qwen4exp and generalized once; each module's `lookup_ids` and mixer only read their keys into it and call it (section 4.4) |
| the Engram rows | `WeightRows` and its hot-row store, under `--host-cache-bytes` (section 4.4) |
| a projection whose output rows hold two roles (`engram_wkv`) | the role table: a role over a run of a tensor's output rows, resolved by `plan_model` (section 4.4) |
| storages, state slots, checkpoints, forks, rollback | the runtime and the backends, extended once (section 4.3) |
| the kernels | the backends, every new op named for its math in `src/backends/backend.hpp`, each with a CPU, a Vulkan and a ROCm form (section 4.9) |
| MXFP4 on ROCm | the ROCm backend's type kernels beside its other types (section 4.9) |

**The two layouts of `deepseek41`.** The reader recognises a layout by its metadata key set (`engram.layer_ids` against `ple.layers`) and refuses a file mixing them; each layout has one name table, and both resolve to the same plan.
Both layouts run one gate path, the model's own math: DeepSeek's `model.py` uses `engram_q` and `engram_k` only as their F32 product, so a load hook forms that product for the fork layout through the module's `engram_norm_weight` (exact, since the product of two BF16 significands fits F32's 24 bits; both are `source` roles, whose bytes the loader reads from their file spans for `fill_tables` and the fit does not count on a device) and reads upstream's `engram_gate` as it; the stream's norm takes the product and the key's norm a ones table the module fills at load, as it fills the rope tables, and both tables are counted in the footprint (section 4.4).
The layout difference stops in the reader.

### 4.2 The layer math as backend ops

Every new op has a CPU form with a unit test against a reference written from the math, then a Vulkan form and a ROCm form held to the CPU by the same test (ADDING-AN-ARCHITECTURE.md, New backend ops), the ROCm rules being section 4.9's; kernels follow the row's extent, every multiply-add is an explicit `fma` (`fmaf` in HIP) and order-sensitive accumulators are `precise` in GLSL.

| Piece | Op | New or reused |
|---|---|---|
| mHC coefficients: 24 mixes as an F32 matmul, then the rsqrt, sigmoids and 20 Sinkhorn rounds per row in the reference's order | matmul, then `hc_coeffs` | new; one invocation per row, so batch-invariant |
| collapse u = sum of pre_k X_k, then RMSNorm | `hc_collapse_norm`, or with the coefficients in `hc_coeffs_collapse` | new |
| expand X'_k = post_k F(u) + sum over j of comb[j][k] X_j, in j order | `hc_expand` | new; V4.1 carries `pre` in the arena |
| query, window key, the shared vector's RMSNorm and rope on its last 64 dims, inverse rope on the output | `norm_rope_partial` with adjacent pairs and an offset, an inverse mode, and two tables | extended under a mode, existing SPIR-V unchanged by hash |
| compressor: softmax pooling per channel over a group's slots, from the sequence's stored tail and this pass's rows, by absolute position | `compress_pool` | new; a group's entry never depends on where a pass cut it (F6) |
| index scores sum over heads of w_h ReLU(q_h . k_j), keys decoded from FP4 on the fly | `indexer_scores` | new |
| top-k by score then lower index, a running best-k set merged over key tiles (O(k) workspace a row at any context), returned by position | `topk_rows` | new (F8, F24) |
| candidate blocks on layer 20, carried to 24-36 | `candidate_blocks` | new |
| attention over the window then the selected entries, one 512-wide vector as K and V, a learned sink joining the denominator as exp(sink - max) after the max, which starts at -1e30 over the named scores, so a row naming nothing gives zeros | `sparse_attention_sink` | new; qwen4exp's `sparse_attention` reads full-resolution K/V and has no sink |
| grouped output projection, 8 groups of 4096 to 1024 | `matmul_experts` with a constant routing made at load | reused, no reshape of placed weights (F17) |
| sqrt-softplus scores, selection by score plus bias, weights from the unbiased scores normalized and scaled by 1.5; V4's hash mode | `route_experts` scoring modes | extended under a mode |
| SwiGLU clamp silu(min(g, L)) times clamp(u, plus or minus L) on every path | `silu_mul` clamp variant | extended; a fused path without the clamp is refused (F4) |
| Engram gate: per stream, X RMS-normalized with the product of `engram_q` and `engram_k` and K with ones, dot over sqrt(d), signed square root clamped at 1e-6 with the dot's own sign at zero (`copysign`), sigmoid, then X_c += g_c v | the shared n-gram gate: `matmul_group`, `group_rms_norm`, `signed_sqrt_gate`, then `add` into the streams | reused (revision of 2026-11-04, section 4.4) with one change: `signed_sqrt_gate` gains a sign-at-zero mode, one line on each of the three backends, since a dot of +0 or -0 gives sigmoid(+1e-3) or sigmoid(-1e-3) in DeepSeek's code and 0.5 in Qwen3.8's; eps 1e-20 tested on the existing norm on all three backends |
| V4: Hadamard, query norm, ratio-4 and ratio-128 pooling | the same ops in modes | with V4 only |

### 4.3 Caches and state

- **Paged entries.** A KV source's compressed entries and index keys are one paged storage layer of pooled rows in the KV blocks, one row a group holding the entry and then the index key derived from it, so both keep one length, one block table, one retract and one replica (LayerPlan::kv_pool and kv_pool_width, D + ID floats on a source that owns keys).
  Under `f32` the row holds both as F32 values rounded to their formats; under `native` (step 9c) it holds the two model formats side by side, FP4 entries with E4M3 scales (288 B) and MXFP4 index keys (68 B) on V4.1, the keys in the GGUF MXFP4 block, and the window ring holds FP8 rows (528 B), each row its blocks then zero bytes to a whole word, every value read back the bits the F32 form holds; FP8 entries (711 B) on V4.
  Every such storage uses blocks spanning 128 tokens, so a multiple of 128 is a whole block in every storage and forks share whole blocks as today.
  V4.1 keeps them on layers 2, 8, 14 and 20 only; every other compressed layer reads its KV source's rows (LayerPlan::entry_source), on that source's device its storage layer and on a later device a replica there.
- **Per-sequence state.** The 128-token window ring with k_max headroom for drafts and the compressor's open group are a fixed, private state per sequence, held in state slots allocated at load, in the model's format (`native`) or F32.
  So a DeepSeek layer keeps paged entries and a fixed state at once, which no layer does today: one runtime addition, a cache kind holding both, landed in a commit of its own with DeepSeek as its first user and every existing architecture byte-identical.
- **Token history.** Layers 1 and 14 both read the three preceding token ids, possibly on different stages. Today `Model::prepare_tokens` snapshots the tail for one stage (`token_stage_`) and that stage's commit advances it (`passes.hpp:596-602` and `passes.hpp:698-701` at dd4163407).
  The change, the narrow extension of today's mechanism (a developer's second review): the pass snapshots each entry's preceding ids when its first lookup stage is prepared, that stage's commit advances the tail once, and every later lookup stage reads the pass's retained snapshot, never the live tail.
  A continuing chunk may begin once the previous chunk's first stage has committed (`passes.hpp:42` at dd4163407), before that chunk's later lookup stage has run; stages run passes in formation order, so the next chunk's first lookup stage is prepared after the previous chunk's has committed, and the same-stage order supplies the right tail without serializing the pipeline.
  One tail a sequence, never one per lookup, with the host identity and serialization unchanged in owner.
  Tests: both lookups on separate stages, with chunk B begun after chunk A's first stage commits and before A's last lookup stage runs, each lookup reading its correct history; overlapping passes, a checkpoint restore and a partial draft acceptance.
- **Crossing rows.** On a split the source layers' new entries, index keys, index lists, candidate sets and the carried `pre` cross with the residual for this pass's rows only (F10); readers on later stages keep replicas.
- **Reuse.** A checkpoint is the full state at a multiple of 128, where V4.1's ratio-2 and ratio-1 tails are empty, about 2.6 MiB on V4.1 in the model's format; batch assembly ends a slice there, legal because the compressor is cut-invariant.
  On V4 the ratio-4 compressor's overlapping groups carry the previous group's first halves across every boundary, so V4's checkpoint holds them as state (about 20 KiB a ratio-4 layer, 420 KiB in all, a checkpoint about 4.1 MiB), and ratio 128's tail is empty only at a multiple of 128.
  Prefix reuse, pause and resume go through qwen35's checkpoint slots and `make_room`.
- **Rollback by length** (a developer's review). qwen35's retract reruns the recurrence from a mark's saved inputs (`Model::rerun`, `Architecture::recur`); this cache kind restores a prefix without either, in the history and cache owners:
  - every piece is indexed by absolute position: the window ring's slot for position q is q mod (128 + k_max), the compressor's open-group rows a ring of r + k_max slots the same way (2r + k_max on V4's overlapping ratio 4, which also keeps the previous group), and the entries' and index keys' lengths floor(L / r);
  - after a pass of k rows past length L (k at most k_max), no slot of a position in [L - 128, L) has been written, since the slot of q in [L, L + k) last held q - 128 - k_max, which is below L - 128; so retracting to any accepted length L + a (0 to k) sets the lengths and nothing else, and entries that rejected rows completed are dropped with them;
  - replicas on later stages hold the same lengths, set by the same retract;
  - a pass that fails after a source stage commits is restored the same way where its rows fit the headroom, and otherwise back to the checkpoint, or to 0, as for qwen35.
  Tests: accepting every prefix from 0 through all drafts, then one more decode, across group and 128-token boundaries, after a fork, and with a failure injected after a source stage commits; each equal to decoding the accepted tokens one at a time.
  DeepSeek's bounded replay is not used, since it is not exact (F25 shows the cost of inexact restore).
- **Sizes.** The source layers' entries and index keys are 890 B a token on V4.1 in the model's format (720 B of entries and 170 B of keys over layers 2, 8, 14 and 20), against 6,400 B for the same values in F32; the window rings are a fixed 2.6 MiB a sequence.

### 4.4 Engram as Flash-Next's PLE (revised 2026-11-04)

Engram and qwen4exp's PLE are one computation: hashed n-gram rows of a table, concatenated, projected to a per-stream key and a shared value, the stream and the key each RMS-normalized per stream, `sigmoid(s(g) sqrt(max(|g|, 1e-6)))` of their dot g over sqrt(d) gating the value per stream, added to the streams.
The one difference in the gate is s at a zero dot: Qwen3.8's HF code takes `gate.sign()`, 0 at +0 and -0 (gate 0.5), and DeepSeek's `model.py:362` at e5decd76 takes `torch.copysign`, the zero's own sign (gate sigmoid(+1e-3) or sigmoid(-1e-3)).
PLE then adds a normed, dilated convolution of the gated value; V4.1's files carry no convolution tensor in either layout, and DeepSeek's `Engram.forward` (`model.py:350-365` at e5decd76) returns h plus the gated value with none, so Engram stops after the gate (the reference tool, step 2, pins this before step 4a moves anything).
The upstream converter even writes Engram's keys under qwen4exp's names (`ple.layers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `ple.layer_multipliers`, section 2.3).
So DeepSeek calls qwen4exp's pieces, made shared, and adds nothing beside them:

| Piece | Today (qwen4exp only) | Shared form, its owner | What DeepSeek supplies |
|---|---|---|---|
| the hash | `ple_rows(const Config&, ...)` | `ngram_rows(const NgramHash&, ...)` in `arch/blocks.hpp`: the orders, heads a order, multipliers, head offsets and vocabulary sizes, the fill id, whether that id in text cuts later orders, and an optional token map applied before the fold; int64 products and xor that wrap, folded by floor modulo | per layer: 4 multipliers, 24 offsets and primes from `engram.*` (fork) or from `ple.*` (upstream), `token_map`, fill with the mapped pad id `token_map[2]`, which cuts only before the start, so a pad id in text cuts nothing; qwen4exp: its keys, fill EOS, which cuts in text too (`qwen4exp.hpp:291-293 at 840b96ec7`), no map |
| the token tail | `LayerPlan::token_history` and `token_padding` on one layer | the same fields on every lookup layer (section 4.3, token history) | `max_ngram_size - 1` = 3 ids, padded with 2 before the map |
| the rows | `LayerPlan::lookup`, `WeightRows`, the hot-row store, the read ahead, `Model::start_lookup` and `finish_lookup` | unchanged | the fork's two tables are two `WeightRows`; upstream's one table read by both layers is one, which the loader already shares (`load.hpp:385 at 840b96ec7`) |
| projections and gate | `ple`: `matmul_group` of key and value, `group_rms_norm` of key and of stream, `signed_sqrt_gate` | `ngram_gate` in `arch/blocks.hpp`, those calls as they are; qwen4exp's `ple` becomes `ngram_gate`, then its norm and `ple_recur` | `engram_wkv`'s key rows (0 to 20479) and value rows (20480 to 25599) as two roles over row runs of the one tensor; the F32 product of `engram_q` and `engram_k` as the stream's norm weight and a ones table as the key's; eps 1e-20 from the configuration; the gate's `copysign` mode |
| into the streams | `add` of the PLE output into the H streams (`qwen4exp.hpp:1018 at 840b96ec7`, the convolution's output) | unchanged; `ngram_gate` writes the gated value to the output slot, which qwen4exp's norm and convolution then read | `add` of the gated value from that slot |

- **Order of the work.** Step 4a is a hoist, not a pure move: `ple_rows` and `ple` take `qwen4exp::Config` (`qwen4exp.hpp:248` and `qwen4exp.hpp:58` at 840b96ec7), and `arch/blocks.hpp` names no architecture and is included by `qwen4exp.hpp`, so it cannot see that type.
  Step 4a therefore moves the hash and the gate into `arch/blocks.hpp` with the configuration fields they read passed as arguments (the widths E, H and D, eps, and the hash's fields in a `NgramHash` struct holding qwen4exp's fields only, with their types), behaviour unchanged, in a commit of its own held byte-identical for qwen4exp: its arch, graph and model tests, and Flash-Next's logits on the CPU and on MI50s against main.
  The gate is split from the convolution in 4a, since it is exactly `ple`'s first four calls: `ngram_gate` writes the gated value to its own output slot, and qwen4exp's `ple` runs it, then its norm and `ple_recur`.
  `PleWeights` and `PleScratch` stay qwen4exp's, since they hold the convolution's weights and the rows only its rerun reads (`qwen4exp.hpp:945 at 840b96ec7`).
  Step 4b generalizes the shared pieces (the fill rule and the map in `NgramHash`, the gate's sign-at-zero mode on the CPU, Vulkan and ROCm), again byte-identical for qwen4exp, with the hash tested on DeepSeek's form against values written from the reference.
  As built (a developer's proposal of 2026-11-05 14:37): `NgramHash` gains `token_map`, `mapped_vocab`, the map's range over which the products are bounded, and `fill_cuts`; the per-layer ranges need no field, since each lookup layer holds its own `NgramHash`; and the mode is `backend::ZeroSign`, which went into ROCm's op in 4b since landing B had brought the op to main, so step 9b no longer carries it.
  What only DeepSeek reaches until step 7 (the map, the fill rule, the mode) needed no line in `tests/data/known_findings.txt`, since the backends name the mode and `ngram_rows` reads the hash's fields.
- **Two roles over one tensor.** The plan's roles today read whole tensors; `engram_wkv`'s rows are two products. A role gains a first output row, which `plan_model` resolves to the one buffer at that row times the row's bytes with the run's rows as its outputs (Q8_0 rows of 6144 are whole blocks, 6528 bytes), and the role check holds the first row plus the run within the tensor; so the gate reads contiguous key and value rows and no op changes on any backend.
  The placement already counts a tensor two roles take once, and tensor-group shards apply inside each role's run through the shard owner's extents. The alternative, a stride on `group_rms_norm` and `signed_sqrt_gate`, changes three backends' ops and is not chosen (the reviewer's answer to the revision's first question).
- **One gate path for both layouts.** DeepSeek's `model.py:356-360` at e5decd76 forms `q_weight * k_weight` in F32 ("only ever used as a product") and computes the dot as sum(h * weight * key) * rstd_h * rstd_k * dim^-0.5, the rstds after the sum.
  So both layouts run the same calls: the product formed at load for the fork layout, exact in F32, or read as upstream's `engram_gate` [5120, 4], on the stream's norm, and a ones table the module fills at load on the key's norm.
  The product and the ones table are F32 tables of 5120 x 4 a layer (80 KiB each), position tables like the ropes, so the footprint counts them once on the host and once on every device that copies its weights, since the runtime adopts every table on every device it uses; the file's BF16 `engram_q` and `engram_k` are `source` roles, read only to form the product and counted on no device.
  llmx's bits still differ from the reference's (the norm before the dot against the scale after the sum), inside the tiny-model bound; no byte identity with the reference is claimed.
- **One op change for Engram: the sign at zero.** CPU and Vulkan have every call on main, and ROCm gets them with a developer's Flash-Next step 4 (section 4.9); `signed_sqrt_gate` alone changes, gaining a mode for the sign of a zero dot: the three-way `sign()`, 0 at +0 and -0 (Qwen3.8, the default, so qwen4exp is unchanged), or the dot's own sign bit as `copysign` takes it (DeepSeek).
  On the CPU the mode is one line at `cpu_backend.hpp:1672 at 840b96ec7`, which today takes the three-way sign; Vulkan's form is one line as well, and ROCm's went into a developer's op in step 4b.
  A dot of -0 is reached through an fma chain from products whose exact sum underflows negative: the CPU's, and ROCm's once the dim fills the 256 lanes of its sum; Vulkan adds rounded products to +0 and never gives -0, so the -0 case is checked on the CPU and on ROCm at dim 256 and +0 on all three.
  Today's op is right for Qwen3.8: at transformers 5.17.0, the version in the two environments on the test machine (`modeling_qwen4_exp.py` SHA-256 ca9f00bb...), line 1247 takes `gate.sign()`, and the reviewer read the pinned 5.16.1 source at its tag on 2026-11-04: the same `.sign()` and no `copysign` in the file, so the mode is DeepSeek's alone and qwen4exp keeps today's bits.
- **What is tested first** (step 6, on all three backends): `group_rms_norm` at eps 1e-20 over rows near 1e-20; `signed_sqrt_gate` at a dot of +0 and of -0 under each mode was step 4b's (`stream-ops`).

The rest of the table's handling is the cache plan's, unchanged:

- **One owner per table.** The fork layout's two tables are two `WeightRows`; the upstream layout's one table, read by layers 1 and 14 at offset ranges, is one `WeightRows` serving two lookups.
  No second mechanism: the module declares each layer's `lookup` (24 rows a token, the table's row width and type) and its `lookup_ids` hook calls the shared hash; the runtime reads, stores, uploads and gathers.
- **The hash.** Each id goes through the 129,280-entry `token_map` to one of 99,092 compressed ids, the products with the per-layer odd multipliers are int64, which the reference's multiplier bound keeps from wrapping (llmx wraps as torch would past it), they are XOR-folded over the token and the three before it, reduced modulo each head's prime and offset.
  Positions before the start take the mapped pad id `token_map[2]` (`engram.py:147` and `engram.py:170-174` at 11f35ecb), and the cut is sticky only there and at DEAD ids, the masked image positions, which come with vision; a pad id 2 in text is an ordinary token and cuts nothing, unlike qwen4exp's EOS.
  It depends on token ids alone, so rows are read ahead for a prompt and for drafts, and layer 14's rows are read while layers 1 to 13 run.
- **The store.** Each table's hot rows live in the store of CACHE-PLAN.md section 9 under the one `--host-cache-bytes` budget, rows first; its cap of 1.5M tokens' rows is 10.3 GiB for the fork layout's 136-byte rows and 18.9 GiB for MXFP8's 264-byte rows.
  The survey there puts DeepSeek's hit rate at 0.60 with 2 GiB and 0.66 with 16 GiB; what misses are n-grams never seen, which only the file serves.
- **Where the table is.** `--lookup-storage file` on the test machine: 97.3 GiB (or 188.8) exceeds the host, and every MI50 is full of weights. On a host whose budget holds a table, the store at full size is the table in memory (CACHE-PLAN.md section 9, step 3); a split by rows over devices (its step 4) only on a measured gain.
- **The fork's lessons:** no prefault and no page-fault gathers (F11), the history from tokens across checkpoints, forks and pauses (F12), `engram_q` times `engram_k` never a host node in the pass (F11).

### 4.5 Numerics

- **Model formats, exact:** the window's FP8 (E4M3 with an E8M0 scale per 32 on V4.1; per 64 over dims 0-447 on V4), the index keys' and queries' FP4 with an E8M0 scale per 32, V4.1's stored entries in FP4 with an E4M3 scale per 16.
  Scales follow the reference's rule, 2 to the ceiling of log2(amax / max) from one correctly rounded F32 multiply and integer operations, not the OCP rule of llmx's MXFP4 writer; codes are chosen by exact comparisons, so the CPU and Vulkan store identical bytes for identical inputs.
  Decoding is exact to F32, subnormal scales included, under the quant plan's denormal policy.
  Each GLSL module of these encoders and decoders declares the float controls it relies on (denormal preserve, round to nearest even) through the kernel table's `controls`, and a device without them refuses that kernel by name; nothing relies on an undeclared control.
- **Activations follow `--dtype`** (PRECISION.md): the registry declares BF16, so `auto` is F16 on the MI50 and an AVX2 CPU, and `int8` is the opt-in matched to the fork's 8-bit activations.
  F32 stays for the router, the compressor, mHC, the index scores and the head's mix, as in the reference.
  The engine's FP8 activation quantization, the new FP8 of `o` among it, and its BF16 index scores are not emulated (question 7).
- **mHC sums of squares as wide as the reference's:** `hc_coeffs` over the 4 x 5120 flattened streams and `hc_collapse_norm`'s norm over 5120 sum in 8 accumulators of 8 lanes on the CPU, and in the same order on the HIP and CUDA collapse, which keeps them within about an F32 tree sum's error, as torch's `square().mean()`; the block tree of the device `hc_coeffs` and Vulkan's tree sums are as wide already.
- **Engram gate dot as wide as the reference's:** `signed_sqrt_gate` sums each 5120-wide key and query dot in the same 8 accumulators of 8 lanes on the CPU (issue 1572), where one FMA chain was about 18 F32 units off the exact sum at the median; the device gates sum in a block tree already.
- **One site per function** (exp, rsqrt, the pool's division), identical in C++ and GLSL where byte identity is claimed, else an ULP bound in the op's gate.

### 4.6 Tokenizer and chat

- The `joyai-llm` pretokenizer: digits in runs of 1 to 3, runs of CJK ideographs and kana, then the split over letters, marks, punctuation and symbols, which needs real Unicode general categories: a generated table in `src/core/`, dependency-free, used by this pretokenizer only so qwen2's and qwen35's ids do not move.
  The table is of the Unicode version the reference tokenizer's regex engine uses; its generator pins the UCD files by version and SHA-256, and the id test carries characters of the newest Unicode versions, where versions disagree.
- Chat renders the file's own template, as for every model; the fork-layout file's is the converter's and the upstream files carry none.
  Its renders are compared with DeepSeek's `encoding.py` on its five official cases and the differences recorded, not gated, since the template is not DeepSeek's (decision 1.3).
  A file without a template is refused by `chat` and `serve` as today.
- A file carrying the 1214 release's own chat template, byte for byte, reads the control-token text a request gives as plain text, as that release's `encoding.py` `tokenize_prompt` does: control ids come only from the template's own text, and the eight grounding markers stay control in the assistant's content, reasoning and call arguments (`chat::LiteralText`, [inference/chat](src/inference-chat.md)).
  The trigger is the template's SHA-256 (`deepseek4::kLiteralTemplate`), since the hash is what ties a file to the release whose reading of control text the rule copies and whose golden render holds it: the released 1214 files carry `general.version = 1214` and that template, but `general.version` is a converter's free-form field that nothing in llmx reads, and the 1017 files carry several templates while the 1017 `encoding.py` tokenizes the whole string, as every other file does.
  A 1214 file whose template a converter rewrote keeps the whole-string reading, which no test holds for it, though the release's `encoding.py` reads control text as plain text whatever the template; a revised 1214 template is added to the rule by its hash, with a render test against that revision's `encoding.py`.

### 4.7 DSpark

- A sidecar `dflash` file (or, in the upstream layout, DSpark keys beside the trunk, no file of it read yet) is paired by `normalize_drafter` after tokenizer equality; its taps are refused outside the target (the earlier `dsv41-broken-hold` file).
  As built (step 13): its stages become blocks after the target's layers and its own keys `nextn.` keys of the target's, the noise id is its `tokenizer.ggml.mask_token_id`, every other `dflash.` key must equal the target's, a target that already carries stages is refused, and `conf_proj` is kept as `blk.L.nextn.confidence.weight` of the last stage, which no role reads, so no device holds it.
- A tap is the mean of the streams entering its layer, taken after that layer's Engram as model.py takes it, so a tap may sit on an Engram layer (the tiny fixture taps 3, 4 and 6, Engram on 4); the taps' slot crosses a layer split with the residual from the layer after the first tap (`ModelPlan::Carried`).
- It gives a block of drafts a call (`ModelPlan::draft_block`, SPECULATIVE.md section 9), its window rings a state slot on each device holding a stage, the head's where the fit keeps them whole beside it, and no carried row.
  Its stages run where the split puts them (SPECULATIVE.md section 9): a draft's rows carry the residual's streams and `pre_ffn` between devices, its ids cross from the head to stage 0's device, and the context rows' collapsed rows cross once to each device holding a stage.
  On a tensor group its stages split as the trunk's blocks do (`DeepSeek41::shard_block`), the head and the Markov bias by vocabulary rows, and a draft call runs as six sum parts, a stage's two sublayers each, then a pick part a draft (`ModelPlan::draft_sums`, docs/src/model-architecture.md); `token_embd`, `main_proj`, the norms and the Markov table stay whole on each member.
- The block always runs whole, since its rows read each other, but the output head and the Markov picks run over the drafts asked for alone, the longest chain's in a batch (`dspark_head` in `llmx-arch-deepseek4-test`).
- Its drafts read the context rows of the window before the block alone (`ModelPlan::draft_window`), so a prompt's slices before the window of its end or its kept state leave them out (SPECULATIVE.md section 9).
- It drafts through the proposer-independent verify (SPECULATIVE.md): one entry of k+1 rows, exact acceptance, the ring and tails restored by length, the Engram history following the kept tokens; output with it on equals output with it off.
- Its experts are checked against the trunk's at load, the first 64 KiB of each stack against the same block's of the same type, and a sidecar whose experts equal the trunk's is refused (F14, F21).

### 4.8 Placement and memory

- **Test machine, V4.1:** weights without Engram are 278.5 GiB in the fork layout and 284.6 GiB in the lossless upstream layout, so V4.1 needs all ten MI50s at about four layers a card: the first card held 28.97 GiB of weights in the earlier plan's count, short of room for a 1M-token budget, which is why the default context is what the fit admits.
  With production on GPUs 0-3, V4.1's device gates run in whole-machine windows (question 5); development runs on the six development cards with truncated real files (the first N layers) and the tiny models.
  Revision of 2026-11-04: a window is midnight local time onward, announced to the maintainers first, `<pool>` checked for 300 GiB free, production stopped with `docker stop llmx-serve` and restored with `docker start llmx-serve` and a `/v1/health` answer before it ends; all ten MI50s, both device backends, Vulkan and ROCm, measured in the same window.
- **Test machine, V4:** 145.6 GiB (MXFP4) or 150.8 GiB (UD) fits GPUs 4-9 beside production.
- **Generic hardware:** V4.1 needs about 280 GiB of device memory for weights plus the KV budget (eight 48 GB cards, four 80 GB cards, two 192 GB cards), and its Engram table in host memory where the host holds it, else read from the file through the store; V4 about half.
  Host experts beside one large device follow `--n-cpu-moe` where the host holds the experts (269 GiB on V4.1).
- **Tensor groups:** 64 query heads over one shared vector, 32 index heads and 384 experts shard by heads and experts, and the 8 output groups allow widths 2 and 4; built after the layer split, on the owner's 1.5x tensor-split target (step 14).
  As built (2026-11-11): five stages of width 2 on ten MI50s, the only shape whose weights fit them, with the query, the sinks, the output groups, the routed and shared experts, the head and the BF16 embedding split and the shared vector, the compressor, the indexer, Engram and the router whole on every member (docs/src/model-arch-deepseek4.md); the embedding's vocabulary rows split so the first group fits at the default ubatch (TENSOR-SPLIT.md, section 4.2).
  One group of width 4 on four MI50s runs the 1214 file with its experts in host memory and on disk, but this is not qualified on cards: of six texts checked against the HF reference at F32, a 14-token chat lies outside its limit every time it runs unchanged (abs mean of the NLL differences 0.02218, limit 0.00874), where the layer split is inside on all six.
- **Activity-based expert placement (planned):** it applies only to tensor groups; under a layer split a layer's experts stay on the device that runs the layer.
  First record each member's routed work per pass; if the busiest member is more than about 15% over the mean, choose a static expert placement once at load from a routing trace.
  Moving experts while serving, or copying hot experts, comes only if serving traffic shows a skew a static placement cannot handle.
  Moving an expert to another member changes which partial it lands in and so the order of the group sum, so outputs stay bit-identical across placements only if the sum order is fixed per expert.
  Decode for one user gains little, since each token picks only a few experts.
- **Not here:** expert parallelism (MULTI-DEVICE.md).

### 4.9 ROCm (new, 2026-11-04)

The ROCm backend implements the same `Backend` ops; the module, the runtime and the tests do not know which device backend runs, and nothing here is ROCm-only above `src/backends/rocm/`.

- **What DeepSeek takes from ROCm's Flash-Next work** (`feat/rocm-types`, [ROCM](ROCM.md), Flash-Next on ROCm): BF16 among its weight types (step 1), routed experts and the fused step (step 3), `group_rms_norm`, `signed_sqrt_gate` and the stream ops (step 4), and the layer split over ROCm devices (steps 0 and 7). A developer's plan lands its steps 1 to 3 as landing A and 4 to 7 as landing B (ROCM.md on `feat/rocm-types`, Flash-Next on ROCm), so the stream ops reach main with steps 5 to 7 unless he lands step 4 alone: DeepSeek's ROCm ops (step 9b) start at landing B, or at step 4 alone if he lands it so, and do not otherwise wait for Flash-Next's indexer, sparse attention or MTP, which DeepSeek does not call. Landing B reached main at e66541e77, so the gate's sign-at-zero mode went into ROCm's `signed_sqrt_gate` with the CPU's and Vulkan's in step 4b. Coordination is through the devlog; DeepSeek's branches never edit a developer's.
- **What only DeepSeek needs on ROCm:**
  - MXFP4 rows: the routed experts and the Engram tables of the fork layout (row kernel, routed products, prompt tile), held to the CPU's MXFP4 decoder bit for bit in its twins and products as the other ROCm types are.
    It is not in a developer's step 1 list but is in the ROCm backend's final gate matrix (ROCM.md on `feat/rocm-types`), so it is the ROCm backend's type work with a gate of its own (step 9a): the type in the backend's kernels and its one descriptor row, held by the existing MXFP4 fixtures with `--device rocm:0` and the backend's type test, landable before and apart from the DeepSeek ops, a prerequisite of step 10 and not of step 9b.
    Whether a developer takes it into his type plan or DeepSeek builds it with him reviewing is asked of him by name in the maintainers' log.
  - Every new op of section 4.2 (`hc_coeffs`, `hc_collapse_norm`, `hc_expand`, the `norm_rope_partial` modes, `compress_pool`, `indexer_scores`, `topk_rows`, `candidate_blocks`, `sparse_attention_sink`, the `route_experts` modes, the `silu_mul` clamp) and the model formats' FP8 and FP4 encoders and decoders, in `src/backends/gpu/kernels/`.
- **ROCm's rules:** every kernel compiles under the one HIP flag list of the CMake build, which carries `-ffp-contract=off`, so no build fuses a product another keeps apart; every fused multiply-add is written as `fmaf`; a sum's order is the CPU's or Vulkan's where the op claims those bits, else ROCm's own bits held to the CPU's bound (`docs/src/backends-gpu.md`); the encoders use integer operations and one correctly rounded multiply, so the CPU, Vulkan and ROCm store identical bytes, checked by the encoders' subnormal-scale cases on the device; `implements` names each op, so a ROCm device without one refuses the model at load by its name.
- **Tests:** one test owner per op, run with `--device rocm:0` as with `--device vulkan:0` (as the reviewer ruled for Flash-Next's ROCm ops); then the tiny suites on one MI50 under ROCm, slice invariance bitwise, `llmx-split-check` over ROCm stages bit-identical to one ROCm device, and the device against the CPU on the real file in a window.
- **Speed:** ROCm and Vulkan cells are recorded side by side on the same cards; the fork's HIP build is the matched reference for ROCm, as it is for ROCm's other models.

## 5. Correctness gates

1. **Tiny models** (the gate revision of 2026-09-26): `tools/` builds tiny `deepseek41` and `dflash` models through DeepSeek's `ModelArgs` and `Transformer` at the pinned code (for V4.1 the local checkpoint's, read-only and pinned by the SHA-256s of the provenance, compared with the Hub's at 1017's 1bae0e10 only where that is reachable without a download; for V4 0731's 7872f01b, its source settled when step 15 starts), its kernels replaced by F32 CPU code, its top-k by llmx's total order, the model formats' QDQ on and the activation QDQ off, the real tokenizer, with every layer kind, selection and candidate blocks engaged within 256 tokens, and writes them in the fork's layout and in upstream's.
   They hold 2e-5 per logit and 1e-5 NLL across ubatches, threads, decode after prefill, scoring, `--then-ids`, cuts at every offset around group edges, and splits; decisions within a measured margin of a tie run in forced mode (the port takes llmx's selections). Hosted CI runs them.
   For V4 the port is cross-checked against transformers' `deepseek_v4` on the same weights, and a fork at a multiple of 128 must continue bit-identically, the carried ratio-4 halves included.
2. **Ops:** every new op against its math reference; QDQ exhaustively against decoders written from the format description; Sinkhorn against float64; top-k at widths 1 to 2^18 with ties, NaN and -inf fillers and any tiling.
3. **The real file, layered and file-exact:** the official code with the CPU kernel port on the GGUF's weights as `tests/spec_decode.py` decodes them, activation rounding off, F32, its router top-k in llmx's total order (biased score descending, a tie to the lower expert id); for V4 transformers' `deepseek_v4` on the UD weights. Both parts pass, or the file is not qualified.
   Part A, layered: every op of every layer, the Engram and the head is run in the official code on llmx's own dumped inputs, once in F32 and once in float64; an op's bound is 2 x the official F32 op's error against its float64 op on the same inputs (the image rule of item 8), frozen from the reference alone, and each row's error is its largest difference from the float64 row over max(1, the row's largest magnitude).
   A position over its op's bound is allowed only where the reference shows a discrete choice the model defines within reach of the difference, an FP8 or FP4 code boundary or a router's 6th against 7th expert below 1e-4, and the op meets the bound with that choice forced to llmx's; router picks are equal apart from exact ties, and the head on llmx's last layer has top-1 equal at every position.
   Part B, end to end: llmx against the same reference under the budget of docs/PRECISION.md (Released files whose reference parts from itself), on two fresh 512-token prompts, one raw text and one chat-rendered tool conversation, scored once; the raw, chat, control-text and tool prompts are calibrated and reported the same way as regression data.
   On a `-vl` file its inputs include the encoder rows at the image marker's positions, from the official `vision.py` on the mmproj's weights, so an image prompt's rows are held as text rows are; until it is built, image rows' correctness on the real file is open.
4. **The 16k rule** (AGENTS.md, Traps the gates exist for): two fresh 16,384-token inputs, raw and chat-rendered, against the layered reference, on the layer split and on tensor groups of 5x2 beside it, under the frozen empirical depth contract of 2026-10-19 (QWEN38-FLASH.md section 6), its calibration pair being the reference in F32 against the reference at the engine's precision (question 6). Part B of item 3, the one-ulp perturbation arm, is its short-prompt counterpart.
5. **Devices and splits:** the tiny suites on one MI50 under Vulkan and under ROCm, and on the Radeon VII under Vulkan; slice invariance bitwise on the device; two layer shares giving identical bytes; `llmx-split-check` over CPU stages bit-identical to one CPU; the device against the CPU path on the real file by the device-against-CPU criterion; on tensor groups (step 14), the tiny models on CPU groups of 2 and 4 and on device groups of 2, and the real file's 5x2 groups against its layer split by the same criterion, ROCm int8's layer split against Vulkan's as the calibration pair.
6. **Serving:** server equals CLI equals each request alone with prefix splits at 1, 3, 127, 128, 129; a checkpoint fork continues bit-identically; `tools/server_mix_check.py`; two fresh servers give the same bytes; DSpark on equals off.
7. **Everything else unchanged:** every step keeps existing models byte-identical to main, checked by what the step can break under AGENTS.md's merge gates at landing (a docs or tokenizer step needs no device qualification), with unchanged evidence carried explicitly and a focused fix rerunning only what it touches.
8. **Images** (2026-11-16): the padded fit, a tiny `deepseek41v` tower's rows and a tiny end-to-end golden across the first MoE layer with image and text rows come from the official code (docs/ASSETS.md, The deepseek41 tiny reference) and run in hosted CI; the tiny tower's rows in CI and the release mmproj's by hand are held per image to twice the official F32 forward's error with the attention sums in llmx's order, against the official float64 rows (the reviewer's ruling of 2026-11-16: the sum order is part of what the path computes, so the reference runs at it; the official F32 error as torch orders the sums is recorded beside it as information, never a gate).

   Each row's error is its largest difference from the official float64 rows over max(1, the row's largest magnitude), the worst row an image's; "llmx order" is the official F32 forward with only the attention's exp and PV sums taken over keys in sequence, as llmx's CPU attention takes them, measured on 2026-11-16 by the developers.

   | Image (release F16 mmproj) | Grid, rows | Official F32 (information) | Official F32, llmx order | Bound, 2x llmx order | llmx CPU F32 | Headroom |
   |---|---|---:|---:|---:|---:|---|
   | corn.jpeg 450x308 | 33x47, 189 | 3.79e-6 | 1.25e-5 | 2.50e-5 | 1.28e-5 (row 23) | 1.95x |
   | carrots.jpeg 1024x701 | 51x74, 444 | 1.02e-4 | 1.09e-4 | 2.18e-4 | 1.21e-4 (row 334) | 1.80x |

   The tiny tower in CI (tests/vision.py) holds each image the same way, llmx below the bound on all four: 5.2e-8 against 1.92e-7 at the smallest grid, 3x3, up to 1.09e-7 against 3.08e-7 at 15x22.
   llmx's CPU attention sums exp and PV in key order, as every text model's does; a blocked or pairwise sum would be more precise at long rows (about 3.3x at 189 keys) but moves every CPU model's bits, so it is a precision candidate for its own branch under the full CPU HF gate, not part of image input.

### 5.1 The 1214 file's real-file gate, measured 2026-12-15 to 2026-12-22

These are the developers' measurements on DeepSeek-V4.1-Flash-1214 MXFP4 (12 shards), llmx 0.3.0 on the CPU in F32, against the official code on the GGUF's weights with activation rounding off ("arm 1"); the file is not qualified, by four rows of one op (see the last verdict of this section).

- **The released-file rule fails, and the reference fails it too.** llmx against arm 1 on the tool prompt (344 rows): 10 misses above the 0.1 margin, 96 positions short of top-5, largest logit error 4.89. Arm 1 against itself with every embedding value one F32 ulp off: 10 and 8 misses (largest margin 2.02), 81 and 48 short of top-5, largest error 2.99 and 2.78. The 10 misses stay recorded as a failure of the 0.1 rule.
- **Op replay.** Every op of every block, run in the official code on llmx's own dumped inputs, equals llmx to F32 rounding: medians 1e-11 to 6.5e-6 relative, maxima up to 1.6e-3 at a few positions where an FP8 or FP4 code flips, router picks equal except 3 exact ties (equal biased scores, which torch breaks to the higher id and llmx to the lower), the head on llmx's last layer 344 of 344 top-1 equal with largest difference 2.7e-5. The two runs part from layer 2, the first compressed layer, and the perturbed reference parts from arm 1 there by the same amount (attention output 5.5e-3 against llmx's 6.7e-3).
- **llmx against its perturbed self** (same prompt, two seeds): 8 and 8 misses, 87 and 68 short of top-5, largest error 3.28 and 2.91, NLL difference RMS 0.347 and 0.304, absolute mean 0.032 and 0.018, against the reference's 0.295 and 0.262, 0.028 and 0.011: llmx spreads a one-ulp push as the reference does. The same source built with another compiler gives 3.28 against arm 1 where the release build gives 4.89.
- **Arm 2**, the checkpoint's FP8 weights in place of the GGUF's: 320 of 344 tool rows top-1 equal to arm 1, 19 above 0.1, largest difference 9.62. The conversion to Q8_0 and MXFP4 moves the logits about twice as far as llmx's arithmetic does; that is the file's quality and no gate here covers it.
- **Calibration, frozen 2026-12-16** before llmx read a fresh prompt: the reference with every embedding value one F32 ulp off, seeds 1 to 8, against seed 0 on all six prompts; the limits per prompt are in docs/PRECISION.md (Released files whose reference parts from itself) and the record in [limits.json](benchmarks/deepseek41-1214-gate-20261215/limits.json). The seeds' worst values on the gate prompts are 11 misses, 64 short of top-5 and largest error 3.80 on fresh-raw, and 35 misses, 190 short and largest error 35.75 on fresh-tool, whose reference logits reach 208.3; on tool they are 10, 81 and 4.89, the last equal to llmx's release figure against arm 1.
- **Part B, 2026-12-16: passes.** llmx scored once on the two fresh prompts is inside all ten frozen limits, using at most 0.55 of a limit (docs/PRECISION.md, Released files whose reference parts from itself, with the scores); its values are finite, and on fresh-tool it is above |logit| 100 on the same 6 rows as the reference.
- **Part A, 2026-12-16: fails.** Every op of layers 0 to 39 and the head ran in the official code on llmx's dumped tool-prompt inputs (344 rows), in F32 and in float64, each op's bound being 2 x the F32 op's worst row error; the record of every row over a bound is [partA.json](benchmarks/deepseek41-1214-gate-20261215/partA.json).
  The hyper-connection ops are over their bounds in every layer with no code or router choice involved: the mix's pre coefficients on 6831 of 13,416 rows (up to 28.0 x the bound), the FFN input on 2645 (24.2 x), the attention output's hc_post on 2070 (16.0 x) and the FFN's hc_post on 1279 (13.2 x).
  The cause is llmx's CPU `hc_coeffs`, which sums the 20,480 squares of the flattened streams into one F32 accumulator in order: emulating that loop on llmx's streams gives an rs error up to 2.3e-5, and in the five layers checked the 50 rows with the largest emulated error are 48 to 50 of the rows over (issue 1495).
  Smaller and not yet explained: the FFN output on 7 rows (up to 2.3 x), the attention input on 8 (1.6 x), the Engram on 37 rows of its 2 layers (2.2 x) and the head on 3 rows (1.33 x), whose top-1 is equal on all 344.
  The attention output is over on 385 rows in 19 layers, up to 260 x its bound, in runs of rows that follow a KV code flip. A row is excused only by a position where the reference's own F32 arm quantizes to another FP8 window or FP4 compressed code than its float64 arm, in the row's window (p - 128, p] or among the compressed entries at or before p: 133 rows are excused and 252 in 12 layers are not, the pattern of llmx flipping codes the reference's F32 does not (issue 1518). A flip under a 1e-5 relative push, the looser test first used, is within reach of all 385 rows, and the forced-choice clause needs llmx's own codes, which were not dumped.
  Router picks equal llmx's in every layer; the float64 arm's own picks differ on 1 row in each of layers 36 and 37, with gaps below 1e-4.
- **Verdict, 2026-12-16:** the file is not qualified. Part B passes, but Part A fails on an llmx precision fault, so the gap is not shown to be the model's alone; after the fixes (issues 1495 and 1518), Part A and Part B's two fresh prompts are run again under the frozen limits.
- **Part A, 2026-12-22, main 56dedb985** with the fixes of issues 1495, 1518 and 1572: 4 rows of one op are over their bound and not excused, every other op passes; the record is [partA.json](benchmarks/deepseek41-1214-gate-20261222/partA.json).
  It ran on the dumps of an older build with the same three fixes, whose 492 dump files and logits the build of main repeats byte for byte.
  The attention output is over on 214 rows in 9 layers, up to 111 x the bound, and all of them are excused: with llmx's own FP8 and FP4 codes forced into the reference every row is inside its unforced bound, at 0.51 of it at most, and each row over has a code boundary within its reach.
  llmx's values before those codes are nearer to float64 than the official F32 arm's; 59 of its codes differ from float64's over all layers, against 120 of the official F32 arm's.
  Router picks equal both arms' in every layer.
  The head is inside its bound at 0.26 of it, with top-1 equal on all 344 rows.
- **The four rows are in the attention's input**, the collapse of the streams and its RMSNorm: layer 12 row 0 at 1.53 x its bound, layer 16 row 0 at 1.19, layer 21 row 133 at 1.06 and layer 22 row 60 at 1.22, all in column 2455.
  They stay open and are not passed. No fault of llmx is found: the op rebuilt from the dumps gives llmx's bits in every layer, its median error is 0.93 of the official F32 op's, and in these rows its roundings add up to 1.15 to 2.97 F32 units where the official op's come to 0.15 to 0.97.
  The official F32 op misses the same bound against itself on 1 of the 13,416 rows when it adds its four streams in reverse, and on 1 when it adds them in pairs; were its worst row taken over these orders as well, all four rows would be inside, at 0.85 of the bound at most.
  Whether a rounding-only op may take its bound from such a list of orders is not decided, and the bound stands as written.
- **Part B, 2026-12-22, the same build: passes** all ten frozen limits, using at most 0.62 of one (docs/PRECISION.md, Released files whose reference parts from itself).
- **Verdict, 2026-12-22:** the file is not qualified: Part B passes and Part A has the four rows above open. The faults of issues 1495, 1518 and 1572 are gone from it.

## 6. Speed gates

- **Arms:** llmx against the fork at its newest DeepSeek commit with the same 1017 file, on the same cards, at default clocks, cards pinned, rounds interleaved, contention recorded; llmx `--dtype int8` is the arm matched to the fork's 8-bit activations, and `auto` is reported beside it. llmx runs each cell on Vulkan and on ROCm (revision of 2026-11-04), and the fork's ROCm build is the reference both are held to. Upstream llama.cpp (which has the indexer) is reported where it runs, gating nothing.
- **Cells:** the architecture gate's pp64, pp247, pp512, pp4096, tg32, tg128 and pp16384 then tg512 (ADDING-AN-ARCHITECTURE.md, Gates), a 16k agent follow-up turn, cold and warm Engram with bytes read; the server through `tools/server_load.py` at 1 to 64 users, 4096/256 and 16384/128, with TTFT, ITL and end-to-end p50 and p99.
- **Pass:** at least 2x the fork's layer-split server and 1.5x its tensor split at 16 to 64 users with ITL p99 no worse; single-stream prefill and decode above the fork's layer split by the margin proposed after step 10's first measurement.
- The comparison with the fork is the phase's final gate (AGENTS.md, Merge gates), after steps 10 to 14, not each step's; each step records its own cells and holds existing models level with main.
- First support may land below a cell only as AGENTS.md allows, with the cells listed and their recovery named.

## 7. Steps

Each step is a branch off main with its own gates, landing as AGENTS.md says; every step keeps existing models byte-identical.
Between a step's commits only the builds, the focused test of the change and short microbenchmarks run; its full gates run once, at the head that lands, and each step opens with a PROPOSAL or ends with a REVIEW-REQUEST to the reviewer.
Revised 2026-11-04: steps 4a, 4b and 9 are new, and every later step is renumbered by one; by the reviewer's review the same day step 9 is two steps, 9a and 9b, with no renumbering.

| | Step | Gate |
|---|---|---|
| 0 | Measure and vet, no llmx code: the fork on the 1017 file at the cells of section 6 in a whole-machine window; TileLang 0.1.12's casts and fast-math read; the reference environment (a torch with `float8_e8m0fnu` and `float4_e2m1fn_x2`) | numbers recorded here |
| 1 | This page, and its revision of 2026-11-04 | The reviewer's and a developer's reviews and the owner's decisions; the revision reviewed by the reviewer alone, a developer being away |
| 2 | The reference tool: tiny generator, GGUF writer in both layouts, the fork's and upstream's (upstream's MXFP8 tables, written F32 here, with step 16), goldens, the layered file-exact reference, in the environment at `<work>/llmx-dsdev2-env` on a copy of the checkpoint's code checked against its digests; it pins Engram's fill, cut and map against `engram.py` and the absence of its convolution | the gates of section 5.1 on the port itself |
| 3 | The `joyai-llm` pretokenizer and the Unicode table | ids equal to `tokenizers` on the multilingual set, the specials and a long prompt; qwen2 and qwen35 ids unchanged |
| 4a | The hoist: qwen4exp's n-gram hash and gate into `arch/blocks.hpp`, the configuration fields they read passed as arguments, behaviour unchanged, a commit of its own (section 4.4) | qwen4exp byte-identical: its own tests, Flash-Next's logits on the CPU and on four MI50s at the 2x2 `--dtype int8` placement against main |
| 4b | The shared n-gram lookup generalized: `NgramHash` (fill, cut, token map, per-layer ranges), `signed_sqrt_gate`'s sign-at-zero mode on the CPU, Vulkan and ROCm | qwen4exp byte-identical as in 4a; the hash's DeepSeek form against values from the reference; the mode at +0 and -0 |
| 4 | The module opened: configuration, refusals, plan, footprint, `info`; the plan refuses the architecture by name | `arch-deepseek4` with every refusal's text |
| 5 | The runtime additions: the cache kind with entries and state, token history on two stages, crossing rows, `native`, a role over a run of output rows, a load hook for buffers derived from weights (Engram's `engram_q` times `engram_k`, step 4's `engram_norm_weight`); today the token history must sit on one layer that keeps a recurrent state, with a padding id inside the vocabulary (`runtime.hpp:433-435 at 840b96ec7`), which the new cache kind meets or the step relaxes, beside the stage limit of section 4.3 | existing architectures byte-identical; their own tests |
| 6 | The CPU ops, the position tables' values (`fill_tables`, against values written from model.py's YaRN formula), and `group_rms_norm` at Engram's eps 1e-20; the sign at +0 and -0 was step 4b's | each op's unit test |
| 7 | V4.1 on the CPU | section 5.1 on the tiny models; split-check over CPU stages; the real file not recorded, since it is 376 GiB on a 62 GiB host and the CPU streams no weights per pass, so its first record is step 10's |
| 8 | The Vulkan ops; as built (2026-11-06): ten kernels for the ten ops, `topk_rows` and `candidate_blocks` one kernel, the routing rule its own kernel, the clamp and the rope forms new builds of `silu_mul` and `norm_rope_partial`, and `moe_step` running the base's ops for that rule or a clamp (docs/src/backends-vulkan.md) | `backend-vulkan` against the CPU; existing SPIR-V unchanged or level on both cards; as measured: the format codes and the selections bit for bit and the rest within 1e-5 or 1e-6, since RADV fuses no `fma`, the tiny suite on one MI50 within the CPU's bounds, every existing SPIR-V module byte-identical, so the Radeon VII check is the tiny suite alone |
| 9a | MXFP4 on ROCm, the ROCm backend's type work (section 4.9), landable before and apart from 9b | the existing MXFP4 fixtures with `--device rocm:0` and the backend's type test; existing ROCm models byte-identical |
| 9b | The DeepSeek ROCm ops, from a developer's landing B (his steps 4 to 7), or his step 4 if he lands it alone (section 4.9); as built (2026-11-06): a kernel for each op, `topk_rows` and `candidate_blocks` one, the routing rule its own, the rope forms their own and the clamp an argument of `silu_mul`'s kernels, `moe_step` the base's sequence (docs/src/backends-gpu.md) | each op's test with `--device rocm:0` against the CPU; the tiny models on one MI50 under ROCm; existing ROCm models byte-identical; as measured: the formats, the selections, the routing picks, the collapse, the expansion, the index scores and the non-plain rope forms bit for bit and the rest within the check's bounds, the tiny suite on one MI50 within the CPU's bounds, Qwen3 and Qwen3.5 outputs byte-identical |
| 9c | `native`: the entries' and the window's packed bytes in the model's formats on the CPU, Vulkan and ROCm, then the default cache type of an entries plan (owner, 2026-11-05) | outputs identical to `f32`; the footprint at the packed sizes |
| 10 | V4.1 on ten MI50s, Engram from the file, on Vulkan and on ROCm, after 9a and 9b | section 5.3 to 5.5; the speed cells measured and recorded |
| 11 | Serving: checkpoints, pause, reuse; until it lands, `serve` refuses the model by name as the scheduler is made (`ModelPlan::unserved`, set in step 7); as built (2026-11-09): an entries layer keeps a state slot, so the server's checkpoints, parking and tiers serve it unchanged and the refusal and its field are gone | section 5.6; the server cells measured and recorded |
| 12 | The exact prefill skip | logits, states and forks bit-identical on and off; speed recorded |
| 13 | DSpark, its drafter ops on ROCm from a developer's Flash-Next step 6; as built (2026-11-10): the `dflash` sidecar paired by `normalize_drafter`, the stages planned as window-only blocks with their own experts and clamps, the taps written through `mix_rows` (a new ROCm kernel, `llmx_mix_rows`; the CPU and Vulkan had the op), block drafts a call through `ModelPlan::draft_block`, `Proposer::block` and `spec::draft_length`'s block bound, and the drafter's cache a state slot (`src/model/arch/deepseek4/dspark.hpp`) | section 5.6's drafting cases; acceptance recorded; as built: the tiny sidecar's drafts and draft logits against `tools/deepseek4_reference.py --dspark`'s golden, two CPU stages bit for bit with one, and drafting identity in `generate` and `serve` (docs/TESTS.md) |
| 14 | Tensor groups for these models, through Vulkan's and ROCm's collectives | section 5.5 on groups; cells recorded |
| 15 | V4 (question 1), dropped on 2026-11-24 | none |
| 16 | The upstream layout and MXFP8 (question 2) | the tiny models in that layout; the layered reference on its file |

## 8. Not chosen

- **Two modules for V4 and V4.1:** they would share every runtime addition and most ops; V4 itself is dropped (2026-11-24).
- **The window as paged history** released past 128 tokens: forks at older positions would still need state, and the ring reuses qwen35's checkpoint machinery.
- **Bounded replay, dense attention over V4.1's entries, an Engram-off switch, a running-softmax compressor, an f16 cache, emulated FP8 activations:** none is the model, or none is exact.
- **Engram tables resident on the devices on the test machine:** every MI50 is full of weights; a split by rows only on a measured gain elsewhere.
- **A converter in llmx:** llmx reads files.

## 9. The owner's decisions (2026-10-27)

Decided by the owner on 2026-10-27, after the reviewer's and a developer's clearance, every question as recommended; decision 6 is an owner-approved gate change.

| | Question | Recommendation | Decided |
|---|---|---|---|
| 1 | Support DeepSeek-V4 as well, as a variant of the same module after V4.1's CPU step (about a quarter to a third more model work, no runtime work of its own)? | yes: it fits six MI50s beside production and has an independent HF reference | yes, V4 too, after V4.1's CPU step; reversed on 2026-11-24, V4-Flash is dropped |
| 2 | Read both `deepseek41` layouts: the fork's (the file on the host) first, upstream's (Unsloth's published files, whose UD-Q8_K_XL is lossless by construction) after an MXFP8 decoder from a developer? | yes | yes, both layouts, the local one first, upstream's MXFP8 after a developer adds the decoder |
| 3 | May llmx read the other project's 1017 GGUF and its NVMe copy of the table shards, read-only, once that project says its conversion and publishing are done, rather than download a copy of 404 GB? | yes | yes, read-only once that project says it is finished, no download |
| 4 | Keep V4.1's real-model gate file-exact on that file, with no download of the lossless 508 GB file now (610 GB free less the 300 GiB reserve)? | yes; revisit when the pool has room | yes, checked against the local file's own weights, the 508 GB download skipped |
| 5 | Book whole-machine windows, production stopped and announced, for V4.1's ten-card gates (steps 0, 9, 10, 12)? | yes | yes, announced windows with production stopped |
| 6 | For the 16k rule, the depth contract of 2026-10-19 with the reference in F32 against the reference at the engine's precision as its calibration pair (a gate revision)? | yes | yes, the 2026-10-19 depth rules calibrated as proposed (a gate change) |
| 7 | Leave 1017's new FP8 of the attention output unemulated, as every activation FP8 is? | yes | yes, not emulated |
| 8 | The fork at its newest commit on the same 1017 file as the speed reference, upstream llama.cpp reported beside it? | yes | yes |
| 9 | Copy V4-0731's UD-Q8_K_XL (162 GB) back from the backup share when step 14 starts? | yes | yes, when the V4 step starts; void since V4 is dropped on 2026-11-24 |

The step numbers in this table are those of 2026-10-27; in the revised table of section 7 they are steps 0, 10, 11 and 13 (question 5) and step 15 (question 9).

The owner's requirements of 2026-11-04 (section 0), which override the plan where they differ: one module on the shared runtime under ADDING-AN-ARCHITECTURE.md's order and gates; Engram on Flash-Next's PLE implementation, generalized in its owner, with no second hash, table reader or gate; CPU, Vulkan and ROCm, ROCm's kernels without contraction and with `fmaf`; whole-machine windows from midnight rig time under the announced-window rule, on all ten MI50s (renderD128 and renderD131 opened by the owner the same day, as the coordinator relayed).

## 10. Review dispositions

Each finding of the reviewer's and a developer's reviews, rechecked against the code and the files, fixed or rejected with the evidence beside it; both cleared the plan for the owner at 07:33 and 07:36 on 2026-10-27.
The reviewer alone reviewed the revision of 2026-11-04, a developer being away (20:16, approve with six changes); a developer rechecked each point against the code, the headers and the checkpoint's files and folded them in the same day, the rows marked 2026-11-04.

| Reviewer | Finding | Disposition |
|---|---|---|
| The reviewer 07:11 | (1) a checkpoint at 128 finds the tails empty only on V4.1; V4's ratio-4 overlap carries half a group | taken: 4.3 states V4's carried halves as checkpoint state (the 2026-09-26 plan's count, 420 KiB), section 5.1 adds the V4 fork at 128 |
| The reviewer 07:11 | (2) the Unicode table must be the reference regex engine's version, pinned | taken: 4.6 |
| The reviewer 07:11 | (3) the FP8/FP4 GLSL modules declare their float controls through the kernel table | taken: 4.5; checked that the kernel table's `controls` and `preserved_controls` exist (`vulkan_kernels.hpp:1501-1530` at dd4163407) |
| The reviewer 07:11 | (4) `native` as the architecture's declared cache format, one meaning, refused where none is declared | taken: 1.3 |
| The reviewer 07:11 | the fork comparison is the phase's final gate, not each step's | taken: section 6 and the step table |
| A developer 07:27 | (1) retract by length is unspecified: today's retract reruns through `Architecture::recur`; every piece must describe the same prefix | taken: 4.3's rollback by length, positions-indexed rings with the headroom argument, replicas, failure after a source stage commits, and its tests; checked `Model::rerun` (`history.hpp:856-898` at dd4163407) |
| A developer 07:27 | (2) token history is snapshotted for one stage and advanced at its commit; two lookups on two stages need one immutable snapshot and one advancing owner | taken: 4.3's token history; checked `prepare_tokens` and the commit's advance in `passes.hpp` at dd4163407 |
| A developer 07:27 | (3) "at every step" means the existing-model invariant, checked by AGENTS.md's changed-path rules, evidence carried | taken: section 5.7 |
| A developer 07:33 | the begin_pass snapshot can read a stale tail, since the next chunk may begin after only the previous chunk's first stage commits | taken: snapshot at the first lookup stage, advance at its commit, later lookup stages read the retained snapshot, with the ordering test; checked `passes.hpp:42` and `passes.hpp:60` at dd4163407 |
| The reviewer 07:33 | cleared for the owner; a developer's changes reopen none of the four points | recorded |
| The reviewer 07:36 and 07:41 | a correction: A developer's ordering point was right and his own 07:33 too quick; cleared again at 5d2a028bd with it folded in | recorded |
| A developer 07:36 | cleared for the owner's decisions (design only, not the numerical-policy questions or implementation gates) | recorded |
| The reviewer 2026-11-04 (1) | Engram is PLE without its convolution; qwen4exp's add adds the convolution's output, so `ngram_gate` must leave the gated value in the output slot for DeepSeek | taken: 4.4's stream row; rechecked `qwen4exp.hpp:1018 at 840b96ec7` and `model.py:350-365` at e5decd76, which return h plus the gated value with no convolution |
| The reviewer 2026-11-04 (2) | the zero-dot rule was stated backwards: DeepSeek's `copysign` gives sigmoid(+-1e-3) at +-0, the CPU op takes sign 0 (gate 0.5); one sign-at-zero mode on three backends unless HF's Qwen3.8 PLE also takes `copysign` | taken: 4.2's Engram row, 4.4's gate bullets and steps 4b, 6 and 9b give the mode, tested at +0 and -0 under each rule; rechecked `model.py:362` at e5decd76 and `cpu_backend.hpp:1672 at 840b96ec7`. HF's Qwen3.8 PLE takes `gate.sign()` at transformers 5.17.0 (line 1247 of `modeling_qwen4_exp.py` at ca9f00bb, the version on the test machine), so today's op is right for Flash-Next and no finding is raised; the reviewer read the pinned 5.16.1 source at its tag in his final review (20:41), the same `.sign()` |
| The reviewer 2026-11-04 (3) | the q*k product is the model's math for both layouts: formed at load for the fork layout in F32, read as `engram_gate` upstream, on the stream norm, a module-filled ones table on the key norm, counted in the footprint; bits differ from the reference, no byte identity claimed | taken: 4.1's layout paragraph and 4.4's one-gate-path bullet, the two 80 KiB F32 tables a layer in the footprint; rechecked `model.py:356-360` at e5decd76 |
| The reviewer 2026-11-04 (4) | the hash fills with the mapped pad id and cuts only before the start and at DEAD ids; a pad id in text does not cut, where qwen4exp's EOS does | taken: 4.4's hash row and hash bullet; rechecked `engram.py:147` and `engram.py:170-174` at 11f35ecb and `qwen4exp.hpp:291-293 at 840b96ec7` |
| The reviewer 2026-11-04 (5) | step 4a is not a pure move: `ple_rows` and `ple` take `qwen4exp::Config`, which `arch/blocks.hpp` cannot see; hoist with the fields as arguments, still its own byte-identical commit; `PleScratch`'s saved rows stay qwen4exp's | taken: 4.4's order bullet and step 4a's row; rechecked `qwen4exp.hpp:58`, `qwen4exp.hpp:248` and `qwen4exp.hpp:945 at 840b96ec7`, and that `arch/blocks.hpp` names no architecture |
| The reviewer 2026-11-04 (6) | the first question: a role over a run of output rows, not a stride; a role gains a first row, its check holds first plus outputs within the tensor, no op changes | taken: 4.4's two-roles bullet |
| The reviewer 2026-11-04 (7) | step 9's dependence: A developer lands his steps 4 to 7 together as landing B; MXFP4 on ROCm is the backend's type work with its own gate, landable before the DeepSeek ops, a prerequisite of step 10, not of step 9; ask a developer by name | taken: 4.9 and steps 9a, 9b and 10; the question put to a developer by name, in the maintainers' log, with the revision's review request |
| The reviewer 2026-11-04 (8) | the reference's source: the local checkpoint read-only, the environment on the root pool, the local digests as the pin | taken: 1.3, 2.2, 5.1, step 2 and the provenance, with the full SHA-256s computed again on the test machine |
| The reviewer 2026-11-04 (9) | the order follows ADDING-AN-ARCHITECTURE.md; minor: the token history today needs a recurrent layer and a padding id in the vocabulary (`runtime.hpp:433-435 at 840b96ec7`) | taken: step 5's row, beside the stage limit of 4.3 |
| The reviewer 2026-11-04 (10) | form: the page is a plan, the STATUS block names only what exists, ASCII, docs only | recorded; docs and dead-code run again on the tree that lands |

## Provenance

- **GGUF headers on the test machine,** read on 2026-10-27 between 06:33 and 06:50 UTC by a header-only script piped over ssh (metadata and tensor infos, no tensor data; nothing written there), after `fuser` showed no process holding the files: the 12 shards `DeepSeek-V4.1-Flash-MXFP4-000{01..12}-of-00012.gguf` and `DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf` in `<pool>/models/DeepSeek-V4.1-Flash-1017-GGUF/`, and `DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf` and `BAD-trunk-experts.gguf` in `<pool>/models/dsv41-1017-sidecar-fixed/`; the chat template was taken from shard 1's header.
  The coordinator's reminder of 06:14 forbids even header reads of these files; the coordinator's decision of 06:31 then allowed a developer header reads only, of files no process writes, with every file listed, and this list is that disclosure.
  Listings only: those folders, `<pool>/models/DeepSeek-V4.1-Flash-1017/` (the checkpoint), `/opt/models/dsv41-engram-nvme` and the backup share's V4 files.
  A research helper also ran one `grep` on the checkpoint's `config.json` with its output discarded, outside the brief; disclosed here, nothing came of it.
- **DeepSeek's code and configs:** on 2026-10-27 compared through the Hub at the revisions in section 2.1 and 2.4 (no weights); the upstream layout from range reads of the Unsloth headers at 60ad3651.
  Since 2026-11-04 nothing is fetched from the Hub (the owner and the coordinator): the reference reads the code, configuration and tokenizer of the local checkpoint `<pool>/models/DeepSeek-V4.1-Flash-1017`, read-only, whose files may not carry the revision pin, so these SHA-256s are the pin, computed by a developer with `sha256sum` over ssh on 2026-11-04 at 20:20 rig time, nothing written there; a line number in one of these files on this page names the first eight digits of its digest:
  - `engram.py` 11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897
  - `model.py` e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d
  - `kernel.py` 1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455
  - `config.json` 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
  - `convert.py` 035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76
  - `encoding.py` 13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2
  - `generate.py` 8668d67f7d108e32b90d50cb0d8606889ceb2219bfe95741d84e22f70768e9f0
  - `tokenizer.json` c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b
  - `tokenizer_config.json` 6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547
  The first seven agree with the eight-digit prefixes the reviewer recorded in his review of 2026-11-04 (20:16); the tokenizer files are new here.
- **Qwen3.8's HF gate:** `modeling_qwen4_exp.py` of transformers 5.17.0 in the two environments `<work>/convenv` and `<work>/llmx-p2-q3-env` (SHA-256 ca9f00bbd73cfcfbad7ba6073b5ecc23ca27bdace58b746fe6ead6ab175efc0c, the same in both), read by `grep` on 2026-11-04.
- **The fork:** its git history and the other project's logs under `<work>`, read-only.
