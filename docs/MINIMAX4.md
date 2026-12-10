# MiniMax-M4 (planned)

Design notes for MiniMax-M4, written before any code (`docs/ADDING-AN-ARCHITECTURE.md`, The order of the work, step 1).
Nothing here is implemented, and nothing lands as M4 support before the weights, `config.json`, the tokenizer and the reference modeling code are published: correctness is the HF reference (AGENTS.md, Tests), which does not exist yet.
The generic owner changes named below land on their own merits, each with its own failing test and gates, and serve other models too.

Sources, read on 2026-12-10:

- the technical report, [arXiv 2612.11484](https://arxiv.org/abs/2612.11484) v1 of 2026-12-07, section 4.2 checked against the PDF text;
- the model's GitHub repository `MiniMax-AI/MiniMax-M4`, which holds the README, figures and the report and says the weights follow later;
- Hugging Face, where `MiniMaxAI/MiniMax-M4` does not exist on that date, and no converter, GGUF file or pull request to another runtime adds the model.

The predecessor, MiniMax-M3.1-Flash, is the `minimax-m3` architecture ([MINIMAX](MINIMAX.md)); its DSpark drafter reader is not carried forward, since M4's draft format is unknown.

## The model, from the report

A "?" is a value the report does not state, read from `config.json` at release.

| item | M4 (report) | M3.1-Flash (`minimax-m3`) |
|---|---|---|
| parameters, total / active | 2.74T / 66B | about 428B / 23B |
| layers / leading dense | 68 / 4 | 60 / 3 |
| hidden | 7168 | 6144 |
| attention | MSA2, block-sparse on every layer | MSA on every layer |
| query heads / KV heads | 128 / 1 (MQA) | 64 / 4 |
| head width | 256: one vector a token is both K and V, K the whole vector with rope on 64 dims, V the 192 dims without rope | 128, K and V apart |
| rope | partial, 64 of 256, YaRN from a 24K original context; theta ? | NeoX on 64 of 128, theta 1e7 |
| QK norm | per head, zero-centred RMSNorm (1 + w) | the same |
| sparse blocks | 16 positions a block, 128 blocks kept (2048 tokens); the first block and the query's local blocks always kept | 128 positions, 16 kept, the own block pinned |
| index branch | 16 index query heads on 1 index key head, width 128 with rope on 64; score q.k / sqrt(128), max over heads and over the pooled keys of a block, no ReLU and no head weights | 4 index heads, one a KV head, unscaled, block max |
| index keys | 4 consecutive keys pooled into one by a softmax over q_hat . k_j / sqrt(128), q_hat a learned vector a layer | one key a position |
| lookahead | from layer 2 the index branch reads the residual after layer n - 2's attention, before its MoE, through layer n's attention norm; layers 0 and 1 read their own input | none |
| MoE | 384 routed, top 4, 1 shared, expert width 5120; sigmoid scores, top-k on score + bias, weights renormalized without the bias times a scale ? | 128 routed, top 4, 1 shared, width 3072; the same rule, scale 2.0 |
| GLU | SwiGLU (the report's FLOP count); clamp ? | quick_gelu form, alpha 1.702, limit 7 |
| dense FFN width | ? | 12288 |
| vocabulary, tokenizer | ?; ChatML-format training data | 200064, `minimax-m2` pretokenizer |
| context | 1M | 1M |
| drafter | a 5-layer dense DSpark draft model trained beside the trunk | a DSpark sidecar |
| vision | a ViT of about 631M, 32 layers, patch 14, 2-frame temporal groups, 2x2 merge, 3D rope | none |
| training precision | routed experts in block-scaled FP4 (MX or NV variant ?), attention and the shared expert FP8, the sparse QKV FP8 E4M3 without scales, the indexer's Q and K block FP4 with BF16 scores | MXFP8 dense, NVFP4 experts |

Checked arithmetic: the routed experts are 64 x 384 x 3 x 7168 x 5120 = 2.706T parameters, and the active count, about 28.2B routed, 7B shared, 29B attention and the head, matches the report's 66B.
The KV cache is small, about 0.6 KiB a token a layer at f16 plus the pooled index key, about 39 GiB at 1M tokens; no SSD KV offload is needed.

## Known and unknown

| item | known from the report | unknown until release | risk |
|---|---|---|---|
| layer, head and expert counts, widths | yes | dense FFN width | low |
| K = V single vector, V a sub-range | the split 64 rope + 192 value | the order of the dims in the row | med |
| rope | partial 64, YaRN from 24K | theta, NeoX or adjacent pairing, the YaRN factors | med |
| block selection | B 16, K 128, first block kept | how many local blocks | med |
| index scores | head max, 1/sqrt(128) scale | none | low |
| index key pooling | window 4, softmax over q_hat . k | window alignment to absolute positions, rope and norm before or after pooling, the open window's handling | med |
| lookahead | the planes read, layers 0 and 1 apart | none beyond the reference's order | med |
| routing | sigmoid, bias, renormalize | the scale, the top-k grouping if any | med |
| GLU | SwiGLU | a clamp | med |
| tokenizer and chat template | ChatML data | the vocabulary, the pretokenizer, the template | high |
| tensor names and GGUF keys | none | all: no converter exists | high |
| file precision | FP4 experts, FP8 elsewhere in training | MX or NV FP4, the FP8 scale layout, the published dtype | high |
| drafter | 5 dense layers | taps, width, block size, the file | high |
| vision | the encoder's shape | its tensors and preprocessing | high |

## What llmx already has

| piece | owner today | M4 |
|---|---|---|
| zero-centred RMSNorm, per-head QK norm, partial rope with YaRN | blocks, `norm_rope_partial`, `model/rope.hpp` | reused; pairing and theta to check |
| sigmoid routing with bias and renormalization | `RouteRule::sigmoid` on every backend | reused at 384 experts |
| shared expert, leading dense layers | `blocks::SharedExpert` | reused through the config |
| SwiGLU | the default GLU form | reused; `minimax-m3`'s quick_gelu has no M4 user |
| block-sparse attention over kept block ids | `sparse_attention` with groups and blocks | reused at B 16 and one group; extended for a value sub-view of the key row and value width unequal to key width, at 128 query heads on one KV head |
| one vector as K and V | DeepSeek-V4.1's single-vector cache | its layout reused, without a sink and with V a sub-range |
| index scores | `indexer_scores` | a mode taking the max over 16 heads with the scale, over pooled keys |
| pooled key storage | DeepSeek-V4.1's `kv_pool` and `compress_pool` | a pooling mode of one learned-query softmax weight a key |
| block choice | `candidate_blocks` | the first and local blocks pinned |
| residual planes across layers and stages | none | new: two planes carried with the residual across a layer split and replicated on a tensor group |
| NVFP4 and MXFP4 experts, F8_E4M3 with a scale grid | the quant decoders and the backends' kernels | reused if the file is one of them (Low-precision weights, below) |
| DSpark drafter | DeepSeek-V4.1's reader and the shared DFlash pieces | a reader of its own once the draft format is known |

## Low-precision weights on each backend

What the backends do with the formats M4 trains in, read from the code on 2026-12-10.
GGUF NVFP4 and MXFP4 keep their block bytes and are decoded by the kernels; NVFP4's F32 tensor `.scale` is passed to them.
HF FP8 E4M3 weights stay FP8 bytes, and their tensor, channel or 128 x 128 block scales become an F32 grid that the device applies.

| format | CPU | ROCm | CUDA | Vulkan |
|---|---|---|---|---|
| NVFP4 | runs | runs, with int16 twins where one scale serves a projection | the ROCm kernels compiled; never run on a card | runs |
| MXFP4 | runs | runs, dense and routed | runs, checked on one card | runs; refused on devices without F64 and the float controls it needs |
| F8_E4M3 with scales | runs | runs, f16 prompt tiles, no int8 twin | the ROCm kernels compiled; never run on a card | runs |

HF directories of MXFP4 or NVFP4 are refused (`quant_method` not read), FP8 blocks other than 128 x 128 are refused, and an expert row window over an F8_E4M3 grid is refused on every backend.
The FP8 one-row decode on an MI50 reads well below Q8_0's bandwidth, so an FP8 file would decode slower there than the same model at Q8_0.

## Fit

The full model does not fit ten 32 GB MI50s with 125 GiB of host memory in any quantization: FP4 experts with the rest at FP8 are about 1.5 TB, Q8_0 about 2.9 TB and even 1.5 bits a weight about 0.57 TB.
Only the non-routed part, about 41 GB, fits on two cards; with the routed experts streamed from disk a token reads about 15 GB of experts, a decode bound well under 1 token a second.
A file-exact reference needs about 1.5 TB of disk.
A smaller release in the M3.1-Flash shape (about 430B total, 23B active) would fit nine or ten cards at FP4 experts, near 30 tokens a second at the bandwidth bound.

## Order of work

Prep, before the release, generic owner changes only:

1. MSA2 as modes of the one sparse-attention owner: the value sub-view of a single K = V row, MQA at 128:1, blocks of 16 with 128 kept and no sink, the first and local blocks pinned; CPU op tests against a double-precision form of the report's formulas, devices held to the twin bits.
2. The index-score head-max mode with its scale; the learned-query pooling as a mode of `compress_pool` with keys in `kv_pool` storage.
3. The lookahead residual planes in the pass, held on a branch until the release, since M4 is their only user.
4. The FP4 and FP8 gaps of the table above, as generic type work with a measured model speed gain, on any model of those types.
5. A tiny-fixture generator and a numpy form of the report's formulas for the op tests, never a substitute for the HF gate.

At the release:

1. Read `config.json`, the modeling file and the tokenizer, and turn every unknown above into a fact.
2. The module under `src/model/arch/` with its tiny fixtures from the reference's own modeling code, crossing the first sparse drop at B 16, and its suite component at the F32 bounds; the CPU first, its failing tests first.
3. The real file, or a smaller release, held to the file-exact HF reference over the 512-token windows and the 16k sequences.
4. Backends in order: CPU, ROCm, CUDA, Vulkan, each with the suite on its device and a timing round against the reference runtime on the same cards.
5. The DSpark drafter, then vision.

## Open questions

- Whether a smaller M4 is released, which decides whether any device placement can run it whole.
- The storage for a file-exact reference of the full model.
- Whether the `minimax-m3` module is kept beside M4 or retired when M4 lands.
- The speed target: no useful decode of the full model is possible on ten MI50s.
