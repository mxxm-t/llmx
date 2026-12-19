# Mistral 5 Nano (NemoChonk), planned

Mistral 5 Nano (Preview), published 2026-12-17 as `mistralai/NemoChonk-Nano-95B-A7B-Preview`, is a 95.2B mixture of experts with 6.7B active parameters, text and image input and a 1M-token context.
This page is the design for running it in llmx: the shapes, the forward pass of each layer kind, the GGUF convention the files on the Hub use, what llmx already has and what is new, and the gates.
The plan's steps and their state are in [STATUS](STATUS.md), block "Mistral 5 Nano".

## 1. The checkpoint

The release is Mistral's native layout: `params.json`, `tekken.json` and four `consolidated-*.safetensors` shards, 63.28 GB in all.
It is not a BF16 checkpoint of 190 GB: the routed experts are stored packed as MXFP4 and the rest as BF16.

| Tensor class | Stored as | Params | Bytes |
|---|---|---|---|
| routed experts, 28 layers x 512 | MXFP4: U8 E2M1 pairs and one U8 E8M0 scale per 32 inputs | 47.9 G | 47.92 GB |
| GDP mixers, router, latent projections, indexer keys | BF16 | 2.15 G | 4.31 GB |
| token embedding and output head, untied | BF16 | 1.61 G | 3.22 GB |
| sparse-attention q/k/v/o, indexer q, shared experts, dense FFN | BF16 with an F32 `qscale_weight` per 1x32 block | 1.23 G | 2.47 GB + 0.15 GB scales |
| MTP block (one layer, its own 512 MXFP4 experts) | as above | 1.79 G | 1.86 GB |
| vision tower and adapter | BF16 | 1.67 G | 3.34 GB |

The publisher's reference serving rounds each BF16 matrix that has a `qscale_weight` to E4M3 with a UE8M0 power-of-two scale per 1x32 block at load (MXFP8), and quantizes those matrices' activations and the routed experts' activations to MXFP8 dynamically.
The BF16 values are the masters: only 206 of the 3072 values of one row of layer 5's `wq` are E4M3 values under their scale.
The reference also has a BF16-trunk path that ignores `qscale_weight`, and the GGUF files on the Hub store that trunk.

## 2. Shapes

- Residual 3072, three residual streams (section 4), RMSNorm eps 1e-5, no embedding scale, vocabulary 262144, untied head computed in F32.
- 72 sublayers from `hybrid_layer_pattern`: 32 `M` (GDP linear attention), 8 `*` (sparse MQA), 28 `E` (latent MoE), 4 `-` (dense FFN).
  As llmx layers that is 40 layers, a mixer each: 4 with a dense FFN, 28 with a latent MoE, 8 with no feed-forward part.
  The checkpoint numbers tensors by sublayer and stores an `E` under the index of the mixer before it; the GGUF files number the 40 layers and the MTP block as layer 40.
- GDP: 24 heads, q and k head width 128, v head width 64, three Householder steps a token, depthwise causal convolution of width 4.
- Sparse MQA: 16 query heads of 256 over one K and V head of 256, no positional encoding, scale 256^-0.5, keys chosen by an indexer of 4 heads of 128, top 2048.
- Latent MoE: 512 experts, top 10, one shared expert; routed experts run in a latent of 768 with an expert width of 4096; shared expert 3072 -> 4096 -> 3072; dense FFN 3072 -> 12288 -> 3072.
- MTP: one block of sparse MQA and latent MoE on a single stream, applied three times by the reference.
- Vision: 30 layers at 2048, 16 heads, patch 14, images up to 1540, 2x2 patch merge, an adapter to 3072.

## 3. The layers

What follows is read from the publisher's reference implementation; items marked "to confirm" are checked against it on real values before the math is written.

### GDP (gated DeltaProduct)

- `qkv = conv_silu([wq x | wk x | wv x])`, depthwise over 3072 + 9216 + 4608 channels, width 4, causal, conv state per sequence.
- k and v hold three keys and values per head, head-major: `k[h][j][128]`, `v[h][j][64]`, `beta[h][j] = sigmoid(w_beta x)`, all F32.
- q and every key are L2-normalized (eps 1e-6 inside the rsqrt), q scaled by 128^-0.5.
- Decay once a token: `g = -exp(A_log) * softplus(w_decay x + dt_bias)`, no lower bound.
- State `S[h]` of 64 x 128 in F32: `S *= exp(g)`, then for j = 0..2 `S += beta_j (v_j - S k_j) k_j^T`, then `o = S q`.
  That is the gated delta rule over three sub-tokens a token, with decay only on the first and the output read only after the last.
- Output gate: `o_norm(o * silu(wo_gate x))`, an RMSNorm per head of 64 with each head's own weight, `ssm_norm` holding heads x 64 (the gate before the norm, unlike qwen35), then `wo`.

### Sparse MQA with an indexer

- `q = wq x` (16 x 256), `k = wk x`, `v = wv x` (256 each), no rope, no q or k norm, softmax over the selected keys, `wo`.
- Indexer: `qi = wq_b(LayerNorm(x))` (4 x 128, LayerNorm with bias, eps 1e-6), `ki = LayerNorm(wk_i x)` (128, with bias), head weights `w = weights_proj(x) * 128^-0.5 * 4^-0.5`.
- Score and selection: `sum_h w_h relu(qi_h . ki_s)` over causal positions, top 2048, and a prompt of 2048 positions or fewer attends to all; the tiny goldens confirm the ReLU and the all-positions rule (llmx's scores past a row's length are -inf), while the tie order is still to confirm, as no fixture pick sits within 6e-5 of a tie.
- Each of the 8 attention layers has its own indexer; none reuses another's selection.
- The reference stores K, V and the indexer keys in FP8 by default; llmx keeps its own cache types (`docs/PRECISION.md`), each position's index key a pooled row of one position beside K and V.

### Latent MoE with a shortcut read

- The router and the routed path read the streams as they were before the layer's mixer (the shortcut): `r = shortcut_norm(read_shortcut(S))`.
- Router: `logit = gate(r)` in F32, select the top 10 of `sigmoid(logit) + bias`, weights `sigmoid(logit)` of those, normalized to sum 1 and times 3.16.
- Routed: `latent = down(r)` (768), `sum_e w_e w2_e(a(w1_e latent))`, ungated experts, then `routed_norm` (RMSNorm over 768) and `up` to 3072.
- Shared: `w2(a(w1 f))`, where `f = ffn_norm(read_ffn(S'))` reads the streams after the mixer's write; the layer's update is routed plus shared.
- `a(x) = relu(16 tanh(x / 16))^2`, the clamped squared ReLU; the dense FFN is `w2(a(w1 f))` as well.

### MTP

- `x = eh_proj([enorm(embed(next token)) | hnorm(h)])`, h the target's final hidden after the readout and the final norm.
- One pre-norm block on a single stream: sparse MQA with its own indexer, then the latent MoE whose shortcut reads the block's input, then a shared head norm and the target's head.
- The shortcut is Nano's: its block carries `ffn_pre_exp_norm`, and the routed input is `rms(x, ffn_pre_exp_norm)` of the block's input; Flash's block carries none, and the routed input is the ffn-normed residual, as the shared expert's is in both.
- The block's cache row at a position pairs that position's token with the target's hidden row before it, so a sequence's first token has none; llmx keeps the block's KV from position 1 and runs it as `--drafter embedded` (docs/src/model-arch-nemochonk.md), a chain's later draft reading the block's own normed output as its hidden row.

## 4. The wide residual

- Three streams of 3072, each the embedding at the start.
- A part reads `sum_s sigmoid(read_s) x_s` and normalizes it with the part's norm.
- A part writes `x_s = ret_s x_s + 2 sigmoid(write_s) u`, `ret_s = 1 - 0.1 sigmoid(-retention_s)`, the same update into every stream.
- The final readout mixes the three with its own weights before the output norm.
- The GGUF files store each part's weights as `hc_*_read` [3], `hc_*_mix` [3, 3] and `hc_*_write` [3] in F32, values derived from those logits by the converter; the map is confirmed on the real tensors before the reader is written.
- The residual row llmx carries is the three streams, 9216 floats, which is also what a crossing between devices carries.

## 5. The files llmx reads

The GGUF files on the Hub, converted from this checkpoint, name `general.architecture` `nemochonk` and share one tensor naming:
- `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`: MXFP4 (59.90 GB: BF16 trunk, MXFP4 experts, MTP included), IQ2_M (37.04 GB), and `mmproj` BF16 (3.38 GB, `clip.projector_type` `pixtral`);
- unsloth (UD-Q4_K_XL, UD-Q8_K_XL, the MTP block in a file of its own), lmstudio-community and others.

Keys under `nemochonk.`: 41 blocks with per-layer `feed_forward_length`, `head_count_kv` and `expert_feed_forward_length` arrays that give each layer's kind, `moe_latent_size`, `expert_weights_scale`, `expert_gating_func`, `router_bias_space`, `attention.indexer.*`, `ssm.*`, `hyper_connection.count` and `nextn_predict_layers`.
The tokenizer is `gpt2` with `tokenizer.ggml.pre` `tekken-num3`, and the chat template is in the file.
The module reads this convention, so every file on the Hub that keeps to it runs.

The first gate file is the MXFP4 file: it is the checkpoint's own weights with no rounding.

## 6. What llmx has, and what is new

Already there, reused through their owners:
- the gated delta rule, the causal convolution and the gated RMSNorm of qwen35 (`Op::gated_delta_rule`, `Op::causal_conv_silu`, `Op::gated_rms_norm`) and its recurrent state slots and checkpoints;
- the indexer, top-k and sparse attention of the DeepSeek-V4.1 and qwen4exp modules (`Op::indexer_scores`, `Op::topk_rows`, `Op::sparse_attention`, `Op::layer_norm`);
- residual streams mixed and written by fixed weights (`Op::mix_streams`, `Op::inject_streams`);
- MXFP4 experts and sigmoid routing with a selection bias (`Op::routed_experts`, `Op::sigmoid_routing`);
- the MTP drafter hooks, and the vision encoder contract with the image path.

New:
- three Householder steps a token in the gated delta rule, as a parameter of `Op::gated_delta_rule` whose default is one step;
- the gate before the norm in `Op::gated_rms_norm`, as a form of that op;
- the clamped squared ReLU, and ungated routed experts;
- the shortcut read: the MoE reads the streams before the mixer, so the mixer part writes the shortcut row into a slot the feed-forward part reads; when the feed-forward part runs on another device (experts on the host), that row crosses with the residual, which is runtime machinery added in a commit of its own;
- the `tekken-num3` split: tiktoken-style pieces with digits grouped in threes from the right and no contraction branch, whole pieces before BPE, no NFC, 1000 control tokens;
- the Pixtral vision tower: 2D rope over patch rows and columns, RMSNorm, SwiGLU, a 2x2 patch merge, `[IMG_BREAK]` after each row and `[IMG_END]`, and the processor's resize;
- reading a reply's `[TOOL_CALLS]name[ARGS]` calls and `[THINK]` reasoning back; the template itself, its reasoning-effort setting included, renders with the existing renderer as transformers renders it.

## 7. Precision and references

- No HF transformers implementation exists.
  The reference is a torch implementation written from the publisher's math into `tools/`, run on the CPU in F32 with the file's exact weights; that is a gate revision the maintainer approves.
- The exact weights are the BF16 trunk and the MXFP4 experts as stored, with F32 activations and sums, per `docs/PRECISION.md`.
  The publisher's MXFP8 trunk and MXFP8 activations are a lower precision and are never the default.
- The tiny fixture is a random-weight model of the real architecture with every layer kind, written by that reference.
- The released model does not fit a host at F32, so it is checked against the reference's layers run one at a time on the real file (`tools/nemochonk_file_reference.py`, docs/ASSETS.md).
- The router's biased scores of the real file come within 7.2e-7 of each other at the top-10 cut, where the reference's F32 cannot order the experts, so the reference takes llmx's pick wherever every expert the two picks differ in scores within `MARGIN_ULPS` ulps of its own k-th score (`RouteFollower`, as for minimax-m3 and Inkling-2).
  `MARGIN_ULPS` is twice the largest deviation of llmx's CPU F32 router scores from the reference's over the first 64 ids of the long raw row, every pick followed and the weights exact: 304 ulps, from 152 ulps (2.21e-6), with no pick differing there (2026-12-18, llmx 9560ef796), frozen before the gate's rows were run; a pick beyond it fails the row and is never a reason to widen it.
- The indexer keeps 2048 keys, so a raw row of 2304 tokens is the gate's sparse row; the reference records how far keeping every key would move each sparse position's attention output.
  An indexer score is a weighted sum of relu terms, so many keys score exactly 0, and on that row 158 of layer 22's 256 sparse positions cut inside a run of up to 703 such keys; there the reference keeps the lower keys, llmx's order (docs/DEEPSEEK4.md, section 4.2), where torch's topk leaves the choice unspecified.
- KV per token at f16: 8 layers x 512 values, about 8 KiB, so 1M positions take about 8.6 GB; the GDP state is about 25 MB a sequence.

## 8. Converter and published files

llmx writes its own GGUF files of this model, in the `nemochonk` convention, from the consolidated checkpoint:
- the converter maps names, reorders the expert nibbles into ggml's MXFP4 blocks (scale byte unchanged), and derives the stream weights; its MXFP4 output is checked tensor for tensor against the MXFP4 file on the Hub;
- files: MXFP4 (lossless, about 59.9 GB), the Q8_0 trunk with the MXFP4 experts (about 55.0 GB), and `mmproj` BF16 (lossless, 3.38 GB); a smaller expert type for one 32 GB card is measured before it is proposed;
- a file is published only after llmx matches the reference on that file.
