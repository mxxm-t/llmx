# Mistral 5 Nano and Flash (NemoChonk)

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
- Output gate: `o_norm(o * silu(attn_gate x))`, an RMSNorm per head of 64 with each head's own weight, `ssm_norm` holding heads x 64 (the gate before the norm, unlike qwen35), then `wo`.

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
- In llmx the layer is one `Backend::moe_step` with a latent and experts without a gate ([backends-backend](src/backends-backend.md)), so `--cpu-moe --expert-cache` runs its experts on the device from slots, as for the other routed models ([MOE-OFFLOAD](MOE-OFFLOAD.md)).
  Without `--expert-cache`, `--cpu-moe` keeps them on the CPU; a tensor group, which has no plan without slots, takes what slots fit.
  On a group each member's slots hold its hidden rows of the up and the down matrix, and the members' routed sums join in the latent.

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
- a reply's `[TOOL_CALLS]name[ARGS]` calls and `[THINK]` reasoning, read by their tokens as mistral_common 1.13.1 reads them (docs/SERVER.md, Tool calls), and control-token text in a request read as plain text, as its encoder does; the template itself, its reasoning-effort setting included, renders with the existing renderer as transformers renders it.

## 7. Precision and references

- No HF transformers implementation exists.
  The reference is a torch implementation written from the publisher's math into `tools/`, run on the CPU in F32 with the file's exact weights; that is a gate revision the maintainer approves.
- The exact weights are the BF16 trunk and the MXFP4 experts as stored, with F32 activations and sums, per `docs/PRECISION.md`.
  The publisher's MXFP8 trunk and MXFP8 activations are a lower precision and are never the default.
- The tiny fixture is a random-weight model of the real architecture with every layer kind, written by that reference.
- The released model does not fit a host at F32, so it is checked against the reference's layers run one at a time on the real file (`tools/nemochonk_file_reference.py`, docs/ASSETS.md).
- The router's biased scores of the real file come within 7.2e-7 of each other at the top-10 cut, where the reference's F32 cannot order the experts, so the reference takes llmx's pick wherever every expert the two picks differ in scores within `MARGIN_ULPS` ulps of its own k-th score (`RouteFollower`, as for minimax-m3 and Inkling-2).
  `MARGIN_ULPS` is twice the largest deviation of llmx's CPU F32 router scores from the reference's over the first 64 ids of the long raw row, every pick followed and the weights exact: 304 ulps, from 152 ulps (2.21e-6), with no pick differing there (2026-12-18, llmx 9560ef796), frozen before the gate's rows were run; a pick beyond it fails the row and is never a reason to widen it.
  Flash's file chooses by logit plus bias (section 9), so `MARGIN_ULPS` is frozen per bias space, and its keys' distances are ulps of the k-th logit plus bias: 768 ulps, twice the largest deviation measured the same way on Flash's file, 384 ulps (7.39e-6 at most in value), with no pick differing (2026-12-19, llmx bf55c834f), frozen before the gate's rows were run.
  At that margin llmx's CPU F32 path passes Nano's five rows on Flash's file: the window NLL error is at most 9.5e-7 against 0.02, every top-1 agrees, and the sparse row follows two picks, each 2 ulps from the k-th key, and none beyond it (docs/STATUS.md).
- The indexer keeps 2048 keys, so a raw row of 2304 tokens is the gate's sparse row; the reference records how far keeping every key would move each sparse position's attention output.
  An indexer score is a weighted sum of relu terms, so many keys score exactly 0, and on that row 158 of layer 22's 256 sparse positions cut inside a run of up to 703 such keys; there the reference keeps the lower keys, llmx's order (docs/DEEPSEEK4.md, section 4.2), where torch's topk leaves the choice unspecified.
- At 16,384 tokens the Nano MXFP4 file is held on ROCm over four MI50s to limits of its own on a raw and a chat input, and passes them at the default path and at float32, as a layer split and at tensor width 4 (docs/PRECISION.md, Mistral 5 Nano 16k depth scores, which also lists what those runs do not cover).
- KV per token at f16: 8 layers x 512 values, about 8 KiB, so 1M positions take about 8.6 GB; the GDP state is about 25 MB a sequence.

## 8. Converter and published files

llmx writes its own GGUF files of both models, in the `nemochonk` convention, from the consolidated checkpoint:

```
python -X utf8 tools/nemochonk_convert.py convert CHECKPOINT OUT.gguf --name NAME --mmproj OUT-mmproj.gguf --base-model ORG/NAME --shard-gb 50
python -X utf8 tools/nemochonk_convert.py compare OURS.gguf THEIRS.gguf
```

- It needs Python with numpy and, from the repository, only `tests/spec_decode.py`, and it reads the layer pattern itself, since the test's fixture reads the same pattern on its own.
- The converter maps names, reorders the expert nibbles into ggml's MXFP4 blocks (scale byte unchanged), puts the Householder steps' rows step first, widens vectors, the router and the convolutions to F32, and derives the stream weights and the decay from their logits.
  Everything but those derived vectors is the checkpoint's value; Nano's `qscale_weight` tables (section 1) are not written.
- The derived vectors (`hc_*` and `ssm_a`) are computed in F64 and rounded once, so they have the same bits on every machine.
  On Nano 922 of the 1075 text tensors and all 277 `mmproj` tensors are byte-identical with ggml-org's files, and the 153 that differ are derived vectors, each within 1 ulp: that file's values follow the F32 `exp` of the machine it was made on.
  That is ggml-org's file of 2026-12-18 (sha256 `52fdf74c...`); its repositories have since replaced it with smaller files whose other matrices are Q8_0 and whose MTP block is a file of its own.
- `--trunk q8_0` rounds the trunk to Q8_0, a lossy file of about 55.0 GB for Nano; the default keeps BF16, 59.9 GB for Nano and 255.1 GB for Flash.
- `--shard-gb N` writes the text file as `OUT-00001-of-0000N.gguf` and so on, whole tensors in order and no file above N GB (10^9 bytes), its header counted; the first shard holds the metadata and is the one llmx opens. Without it the text is one file.
- The licence, languages and tags of the checkpoint's `README.md` and the repository `--base-model` names go into the `general.*` keys of the text file and the `mmproj`.
- The chat template is `tools/nemochonk_chat_template.jinja`, or the file `--chat-template` names.
  The publisher ships none, so ours is held to mistral_common 1.13.1's text and ids ([TESTS](TESTS.md), `chat-template`), its order of an image and texts included (The vision tower, below).
- The suite's `nemochonk-convert` component runs it on a tiny checkpoint ([TESTS](TESTS.md)).
- A file is published only after llmx matches the reference on that file.
  Nano's own file (59.90 GB, sha256 `b8c86a67...`) passes the five rows of section 7 on the CPU at F32: every top-1 agrees at 709 positions, and the largest window NLL error is 3.3e-7 against 0.02 (docs/STATUS-2026-12.md, Mistral 5 converter test and docs).
  Flash's own six shards hold the 1374 text tensors of the one-file conversion that passed those rows (section 9) byte for byte, and their metadata differs in the `general.*` licence, language, tag and source keys and the `split.*` keys alone, so the rows were not run again on the shards.

### The vision tower

The `mmproj` file (projector `pixtral`, BF16) holds a ViT of patch 14, 2048 wide, 30 blocks of 16 heads of 128, RMSNorm (eps 1e-5, weight only), q, k, v and output products without bias, a SwiGLU feed-forward of 6144 and a 2D rope of base 10000 on adjacent pairs, rows on the even frequencies and columns on the odd ones; then the merger's RMSNorm over every patch, `mm.patch_merger` over each token's 2x2 patches (8192 to 2048), and the adapter's `mm.1` (2048 to 3072), the GELU and `mm.2` (3072 to 3072).
An image of h by w tokens takes h (w + 1) rows, each token row followed by `[IMG_BREAK]` and the last by `[IMG_END]`, both rows of the text model's `token_embd`, at plain text positions; llmx reads them from the text file (`docs/src/model-arch-pixtral_vision.md`).
The text model takes them at the ids of `[IMG]`, and nothing in it depends on whether a row is an image's ([VISION](VISION.md), section 14).
An image stays in its own turn, and several images follow one another with nothing between them, as mistral_common 1.13.1 encodes them (tokenizer version 15, special ids 10, 12 and 13).
Where a user turn holds one image, last after any number of texts, mistral_common 1.13.1 puts the image first; every other order, and a tool result's, stays as given.
Its source calls this a compatibility hack that a later version removes, so the rule is in the chat template the converter writes and not in llmx, which renders what the file says.
Files converted before 2026-12-29, and those of others that keep the order given, need the image sent first in such a request, as the CLI's `--image` does, or `--chat-template-file tools/nemochonk_chat_template.jinja`.

Preprocessing is mistral_common 1.13.1's `ImageEncoder`: the longest side brought within 1540 pixels, each side ceiled to whole 28-pixel cells, an image Pillow does not open in mode RGB composited onto white, cv2's float32 `INTER_CUBIC` resize and the CLIP mean and std in three F32 steps (`docs/src/image-image.md`).
An RGB PNG with a tRNS key stays in mode RGB, so mistral_common, and llmx with it, leaves its keyed pixels as they are, where a palette or gray tRNS and an alpha channel are matted.
OpenCV keeps the cubic's coordinate, fraction and weights in double and rounds each weight once to float: a float coordinate missed cv2 4.10 by 0.0172 on the 0..255 scale, the double one by 9.2e-5.

The reference, `tools/pixtral_vision_reference.py`, is written from Mistral's definition; on the Nano file's weights with random pixels of 224x336 (96 tokens) it matches transformers 4.57.1's `PixtralVisionModel` and `Mistral3MultiModalProjector` at F32 to 4.44e-6 max abs (1.57e-5 of a row).
The GELU's form conflicts between sources: `params.json` sets `projector_gelu_tanh_approximate` and transformers uses the tanh form, while one serving runtime's Mistral adapter uses the erf form; llmx follows the file's tanh, and the two forms differ by at most 1.02e-4 (1.07e-4 of a row) on that check.
llmx on the CPU at F32 against the float64 reference on mistral_common's pixels, row-relative, measured on 2026-12-18: 56x84 8.3e-7, 100x70 1.5e-6, an RGBA 90x61 6.4e-7, and 2000x700 (a 40x110 grid, 1120 rows) 3.4e-5, below torch float32's own 4.7e-5; the `[IMG_END]` row is exact.

## 9. Mistral 5 Flash (Preview)

Mistral 5 Flash Preview, published beside Nano as `mistralai/NemoChonk-Flash-422B-A24B-Preview`, is the same architecture at 422.1B total and 24.1B active parameters, and runs on this module as a second model.
Its checkpoint (258.3 GB) has the same tensor kinds, the same tokenizer (`tekken.json` byte-identical) and the same vision encoder; the GGUF files use the same names and types.

| | Nano | Flash |
|---|---|---|
| width | 3072 | 5632 |
| GGUF blocks (+ MTP) | 40 + 1 | 52 + 1 |
| GDP / sparse-attention mixers | 32 / 8 | 40 / 12 |
| routed / dense FFNs | 28 / 4 | 36 / 4 |
| attention heads (one 256-wide KV head) | 16 | 32 |
| indexer heads (128 wide, top 2048) | 4 | 8 |
| GDP heads (qk 128, v 64, three Householder steps) | 24 | 40 |
| dense FFN | 12288 | 22528 |
| expert hidden / latent | 4096 / 768 | 7168 / 1536 |
| trunk in the checkpoint | BF16 with MXFP8 scales | BF16, no scales |

Three parts of the math take a value from the file, and Nano's file holds one side of each, so the reader reads them and the tiny fixture covers both sides:
- Router bias space, `nemochonk.router_bias_space`: with `score` (Nano) the top 10 are chosen by `sigmoid(logit) + bias`, with `logit` (Flash) by `logit + bias`; the weights are `sigmoid(logit)` of the chosen ones in both, normalized to sum 1 and times 3.16.
- Decay lower bound, `nemochonk.ssm.decay_min`: Flash's file holds -20 and its GDP layers clamp `g` from below at it before `exp(g)`; Nano's file has no key, and no clamp.
- The MTP block's shortcut: Nano's MoE in the MTP block reads the block's input through `ffn_pre_exp_norm`; Flash's MTP block has no such tensor, and its router and routed path read `ffn_norm`'s output, as its shared expert does.

The gate file is the checkpoint's MXFP4 conversion by `tools/nemochonk_convert.py` (section 8; one file, 255.1 GB): the BF16 trunk and the checkpoint's MXFP4 expert blocks unchanged, one expert row decoded equal to the checkpoint's.
Its 1374 tensors' names, shapes and types and its metadata, but for the `general.*` tags, equal those of ggml-org's MXFP4 file (`ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF`, three shards), and of 106 byte ranges read from both, 94 are equal and the 12 derived F32 stream and decay tensors within 1 ulp; its chat template is Nano's.
On the cards the text model holds 228.6 GiB of weights, 6.1 GiB more with the MTP block; the KV cache is about 15 KiB a token and the GDP state about 52 MiB a sequence.
Flash does not fit a host, so it is held to the reference's layers run one at a time (section 7) on the file's own weights, and llmx's CPU F32 path passes there.

## 10. Tensor split

Both models run on tensor groups and on stages of groups (docs/TENSOR-SPLIT.md, section 4.2 gives each role's split).
Each member runs its share of the GDP heads and their three Householder steps, its share of the attention's query heads over the one KV head, and its share of every feed-forward's hidden rows: the dense FFN's, each routed expert's and the shared expert's.
The KV head, the indexer and its pooled keys, the router with its bias, the latent's down and up projections, `ffn_routed_norm`, the embedding and every stream weight stay whole on every member, and the head splits by vocabulary rows.
The widths that divide every split are those dividing both the GDP heads and the attention heads: 2, 4 and 8 on Nano (24 and 16) and on Flash (40 and 32).

The streams are replicated, so every member reads them and writes the part's update into them itself.
A mixer's partial rows are its `attn_output` product, which the group sums.
`ffn_routed_norm` is not linear in the routed sum, so a routed layer's partial rows hold the shared expert's product and, after it, the routed experts' sum in the latent, both summed in one call; the join then norms the summed latent, raises it by `ffn_latent_up`, adds the summed shared expert and writes the update into the streams.
The MTP block splits no role and runs whole on the first member of the head's group, its KV at its whole shape, reading the replicated streams there.
