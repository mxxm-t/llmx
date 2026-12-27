# `src/model/arch/pixtral_vision.hpp` - the Pixtral vision tower of Mistral 5

The vision tower of Mistral 5 Nano and Flash, read from an mmproj GGUF whose `general.architecture` is `clip` and projector `pixtral`, which `model/arch/registry.hpp`'s `kVisionEncoders` maps here at BF16 ([NEMOCHONK](../NEMOCHONK.md), section 8; [VISION](../VISION.md), section 14).
It is a module of its own, since its rope, its norms, its feed-forward and its merger all differ from the other towers'; the pieces they share live in `model/encoder.hpp` and `model/arch/vision_tower.hpp`.

`read_config` reads `clip.vision.*`: the width, feed-forward, blocks, heads, patch, merge, output width, image size, the RMSNorm epsilon, the normalization's mean and std and `clip.rope.freq_base`.
It refuses `clip.use_silu` false or absent (the SwiGLU feed-forward is required), a merge other than 2, an image size of no whole cells of `patch * merge` pixels, an `image_std` that is not above zero, a head width that is not a multiple of 4 or past 256, and empty sizes, each with its text.

`preprocess` is mistral_common's `ImageEncoder`: `image::Fit::longest_side` within `clip.vision.image_size` (1540 on the Nano file), `image::Matte::white`, OpenCV's float cubic resize and the three F32 normalization steps (`docs/src/image-image.md`).
`--image-max-tokens N` turns into the largest whole cells n whose square block of n (n + 1) rows fits N; N below 2, one token and its end, and N past the image size's own square block (3080 rows on the Nano file) are refused.
An image of h by w tokens takes h (w + 1) rows: each token row followed by `[IMG_BREAK]`, the last one's by `[IMG_END]`; the rows are plain text positions (`VisionPositions::text`), marked `[IMG]` a token.
The two marker rows are the text model's own `token_embd.weight` rows, which the module names in `text_rows` and `open_encoder` decodes from the text model's file (`docs/src/inference-media.md`), so the encoder needs that file.

The plan's roles are the patch kernel (`[patch, patch, 3, width]`, no bias), `v.pre_ln`, each block's nine (`ln1`, `attn_q`, `attn_k`, `attn_v`, `attn_out`, `ln2`, `ffn_gate`, `ffn_up` and `ffn_down`, none with a bias), the merger's `mm.input_norm` and `mm.patch_merger`, the adapter's `mm.1` and `mm.2`, and the two marker rows.

`encode` is Mistral's `PixtralVisionModel` and its adapter as backend ops: the patch product and RMSNorm; in each block RMSNorm, q, k and v as one `matmul_group`, the 2D rope on adjacent pairs over the whole head without a norm, `kv_write` and attention through the non-causal view, the output product added to the residual, RMSNorm, SwiGLU and the down product added; then the merger's RMSNorm over every patch, `mm.patch_merger` over each token's 4 patch rows, `mm.1`, the tanh GELU and `mm.2`, and the block laid out with `gather_rows` from the token rows and the two marker rows.
The rope's pair j of a head turns by the patch's row times f[2j] for j < head_dim / 4 and by its column times f[2(j - head_dim / 4) + 1] after, f[i] = theta^(-2i / head_dim), computed in double; the column frequencies are the odd ones.
`pieces` cuts it like the other towers: the patch embedding, each block's projections, its attention in runs of query rows and the rest, then the merger and the adapter.
`inputs` gives each patch's row and column in merge-block order and the block's layout; the arena grows past the patches where the adapter's rows and the block need more (`EncodeInputs::arena_patches`).
`tools/pixtral_vision_reference.py` holds its rows to a torch tower written from Mistral's definition, which itself matches transformers' `PixtralVisionModel` and `Mistral3MultiModalProjector` on the Nano file's weights to 4.4e-6 ([NEMOCHONK](../NEMOCHONK.md), section 8).
