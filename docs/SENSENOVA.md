# SenseNova-Loop-9B (`sensenova_loop`), planned

SenseNova-Loop-9B is the Qwen3.5-9B text backbone with its middle 24 layers run twice per token and two hyper-connection streams over those layers.
This page is the design of its support: the files, what the model computes beyond Qwen3.5, how it maps onto the runtime and the existing ops, how it is held to HF, and the order of the work.

## 1. The files

- HF: `sensenova/SenseNova-Loop-9B`, `SenseNovaLoopForConditionalGeneration` (model_type `sensenova_loop`, text model_type `qwen3_5_text`), BF16 safetensors with F32 hyper-connection routers, a vision tower, a one-layer MTP head in `mtp.safetensors`, and `modeling_sensenova_loop.py` loaded with trust_remote_code over transformers' Qwen3.5 classes.
- GGUF: `sensenova/SenseNova-Loop-9B-GGUF` (BF16, Q8_0, Q5_K_M, Q4_K_M, an F16 mmproj), `general.architecture = sensenova_loop`.
  - Physical layers 0 to 27 at `blk.0` to `blk.27` and 28 to 31 at `blk.52` to `blk.55`, each stored under the execution layer of its first visit; `block_count = 57`, the 56 execution layers plus the MTP layer at `blk.56.nextn.*` (`nextn_predict_layers = 1`), and `attention.recurrent_layers` lists the 57 execution layers.
  - Keys beyond the qwen35 set: `rope.scaling.type = yarn`, `rope.scaling.factor = 2`, `rope.scaling.original_context_length = 262144`, `loop.start/end/count = 4/28/2`, `mhc.start/end/streams/iterations/fixed_identity/pre_scale = 4/28/2/20/false/1`.
  - Fused tensors that qwen35 files store apart: `attn_qkv_gate.weight` (4096 x 12288: attn_qkv's 8192 rows, then attn_gate's 4096) and `ssm_beta_alpha.weight` (4096 x 64: beta's 32 rows, then alpha's 32), read as row runs (`Role::first_row`, `tensor_rows`); their V heads are in the order qwen35 files hold, checked row by row against the safetensors.
  - Routers `blk.N.hc_attn_fn.{weight,bias}` and `blk.N.hc_ffn_fn.{weight,bias}` on layers 4 to 27, F32, 8 outputs over 8192 inputs.
  - Tokenizer `qwen35`, eos 248046 (`<|im_end|>`), pad 248044.
    llmx ends on the GGUF's eos as qwen35 does ([QWEN35](QWEN35.md)); HF's text config names 248044 (`<|endoftext|>`, the pad), and since llmx ends on one id, a raw completion runs to `-n` or `--stop` past `<|endoftext|>`.
    The safetensors directory agrees: `tokenizer_config.json` names `<|im_end|>` (248046) as `eos_token`, which `src/tokenizer/hf_tokenizer.hpp` takes before config.json's id, and config.json's top-level `eos_token_id` is 248046 too; `generation_config.json` lists both 248044 and 248046.
    No safetensors route reads the model yet; one would also have to accept the multimodal keys of its `tokenizer_config.json` (`audio_*`, `image_token`, `video_token`, `vision_*`, `model_specific_special_tokens`, `processor_class`, `backend`, `is_local`, `local_files_only`), which the tokenizer's key check refuses today.
- Not read for text: `model.language_model.loop_gate.logits` (training only, fixed count at inference), the vision tower, and the MTP head until its drafter follows.

## 2. What the model computes

Everything not named here is Qwen3.5-9B as [QWEN35](QWEN35.md) gives it.

- **Rope:** YaRN with factor 2 over 262144 positions on the 64 rotary dims, applied at every position, with HF's attention factor 0.1 ln 2 + 1 on cos and sin (`src/model/rope.hpp`).
- **Loop:** the layers run in the order 0-3, 4-27, 4-27, 28-31: 56 visits, the second pass continuing from the first pass's output.
  Each visit has its own KV, convolution and recurrent state, as HF gives each visit its own cache slot; the weights are the physical layer's.
- **Hyper-connections (mHC) on layers 4 to 27, two streams:** at physical layer 4 of each pass the hidden row is copied to both streams.
  Each sublayer (attention, then feed-forward) has a router: the two streams as one 8192-wide row are RMS-normalized without a weight, then logits = W x + b, 8 of them.
  pre = sigmoid(l[0:2]); post = 2 sigmoid(l[2:4]); mix = 20 Sinkhorn rounds, rows then columns, of l[4:8] as a 2 x 2 matrix [i][j].
  The sublayer's input is its usual RMSNorm of sum_k pre_k X_k; the streams become X'_i = sum_j mix[i][j] X_j + post_i f.
  At physical layer 27 of each pass the two streams leave as their mean.

## 3. In the runtime

- One module, `src/model/arch/sensenova_loop.hpp`, registered for `sensenova_loop`, since Inkling's loop carries different math.
- The qwen35 layer pieces it shares are free functions of `src/model/arch/qwen35.hpp` both modules call: `full_roles`, `linear_roles`, `ffn_roles`, `shard_linear`, `recur`, and `full_attention` and `linear_attention`, which return the gated rows for the caller's output projection, so qwen35 joins them and SenseNova expands them.
- The plan lists 56 execution layers; execution layers of one physical layer name the same tensors, which the fit counts once and keeps on one device (`src/model/place.hpp`), so a layer split can cut only before visit 4 or after visit 51.
- The residual row is two hidden-width streams throughout; layers outside 4 to 27 use stream 0.
  Enter is `copy_rows` of stream 0 to stream 1, leave is `copy_rows` adding stream 1 into stream 0 and `unit_rows` with gain 0.5 over the whole row, stream 1 left stale and unread.
  Outside 4 to 27 a sublayer copies stream 0 out with `copy_rows` and norms the copy in place, since `rms_norm_rows`'s stride is that of its source and destination both, and returns its product through `copy_rows` with add, since `matmul_add` has no stride.
- The routers reuse deepseek4's ops: an F32 matmul, then `hc_coeffs` with a scale table of ones, the bias as base, norm eps 1e-6, Sinkhorn eps 0 (it is also added to pre) and 20 rounds, then `hc_collapse_norm` with the sublayer's norm; not `hc_coeffs_collapse`, which collapses with an earlier sublayer's pre.
  `hc_expand` gains an order parameter: deepseek4 weights source j into stream k by comb[j][k], SenseNova by mix[k][j]; transposing the logits instead would make Sinkhorn column-first.
- `hc_coeffs` normalizes probabilities, HF its logits in log space: with eps 0 a row spread above about 87 underflows; a unit test covers the edge and the real-file windows record the largest spread.
  Twenty rounds do not make a near-diagonal mix doubly stochastic in either form (rows off one by 4.5e-5 at a spread of 20, in HF's double reference too), so the test holds rows to HF's entries and only the columns, normalized last, to one.
- KV cache f16 by default (`docs/PRECISION.md`); tensor width above 1 is refused until the join through `hc_expand` is tested.

## 4. Correctness

- Tiny fixture: a random-weight model built by `modeling_sensenova_loop.py` in the pinned reference environment, two passes, non-zero routers, a YaRN ramp inside its rotary dims; goldens from HF's cached token-by-token path; HF's `inv_freq` and attention scaling compared to `rope::frequencies`.
- Real file: the BF16 GGUF against file-exact HF on the safetensors, 512-token windows, then the raw and chat-template 16k sequences.
- Devices: Vulkan and ROCm held to the CPU, then the device gates of [ADDING-AN-ARCHITECTURE](ADDING-AN-ARCHITECTURE.md).
- Speed: against mx-llama.cpp where it runs `sensenova_loop`; an open speed gate for first support is recorded, not waived.

## 5. Order of work

1. This page, the STATUS block and the ROADMAP line.
2. The qwen35 layer pieces as shared functions, qwen35 byte-identical.
3. `hc_expand`'s order parameter on the CPU, Vulkan and ROCm, with its unit test and the Sinkhorn edge test; deepseek41 byte-identical.
4. Configuration, plan, refusals and registry entry, `tests/arch_sensenova_loop.cpp`.
5. The math on the CPU against the tiny fixture, then the real file at 512 tokens and 16k.
6. Vulkan and ROCm, device identity, timing.
7. Follow-ups: the MTP drafter from `blk.56.nextn`, tensor width above 1, image input.
