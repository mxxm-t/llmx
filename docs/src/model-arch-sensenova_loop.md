# `src/model/arch/sensenova_loop.hpp` - SenseNova-Loop (`sensenova_loop`)

SenseNova-Loop's module, designed in [SENSENOVA](../SENSENOVA.md): the Qwen3.5 layers of `src/model/arch/qwen35.hpp` with a middle range of physical layers run several times per token and two hyper-connection streams over that range, routed through deepseek4's mHC ops.
The registry opens it for `sensenova_loop`; the suite's `sensenova-loop` component holds it to HF on the tiny fixture (docs/TESTS.md), and `tests/baseline_layered.py` on the BF16 file (`docs/SENSENOVA.md`, section 5).

- `Config` is qwen35's configuration (`qwen35::Config`, read by the shared reader) with the loop: physical layers `[loop_start, loop_end)` run `loop_count` times, and `hc_iterations` Sinkhorn rounds in the routers.
  `read_config` refuses a DFlash sidecar, routed experts, a loop that is empty, outside the physical layers or has no passes, an `mhc` range other than the loop's, a stream count other than two, fixed identity mixes or a pre scale other than 1, fewer than one round, and `attention.recurrent_layers` that differ between visits of one physical layer.
- `physical(config, e)` is the physical layer execution layer `e` runs: those before the loop, the loop `loop_count` times, then the rest, 56 visits on the published file in the order 0-3, 4-27, 4-27, 28-31.
- `stored(config, l)` is the block a physical layer's tensors are stored under, the execution layer of its first visit: the layers before and in the loop at their own index, those after it past the loop's repeats, so the published file holds layers 28 to 31 at `blk.52` to `blk.55`.
- `plan(tensors)` lists every visit with its physical layer's roles, read under `stored`, so the fit places a layer's weights once.
  The merged `attn_qkv_gate` and `ssm_beta_alpha` are read as row runs by `blocks::merged_runs` ([blocks](model-arch-blocks.md)), as in qwen35, and a file that holds their halves loads too.
  Loop visits add the routers `hc_attn_fn` and `hc_ffn_fn` (8 outputs over both streams, read F32) and their biases; a router outside the loop is refused, on the stored blocks after it as well.
  A visit's kind adds `in_loop`, `enters` (the loop's first physical layer) and `leaves` (its last) to qwen35's.
  The residual row is the two streams `[X0 | X1]`, twice the hidden width; slots 10 to 14 hold the router's 8 mixes, pre, post, the 2 x 2 mix and a sublayer's output as wide as a residual row.
  Table 2 is the routers' scale of ones.
- `embed` writes the token's row into X0 and zeros into X1, the second id of each row being one past the table.
- `mixer` and `ffn` take their normed input from `input`: outside the loop X0 copied out by `copy_rows` and normed in place by `rms_norm_rows`, inside it an F32 matmul of the router, `hc_coeffs` (scale of ones, the bias as base, norm eps 1e-6, Sinkhorn eps 0) and `hc_collapse_norm` with the sublayer's norm.
  `emit` projects the sublayer's output into slot 14 and adds it into X0 through `copy_rows` outside the loop, or expands it into both streams by `hc_expand` with `CombOrder::dest_source`, X'_i = sum_j mix[i][j] X_j + post_i f, inside it.
  An entering visit copies X0 to X1 before its mixer; a leaving visit adds X1 into X0 after its feed-forward block and halves the row with `unit_rows`, leaving X1 stale and unread.
- `head` gathers the wanted residual rows, copies out X0, norms it and projects it to logits.
- A tensor width above 1 is refused by `embed` and `mixer` until the streams' join through `hc_expand` is tested on a group.
