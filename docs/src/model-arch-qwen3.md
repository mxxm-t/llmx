# `src/model/arch/qwen3.hpp` - the Qwen3 architecture

Every ordinary projection forwards `Step::dtype`, including routed experts and their residual add. The shared routed block explicitly requests F32 for the MoE router independently of the storage type of its weights. Selection and conversion remain backend responsibilities.

Qwen3's architecture, in namespace `infer::qwen3`: dense Qwen3 and its
mixture-of-experts form, `qwen3moe`, which the registry
([registry](model-arch-registry.md)) reaches through `open_dense` and
`open_routed`. It implements the architecture contract
([architecture](model-architecture.md)); nothing outside `model/arch/`
names it.

- Mixture of experts: a `qwen3moe` file has every key read under the
  `qwen3moe.` prefix, plus `expert_count`, `expert_used_count`,
  `expert_feed_forward_length` and an optional `expert_weights_norm`
  (default true), read with their refusals by `metadata::experts`
  ([metadata](model-arch-metadata.md)); shared experts are refused. A
  layer is routed when `blk.N.ffn_gate_inp.weight` is
  present, its experts the stacked `ffn_{gate,up,down}_exps` tensors, so
  dense and routed layers can mix. A routed feed-forward block is
  `blocks::moe_step` ([blocks](model-arch-blocks.md)), one backend op; the arena gains the router scores, expert ids and weights as slots 9 to
  11, and the feed-forward slots are as wide as a dense layer or k
  experts, whichever is wider.

- `hf_table()`: dense Qwen3's Hugging Face form (`Qwen3ForCausalLM`), the `config.json` keys and tensor names its GGUF converter maps and its embedding and head names, read by [hf_config](model-arch-hf_config.md); `qwen3moe` has none yet, as its experts need stacking.
- `Config`, `read_config(file, prefix, moe)`: the configuration, read
  under the prefix the registry hands it (`qwen3.`, or `qwen3moe.` with
  `moe`): `block_count`, `embedding_length`, `feed_forward_length`,
  `attention.head_count[_kv]`, `attention.key_length`, `context_length`,
  `rope.freq_base` and `attention.layer_norm_rms_epsilon`, through
  [metadata](model-arch-metadata.md) (the gating function through
  `choice`, UINT32 1 or absent), so consumed integer fields accept
  positive INT32/UINT32/INT64/UINT64 values up to `INT_MAX` and consumed
  float fields finite positive F32/F64 values representable as nonzero F32.
  Duplicate consumed keys and wrong types fail.
  Optional defaults apply only when absent: KV heads equal query heads, key
  width is an exact embedding/head quotient, context is 4096, RoPE base is
  10000 and RMS epsilon is 1e-6. Explicit key width can differ from that quotient.
  Declared value/rotary widths must equal key width, and tensor layout
  must be `reference`. The rope scaling keys and the command line's request go to
  `rope::resolve` ([rope](model-rope.md)) after the other checks, which gives the unscaled rope or YaRN and the context, whose allocation limits `check_config` holds again
  when YaRN from the command line changed it. These keys use
  the [GGUF metadata vocabulary](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
- `check_config(config)`: the rules a configuration keeps whichever file it
  came from, which `read_config` calls last: head width even,
  GQA head counts dividing and projection widths fitting the runtime's
  integer indices, at most 256 experts a token and no more than a layer has,
  and context storage fitting float vectors.
- `Qwen3`: Qwen3's architecture over a `Config`, with its roles as the ids
  of `Role` and its layer kinds `dense` and `routed`.
  - `plan(index)`: the embedding gives the vocabulary, refused when it is
    not a positive `int`. A layer is routed when
    `blk.N.ffn_gate_inp.weight` is present, which a dense architecture
    refuses, and a dense layer needs the dense width. A layer's roles are
    its attention's norm, q and k norms and four projections, then its
    feed-forward norm, then the router and three expert stacks or the three
    dense matrices; a routed layer's norm and router are `copy` roles and
    its stacks `window` roles. `blocks::routed_ops` declares `routed_experts`, and `mixed_experts` when the gate and up stacks differ in storage type; the down stack is a separate product. The head's `output.weight` takes
    `token_embd.weight` as its alias, which is the tie. The context is the
    configuration's, the residual the embedding width, the slots
    `slot_widths` with the dense width counted when some layer is
    dense, and the two RoPE tables hold the covered positions at half a
    head each.
    Its mixer slots (`ModelPlan::mixer_slots`) are the attention's query, key, value and output, slots 2 to 5, which a held pass sizes to a part's rows.
    Each role declares its split over a tensor group ([shard](model-shard.md)): the head by its vocabulary rows, q by heads and k and v by KV heads, replicated where the width is a multiple of them, `attn_output` by the heads' columns, the dense block by `blocks::shard_swiglu` and a routed layer's expert stacks by `blocks::shard_experts`, each expert's hidden rows; norms, the embedding and the router stay whole.
    Each layer names its entry norms and their readers (`LayerPlan::Entry`): `attn_norm` with q, k and v, and on a dense layer `ffn_norm` with gate and up, which a tensor group may fuse with the sum before them.
  - `fill_tables`: the RoPE cos and sin tables, `[pos*(head_dim/2) + i]`, through `rope::fill` from the policy (`Config::rope_policy`), at base frequency `rope_theta^(-2i/head_dim)`.
  - `embed`, `mixer`, `ffn` and `head`: the embedding gather; the attention
    (norm, grouped q, k and v projections, `norm_rope_kv`, `attention` and
    the output projection added into the residual); the feed-forward block,
    dense or routed by the layer's kind, reading whichever row of weights it
    is handed; and the head over the rows that want logits, compacted first.
    The embedding, the dense block and the head are the shared pieces of
    [blocks](model-arch-blocks.md), and so is the projection the grouped
    and routed products take.
    - `attention` runs over the paged KV cache; score scratch, causal
      masking and head scheduling belong to the backend. `norm_rope_kv`
      norms and rotates q and k and writes k and v into the views' blocks in
      one op.
    - Q/K/V and the dense gate and up share their input and go through
      `matmul_group`. The CPU groups eligible decode projections; a batched
      prefill keeps sequential matrix calls through the backend's fallback.
    - The norms, the per-head norm and RoPE, the SiLU and the residual adds
      are backend ops (`rms_norm_rows`, `norm_rope_kv`, `silu_mul`, and
      `matmul_add`, which folds the residual add into the output
      projections). Each row keeps the same arithmetic, and each op finishes
      before the matrix operations or cache writes that depend on it begin.
- `slot_widths(config, dense)`: the floats one row takes in each of Qwen3's twelve arena slots, which its plan holds, `ensure` allocates and `footprint` counts.
- `open_dense(file, prefix)`, `open_routed(file, prefix)`: the registry's
  readers of a qwen3 file and a qwen3moe file, each the architecture over
  the configuration `read_config` reads.
- `synthetic_model(name, ...)`: a model of this architecture with a given
  shape and random weights, Q8_0 matrices and F32 norms, its heads together
  as wide as the embedding or wider, written as a file
  of the dense entry `name` the registry passes, which it writes as
  `general.architecture` and as the prefix of every key; the registry's
  `synthetic_model` hands it to `bench` to time without a file.

Supports dense and mixture-of-experts Qwen3 with Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q4_K / Q5_K / Q6_K / MXFP4 weights
and F32 embeddings/matrices/norms. F32 embedding rows are copied directly;
F32 matmul reads weight rows without staging. Missing
`output.weight` selects tied token embeddings for the output projection.

The activation arena's feed-forward slots are as wide as a dense layer's when some layer is dense, and the two rope tables cover the covered positions at half a head each.
