# `src/model/arch/qwen_mixers.hpp` - the mixers Qwen 3.5 and Qwen4 share

In namespace `infer::qwen_mixers`, what [qwen35](model-arch-qwen35.md) and [qwen4exp](model-arch-qwen4exp.md) read, name and split alike for their two mixers, gated full attention and linear attention ([QWEN35](../QWEN35.md)).
Each module keeps its own role ids, layer kinds, saved arena slots, other keys and graph, and hands its ids in; SenseNova-Loop reaches the roles through qwen35.
`tests/arch_boundary.py` lists it in `MODULE_PARTS`: it names tensors only as tails under the prefix a module gives and in its Hugging Face rows, and only files of registered modules include it.

- `Config`: the base of each module's `Config`: the width, the heads, the rotary width and context, the resolved ropes, the linear attention's heads and widths, and a DFlash sidecar's configuration.
- `read_config(file, prefix, config)`: `attention.head_count`, `attention.head_count_kv` (default the query heads), `attention.key_length`, which `attention.value_length` must equal, `rope.dimension_count` (default the head width), `context_length`, `rope.freq_base` and `attention.layer_norm_rms_epsilon`, whose defaults are the caller's, and the linear attention's `ssm.conv_kernel`, which must be `backend::kConvTaps`, `ssm.state_size`, `ssm.group_count`, `ssm.time_step_rank` and `ssm.inner_size`, a whole number of V heads.
- `resolve_rope(file, prefix, base, request, config)`: the DFlash configuration, `rope::resolve` ([rope](model-rope.md)) in the caller's spelling of the base frequency, and the drafter's rope; true when `--yarn` set another context, which the caller holds to its `check_config` again.
- `full_roles` and `linear_roles` append a layer's mixer to its plan: the cache, the tensors, the ops and the tensor-group split.
  A group splits full attention by heads, a q head with its gate, and linear attention by K heads, each with the V heads that read it.
  The caller adds the saved slots of a retract's rerun; `conv_channels` is the width of the conv's rows.
- `merged_pairs(pre, ids)`: the pairs of the linear layer under `pre` that a file may hold as one tensor, `attn_qkv_gate` and `ssm_beta_alpha`, for `blocks::merged_runs` ([blocks](model-arch-blocks.md)).
- `hf_full_names`, `hf_linear_names` and `hf_text_config`: the mixers' tensors in a Hugging Face directory, and the keys beside a `text_config` with the heads the V order follows ([hf_config](model-arch-hf_config.md)).
  The keys inside `text_config` stay in each module's table, which lists every key of its own `config.json` and refuses the rest.
