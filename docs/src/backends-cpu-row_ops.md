# `src/backends/cpu/row_ops.hpp` - the CPU's ops on rows of activations

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- Rows in and out: `embed`, `embed_ids`, `gather_rows`, `mix_rows`, `copy_rows`, `tap_weighted_rows`, and the picks `argmax_rows`, `argmax_part`, `argmax_pick` and `chain_pick`.
- Norms and the rotary embedding: `rms_norm_rows`, `layer_norm_rows`, `group_rms_norm_items`, `gated_rms_norm`, `unit_rows`, `norm_rope_partial` and `l2_clip`, over `rms_norm_raw`, `rope_raw` and `norm_rope_raw`.
- Activations, gates and mixes, an element or a head at a time: `gelu`, `silu_mul`, `softcap`, `sigmoid_mul`, `tanh_gate_add`, `query_mix`, `gate_mix` and the like.
- Convolutions over carried rows: `conv_one` and `causal_conv_silu`.
