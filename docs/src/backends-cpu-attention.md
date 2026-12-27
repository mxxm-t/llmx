# `src/backends/cpu/attention.hpp` - the CPU's attention and KV writes

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `kv_alloc`, `kv_store` and `kv_write`: the KV storage of a cache, and rows written into its blocks in the storage's type.
- `attention`, `sparse_attention`, `sparse_attention_sink` and `attention_rel_sink`, each walking the block table a head and query at a time, with `add_terms` and `check_terms` for the terms a form adds to its scores.

The rows a sparse attention reads are chosen in `index.hpp` ([index](backends-cpu-index.md)).
