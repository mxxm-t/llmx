# `src/backends/cpu/index.hpp` - the CPU's selection of rows for sparse attention

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `pool_kv`, `pool_view`, `pool_write`, `pooled_rows` and `compress_pool`: the pooled rows of a KV cache's groups; `model_format_qdq`, `model_format_pack` and `stored_row` give them their stored format.
- `select_kv`, `indexer_scores` and `raw_index_scores`: the scores of groups and positions.
- `topk_rows`, `candidate_blocks` and `best_k`: the picks, the earliest among equals, with a NaN refused by `refuse_nan`.
