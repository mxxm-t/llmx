# `src/backends/cpu/storage.hpp` - the CPU backend's buffers and KV storage

Included by `cpu_backend.hpp` before its class ([backends-cpu](backends-cpu.md)).

- `CpuBuffer`: bytes in host memory, owned as `core::HostPages` ([host_memory](core-host_memory.md)) or adopted, with the file they were mapped from and their offset in it where the caller named one.
- `KV_BLOCK_TOKENS`: the tokens of a KV block, chosen by the screening in `docs/KV-CACHE.md`.
- `CpuKVStorage`: the KV blocks of `BlockKVStorage` ([kv_storage](backends-kv_storage.md)) in such buffers. It resolves each layer's host pointers once a growth, and gives the addresses of a block, of a token's auxiliary row and of a group's pooled row.
