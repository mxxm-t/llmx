# `src/backends/cpu/products.hpp` - the CPU's matrix products

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `matmul`, `matmul_add`, `matmul_group` and `matmul_at_ids`, with `matmul_raw`, which picks the path of a call from its weight type, dtype and rows.
- `matvec_q8x`, `matmul_q8_prompt`, `float_rows` and `fp8_rows`: the paths themselves, over the dots of `q8_dots.hpp` and `row_dots.hpp`.
- `weight_scales`, `fp8_scales`, `dtype_input`, `fp8_input` and `prepare_q8`: what a call checks and prepares once before its rows.
