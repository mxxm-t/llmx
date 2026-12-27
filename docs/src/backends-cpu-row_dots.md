# `src/backends/cpu/row_dots.hpp` - the CPU's dots over float activations

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `dot_float`, `dot_f32_x4`, `dot_f32_x4x2`, `dot_f32_x4x3` and `dot_raw`: float weights against one, two or three activation columns.
- `dot_row_impl` (Q8_0), `dot_row_q4_K`, `dot_row_q5_K` and `dot_row_q6_K`: packed rows decoded and multiplied in one loop; `dot_row_dequant`, `dequant_dots`, `widen_rows` and `dot_widened` decode a row first.
- `row_dot` and `row_dots` pick among them for a decode row, `dequantize_row` decodes a row for the prompt products, and `fp8_widen`, `fp8_partial` and `fp8_dot` serve F8_E4M3.

The dots against quantized activations are `q8_dots.hpp`'s ([q8_dots](backends-cpu-q8_dots.md)).
