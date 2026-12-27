# `src/backends/cpu/delta.hpp` - the CPU's gated delta rule

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `gated_delta_rule` picks `delta_rows` with or without the product form.
- `delta_rows` runs the prologue over the rows and hands each head to a worker, and `delta_rule_head` steps that head's state row by row.
