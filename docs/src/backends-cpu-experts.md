# `src/backends/cpu/experts.hpp` - the CPU's routed products

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `route_experts` and `route_biased`: the picks of a row and their weights.
- `matmul_experts`, `matmul_experts_add` and `expert_products`: the products of rows with their experts, grouped by expert (`group_by_expert`).
- `moe_step`: a step's gate, up and down products, its GLU (`swiglu`) and their sum in one op, in three pool dispatches where `decode_step` allows.
- `read_experts`: experts whose file the loader left unread, read once a call's routing is known.
