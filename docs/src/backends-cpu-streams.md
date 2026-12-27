# `src/backends/cpu/streams.hpp` - the CPU's ops over residual streams

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `mix_streams` and `inject_streams`: the Qwen4Exp streams read into a block's input and its output written back.
- `hc_coeffs`, `hc_collapse_norm` and `hc_expand`: DeepSeek-V4.1's hyper-connections, their coefficients, the streams collapsed to one input and expanded again.
