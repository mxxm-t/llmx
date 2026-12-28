# `src/core/tanh.hpp` - float tanh with the same bits on the CPU and the GPU

`tanh_exact(float)` computes tanh from IEEE adds, multiplies and one divide, so a CPU op and its GPU kernel that both call it give the same bits.
It is `constexpr`, which makes it a host and device function under HIP and under nvcc's `--expt-relaxed-constexpr`, and every build compiles it without contraction (`docs/BUILD.md`).

- |x| of 9.1 or more gives +-1, which is where float tanh rounds to 1; a NaN is returned as it came; +-0 and subnormals come back unchanged.
- Otherwise e^y - 1 for y = -2|x| is 2^-m (e^r - 1) + (2^-m - 1), with m the nearest integer to -y / ln 2, r = y + m ln 2 taken with ln 2 in two parts so m times the high part is exact, e^r - 1 the Taylor series through r^8 / 8! in Horner form, and 2^-m taken from its exponent bits, m being at most 26, which gives the bits a product of powers of two gives.
- tanh |x| is then -(e^y - 1) / (2 + (e^y - 1)), which keeps its relative precision near 0, where (1 - e) / (1 + e) would lose it.
- Against correctly rounded tanh it is within 2 units of the last place over 320000 values in [-10, 10], near 0 and across 40 decades (an emulation in numpy float32).

Callers: `CpuBackend::tanh_gate_add` (`docs/src/backends-cpu.md`) and `llmx_tanh_gate_add` in `kernels/f32_row_ops.h` (DFly2's correction, held bit for bit by `tests/dspine_checks.hpp`), and `CpuBackend::clamped_relu_sq`, `llmx_clamped_relu_sq`, and Vulkan's `clamped_relu_sq.comp` via `tanh.glsl::tanh_exact` (Mistral 5's activation, held bit for bit on ROCm and CUDA and within 12 units of 2^-24 on Vulkan by `tests/nemochonk_checks.hpp`).
