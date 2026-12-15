# `src/backends/kernel_plan.hpp` - the kernel plan's rows and the call that reads them

Namespace `gpu_plan`, apart from any one vendor's API, so every backend, the CPU's included, chooses its specialized kernels the same way.
It holds the ops that have rows (`Op`, named in `kOpNames`), what a row gives in place of the op's generic kernel (`Pick`), a call as its rows read it (`Call`), a row (`Row`) and the calls that read a table: `plan` gives the first live row holding a call, `repack` the load's row for a marked matrix, and `sound` asserts that a table fits its rule ids (`kRuleRows`) and that each row's tier and budget agree.

The ROCm and CUDA backends keep their tables in `backend_core.hpp` (`docs/src/backends-gpu.md`, Kernel selection) the Vulkan backend its own in `vulkan_backend.cpp` (`docs/src/backends-vulkan.md`, Kernel plan) and the CPU backend its own in `cpu_backend.hpp` (`docs/src/backends-cpu.md`, Kernel plan).
The enums are shared: an op or a pick another backend already names is reused, and one is added only where no backend has a name for it; the need `kQ8PairForms` is the Vulkan profile's Q8_0 decode forms, and the op `moe_step` and the picks `prompt_pairs`, `group_dots` and `step_three` are the CPU's.
A row's kernels are the backend's own numbers plus one: a ROCm or CUDA kernel id, a Vulkan build (the kernel's id times its variants plus the variant), a CPU routine (`kCpuKernelNames`).
A backend resolves each table's live rows when it is built and when `--kernels` or `--numerics` changes, counts the calls each row took and each row's launches by kernel, and returns them through `Backend::take_kernel_paths`, which the `matrix-paths` record prints (`docs/USAGE.md`).
