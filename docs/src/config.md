# `src/config.hpp` - build configuration

Single place for compile-time build knobs.

- CMake regenerates it via `configure_file` into the build dir and adds that dir
  to the include path; the checked-in copy is what the plain `build.bat` path
  uses. Keep the two in sync when adding build knobs.
- **Backends** are the only things that need compile-time config, because GPU
  backends pull in heavyweight SDKs (ROCm/CUDA/SYCL/Vulkan). CPU is always on (no
  external deps). `LLMX_HAS_BACKEND_VULKAN` builds the Vulkan backend, and
  `LLMX_HAS_BACKEND_ROCM` builds the ROCm backend (Linux, and Windows as an
  experimental build), and `LLMX_HAS_BACKEND_CUDA` builds the CUDA backend on
  Linux; SYCL remains planned.
- **Model architectures** are *not* here: the registry
  (`model/arch/registry.hpp`) reads `general.architecture` at run time;
  dense Qwen3, `qwen3moe`, and `qwen35` and `qwen35moe` (Qwen 3.5, 3.6 and 3.8)
  and `qwen4exp` (Qwen3.8-Flash-Next) are implemented.
- **Split mode / node count** are *not* here: layer placement is selected at
  runtime through `--device` and `--layer-shares`, and tensor groups through
  `--tensor-width`; node execution remains planned.

Defines:

- `LLMX_RELEASE_VERSION` identifies the release.
- `LLMX_BUILD_REVISION` is generated at build time: `g<commit>[.dirty]`, or
  `unknown` without usable Git metadata. `LLMX_VERSION_STRING` combines both.
  CMake refreshes metadata every build and rewrites the header only when it
  changes. Every target CMake compiles waits for it, and the generated `config.hpp` does
  not compile without it. Plain `build.bat` writes the same header before compiling.
  Direct compiler builds on `src/config.hpp` without that header retain the `unknown` fallback.
  Plain builds stop before compilation if writing the version header fails.
- Update the CMake project version and the fallback config's version string
  together for a release. Rebuilding does not bump or tag a release.
- `LLMX_HAS_BACKEND_VULKAN` and `LLMX_HAS_BACKEND_ROCM`: whether the Vulkan and
  Linux ROCm backends are compiled in. The CPU backend always is. Thread counts
  are runtime flags, not build options.
