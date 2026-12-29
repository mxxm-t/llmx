#pragma once

// Build configuration: the single place build-time knobs live; CMake regenerates it into the build directory, and the checked-in default serves the plain build.bat path.
// Only backends are compile-time, since GPU backends pull in heavy SDKs; architectures and split mode are chosen at run time.

#define LLMX_RELEASE_VERSION "0.3.0"

// Backends compiled in besides the CPU, which is always built: the Vulkan, ROCm and CUDA backends are opt-in and need their SDKs at build time, ROCm on Linux and Windows and CUDA on Linux only.
#define LLMX_HAS_BACKEND_VULKAN 0
#define LLMX_HAS_BACKEND_ROCM 0
#define LLMX_HAS_BACKEND_CUDA 0
