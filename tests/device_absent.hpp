#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#if LLMX_HAS_BACKEND_VULKAN
#include "backends/vulkan/vulkan_backend.hpp"
#endif
#if LLMX_HAS_BACKEND_ROCM
#include "backends/rocm/rocm_runtime.hpp"
#endif

// Whether this machine has no device of that name, asked once before a test's checks, so a device lost during them is a failure.
// CTest reads the caller's exit 77 as a skip; a backend the build lacks and a device its backend refuses for another reason are errors.
inline bool device_absent(const std::string& name) {
    if (name == "cpu") return false;
    try {
        backend::make_backend(name);
        return false;
    } catch (const std::runtime_error& e) {
        bool absent = false;
#if LLMX_HAS_BACKEND_VULKAN
        absent = absent || dynamic_cast<const backend::VulkanUnavailable*>(&e);
#endif
#if LLMX_HAS_BACKEND_ROCM
        absent = absent || dynamic_cast<const backend::RocmUnavailable*>(&e);
#endif
        if (!absent) throw;
        std::printf("SKIP %s: %s\n", name.c_str(), e.what());
        return true;
    }
}
