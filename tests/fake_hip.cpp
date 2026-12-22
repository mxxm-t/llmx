// A libamdhip64.so without a device for the hip-first-call test: hipInit writes how many threads the process has and fails, and the loader finds every other call by its name but never makes one.
#include "backends/rocm/rocm_runtime.hpp"

#include <filesystem>

extern "C" hipError_t hipInit(unsigned) {
    const std::filesystem::directory_iterator tasks("/proc/self/task");
    const auto n = std::distance(begin(tasks), end(tasks));
    std::fprintf(stderr, "fake hip: hipInit on %td thread%s\n", n, n == 1 ? "" : "s");
    return hipErrorNoDevice;
}

// Each other call by its exported name through an assembler label, since the HIP header declares the same names with its own types; the list's hipInit gets a name nothing looks up.
#define hipInit hipInit_listed
#define LLMX_FAKE_HIP_NAMED(name) \
    extern "C" int fake_##name() __asm__(#name); \
    int fake_##name() { return 1; }
#define LLMX_FAKE_HIP(name, ...) LLMX_FAKE_HIP_NAMED(name)
LLMX_HIP_FUNCTIONS(LLMX_FAKE_HIP)
LLMX_FAKE_HIP(hipGetDevicePropertiesR0600)
