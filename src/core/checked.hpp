#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// Size arithmetic that throws instead of wrapping; each caller names the text of its refusal.

namespace core {

// The refusal, with its two operands; never inlined, so a check adds only its test and a call to the code around it.
#if defined(_MSC_VER)
[[noreturn]] __declspec(noinline) inline void refuse_size(const char* what, uint64_t a, const char* op, uint64_t b) {
#else
[[noreturn]] __attribute__((noinline, cold)) inline void refuse_size(const char* what, uint64_t a, const char* op, uint64_t b) {
#endif
    throw std::runtime_error(std::string(what) + ": " + std::to_string(a) + op + std::to_string(b));
}

inline uint64_t checked_add(uint64_t a, uint64_t b, const char* what) {
    if (b > std::numeric_limits<uint64_t>::max() - a) refuse_size(what, a, " + ", b);
    return a + b;
}

inline uint64_t checked_mul(uint64_t a, uint64_t b, const char* what) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) refuse_size(what, a, " * ", b);
    return a * b;
}

} // namespace core
