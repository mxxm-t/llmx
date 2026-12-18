#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>

// Size arithmetic that throws instead of wrapping; each caller names the text of its refusal.

namespace core {

inline uint64_t checked_add(uint64_t a, uint64_t b, const char* what) {
    if (b > std::numeric_limits<uint64_t>::max() - a) throw std::runtime_error(what);
    return a + b;
}

inline uint64_t checked_mul(uint64_t a, uint64_t b, const char* what) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) throw std::runtime_error(what);
    return a * b;
}

} // namespace core
