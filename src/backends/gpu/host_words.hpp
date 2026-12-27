#pragma once
// The host's side of a word of registered host memory that a kernel sets or reads.

#include <cstdint>

namespace backend {
namespace {

// The host's side of a word of registered host memory a kernel sets: an acquire load, a release store and a compare-exchange; MSVC's interlocked calls are full barriers, at least as strong.
#if defined(_MSC_VER)
inline unsigned host_load(unsigned* p) { return unsigned(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(p), 0, 0)); }
inline uint64_t host_load(uint64_t* p) { return uint64_t(_InterlockedCompareExchange64(reinterpret_cast<volatile long long*>(p), 0, 0)); }
inline void host_store(unsigned* p, unsigned v) { (void)_InterlockedExchange(reinterpret_cast<volatile long*>(p), long(v)); }
inline void host_store(uint64_t* p, uint64_t v) { (void)_InterlockedExchange64(reinterpret_cast<volatile long long*>(p), (long long)v); }
inline bool host_replace(uint64_t* p, uint64_t& had, uint64_t v) {
    const uint64_t was = had;
    had = uint64_t(_InterlockedCompareExchange64(reinterpret_cast<volatile long long*>(p), (long long)v, (long long)was));
    return had == was;
}
#else
inline unsigned host_load(unsigned* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint64_t host_load(uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void host_store(unsigned* p, unsigned v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void host_store(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
// Stores v where the word still holds `had`; false leaves it and gives what it holds in `had`.
inline bool host_replace(uint64_t* p, uint64_t& had, uint64_t v) { return __atomic_compare_exchange_n(p, &had, v, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); }
#endif

} // namespace
} // namespace backend
