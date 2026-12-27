#pragma once
// The picks of an expert cache's step as its device counts them into the host's table (ExpertSlots::picks), for tests that stand in for the device.
#include <atomic>
#include <cstdint>

// Adds `n` to a word of the table, modulo 2^32, while other threads may read it (ExpertTier::hear); the word that says an answer is whole is counted last, with memory_order_release.
inline void count_picks(uint32_t& word, uint32_t n, std::memory_order order = std::memory_order_relaxed) {
    reinterpret_cast<std::atomic<uint32_t>*>(&word)->fetch_add(n, order);
}
