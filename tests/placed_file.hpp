#pragma once
// What the placement tests share: the least room a plan fits in, and a model's weights in a file its loads read.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "format/file_reader.hpp"
#include "model/weights.hpp"

// The least room up to `most` whose plan `fits`, which holds from there on: a short fit waits seconds for the device's memory to settle, so each round asks 32 rooms at once, and a refused plan does not fit.
template <class Fits>
inline size_t least_room(size_t most, Fits fits) {
    size_t lo = 1, hi = most;
    while (lo < hi) {
        const size_t step = std::max<size_t>(1, (hi - lo + 31) / 32);
        std::vector<std::pair<size_t, std::future<bool>>> asked;
        for (size_t room = lo; room < hi; room += step) asked.emplace_back(room, std::async(std::launch::async, [&fits, room] {
                try {
                    return bool(fits(room));
                } catch (const std::runtime_error&) {
                    return false;
                }
            }));
        for (auto& [room, fit] : asked) {
            if (fit.get()) {
                hi = room;
                break;
            }
            lo = room + 1;
        }
    }
    return hi;
}

// The tensors of `weights` one after another in a file of their own, for experts a model reads from their file (Backend::adopt_file); the file goes with this.
struct WeightsFile {
    std::filesystem::path path;
    std::vector<uint64_t> at;   // each tensor's offset
    std::shared_ptr<const format::FileReader> reader;
    WeightsFile(const infer::ModelWeights& weights, const std::string& name)
        : path(std::filesystem::temp_directory_path() / ("llmx-" + name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin")) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        uint64_t end = 0;
        for (const auto& t : weights.tensors) {
            at.push_back(end), end += t.bytes;
            out.write(reinterpret_cast<const char*>(t.data), std::streamsize(t.bytes));
        }
        out.close();
        if (!out) throw std::runtime_error("cannot write " + path.string());
        reader = std::make_shared<const format::FileReader>(path.u8string());
    }
    ~WeightsFile() {
        reader.reset();
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    backend::BufferPtr adopt(const infer::ModelWeights& weights, size_t tensor, backend::Backend& b) const {
        return b.adopt_file(weights.tensors[tensor].data, weights.tensors[tensor].bytes, reader, at[tensor]);
    }
};
