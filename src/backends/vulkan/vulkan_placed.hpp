#pragma once
// A kernel module over buffers bound below their data (docs/VULKAN.md, Storage offset alignment): the same module with the floats in between added to every index.
#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>
#include "backends/vulkan/vulkan_device.hpp"

namespace backend {
namespace {

constexpr uint32_t kPlacedPerWord = 5, kPlacedBits = 6;   // the buffers one push constant word holds and the bits of each, enough for the 63 floats below a 256-byte alignment

// The bindings a module takes from below their data. The floats in between follow the push constants, a slot of kPlacedBits for each buffer and kPlacedPerWord slots a word.
struct PlacedBindings {
    uint32_t shifted = 0, declared = 0;   // a bit for each binding so taken, and for each the module has at all
    uint32_t words = 0;                   // the push constant words added
    std::array<uint8_t, 32> slot{}, count{};   // a shifted binding's first slot and its buffers, whose slots follow each other
};

struct PlacedModule {
    std::vector<uint32_t> words;
    PlacedBindings bindings;
};

// Moves each buffer off `step` to the multiple below, its range still ending where it ended, and packs the floats in between into `between`; false where the module does not take a buffer so.
// `counts` gives each binding's buffers, one each where null; a binding a shifted module does not declare is only moved, and a kernel's own module, whose bindings are left empty, takes no buffer off `step`.
inline bool place_buffers(const PlacedBindings& placed, uint32_t bindings, const uint32_t* counts, VkDeviceSize step, VkDescriptorBufferInfo* buffers, uint32_t* between) {
    for (uint32_t i = 0; i < bindings; ++i) {
        for (uint32_t j = 0, n = counts ? counts[i] : 1; j < n; ++j, ++buffers) {
            const uint32_t below = uint32_t(buffers->offset & (step - 1));
            if (!below) continue;
            const bool shifted = placed.shifted >> i & 1;
            if (!placed.declared || below % sizeof(float) || (!shifted && placed.declared >> i & 1) || (shifted && j >= placed.count[i])) return false;
            buffers->offset -= below;
            if (buffers->range != VK_WHOLE_SIZE) buffers->range += below;
            const uint32_t slot = placed.slot[i] + j;
            if (shifted) between[slot / kPlacedPerWord] |= below / uint32_t(sizeof(float)) << kPlacedBits * (slot % kPlacedPerWord);
        }
    }
    return true;
}

// Adds to each index into a storage buffer the floats its binding starts below its data, read from words after the module's `push` bytes of constants.
// A vector is read and written by its components, since it may start inside one of the array's; blocks of fixed members, 8-byte elements and volatile vectors, whose load is one access, stay as they are.
inline PlacedModule place_module(const uint32_t* words, size_t count, uint32_t push) {
    enum : uint32_t { kTypeFirst = 19, kTypeInt = 21, kTypeFloat = 22, kTypeVector = 23, kTypeArray = 28, kTypeRuntimeArray = 29, kTypeStruct = 30, kTypePointer = 32, kTypeLast = 33, kConstant = 43, kFunction = 54, kVariable = 59,
                      kLoad = 61, kStore = 62, kAccessChain = 65, kInBoundsAccessChain = 66, kArrayLength = 68, kDecorate = 71, kMemberDecorate = 72, kExtractDynamic = 77, kConstruct = 80, kExtract = 81, kIAdd = 128, kISub = 130, kIMul = 132, kUDiv = 134, kUMod = 137,
                      kShiftRight = 194, kShiftLeft = 196, kAnd = 199, kLabel = 248, kMatrixLoad = 4457, kMatrixStore = 4458 };
    enum : uint32_t { kVolatile = 21, kBinding = 33, kOffset = 35, kPushConstant = 9, kStorageBuffer = 12 };
    struct Type { uint32_t op = 0, of = 0, n = 0; };   // the element, pointee or first member, and the width, components, members, storage class or length
    struct Placed { uint32_t binding, var, scalar, lanes, per_float, count, pointer = 0, shift = 0; };   // a view of a binding, which may have several
    if (count < 5 || push % 4) throw std::logic_error("vulkan: a kernel module without a header or whole push constant words");
    uint32_t bound = words[3], uint_type = 0, push_var = 0, push_block = 0;
    std::vector<Type> type(bound);
    std::vector<uint32_t> binding(bound, UINT32_MAX);
    std::vector<char> once(bound);        // volatile blocks
    std::map<uint32_t, uint32_t> value;   // 32-bit constants
    std::vector<std::pair<uint32_t, uint32_t>> vars;   // (pointer type, variable)
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> pointers;   // (storage class, pointee) -> pointer type
    auto each = [&](size_t at, auto&& visit) {
        while (at < count) {
            const uint32_t len = words[at] >> 16;
            if (!len || at + len > count) throw std::logic_error("vulkan: a malformed kernel module");
            if (!visit(at, words[at] & 0xffff, words + at, len)) return;
            at += len;
        }
    };
    size_t body = 0;
    each(5, [&](size_t at, uint32_t op, const uint32_t* w, uint32_t len) {
        if (op == kFunction) { body = at; return false; }
        if (op == kDecorate && len == 4 && w[2] == kBinding) binding.at(w[1]) = w[3];
        else if (op == kTypeInt || op == kTypeFloat) type.at(w[1]) = {op, 0, w[2]};
        else if (op == kTypeVector) type.at(w[1]) = {op, w[2], w[3]};
        else if (op == kTypeRuntimeArray) type.at(w[1]) = {op, w[2], 0};
        else if (op == kTypeArray) type.at(w[1]) = {op, w[2], w[3]};
        else if (op == kConstant && len == 4) value[w[2]] = w[3];
        else if (op == kMemberDecorate && len == 4 && w[3] == kVolatile) once.at(w[1]) = 1;
        else if (op == kTypeStruct && len > 2) type.at(w[1]) = {op, w[2], len - 2};
        else if (op == kTypePointer) type.at(w[1]) = {op, w[3], w[2]}, pointers[{w[2], w[3]}] = w[1];
        else if (op == kVariable && w[3] == kStorageBuffer) vars.emplace_back(w[1], w[2]);
        else if (op == kVariable && w[3] == kPushConstant) push_var = w[2], push_block = type.at(type.at(w[1]).of).op == kTypeStruct ? type[w[1]].of : 0;
        if (op == kTypeInt && w[2] == 32 && w[3] == 0) uint_type = w[1];
        return true;
    });
    if (!body || !uint_type || !push_block) throw std::logic_error("vulkan: a kernel module without code or push constants");

    std::vector<Placed> placed;
    PlacedModule out;
    PlacedBindings& plan = out.bindings;
    uint32_t whole = 0;   // the bindings with a view that stays as it is
    for (const auto& v : vars) {
        const uint32_t bit = binding[v.second];
        if (bit >= 32) throw std::logic_error("vulkan: a kernel binding past 31");
        plan.declared |= 1u << bit;
        uint32_t of = type[v.first].of, buffers = 1;
        if (type[of].op == kTypeArray) {
            if (!value.count(type[of].n) || value[type[of].n] > 4 * kPlacedPerWord) throw std::logic_error("vulkan: a kernel module with an array of buffers whose length place_module does not know");
            buffers = value[type[of].n];
            of = type[of].of;
        }
        const Type block = type[of];
        if (block.op != kTypeStruct || block.n != 1 || type[block.of].op != kTypeRuntimeArray) { whole |= 1u << bit; continue; }
        const uint32_t element = type[block.of].of, lanes = type[element].op == kTypeVector ? type[element].n : 1, scalar = lanes > 1 ? type[element].of : element, width = type[scalar].n;
        if ((type[scalar].op != kTypeInt && type[scalar].op != kTypeFloat) || width > 32 || lanes == 3 || (lanes > 1 && once[of])) { whole |= 1u << bit; continue; }
        placed.push_back({bit, v.second, scalar, lanes, 32 / width, buffers});
    }
    placed.erase(std::remove_if(placed.begin(), placed.end(), [&](const Placed& b) { return whole >> b.binding & 1; }), placed.end());
    for (const Placed& b : placed) {
        if ((plan.shifted >> b.binding & 1) && plan.count[b.binding] != b.count) throw std::logic_error("vulkan: a kernel module with views of one binding of other lengths");
        plan.shifted |= 1u << b.binding;
        plan.count[b.binding] = uint8_t(b.count);
    }
    // The largest arrays take their slots first, each within a word where one holds it, so an index picks its slot by a shift.
    std::vector<uint32_t> room;
    for (uint32_t n = 4 * kPlacedPerWord; n; --n)
        for (uint32_t b = 0; b < 32; ++b) {
            if (!(plan.shifted >> b & 1) || plan.count[b] != n) continue;
            size_t word = 0;
            while (word < room.size() && room[word] < n) ++word;
            if (word == room.size()) room.resize(room.size() + (n + kPlacedPerWord - 1) / kPlacedPerWord, kPlacedPerWord);
            plan.slot[b] = uint8_t((word + 1) * kPlacedPerWord - room[word]);
            for (uint32_t left = n; left; ++word) {
                const uint32_t here = std::min(left, room[word]);
                room[word] -= here;
                left -= here;
            }
        }
    plan.words = uint32_t(room.size());
    const uint32_t push_words = plan.words, members = type[push_block].n;

    std::vector<uint32_t> late, code;   // types and constants for the end of their section, and the functions
    std::map<uint32_t, uint32_t> constants;
    auto emit = [](std::vector<uint32_t>& to, uint32_t op, std::initializer_list<uint32_t> operands, const uint32_t* more = nullptr, uint32_t n = 0) {
        to.push_back((uint32_t(operands.size()) + n + 1) << 16 | op);
        to.insert(to.end(), operands);
        to.insert(to.end(), more, more + n);
    };
    auto constant = [&](uint32_t v) {
        uint32_t& id = constants[v];
        if (!id) emit(late, kConstant, {uint_type, id = bound++, v});
        return id;
    };
    auto pointer = [&](uint32_t storage, uint32_t of) {
        uint32_t& id = pointers[{storage, of}];
        if (!id) emit(late, kTypePointer, {id = bound++, storage, of});
        return id;
    };
    auto math = [&](uint32_t op, uint32_t a, uint32_t b) {
        emit(code, op, {uint_type, bound, a, b});
        return bound++;
    };
    auto log2 = [](uint32_t v) { return v == 4 ? 2u : v == 2 ? 1u : 0u; };
    std::vector<uint32_t> packed;   // the added words, loaded at the start of main
    // The elements the buffer `which` of an array of buffers starts below its data.
    auto shift_of = [&](const Placed& b, uint32_t which) {
        if (b.count == 1) return b.shift;
        const uint32_t slot = plan.slot[b.binding];
        const auto known = value.find(which);
        uint32_t word = packed[slot / kPlacedPerWord], bits = 0;
        if (known != value.end()) {
            if (known->second >= b.count) throw std::logic_error("vulkan: a kernel module indexes past its array of buffers");
            word = packed[(slot + known->second) / kPlacedPerWord];
            bits = constant(kPlacedBits * ((slot + known->second) % kPlacedPerWord));
        } else if (b.count <= kPlacedPerWord) {
            bits = math(kIAdd, math(kIMul, which, constant(kPlacedBits)), constant(kPlacedBits * (slot % kPlacedPerWord)));
        } else {
            const uint32_t index = math(kIAdd, which, constant(0)), row = math(kUDiv, index, constant(kPlacedPerWord));
            bits = math(kIMul, math(kUMod, index, constant(kPlacedPerWord)), constant(kPlacedBits));
            word = bound++;
            emit(code, kExtractDynamic, {uint_type, word, b.shift, row});
        }
        const uint32_t floats = math(kAnd, math(kShiftRight, word, bits), constant((1u << kPlacedBits) - 1));
        return b.per_float > 1 ? math(kShiftLeft, floats, constant(log2(b.per_float))) : floats;
    };
    auto element = [&](const Placed& b, uint32_t op, uint32_t to, uint32_t id, uint32_t which, uint32_t member, uint32_t row, uint32_t lane) {
        const uint32_t indices[4] = {which, member, row, lane};
        emit(code, op, {to, id, b.var}, indices + (b.count == 1), (b.count > 1) + 2 + (b.lanes > 1));
    };
    auto component = [&](const Placed& b, uint32_t id, uint32_t which, uint32_t member, uint32_t first) {
        const uint32_t row = math(kShiftRight, first, constant(log2(b.lanes))), lane = math(kAnd, first, constant(b.lanes - 1));
        element(b, kAccessChain, b.pointer, id, which, member, row, lane);
    };
    struct Vector { const Placed* buffer; uint32_t which, member, at; };
    std::map<uint32_t, std::pair<const Placed*, uint32_t>> blocks;   // a pointer to one buffer of an array -> its index
    std::set<uint32_t> elements;                                     // pointers to elements
    std::map<uint32_t, Vector> vectors;   // a pointer to a whole vector -> its first component's index
    auto at_lane = [&](const Vector& v, uint32_t lane) {
        const uint32_t first = lane ? math(kIAdd, v.at, constant(lane)) : v.at, id = bound++;
        component(*v.buffer, id, v.which, v.member, first);
        return id;
    };
    auto find = [&](uint32_t var) {
        const auto b = std::find_if(placed.begin(), placed.end(), [&](const Placed& p) { return p.var == var; });
        return b == placed.end() ? nullptr : &*b;
    };
    bool entry = false, begun = false;
    each(body, [&](size_t, uint32_t op, const uint32_t* w, uint32_t len) {
        if (entry && !begun && op != kVariable) {
            begun = true;
            for (uint32_t i = 0; i < push_words; ++i) {
                const uint32_t to = pointer(kPushConstant, uint_type), member = constant(members + i), chain = bound++;
                emit(code, kAccessChain, {to, chain, push_var, member});
                packed.push_back(bound++);
                emit(code, kLoad, {uint_type, packed.back(), chain});
            }
            for (Placed& b : placed) {
                const uint32_t slot = plan.slot[b.binding];
                b.pointer = pointer(kStorageBuffer, b.scalar);
                if (b.count > kPlacedPerWord) {
                    const uint32_t n = (b.count + kPlacedPerWord - 1) / kPlacedPerWord;
                    uint32_t vector = 0;
                    for (uint32_t t = 0; t < type.size(); ++t)
                        if (type[t].op == kTypeVector && type[t].of == uint_type && type[t].n == n) vector = t;
                    if (!vector) {
                        type.resize(std::max<size_t>(type.size(), bound + 1));
                        type[vector = bound++] = {kTypeVector, uint_type, n};
                        emit(late, kTypeVector, {vector, uint_type, n});
                    }
                    emit(code, kConstruct, {vector, b.shift = bound++}, &packed[slot / kPlacedPerWord], n);
                }
                if (b.count > 1) continue;
                b.shift = math(kAnd, math(kShiftRight, packed[slot / kPlacedPerWord], constant(kPlacedBits * (slot % kPlacedPerWord))), constant((1u << kPlacedBits) - 1));
                if (b.per_float > 1) b.shift = math(kShiftLeft, b.shift, constant(log2(b.per_float)));
            }
        }
        if (op == kLabel) entry = true;
        if (op == kFunction && entry) throw std::logic_error("vulkan: a kernel module with a second function, which would not see main's shifts");
        const bool chain = op == kAccessChain || op == kInBoundsAccessChain;
        const auto block = op == kArrayLength ? blocks.find(w[3]) : blocks.end();
        const Placed* b = block != blocks.end() ? block->second.first : chain || op == kArrayLength ? find(w[3]) : nullptr;
        if (b && op == kArrayLength) {
            if (b->lanes > 1) throw std::logic_error("vulkan: a kernel module takes the length of an array of vectors");
            const uint32_t all = bound++;
            emit(code, op, {w[1], all, w[3], w[4]});
            emit(code, kISub, {w[1], w[2], all, shift_of(*b, block != blocks.end() ? block->second.second : 0)});
        } else if (b && b->count > 1 && len == 5) {
            blocks[w[2]] = {b, w[4]};
            code.insert(code.end(), w, w + len);
        } else if (b) {
            const uint32_t* index = w + 4 + (b->count > 1);   // the member, the element and a vector's component
            const uint32_t which = b->count > 1 ? w[4] : 0, rest = len - uint32_t(index - w);
            if (rest != 2 && (rest != 3 || b->lanes == 1)) throw std::logic_error("vulkan: a kernel module indexes a buffer in a way place_module does not know");
            const uint32_t first = math(kIAdd, b->lanes > 1 ? math(kShiftLeft, index[1], constant(log2(b->lanes))) : index[1], shift_of(*b, which));
            elements.insert(w[2]);
            if (b->lanes == 1) element(*b, op, w[1], w[2], which, index[0], first, 0);
            else if (rest == 3) component(*b, w[2], which, index[0], math(kIAdd, first, index[2]));
            else vectors[w[2]] = {b, which, index[0], first};
        } else if (op == kLoad && vectors.count(w[3])) {
            const Vector& v = vectors[w[3]];
            std::vector<uint32_t> lanes;
            for (uint32_t i = 0; i < v.buffer->lanes; ++i) {
                const uint32_t from = at_lane(v, i);
                lanes.push_back(bound++);
                emit(code, op, {v.buffer->scalar, lanes.back(), from}, w + 4, len - 4);
            }
            emit(code, kConstruct, {w[1], w[2]}, lanes.data(), uint32_t(lanes.size()));
        } else if (op == kStore && vectors.count(w[1])) {
            const Vector& v = vectors[w[1]];
            for (uint32_t i = 0; i < v.buffer->lanes; ++i) {
                const uint32_t to = at_lane(v, i), value = bound++;
                emit(code, kExtract, {v.buffer->scalar, value, w[2], i});
                emit(code, op, {to, value}, w + 3, len - 3);
            }
        } else {
            // A matrix core takes a pointer on up to 16 bytes, which a shifted one need not be.
            if ((op == kMatrixLoad && elements.count(w[3])) || (op == kMatrixStore && elements.count(w[1]))) throw std::logic_error("vulkan: a kernel module hands a buffer to the matrix cores, which cannot start at any float");
            for (uint32_t i = 1; i < len; ++i)
                if (vectors.count(w[i]) || blocks.count(w[i])) throw std::logic_error("vulkan: a kernel module uses a buffer or a vector in place in a way place_module does not know");
            code.insert(code.end(), w, w + len);
        }
        return true;
    });

    out.words.assign(words, words + 5);
    bool decorated = false, typed = false;
    each(5, [&](size_t at, uint32_t op, const uint32_t* w, uint32_t len) {
        if (at == body) return false;
        if (op == kMemberDecorate && !decorated) {
            decorated = true;
            for (uint32_t i = 0; i < push_words; ++i) emit(out.words, op, {push_block, members + i, kOffset, push + 4 * i});
        }
        // The added members' type stands before the block that holds them.
        if (op >= kTypeFirst && op <= kTypeLast && !typed) {
            typed = true;
            emit(out.words, kTypeInt, {uint_type, 32, 0});
        }
        if (op == kTypeInt && w[1] == uint_type) return true;
        out.words.insert(out.words.end(), w, w + len);
        if (op == kTypeStruct && w[1] == push_block) {
            out.words[out.words.size() - len] += push_words << 16;
            out.words.insert(out.words.end(), push_words, uint_type);
        }
        return true;
    });
    out.words.insert(out.words.end(), late.begin(), late.end());
    out.words.insert(out.words.end(), code.begin(), code.end());
    out.words[3] = bound;
    return out;
}

} // namespace
} // namespace backend
