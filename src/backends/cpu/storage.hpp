#pragma once
// The CPU backend's buffers in host memory, and the KV blocks kept in them.

#include "backends/kv_storage.hpp"
#include "core/host_memory.hpp"
#include "format/file_reader.hpp"

namespace backend {

// Host storage: adopt borrows the caller's pointer to avoid duplicating weights; alloc owns its bytes.
// Owned bytes are the operating system's zero pages, so a buffer costs memory only where it is written: a KV cache backed whole at load takes address space until passes fill it.
class CpuBuffer final : public Buffer {
public:
    explicit CpuBuffer(size_t bytes) : owned_(bytes), size_(bytes) { ptr_ = owned_.data(); }
    CpuBuffer(const void* adopted, size_t bytes, std::shared_ptr<const format::FileReader> file = nullptr, uint64_t file_offset = 0)
        : size_(bytes), ptr_(const_cast<void*>(adopted)), file_(std::move(file)), file_offset_(file_offset) {}

    size_t size() const override { return size_; }
    const void* host_ptr() const override { return ptr_; }
    void* host_address() const { return ptr_; }
    // The file whose bytes at file_offset() are this buffer's, for a weight adopted with its file (Backend::adopt_file), else null.
    const format::FileReader* file() const override { return file_.get(); }
    uint64_t file_offset() const override { return file_offset_; }

private:
    core::HostPages owned_;
    size_t size_ = 0;
    void* ptr_ = nullptr;
    std::shared_ptr<const format::FileReader> file_;
    uint64_t file_offset_ = 0;
};

// KV block size selected by the screening in docs/KV-CACHE.md.
static const size_t KV_BLOCK_TOKENS = 128;

// KV blocks in host memory, kept and grown by BlockKVStorage (backends/kv_storage.hpp).
// Copies are eager, so a growth has no old buffer to keep, and each growth resolves the layers' host pointers once: attention walks the block table for every head of every query.
class CpuKVStorage final : public BlockKVStorage {
public:
    CpuKVStorage(Backend& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                 const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools)
        : BlockKVStorage(owner, "backend", KV_BLOCK_TOKENS, shapes, max_tokens, kt, vt, auxiliary_widths, auxiliary_pools),
          kp_(shapes.size(), nullptr), vp_(shapes.size(), nullptr) {}

    // Block `id` of a layer as bytes, and as the element type it holds; the caller checks the type and casts once per block.
    uint8_t* kraw(size_t layer, int32_t id) { return kp_[layer] + (size_t)id * k_block_bytes(layer); }
    uint8_t* vraw(size_t layer, int32_t id) { return vp_[layer] + (size_t)id * v_block_bytes(layer); }
    float* k(size_t layer, int32_t id) { return (float*)kraw(layer, id); }
    float* v(size_t layer, int32_t id) { return (float*)vraw(layer, id); }
    uint16_t* kh(size_t layer, int32_t id) { return (uint16_t*)kraw(layer, id); }
    uint16_t* vh(size_t layer, int32_t id) { return (uint16_t*)vraw(layer, id); }
    // The address of `token`'s auxiliary row of `layer` for `view`, the row kv_write stores, at the token's place among its block's token rows.
    float* auxiliary_row(size_t layer, const KVView& view, size_t token) const {
        const size_t bt = block_tokens();
        uint8_t* plane = (uint8_t*)static_cast<const CpuBuffer&>(*auxiliary_buffer(layer)).host_address();
        return (float*)(plane + (size_t)view.blocks[token / bt] * auxiliary_block_bytes(layer) + (token % bt) * auxiliary_width(layer) * sizeof(float));
    }
    // The one address of `group`'s pooled row of `layer` for `view` (BlockKVStorage::auxiliary_pool): in the block of the group's first token, after that block's token rows.
    // The owner allocates every block buffer, so the auxiliary plane is a CpuBuffer as the K and V planes after_growth checks are.
    float* pooled_row(size_t layer, const KVView& view, size_t group) const {
        const size_t tokens = auxiliary_pool(layer), token = size_mul(group, tokens), bt = block_tokens();
        uint8_t* plane = (uint8_t*)static_cast<const CpuBuffer&>(*auxiliary_buffer(layer)).host_address();
        return (float*)(plane + (size_t)view.blocks[token / bt] * auxiliary_block_bytes(layer) + auxiliary_rows_bytes(layer) +
                        (token % bt) / tokens * auxiliary_pool_width(layer) * sizeof(float));
    }

private:
    void retire(const BufferPtr&) override {}
    // The pointers are resolved into new tables and swapped in only once every one resolved.
    void after_growth(const std::vector<BufferPtr>& keys, const std::vector<BufferPtr>& values) override {
        std::vector<uint8_t*> kp(keys.size()), vp(values.size());
        for (size_t l = 0; l < keys.size(); ++l) {
            kp[l] = keys[l] ? host_bytes(*keys[l]) : nullptr;
            vp[l] = values[l] ? host_bytes(*values[l]) : nullptr;
        }
        kp_.swap(kp);
        vp_.swap(vp);
    }
    static uint8_t* host_bytes(Buffer& b) {
        auto* cpu = dynamic_cast<CpuBuffer*>(&b);
        if (!cpu) throw std::runtime_error("backend: KV storage needs host blocks");
        return (uint8_t*)cpu->host_address();
    }

    std::vector<uint8_t*> kp_, vp_;
};

} // namespace backend
