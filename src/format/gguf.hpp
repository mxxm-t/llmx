#pragma once
#include <cctype>
#include <cstdint>
#include <functional>
#include <optional>
#include <cstring>
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <map>
#include <unordered_set>

#include "core/checked.hpp"
#include "format/format.hpp"
#include "format/mapped_file.hpp"
#include "format/output_file.hpp"
#include "core/host_memory.hpp"
#include "quant/types.hpp"

// GGUF v3 reader/writer, implemented from scratch over the storage layouts of quant/types.hpp, independently of execution support.
// File layout:
//   header: magic(u32) version(u32) tensor_count(u64) metadata_kv_count(u64)
//   metadata KVs: key(string) type(u32) value
//   tensor infos: name(string) n_dims(u32) dims(u64[n]) type(u32) offset(u64)
//   padding to ALIGNMENT
//   tensor data (each padded to ALIGNMENT), offset relative to data start
// string = u64 length + raw bytes (no terminator)

namespace gguf {

constexpr uint32_t MAGIC     = 0x46554747u; // 'GGUF'
constexpr uint32_t VERSION   = 3;
constexpr size_t   ALIGNMENT = 32;
constexpr unsigned MAX_ARRAY_DEPTH = 256;

inline uint64_t checked_add(uint64_t a, uint64_t b) { return core::checked_add(a, b, "GGUF size addition overflow"); }
inline uint64_t checked_multiply(uint64_t a, uint64_t b) { return core::checked_mul(a, b, "GGUF size multiplication overflow"); }

inline uint64_t aligned_size(uint64_t value, uint64_t alignment) {
    return checked_add(value, (alignment - value % alignment) % alignment);
}

// GGUF value types
enum : uint32_t {
    V_UINT8 = 0, V_INT8 = 1, V_UINT16 = 2, V_INT16 = 3, V_UINT32 = 4,
    V_INT32 = 5, V_FLOAT32 = 6, V_BOOL = 7, V_STRING = 8, V_ARRAY = 9,
    V_UINT64 = 10, V_INT64 = 11, V_FLOAT64 = 12
};

struct MetaValue {
    uint32_t vtype = 0;
    uint64_t u = 0;      // unsigned / array element type
    int64_t  i = 0;
    uint32_t fb = 0;     // float32 bits
    double   f64 = 0;
    bool     b = false;
    std::string s;
    std::vector<MetaValue> arr;
};


// The file offset alignment a tensor of `type` is read at: a float's, or a narrower value's own size, so 16-bit and 8-bit tensors of a directory may follow one of odd length.
inline size_t value_alignment(uint32_t type) {
    const quant::StorageType* t = quant::storage_type(type);
    return t && t->block_size == 1 && t->type_size < alignof(float) ? t->type_size : alignof(float);
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> ne; // dims; ne[0] is fastest
    uint32_t type = 0;
    uint64_t offset = 0;

    uint64_t n_elements() const {
        if (std::find(ne.begin(), ne.end(), uint64_t(0)) != ne.end()) return 0;
        uint64_t n = 1;
        for (auto d : ne) n = checked_multiply(n, d);
        return n;
    }
    // The tensor's bytes: rows of ne[0] values, or one value for rank zero, sized by the quant layer; a tensor of no values holds no bytes however wide its rows, but its storage type must still be known and its rows whole blocks.
    // The type and the row are checked, as zero rows, before the elements are counted, so a file refused for either is refused for it even when its dimensions also overflow.
    uint64_t data_size() const {
        if (!quant::storage_type(type))
            throw std::runtime_error("GGUF: tensor " + name + " has unsupported tensor type " + std::to_string(type));
        const uint64_t width = ne.empty() ? 1 : ne[0];
        quant::row_bytes(type, width, 0);
        const uint64_t n = n_elements();
        return quant::row_bytes(type, width, n ? n / width : 0);
    }
};

struct GGUFModel {
    std::vector<std::pair<std::string, MetaValue>> kv;
    std::vector<TensorInfo> tensors;
    // All tensor data, addressed by `offsets`: an in-memory model's in one allocation, a file's data section in that file, one segment per shard, mapped read-only by map_payload.
    // One heap block per tensor would fragment the weight stream that decode is bandwidth bound on, and mapping shards rather than copying them loads a model larger than host memory.
    std::vector<uint8_t> blob;
    struct Segment {
        std::string path;   // the file, a UTF-8 path
        std::shared_ptr<const format::MappedFile> file;   // null until map_payload maps it
        size_t start = 0;   // where the data section starts in the file
        size_t base = 0;    // the offset its first byte has among `offsets`; segments follow one another in offset order
        size_t size = 0;    // from `start` to the end of the file, as it was when its header was read
        size_t first = 0;   // the index of the first tensor it holds; a file's tensors follow one another in the table
    };
    std::vector<Segment> segments;
    std::vector<std::string> files;   // the paths of every file it was made from, a shard of metadata alone included, which write_gguf does not write over
    std::vector<size_t> offsets;
    // A tensor made at load from parts of the payload (format/hf_quant.hpp), which has no bytes of its own: tensor_data is null for it and span refuses it.
    // It keeps the index and offset of its first part, so the tensor table stays in file order.
    struct Composite {
        uint32_t kind = 0;
        uint32_t group = 0;                                   // inputs per scale
        uint32_t zero_offset = 0;                             // added to each stored zero point (GPTQ's v1 format stores z - 1)
        std::vector<std::pair<TensorInfo, size_t>> parts;     // each part and its offset among `offsets`, in the order `kind` reads them
        std::vector<uint32_t> order;                          // a transform's order: output row n, or column n with `columns`, holds the part's row or column order[n]; empty keeps it
        bool columns = false;
    };
    std::map<size_t, Composite> composites;

    // Drop the tensor bytes, keeping the metadata and the tensor table, for a caller whose model no longer reads them in place, which is any model whose every weight a copying backend took.
    // A file's tensors keep their place in it (span), as before map_payload; tensor_data of a model built in memory is invalid afterwards.
    void release_payload() {
        std::vector<uint8_t>().swap(blob);
        for (Segment& s : segments) s.file.reset();
    }

    // The extent `offsets` address, whichever holds the tensor bytes.
    size_t payload_size() const { return segments.empty() ? blob.size() : segments.back().base + segments.back().size; }

    // Tensor i's bytes, or null while its file is not mapped.
    const uint8_t* tensor_data(size_t i) const {
        if (composites.count(i)) return nullptr;
        if (segments.empty()) return blob.data() + offsets[i];
        const Segment& s = segment_of(i);
        return s.file ? s.file->data() + s.start + (offsets[i] - s.base) : nullptr;
    }
    // Where tensor i's bytes lie in its file, mapped or not; the loader streams a copied weight from there. A model built in memory has no file to name.
    format::FileSpan span(size_t i) const {
        if (segments.empty()) throw std::logic_error("GGUF model has no file: " + tensors[i].name);
        if (composites.count(i)) throw std::logic_error("GGUF tensor is made at load: " + tensors[i].name);
        const Segment& s = segment_of(i);
        return {s.path, uint64_t(s.start + (offsets[i] - s.base)), tensor_bytes(i)};
    }
    // Where `bytes` at `offset` among `offsets` lie in their file: a composite's part, found by offset, since a part has no index of its own.
    format::FileSpan part_span(size_t offset, size_t bytes) const {
        const Segment& s = part_segment(offset, bytes);
        return {s.path, uint64_t(s.start + (offset - s.base)), bytes};
    }
    // A composite's part's bytes where its file is mapped, or null while it is not.
    const uint8_t* part_data(size_t offset, size_t bytes) const {
        const Segment& s = part_segment(offset, bytes);
        return s.file ? s.file->data() + s.start + (offset - s.base) : nullptr;
    }
    // A part read for the last time: its mapped pages leave the host's working set first (MappedFile::drop), and nothing happens while its file is not mapped.
    void drop_part(size_t offset, size_t bytes) const {
        if (const uint8_t* p = part_data(offset, bytes)) part_segment(offset, bytes).file->drop(p, bytes);
    }
    // Drop the tensors `drop` (ascending) from the table; each file keeps the tensors it still holds, and a file left with none and holding no composite's part is no longer a segment.
    void erase_tensors(const std::vector<size_t>& drop) {
        std::vector<Segment> kept;
        for (size_t k = 0; k < segments.size(); ++k) {
            const size_t first = segments[k].first, end = k + 1 < segments.size() ? segments[k + 1].first : tensors.size();
            size_t before = 0, inside = 0;
            for (size_t d : drop) before += d < first, inside += d >= first && d < end;
            const Segment& s = segments[k];
            const bool parts = std::any_of(composites.begin(), composites.end(), [&](const auto& c) {
                return std::any_of(c.second.parts.begin(), c.second.parts.end(), [&](const auto& p) { return p.second >= s.base && p.second - s.base < s.size; });
            });
            if (inside == end - first && !parts) continue;
            kept.push_back(std::move(segments[k]));
            kept.back().first = first - before;
        }
        for (auto it = drop.rbegin(); it != drop.rend(); ++it) {
            if (composites.count(*it)) throw std::logic_error("GGUF composite tensor dropped: " + tensors[*it].name);
            tensors.erase(tensors.begin() + std::ptrdiff_t(*it));
            offsets.erase(offsets.begin() + std::ptrdiff_t(*it));
        }
        segments = std::move(kept);
        std::map<size_t, Composite> moved;
        for (auto& [i, c] : composites) moved.emplace(i - size_t(std::lower_bound(drop.begin(), drop.end(), i) - drop.begin()), std::move(c));
        composites = std::move(moved);
    }
    // Tensor `t` at `offset` among `offsets` placed right after tensor i, in i's file, such as the second of two tensors a stored one is read as.
    void insert_after(size_t i, TensorInfo t, size_t offset) {
        tensors.insert(tensors.begin() + std::ptrdiff_t(i + 1), std::move(t));
        offsets.insert(offsets.begin() + std::ptrdiff_t(i + 1), offset);
        for (Segment& s : segments)
            if (s.first > i) ++s.first;
        std::map<size_t, Composite> moved;
        for (auto& [k, c] : composites) moved.emplace(k > i ? k + 1 : k, std::move(c));
        composites = std::move(moved);
    }
    // A mapped tensor no host reads in place: its pages leave the host's working set first (MappedFile::drop). Nothing for an in-memory model or a file not mapped.
    void drop_pages(size_t i) const {
        if (segments.empty() || composites.count(i)) return;
        const Segment& s = segment_of(i);
        if (s.file) s.file->drop(tensor_data(i), tensor_bytes(i));
    }
    // The tensor's byte extent, independent of whether its payload is mapped.
    size_t tensor_bytes(size_t i) const { return (size_t)tensors[i].data_size(); }

    // Append one tensor's bytes to an in-memory model; callers that know the total should reserve blob first.
    void add_tensor_data(const std::vector<uint8_t>& bytes) {
        blob.resize((blob.size() + alignof(float) - 1) / alignof(float) * alignof(float));
        offsets.push_back(blob.size());
        blob.insert(blob.end(), bytes.begin(), bytes.end());
    }

    // The value stored under `key`, or null. A file repeats no key; the reader refuses one that does.
    const MetaValue* find(const std::string& key) const {
        for (const auto& item : kv)
            if (item.first == key) return &item.second;
        return nullptr;
    }

private:
    // The segment of the file holding tensor i: the last whose first tensor is not past it.
    // Found by index, not by offset, since a zero-sized tensor at the end of one file has the offset the next file starts at.
    const Segment& segment_of(size_t i) const {
        auto it = std::upper_bound(segments.begin(), segments.end(), i, [](size_t t, const Segment& s) { return t < s.first; });
        return *(it == segments.begin() ? it : it - 1);
    }
    // The segment holding `bytes` at `offset` among `offsets`, found by offset, since a part has no index of its own.
    const Segment& part_segment(size_t offset, size_t bytes) const {
        auto it = std::upper_bound(segments.begin(), segments.end(), offset, [](size_t o, const Segment& s) { return o < s.base; });
        if (it == segments.begin() || offset - (it - 1)->base > (it - 1)->size || bytes > (it - 1)->size - (offset - (it - 1)->base))
            throw std::logic_error("GGUF part outside the payload");
        return *(it - 1);
    }
};

// Writes `rows` rows of `width` elements of `size` bytes at `out` from `src`, output row n (or column n with `columns`) from the source's row or column order[n].
// Whole rows, or runs of consecutive columns, move per memcpy.
inline void permute(const uint8_t* src, uint8_t* out, size_t width, size_t rows, size_t size, const std::vector<uint32_t>& order, bool columns) {
    if (order.size() != (columns ? width : rows))
        throw std::logic_error("gguf: an order of " + std::to_string(order.size()) + " for " + std::to_string(columns ? width : rows) + " units");
    if (!columns) {
        for (size_t r = 0; r < rows; ++r) std::memcpy(out + r * width * size, src + size_t(order[r]) * width * size, width * size);
        return;
    }
    std::vector<std::pair<size_t, size_t>> runs;   // (first output column, length)
    for (size_t w = 0, e; w < width; w = e) {
        for (e = w + 1; e < width && order[e] == order[e - 1] + 1;) ++e;
        runs.emplace_back(w, e - w);
    }
    for (size_t r = 0; r < rows; ++r)
        for (const auto& [w, len] : runs) std::memcpy(out + (r * width + w) * size, src + (r * width + order[w]) * size, len * size);
}

inline uint32_t file_alignment(const GGUFModel& m) {
    const MetaValue* value = m.find("general.alignment");
    if (!value) return uint32_t(ALIGNMENT);
    if (value->vtype != V_UINT32 || !value->u || value->u % 8 || value->u > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("invalid GGUF general.alignment");
    return uint32_t(value->u);
}

class Reader {
    std::istream& stream_;
    uint64_t size_, position_ = 0;
public:
    explicit Reader(std::istream& stream) : stream_(stream) {
        stream_.seekg(0, std::ios::end);
        const std::streamoff size = stream_.tellg();
        if (size < 0) throw std::ios_base::failure("cannot determine GGUF file size");
        size_ = uint64_t(size);
        stream_.seekg(0);
    }

    uint64_t size() const { return size_; }
    uint64_t position() const { return position_; }
    uint64_t remaining() const { return size_ - position_; }

    void require(uint64_t bytes) const {
        if (bytes > remaining()) throw std::ios_base::failure("GGUF field exceeds file extent");
    }

    void read(char* data, uint64_t bytes) {
        require(bytes);
        if (bytes > uint64_t(std::numeric_limits<std::streamsize>::max()))
            throw std::runtime_error("GGUF field exceeds stream size limit");
        stream_.read(data, std::streamsize(bytes));
        position_ += bytes;
    }
};

inline std::string read_string(Reader& is) {
    uint64_t n;
    is.read((char*)&n, 8);
    is.require(n);
    std::string s;
    if (n > s.max_size()) throw std::runtime_error("GGUF string exceeds allocation limit");
    s.resize((size_t)n);
    if (n) is.read(&s[0], n);
    return s;
}

inline void write_string(std::ostream& os, const std::string& s) {
    uint64_t n = s.size();
    os.write((const char*)&n, 8);
    os.write(s.data(), (std::streamsize)s.size());
}

inline void pad_to(std::ostream& os, size_t align) {
    size_t pos = (size_t)os.tellp();
    size_t pad = (align - (pos % align)) % align;
    for (size_t k = 0; k < pad; k++) os.put(0);
}

// The fewest bytes a bare value of this type occupies, including the header of an empty string or array.
inline uint64_t minimum_value_size(uint32_t type) {
    switch (type) {
        case V_UINT8: case V_INT8: case V_BOOL: return 1;
        case V_UINT16: case V_INT16: return 2;
        case V_UINT32: case V_INT32: case V_FLOAT32: return 4;
        case V_UINT64: case V_INT64: case V_FLOAT64: case V_STRING: return 8;
        case V_ARRAY: return 12;
        default: throw std::runtime_error("unknown GGUF metadata value type");
    }
}

// Read a bare value: array elements omit their type tags because the array header supplies the type.
inline MetaValue read_typed_value(Reader& is, uint32_t t, unsigned depth = 0) {
    MetaValue v;
    v.vtype = t;
    switch (t) {
        case V_UINT8:  { uint8_t  x; is.read((char*)&x, 1); v.u = x; break; }
        case V_INT8:   { int8_t   x; is.read((char*)&x, 1); v.i = x; break; }
        case V_UINT16: { uint16_t x; is.read((char*)&x, 2); v.u = x; break; }
        case V_INT16:  { int16_t  x; is.read((char*)&x, 2); v.i = x; break; }
        case V_UINT32: { uint32_t x; is.read((char*)&x, 4); v.u = x; break; }
        case V_INT32:  { int32_t  x; is.read((char*)&x, 4); v.i = x; break; }
        case V_FLOAT32:{ float    x; is.read((char*)&x, 4); std::memcpy(&v.fb, &x, 4); break; }
        case V_BOOL:   { uint8_t  x; is.read((char*)&x, 1); v.b = x; break; }
        case V_STRING: v.s = read_string(is); break;
        case V_ARRAY: {
            if (depth >= MAX_ARRAY_DEPTH) throw std::runtime_error("GGUF array nesting limit exceeded");
            uint32_t et; uint64_t cnt;
            is.read((char*)&et, 4);
            is.read((char*)&cnt, 8);
            const uint64_t width = minimum_value_size(et);
            if (cnt > is.remaining() / width)
                throw std::ios_base::failure("GGUF array exceeds file extent");
            if (cnt > v.arr.max_size()) throw std::runtime_error("GGUF array exceeds allocation limit");
            v.u = et;
            v.arr.resize((size_t)cnt);
            for (auto& e : v.arr) e = read_typed_value(is, et, depth + 1);
            break;
        }
        case V_UINT64:  { uint64_t x; is.read((char*)&x, 8); v.u = x; break; }
        case V_INT64:   { int64_t  x; is.read((char*)&x, 8); v.i = x; break; }
        case V_FLOAT64: { double   x; is.read((char*)&x, 8); v.f64 = x; break; }
        default: throw std::runtime_error("unknown GGUF metadata value type");
    }
    return v;
}

inline MetaValue read_meta_value(Reader& is) {
    uint32_t t;
    is.read((char*)&t, 4);
    return read_typed_value(is, t);
}

inline void write_typed_value(std::ostream& os, const MetaValue& v) {
    switch (v.vtype) {
        case V_UINT8:   { uint8_t  x = (uint8_t)v.u;  os.write((const char*)&x, 1); break; }
        case V_INT8:    { int8_t   x = (int8_t)v.i;   os.write((const char*)&x, 1); break; }
        case V_UINT16:  { uint16_t x = (uint16_t)v.u; os.write((const char*)&x, 2); break; }
        case V_INT16:   { int16_t  x = (int16_t)v.i;  os.write((const char*)&x, 2); break; }
        case V_UINT32:  { uint32_t x = (uint32_t)v.u; os.write((const char*)&x, 4); break; }
        case V_INT32:   { int32_t  x = (int32_t)v.i;  os.write((const char*)&x, 4); break; }
        case V_FLOAT32: { float x; std::memcpy(&x, &v.fb, 4); os.write((const char*)&x, 4); break; }
        case V_BOOL:    { uint8_t  x = v.b ? 1 : 0;   os.write((const char*)&x, 1); break; }
        case V_STRING:  write_string(os, v.s); break;
        case V_ARRAY: {
            uint32_t et = (uint32_t)v.u;
            uint64_t cnt = v.arr.size();
            os.write((const char*)&et, 4);
            os.write((const char*)&cnt, 8);
            for (const auto& e : v.arr) write_typed_value(os, e);
            break;
        }
        case V_UINT64:  { uint64_t x = v.u; os.write((const char*)&x, 8); break; }
        case V_INT64:   { int64_t  x = v.i; os.write((const char*)&x, 8); break; }
        case V_FLOAT64: { double   x = v.f64; os.write((const char*)&x, 8); break; }
        default: throw std::runtime_error("unknown GGUF metadata value type");
    }
}

inline void write_meta_value(std::ostream& os, const MetaValue& v) {
    os.write((const char*)&v.vtype, 4);
    write_typed_value(os, v);
}

// Write `m`'s metadata and tensor table to `path`, tensor i's bytes taken from `data(i)`: by default its own, which a file's model has once map_payload maps it.
inline void write_gguf(const GGUFModel& m, const std::string& path, const std::function<const uint8_t*(size_t)>& data = {}) {
    const uint32_t alignment = file_alignment(m);
    const auto bytes_of = [&](size_t i) { return data ? data(i) : m.tensor_data(i); };
    // Refused before the output is opened, so a refusal leaves whatever is at `path` as it was.
    for (size_t i = 0; i < m.tensors.size(); i++)
        if (!bytes_of(i) && m.tensor_bytes(i)) throw std::runtime_error("GGUF tensor is not mapped: " + m.tensors[i].name);
    format::OutputFile output(path, std::ios::binary, m.files);
    output.write([&](std::ostream& os) {
        uint32_t magic = MAGIC;
        uint32_t ver   = VERSION;
        uint64_t ntc   = m.tensors.size();
        uint64_t nkv   = m.kv.size();
        os.write((const char*)&magic, 4);
        os.write((const char*)&ver,   4);
        os.write((const char*)&ntc,   8);
        os.write((const char*)&nkv,   8);

        for (const auto& kv : m.kv) {
            write_string(os, kv.first);
            write_meta_value(os, kv.second);
        }

        // Tensor infos are packed contiguously (no padding between them).
        uint64_t data_offset = 0; // aligned start of each tensor's data
        for (const auto& t : m.tensors) {
            write_string(os, t.name);
            uint32_t nd = (uint32_t)t.ne.size();
            os.write((const char*)&nd, 4);
            for (uint64_t d : t.ne) os.write((const char*)&d, 8);
            os.write((const char*)&t.type, 4);
            os.write((const char*)&data_offset, 8);
            data_offset = aligned_size(checked_add(data_offset, t.data_size()), alignment);
        }
        pad_to(os, alignment);

        for (size_t i = 0; i < m.tensors.size(); i++) {
            os.write((const char*)bytes_of(i), (std::streamsize)m.tensor_bytes(i));
            pad_to(os, alignment);
        }
    });
    output.publish();
}

namespace detail {

inline uint64_t read_header(Reader& reader, GGUFModel& m) {
    uint32_t magic;
    uint32_t ver;
    uint64_t ntc, nkv;
    reader.read((char*)&magic, 4);
    if (magic != MAGIC) throw std::runtime_error("not a GGUF file (bad magic)");
    reader.read((char*)&ver, 4);
    if (ver != VERSION) throw std::runtime_error("unsupported GGUF version");
    reader.read((char*)&ntc, 8);
    reader.read((char*)&nkv, 8);
    if (ntc > reader.remaining() / 24 || nkv > reader.remaining() / 13 ||
        ntc > m.tensors.max_size() || nkv > m.kv.max_size())
        throw std::runtime_error("GGUF entry count exceeds file or allocation limit");

    std::unordered_set<std::string> keys;
    for (uint64_t k = 0; k < nkv; k++) {
        std::string key = read_string(reader);
        if (!keys.insert(key).second) throw std::runtime_error("duplicate GGUF metadata: " + key);
        m.kv.emplace_back(std::move(key), read_meta_value(reader));
    }
    const uint32_t alignment = file_alignment(m);

    // Tensor infos are packed contiguously (no padding between them).
    for (uint64_t i = 0; i < ntc; i++) {
        TensorInfo t;
        t.name = read_string(reader);
        uint32_t nd;
        reader.read((char*)&nd, 4);
        if (nd > 4) throw std::runtime_error("unsupported GGUF tensor rank");
        reader.require(uint64_t(nd) * 8 + 12);
        t.ne.resize(nd);
        for (uint32_t d = 0; d < nd; d++) reader.read((char*)&t.ne[d], 8);
        // ggml holds four axes for every tensor, so a trailing one past the second says nothing and some files write it.
        while (t.ne.size() > 2 && t.ne.back() == 1) t.ne.pop_back();
        reader.read((char*)&t.type, 4);
        reader.read((char*)&t.offset, 8);
        m.tensors.push_back(std::move(t));
    }
    // A file of metadata alone may end at its header, before the padding to a data section it does not have.
    if (m.tensors.empty()) return reader.position();
    const uint64_t data_start = aligned_size(reader.position(), alignment);
    if (data_start > reader.size()) throw std::ios_base::failure("GGUF data section exceeds file extent");
    const uint64_t available = reader.size() - data_start;

    for (const auto& t : m.tensors) {
        const uint64_t bytes = t.data_size();
        if (t.offset % alignment) throw std::runtime_error("unaligned GGUF tensor offset");
        if (t.offset > available || bytes > available - t.offset)
            throw std::ios_base::failure("GGUF tensor exceeds file extent");
    }
    return data_start;
}

// One file of a model as its header describes it: where its data section starts, its size when the header was read, and the model's tensors it holds, [begin, end).
struct Input {
    std::string path;
    uint64_t data_start, size;
    size_t begin, end;

    Input(const std::string& file, GGUFModel& header, size_t first) : path(file), begin(first) {
        std::ifstream stream(std::filesystem::u8path(file), std::ios::binary);
        if (!stream) throw std::runtime_error("cannot open file: " + path);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        Reader reader(stream);
        size = reader.size();
        data_start = read_header(reader, header);
        const uint64_t total = checked_add(first, header.tensors.size());
        if (total > header.tensors.max_size())
            throw std::runtime_error("GGUF tensor count exceeds allocation limit");
        end = size_t(total);
    }
};

struct Split {
    uint16_t no = 0, count = 1;
    int32_t tensors = 0;
    bool present = false;
};

inline Split split_info(const GGUFModel& m) {
    const MetaValue* values[3] = {m.find("split.no"), m.find("split.count"), m.find("split.tensors.count")};
    if (!values[0] && !values[1] && !values[2]) return {};
    if (!values[0] || !values[1] || !values[2] ||
        values[0]->vtype != V_UINT16 || values[1]->vtype != V_UINT16 ||
        values[2]->vtype != V_INT32 || values[2]->i < 0)
        throw std::runtime_error("invalid GGUF split metadata");
    // Merging a set leaves a count of 0 in the one file it writes, which is whole: a set of one.
    const uint64_t count = std::max<uint64_t>(values[1]->u, 1);
    if (values[0]->u >= count) throw std::runtime_error("invalid GGUF split metadata");
    return {uint16_t(values[0]->u), uint16_t(count), int32_t(values[2]->i), true};
}

inline bool equal_value(const MetaValue& a, const MetaValue& b) {
    if (a.vtype != b.vtype) return false;
    switch (a.vtype) {
        case V_UINT8: case V_UINT16: case V_UINT32: case V_UINT64: return a.u == b.u;
        case V_INT8: case V_INT16: case V_INT32: case V_INT64: return a.i == b.i;
        case V_FLOAT32: return a.fb == b.fb;
        case V_FLOAT64: return std::memcmp(&a.f64, &b.f64, sizeof(double)) == 0;
        case V_BOOL: return a.b == b.b;
        case V_STRING: return a.s == b.s;
        case V_ARRAY:
            if (a.u != b.u || a.arr.size() != b.arr.size()) return false;
            for (size_t i = 0; i < a.arr.size(); ++i)
                if (!equal_value(a.arr[i], b.arr[i])) return false;
            return true;
        default: return false;
    }
}

inline std::string split_suffix(uint16_t no, uint16_t count) {
    const std::string index = std::to_string(unsigned(no) + 1);
    const std::string total = std::to_string(count);
    return "-" + std::string(5 - index.size(), '0') + index + "-of-" +
           std::string(5 - total.size(), '0') + total + ".gguf";
}

} // namespace detail

// Read a GGUF file, or the first shard of a set and the shards beside it: the metadata and the tensor table, checked, with every tensor laid out in its file.
// Nothing past the headers is read and nothing is mapped, so a command that needs the metadata alone neither reads the payload nor holds the files; map_payload maps the payload and warm reads it in.
inline GGUFModel read_gguf(const std::string& path) {
    GGUFModel m;
    std::vector<detail::Input> files;
    files.emplace_back(path, m, 0);
    const auto split = detail::split_info(m);
    // Tensors are found by name, so a name repeated in one file or across shards is refused, as is a shard that takes a set past its tensor count.
    std::unordered_set<std::string> names;
    auto check_tensors = [&](const GGUFModel& header, size_t total) {
        if (split.present && total > uint64_t(split.tensors))
            throw std::runtime_error("GGUF split tensor count mismatch");
        for (const auto& t : header.tensors)
            if (!names.insert(t.name).second)
                throw std::runtime_error("duplicate GGUF tensor: " + t.name);
    };
    if (split.present) {
        if (split.no) throw std::runtime_error("open the first GGUF shard (split.no must be zero)");
        std::string prefix;
        if (split.count > 1) {
            const std::string suffix = detail::split_suffix(0, split.count);
            if (path.size() < suffix.size() || path.compare(path.size() - suffix.size(), suffix.size(), suffix))
                throw std::runtime_error("GGUF shard filename must end in " + suffix);
            prefix = path.substr(0, path.size() - suffix.size());
        }
        check_tensors(m, m.tensors.size());
        for (uint16_t index = 1; index < split.count; ++index) {
            GGUFModel header;
            files.emplace_back(prefix + detail::split_suffix(index, split.count), header, m.tensors.size());
            const auto next = detail::split_info(header);
            if (!next.present || next.no != index || next.count != split.count || next.tensors != split.tensors)
                throw std::runtime_error("inconsistent GGUF split metadata");
            for (const auto& kv : header.kv) {
                if (kv.first == "split.no" || kv.first == "general.alignment") continue;
                const MetaValue* first_value = m.find(kv.first);
                if (!first_value || !detail::equal_value(*first_value, kv.second))
                    throw std::runtime_error("inconsistent GGUF shard metadata: " + kv.first);
            }
            check_tensors(header, files.back().end);
            for (auto& tensor : header.tensors) m.tensors.push_back(std::move(tensor));
        }
        if (m.tensors.size() != uint64_t(split.tensors))
            throw std::runtime_error("GGUF split tensor count mismatch");
        // The assembled model can be written as one file; split keys describe its inputs only.
        m.kv.erase(std::remove_if(m.kv.begin(), m.kv.end(), [](const auto& kv) {
            return kv.first == "split.no" || kv.first == "split.count" || kv.first == "split.tensors.count";
        }), m.kv.end());
    } else {
        check_tensors(m, m.tensors.size());
    }

    // Each file's data section is placed after the one before in the model's offsets, so the tensors of a set of shards are addressed as one payload; a shard of metadata alone holds nothing to lay out.
    size_t base = 0;
    m.offsets.reserve(m.tensors.size());
    for (const auto& file : files) {
        m.files.push_back(file.path);
        if (file.begin == file.end) continue;
        const size_t size = size_t(file.size - file.data_start);
        for (size_t i = file.begin; i < file.end; ++i) {
            if (m.tensors[i].offset % alignof(float)) throw std::runtime_error("GGUF tensor offset is not float aligned");
            m.offsets.push_back(size_t(checked_add(base, m.tensors[i].offset)));
        }
        m.segments.push_back({file.path, nullptr, size_t(file.data_start), base, size, file.begin});
        base = size_t(aligned_size(checked_add(base, size), alignof(float)));
    }
    return m;
}

// The tensors of `other`, a file read_gguf read, joined to `m`'s as files after its own, each in its file as before, so the two load as one payload; `other`'s metadata is not taken.
// A name both hold is refused, and nothing changes.
inline void append(GGUFModel& m, GGUFModel&& other) {
    if (m.segments.empty() || other.segments.empty()) throw std::logic_error("GGUF: only the tensors of files are joined");
    std::unordered_set<std::string> names;
    for (const auto& t : m.tensors) names.insert(t.name);
    for (const auto& t : other.tensors)
        if (!names.insert(t.name).second) throw std::runtime_error("duplicate GGUF tensor: " + t.name);
    const size_t base = size_t(aligned_size(m.payload_size(), alignof(float))), first = m.tensors.size();
    for (size_t i = 0; i < other.tensors.size(); ++i) {
        m.offsets.push_back(size_t(checked_add(base, other.offsets[i])));
        m.tensors.push_back(std::move(other.tensors[i]));
    }
    for (auto& s : other.segments) {
        s.base = size_t(checked_add(base, s.base));
        s.first += first;
        m.segments.push_back(std::move(s));
    }
    m.files.insert(m.files.end(), other.files.begin(), other.files.end());
}

// The block a tensor named as GGUF names a block's tensors ("blk.N.") belongs to, or nothing for a tensor of no block.
inline std::optional<size_t> block_of(const std::string& name) {
    const std::string prefix = "blk.";
    if (name.compare(0, prefix.size(), prefix)) return std::nullopt;
    size_t i = prefix.size(), n = 0;
    if (i == name.size() || !std::isdigit((unsigned char)name[i])) return std::nullopt;
    for (; i < name.size() && std::isdigit((unsigned char)name[i]); ++i) {
        if (n > (SIZE_MAX - 9) / 10) return std::nullopt;
        n = n * 10 + size_t(name[i] - '0');
    }
    if (i == name.size() || name[i] != '.') return std::nullopt;
    return n;
}

// The size read_gguf found the file at `path` to have, from its start to the end of its payload, which it must keep while the model is loaded.
inline uint64_t file_size(const GGUFModel& m, const std::string& path) {
    for (const auto& s : m.segments)
        if (s.path == path) return uint64_t(s.start) + s.size;
    throw std::logic_error("GGUF model has no file " + path);
}

// Refuse a file of `m` whose size is no longer the one its header was read at, since the extents read_gguf checked no longer describe it.
inline void check_size(const GGUFModel& m, const std::string& path, uint64_t size) {
    if (size != file_size(m, path)) throw std::runtime_error("GGUF file changed size since its header was read: " + path);
}

// Map every file read_gguf laid out that is not mapped yet, so tensor_data addresses its tensors in place.
// A file whose size changed since its header was read is refused, since the extents read_gguf checked no longer describe it.
inline void map_payload(GGUFModel& m) {
    for (auto& s : m.segments) {
        if (s.file) continue;
        auto file = std::make_shared<const format::MappedFile>(s.path);
        check_size(m, s.path, file->size());
        s.file = std::move(file);
    }
}

// The bytes of `tensors`, padding excluded.
inline size_t bytes_of(const GGUFModel& m, const std::vector<size_t>& tensors) {
    size_t total = 0;
    for (size_t i : tensors) total = size_t(checked_add(total, m.tensor_bytes(i)));
    return total;
}

// Warm `tensors` in order by touching bytes at page-sized intervals within steps of up to 8 MiB; an unaligned tensor can leave its final page untouched.
// `progress` gets their bytes: 0 first when there are any, then after every step, and their total last, so tensors holding no bytes report (0, 0) once, and a tensor whose file is not mapped (map_payload) is refused before any progress.
inline void warm(const GGUFModel& m, const std::vector<size_t>& tensors, const format::LoadProgress& progress = {}) {
    for (size_t i : tensors)
        if (!m.tensor_data(i) && m.tensor_bytes(i)) throw std::logic_error("GGUF tensor is not mapped: " + m.tensors[i].name);
    const size_t total = bytes_of(m, tensors), page = core::page_size();
    if (progress && total) progress(0, total);
    size_t completed = 0;
    volatile uint8_t sink = 0;
    for (size_t i : tensors) {
        const uint8_t* p = m.tensor_data(i);
        const size_t bytes = m.tensor_bytes(i);
        for (size_t offset = 0; offset < bytes;) {
            const size_t chunk = std::min(bytes - offset, size_t(8 * 1024 * 1024));
            uint8_t acc = 0;
            for (size_t b = 0; b < chunk; b += page) acc ^= p[offset + b];
            sink = sink ^ acc;
            offset += chunk;
            completed += chunk;
            if (progress && completed < total) progress(completed, total);
        }
    }
    if (progress) progress(completed, total);
}

} // namespace gguf
