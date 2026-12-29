#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "core/json.hpp"

namespace hub {

struct File {
    std::string name;
    uint64_t size = 0;
    std::string digest;
    bool lfs = false;
};

struct Manifest {
    std::string revision;
    std::vector<File> files;
};

inline std::string lower(std::string text) {
    for (char& c : text) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}

// A file name or a quant in lowercase with every '_' as '-', so that both spellings of a quant compare equal.
inline std::string one_spelling(std::string text) {
    text = lower(std::move(text));
    std::replace(text.begin(), text.end(), '_', '-');
    return text;
}

inline bool hex_digest(const std::string& s, size_t length) {
    if (s.size() != length) return false;
    for (char c : s) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

inline void validate_path(const std::string& path) {
    if (path.empty() || path.size() > 4096) throw std::runtime_error("pull: invalid repository file path");
    size_t start = 0;
    while (start < path.size()) {
        const size_t end = path.find('/', start);
        const std::string part = path.substr(start, end == std::string::npos ? end : end - start);
        if (part.empty() || part == "." || part == ".." || part.back() == '.' || part.back() == ' ')
            throw std::runtime_error("pull: unsafe repository file path");
        for (unsigned char c : part)
            if (c < 32 || c == 127 || std::string("\\:*?\"<>|").find(char(c)) != std::string::npos)
                throw std::runtime_error("pull: repository path is not portable");
        const std::string stem = lower(part.substr(0, part.find('.')));
        if (stem == "con" || stem == "prn" || stem == "aux" || stem == "nul" ||
            (stem.size() == 4 && (stem.substr(0, 3) == "com" || stem.substr(0, 3) == "lpt") &&
             stem[3] >= '0' && stem[3] <= '9'))
            throw std::runtime_error("pull: reserved repository file name");
        if (end == std::string::npos) return;
        start = end + 1;
    }
    throw std::runtime_error("pull: repository path ends in slash");
}

inline void validate_repo(const std::string& repo) {
    const size_t slash = repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 == repo.size() ||
        repo.find('/', slash + 1) != std::string::npos || repo.size() > 193)
        throw std::runtime_error("pull: expected owner/repository:quant");
    validate_path(repo);
    for (char c : repo)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '/' || c == '-' || c == '_' || c == '.'))
            throw std::runtime_error("pull: invalid repository ID");
    if (repo.find("..") != std::string::npos || repo.find("--") != std::string::npos)
        throw std::runtime_error("pull: invalid repository ID");
}

inline std::string url_encode(const std::string& text, bool keep_slashes = false) {
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : text) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~' ||
            (keep_slashes && c == '/')) out += char(c);
        else { out += '%'; out += digits[c >> 4]; out += digits[c & 15]; }
    }
    return out;
}

// Keys are string literals, so no temporary string reaches a caller that keeps the returned reference.
inline const jmini::Value* optional_member(const jmini::Value& value, const char* key) {
    if (!value.isObject()) throw std::runtime_error("pull: metadata object required");
    const jmini::Value* result = nullptr;
    for (const auto& item : value.obj) if (item.first == key) {
        if (result) throw std::runtime_error(std::string("pull: duplicate metadata field: ") + key);
        result = &item.second;
    }
    return result;
}

inline const jmini::Value& member(const jmini::Value& value, const char* key) {
    const auto* result = optional_member(value, key);
    if (!result) throw std::runtime_error(std::string("pull: missing metadata field: ") + key);
    return *result;
}

inline std::string string_member(const jmini::Value& value, const char* key) {
    const auto& result = member(value, key);
    if (!result.isString()) throw std::runtime_error(std::string("pull: metadata string required: ") + key);
    return result.str;
}

inline uint64_t size_member(const jmini::Value& value) {
    const auto& size = member(value, "size");
    if (!size.isNumber() || !std::isfinite(size.num) || size.num < 0 ||
        size.num > 9007199254740991.0 || std::floor(size.num) != size.num)
        throw std::runtime_error("pull: invalid file size");
    return uint64_t(size.num);
}

struct ShardName {
    std::string base;
    unsigned index = 0, count = 0;
};

inline ShardName shard_name(const std::string& name, bool validate = true) {
    ShardName out{name, 0, 0};
    if (name.size() < 21 || lower(name.substr(name.size() - 5)) != ".gguf") return out;
    const size_t p = name.size() - 20;
    if (name[p] != '-' || name.compare(p + 6, 4, "-of-") != 0) return out;
    for (size_t i : {p + 1, p + 10})
        for (size_t j = i; j < i + 5; ++j)
            if (name[j] < '0' || name[j] > '9') return out;
    out.index = unsigned(std::stoul(name.substr(p + 1, 5)));
    out.count = unsigned(std::stoul(name.substr(p + 10, 5)));
    out.base = name.substr(0, p) + name.substr(name.size() - 5);
    if (!validate) return out;
    if (!out.index || !out.count || out.index > out.count || out.count > 65535)
        throw std::runtime_error("pull: invalid shard filename");
    if (name.substr(name.size() - 5) != ".gguf")
        throw std::runtime_error("pull: sharded GGUF requires canonical .gguf filenames");
    return out;
}

inline void validate_quant(const std::string& quant) {
    if (quant.empty() || quant.size() > 32) throw std::runtime_error("pull: quant is required");
    for (char c : quant)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-')) throw std::runtime_error("pull: invalid quant");
}

// The commit the metadata resolved to and its sibling list.
inline const jmini::Value& siblings_of(const jmini::Value& root, Manifest& result) {
    result.revision = string_member(root, "sha");
    if (!hex_digest(result.revision, 40)) throw std::runtime_error("pull: invalid resolved commit SHA");
    const auto& siblings = member(root, "siblings");
    if (!siblings.isArray()) throw std::runtime_error("pull: siblings array required");
    return siblings;
}

// A sibling's file `name`: its size and the digest a download is verified by, the LFS SHA-256 or else the Git blob SHA-1.
inline File sibling_file(const jmini::Value& sibling, const std::string& name) {
    File file{name, size_member(sibling), {}, false};
    if (!file.size) throw std::runtime_error("pull: empty file " + name);
    const auto* lfs_value = optional_member(sibling, "lfs");
    if (lfs_value && lfs_value->t != jmini::Value::T::Null) {
        const auto& lfs = *lfs_value;
        file.digest = string_member(lfs, "sha256");
        file.lfs = true;
        if (size_member(lfs) != file.size || !hex_digest(file.digest, 64))
            throw std::runtime_error("pull: invalid LFS size or SHA256");
    } else {
        file.digest = string_member(sibling, "blobId");
        if (!hex_digest(file.digest, 40)) throw std::runtime_error("pull: invalid Git blob SHA1");
    }
    return file;
}

// What a GGUF file holds by its name, in the order in which `select` takes a quant's one match.
enum class FileKind { model, vision, drafter };

// The kind a lowercase GGUF name before its quant suffix gives, by its words between '-', '_', '.' and '/': a drafter by mtp, draft or drafter, or a word that starts with dflash, dfly, dspark or dspine, and else a vision encoder by mmproj.
inline FileKind file_kind(const std::string& prefix) {
    FileKind kind = FileKind::model;
    for (size_t start = 0; start <= prefix.size();) {
        const size_t end = std::min(prefix.find_first_of("-_./", start), prefix.size());
        const std::string word = prefix.substr(start, end - start);
        if (word == "mtp" || word == "draft" || word == "drafter") return FileKind::drafter;
        for (const char* drafter : {"dflash", "dfly", "dspark", "dspine"})
            if (word.rfind(drafter, 0) == 0) return FileKind::drafter;
        if (word == "mmproj") kind = FileKind::vision;
        start = end + 1;
    }
    return kind;
}

inline Manifest select(const std::string& metadata, const std::string& quant,
                       const std::string& filename = {}) {
    validate_quant(quant);
    if (!filename.empty()) validate_path(filename);
    const auto root = jmini::parse(metadata);
    Manifest result;
    const auto& siblings = siblings_of(root, result);
    std::map<std::string, std::vector<File>> groups;
    // Each group's rank: a name that spells the quant as asked before one with '-' for '_' or the reverse, then its kind.
    std::map<std::string, std::pair<bool, FileKind>> ranks;
    std::set<std::string> paths;
    const std::string spelled = lower(quant) + ".gguf", suffix = one_spelling(spelled);
    for (const auto& sibling : siblings.arr) {
        const std::string name = string_member(sibling, "rfilename");
        if (name.size() < 5 || lower(name.substr(name.size() - 5)) != ".gguf") continue;
        const ShardName shard = shard_name(name, false);
        const std::string base = lower(shard.base);
        if (base.size() < suffix.size()) continue;
        const size_t prefix = base.size() - suffix.size();
        if (one_spelling(base.substr(prefix)) != suffix) continue;
        if (prefix && base[prefix - 1] != '-' && base[prefix - 1] != '.' && base[prefix - 1] != '/' && base[prefix - 1] != '_') continue;
        shard_name(name);
        validate_path(name);
        if (!paths.insert(lower(name)).second) throw std::runtime_error("pull: duplicate or case-colliding GGUF paths");
        const std::string key = shard.base + '\0' + std::to_string(shard.count);
        groups[key].push_back(sibling_file(sibling, name));
        ranks[key] = {base.compare(prefix, spelled.size(), spelled) != 0, file_kind(base.substr(0, prefix))};
    }
    if (groups.empty()) throw std::runtime_error("pull: no GGUF file matches quant " + quant);
    auto chosen = groups.begin();
    if (!filename.empty()) {
        chosen = groups.end();
        for (auto it = groups.begin(); it != groups.end(); ++it)
            for (const auto& file : it->second) if (file.name == filename) chosen = it;
        if (chosen == groups.end()) throw std::runtime_error("pull: --file does not match the requested quant");
    } else {
        // The first rank that has a match must have just one: a model, or without one a vision encoder, or without either a drafter.
        size_t matches = 0;
        for (auto it = groups.begin(); it != groups.end(); ++it) {
            const auto rank = ranks[it->first], best = ranks[chosen->first];
            if (it == groups.begin() || rank < best) { chosen = it; matches = 1; }
            else if (rank == best) ++matches;
        }
        if (matches != 1) {
            std::string message = "pull: ambiguous quant; select a file with --file:";
            for (const auto& group : groups) message += "\n  " + group.second.front().name;
            throw std::runtime_error(message);
        }
    }
    result.files = std::move(chosen->second);
    std::sort(result.files.begin(), result.files.end(), [](const File& a, const File& b) { return a.name < b.name; });
    const auto first = shard_name(result.files.front().name);
    if (first.count) {
        if (result.files.size() != first.count) throw std::runtime_error("pull: incomplete GGUF shard set");
        for (size_t i = 0; i < result.files.size(); ++i) {
            const auto shard = shard_name(result.files[i].name);
            if (shard.index != i + 1 || shard.count != first.count)
                throw std::runtime_error("pull: inconsistent GGUF shard set");
        }
    } else if (result.files.size() != 1) throw std::runtime_error("pull: mixed sharded and single GGUF files");
    return result;
}

// The shard number and count of a root `model-NNNNN-of-NNNNN.safetensors`, or {0, 0} for any other name.
inline std::pair<unsigned, unsigned> safetensors_shard(const std::string& name) {
    static const std::string head = "model-", middle = "-of-", tail = ".safetensors";
    if (name.size() != head.size() + 5 + middle.size() + 5 + tail.size() || name.compare(0, head.size(), head) ||
        name.compare(head.size() + 5, middle.size(), middle) || name.compare(name.size() - tail.size(), tail.size(), tail)) return {0, 0};
    for (size_t at : {head.size(), head.size() + 5 + middle.size()})
        for (size_t j = at; j < at + 5; ++j)
            if (name[j] < '0' || name[j] > '9') return {0, 0};
    return {unsigned(std::stoul(name.substr(head.size(), 5))), unsigned(std::stoul(name.substr(head.size() + 5 + middle.size(), 5)))};
}

// The root files of a safetensors model directory, chosen from the sibling list alone, as docs/src/hub.md lists them.
// Whether the index names exactly each shard's tensors is the loader's check (safetensors::read_directory).
inline Manifest select_directory(const std::string& metadata) {
    const auto root = jmini::parse(metadata);
    Manifest result;
    std::map<std::string, const jmini::Value*> files;
    std::set<std::string> paths;
    bool bin = false;
    for (const auto& sibling : siblings_of(root, result).arr) {
        const std::string name = string_member(sibling, "rfilename");
        if (name.find('/') != std::string::npos) continue;
        if (!paths.insert(lower(name)).second || !files.emplace(name, &sibling).second)
            throw std::runtime_error("pull: duplicate or case-colliding repository file " + name);
        bin = bin || (name.size() > 4 && lower(name.substr(name.size() - 4)) == ".bin");
    }
    auto take = [&](const std::string& name) {
        validate_path(name);
        result.files.push_back(sibling_file(*files.at(name), name));
    };
    if (!files.count("config.json")) throw std::runtime_error("pull: the repository has no config.json, so it is not a model directory; give a GGUF quant as owner/repo:quant");
    std::vector<std::string> weights;
    for (const auto& [name, sibling] : files)
        if (name.size() > 12 && lower(name.substr(name.size() - 12)) == ".safetensors") weights.push_back(name);
    if (weights.empty())
        throw std::runtime_error(bin ? "pull: the repository holds its weights in .bin files only, which llmx does not read; it reads .safetensors"
                                     : "pull: the repository has no .safetensors weights");
    for (const char* name : {"config.json", "tokenizer.json", "tokenizer_config.json"}) {
        if (!files.count(name)) throw std::runtime_error(std::string("pull: the repository has no ") + name);
        take(name);
    }
    if (files.count("chat_template.jinja")) take("chat_template.jinja");
    if (files.count("model.safetensors.index.json")) {
        take("model.safetensors.index.json");
        const unsigned count = safetensors_shard(weights.front()).second;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto [index, of] = safetensors_shard(weights[i]);
            if (!index || of != count) throw std::runtime_error("pull: " + weights[i] + " is not a shard model-NNNNN-of-NNNNN.safetensors beside the index");
            if (index != i + 1) throw std::runtime_error("pull: incomplete safetensors shard set");
            take(weights[i]);
        }
        if (weights.size() != count) throw std::runtime_error("pull: incomplete safetensors shard set");
    } else {
        for (const std::string& name : weights)
            if (name != "model.safetensors") throw std::runtime_error("pull: " + name + " has no model.safetensors.index.json to name its tensors");
        take("model.safetensors");
    }
    return result;
}

} // namespace hub
