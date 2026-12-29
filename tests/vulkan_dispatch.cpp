// plan_twins.hpp comes first: on Windows the implementation includes dxgi.h, whose rpcndr.h makes `hyper` a macro, which is a function there.
#include "plan_twins.hpp"
// Include the implementation to lower the device's workgroup counts and to read every dispatch as it is recorded, without a model.
#include "backends/vulkan/vulkan_backend.cpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <set>

namespace {
struct Seen {
    PFN_vkCmdDispatch real = nullptr;
    uint32_t x = 0, y = 0;   // the largest counts one command recorded
    size_t commands = 0;
} seen;

VKAPI_ATTR void VKAPI_CALL record(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    seen.x = std::max(seen.x, x);
    seen.y = std::max(seen.y, y);
    ++seen.commands;
    seen.real(cmd, x, y, z);
}

// The device's workgroup counts lowered to `x` and `y`, 0 leaving one as the device reports it, and its dispatches read, for as long as this stands.
struct Counts {
    backend::Device& d;
    uint32_t was[2];
    Counts(backend::Device& device, uint32_t x, uint32_t y) : d(device), was{d.props.limits.maxComputeWorkGroupCount[0], d.props.limits.maxComputeWorkGroupCount[1]} {
        if (x) d.props.limits.maxComputeWorkGroupCount[0] = x;
        if (y) d.props.limits.maxComputeWorkGroupCount[1] = y;
        seen = Seen{d.fn.vkCmdDispatch};
        d.fn.vkCmdDispatch = record;
    }
    ~Counts() {
        d.fn.vkCmdDispatch = seen.real;
        for (int i = 0; i < 2; ++i) d.props.limits.maxComputeWorkGroupCount[i] = was[i];
    }
};

using Floats = std::vector<float>;

// Rows of query and key heads through norm_rope_kv, 2304 workgroups by default, then attention over the rows it wrote: q and the attention's output.
// With `alone` the lowered count holds for the attention alone and its dispatches alone are read.
Floats rope_and_attention(backend::Backend& b, size_t rows = 48, size_t heads = 32, size_t kv_heads = 8, size_t dim = 32, bool alone = false) {
    const size_t half = dim / 2;
    Floats cs(rows * half), sn(rows * half);
    std::vector<uint32_t> pos(rows);
    for (size_t t = 0; t < rows; ++t) {
        pos[t] = uint32_t(t);
        for (size_t i = 0; i < half; ++i) {
            const double f = std::pow(10000.0, -2.0 * double(i) / double(dim));
            cs[t * half + i] = float(std::cos(double(t) * f));
            sn[t * half + i] = float(std::sin(double(t) * f));
        }
    }
    const auto q = plan_twins::held(b, row_classes::values(rows * heads * dim, 11)), k = plan_twins::held(b, row_classes::values(rows * kv_heads * dim, 12));
    const auto v = plan_twins::held(b, row_classes::values(rows * kv_heads * dim, 13)), norm = plan_twins::held(b, row_classes::values(dim, 14));
    const auto c = plan_twins::held(b, cs), s = plan_twins::held(b, sn), out = b.alloc(rows * heads * dim * sizeof(float));
    const auto st = b.kv_alloc(1, kv_heads, dim, 512);
    std::vector<int32_t> map(st->max_blocks());
    for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(i);
    const backend::KVView view{st.get(), map.data(), map.size(), 0, rows};
    const backend::Backend::RopeArgs rope{{c.get(), 0}, {s.get(), 0}, half, pos.data(), 1e-6f};
    uint32_t& most = static_cast<backend::VulkanBackend&>(b).device()->props.limits.maxComputeWorkGroupCount[0];
    const uint32_t lowered = most;
    if (alone) most = 65535;
    b.norm_rope_kv({q.get(), 0}, heads * dim, heads, {norm.get(), 0}, {k.get(), 0}, {v.get(), 0}, kv_heads * dim, kv_heads, {norm.get(), 0}, rope, rows, 0, &view, 1);
    if (alone) most = lowered, seen = Seen{seen.real};
    b.attention({q.get(), 0}, 0, &view, 1, {out.get(), 0}, int(heads), int(kv_heads), int(dim));
    Floats got = twin_checks::read(b, *q, rows * heads * dim);
    plan_twins::append(got, twin_checks::read(b, *out, rows * heads * dim));
    return got;
}

// An elementwise op of 2500 workgroups, whose threads read their place from gl_GlobalInvocationID.
Floats add(backend::Backend& b) {
    const size_t n = 256 * 2500 - 3;
    const auto x = plan_twins::held(b, row_classes::values(n, 21)), y = plan_twins::held(b, row_classes::values(n, 22));
    b.add({x.get(), 0}, {y.get(), 0}, n);
    return twin_checks::read(b, *x, n);
}

// An op whose workgroups stride over its elements by gl_NumWorkGroups, so it takes the counts whole and is never cut.
Floats gelu(backend::Backend& b) {
    const size_t n = 256 * 2500 - 3;
    const auto x = plan_twins::held(b, row_classes::values(n, 23)), y = b.alloc(n * sizeof(float));
    b.gelu({y.get(), 0}, {x.get(), 0}, n, backend::GeluForm{});
    return twin_checks::read(b, *y, n);
}

// A prompt's product, its output rows along x and its columns along y.
Floats product(backend::Backend& b, uint32_t type) {
    const size_t nin = 64, nout = 1536, columns = 700;
    const auto w = plan_twins::held(b, plan_twins::matrix(type, nin, nout, 31)), x = plan_twins::held(b, row_classes::values(nin * columns, 32)), y = b.alloc(nout * columns * sizeof(float));
    b.matmul({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, columns);
    return twin_checks::read(b, *y, nout * columns);
}

struct Case {
    const char* name;
    uint32_t x, y;   // the lowered counts, 0 leaving one
    bool cut;        // whether the whole's counts pass them, so the call takes more commands
    std::function<Floats(backend::Backend&)> run;
};

// Each call under lowered counts gives its own bits under the device's, and no command passes the counts.
int cuts() {
    auto owner = std::make_unique<backend::VulkanBackend>(0);
    auto& b = *owner;
    backend::Device& d = *b.device();
    const Case cases[] = {
        {"norm_rope_kv and attention", 1000, 0, true, [](backend::Backend& g) { return rope_and_attention(g); }},
        {"attention by tile", 5, 0, true, [](backend::Backend& g) { return rope_and_attention(g, 256, 8, 2, 128, true); }},
        {"an index's pooling and scores by tile", 12, 0, true, [](backend::Backend& g) { return plan_twins::select(g, 8, 32, 1024); }},
        {"add", 1000, 0, true, add},
        {"gelu", 1000, 0, false, gelu},
        {"an F32 product", 7, 4, true, [](backend::Backend& g) { return product(g, quant::GGML_TYPE_F32); }},
        {"a Q8_0 product", 7, 4, true, [](backend::Backend& g) { return product(g, quant::GGML_TYPE_Q8_0); }},
        {"index scores of 640 rows", 0, 16, true, [](backend::Backend& g) { return plan_twins::scores(g, 128, false); }},
        {"index scores of 40 rows, a workgroup row each", 0, 16, true, [](backend::Backend& g) { return plan_twins::scores(g, 128, false, false, 40); }},
    };
    int failures = 0;
    for (const Case& c : cases) {
        Floats whole, cut;
        Seen was, now;
        {
            const Counts counts(d, 0, 0);
            whole = c.run(b);
            was = seen;
        }
        try {
            const Counts counts(d, c.x, c.y);
            cut = c.run(b);
            now = seen;
        } catch (const std::exception& e) {
            std::cerr << "vulkan-dispatch: " << c.name << " under lowered counts: " << e.what() << '\n';
            ++failures;
            continue;
        }
        size_t differ = 0;
        for (size_t i = 0; i < whole.size(); ++i) differ += std::memcmp(&whole[i], &cut[i], sizeof(float)) != 0;
        const bool reaches = (c.x && was.x > c.x) || (c.y && was.y > c.y), fits = (!c.x || now.x <= c.x) && (!c.y || now.y <= c.y);
        const bool ok = !differ && fits && reaches && (now.commands > was.commands) == c.cut;
        (ok ? std::cout : std::cerr) << "vulkan-dispatch: " << c.name << (ok ? "" : " FAILED") << ", " << whole.size() << " values, " << differ << " differ, " << was.commands << " commands of up to "
                                     << was.x << " by " << was.y << " workgroups, " << now.commands << " of up to " << now.x << " by " << now.y << " under counts of " << c.x << " by " << c.y << '\n';
        failures += !ok;
    }
    std::cout << "vulkan-dispatch: this device reports counts of " << d.props.limits.maxComputeWorkGroupCount[0] << " by " << d.props.limits.maxComputeWorkGroupCount[1] << '\n';
    return failures;
}

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// The kernels that read their workgroup count along a dimension, a name ending in * for all it begins, and how the caller holds each within the device's count there.
// A caller bounds its count by maxComputeWorkGroupCount itself, never by the size of its data; a kernel whose caller cannot takes the whole's count from its push constants and is cut.
struct Whole {
    const char* kernel;
    char along;
    const char* caller;
};
const Whole kWhole[] = {
    {"softcap", 'x', "striding_groups in softcap"},
    {"clamped_relu_sq", 'x', "striding_groups in clamped_relu_sq"},
    {"gelu", 'x', "striding_groups in gelu"},
    {"add_bias", 'x', "striding_groups in add_bias"},
    {"column_softplus", 'x', "striding_groups in column_softplus"},
    {"mix_rows", 'x', "striding_groups in mix_rows"},
    {"indexer_scores", 'x', "indexer_scores, whose workgroups stride over the positions"},
    {"indexer_scores_first", 'x', "indexer_scores, whose workgroups stride over the positions"},
    {"sparse_attention*", 'x', "sparse_attention, which folds its pairs into rows of workgroups"},
    {"group_rms_norm", 'y', "group_rms_norm, whose slices stride over a group's chunks"},
};

bool names(const Whole& w, const std::string& kernel) {
    const std::string n = w.kernel;
    return n.back() == '*' ? kernel.compare(0, n.size() - 1, n, 0, n.size() - 1) == 0 : kernel == n;
}

// A module's instructions as word runs, the header left out.
std::vector<std::vector<uint32_t>> instructions(const uint32_t* words, size_t count) {
    std::vector<std::vector<uint32_t>> out;
    for (size_t at = 5; at < count; at += words[at] >> 16) {
        require((words[at] >> 16) && (words[at] >> 16) <= count - at, "a malformed module");
        out.emplace_back(words + at, words + at + (words[at] >> 16));
    }
    return out;
}

// each_part, by which a caller cuts a width whose kernel takes its first workgroup as a push constant: from `first` on every workgroup once and in order, at most `most` a part.
int parts() {
    int failures = 0;
    for (const size_t first : {size_t(0), size_t(3)})
        for (const size_t n : {size_t(0), size_t(1), size_t(6), size_t(7), size_t(8), size_t(14), size_t(15), size_t(20)}) {
            size_t next = first, calls = 0;
            bool ok = true;
            backend::each_part(first, first + n, 7, [&](size_t at, uint32_t gx) { ok &= at == next && gx && gx <= 7, next += gx, ++calls; });
            if (ok && next == first + n && calls == (n + 6) / 7) continue;
            std::cerr << "vulkan-dispatch: " << n << " workgroups from " << first << " in parts of 7 end at " << next << " after " << calls << " parts\n";
            ++failures;
        }
    return failures;
}

// Every kernel's module with a first workgroup of (5, 0), (0, 7) and (5, 7) differs from its own by constants and by one sum after each load of a workgroup or invocation id, of the base along the component loaded.
// `dir` keeps each module as a file for spirv-val.
int modules(const char* dir) {
    std::set<std::string> no_x, no_y, all;
    size_t held = 0, sums = 0, idle = 0;
    int failures = 0;
    const std::array<uint32_t, 2> bases[] = {{5, 0}, {0, 7}, {5, 7}};
    for (int id = 0; id < backend::K_COUNT; ++id)
        for (const char* alt : {"", "-lanes", "-run-tests"}) {
            const backend::TileModule* const other = !std::strcmp(alt, "-lanes") ? backend::lanes_module(backend::KernelId(id)) : *alt ? backend::run_tests_module(backend::KernelId(id)) : nullptr;
            if (*alt && !other) continue;
            const std::string name = std::string(backend::kKernelNames[id]) + alt;
            all.insert(name);
            std::vector<uint32_t> storage;
            const auto info = backend::kernel_module(backend::KernelId(id), false, ~0u, storage, false, other);
            const auto own = instructions(info.pCode, info.codeSize / sizeof(uint32_t));
            for (const std::array<uint32_t, 2>& base : bases) try {
                std::vector<uint32_t> words;
                try {
                    words = backend::based_module(info.pCode, info.codeSize / sizeof(uint32_t), base);
                } catch (const std::logic_error&) {
                    if (!base[1]) no_x.insert(name);
                    if (!base[0]) no_y.insert(name);
                    require(no_x.count(name) || no_y.count(name), "refused along both dimensions but along neither alone");
                    continue;
                }
                if (dir) {
                    std::filesystem::create_directories(dir);
                    std::ofstream out(std::filesystem::path(dir) / (name + "-" + std::to_string(base[0]) + "-" + std::to_string(base[1]) + ".spv"), std::ios::binary);
                    out.write(reinterpret_cast<const char*>(words.data()), std::streamsize(words.size() * sizeof(uint32_t)));
                    require(bool(out.flush()), "cannot write a module");
                }
                std::map<uint32_t, uint32_t> kind, constant;     // an id variable or its chain to its builtin, a constant to its value
                std::map<uint32_t, int> component;               // a chain to the component it reads
                std::map<uint32_t, std::vector<uint32_t>> vector;
                std::array<uint32_t, 2> local{};
                const auto now = instructions(words.data(), words.size());
                size_t o = 0, found = 0;
                std::set<uint32_t> results;
                for (size_t i = 0; i < now.size(); ++i) {
                    const auto& w = now[i];
                    const uint32_t op = w[0] & 0xffffu;
                    if (op == 16 && w[2] == 17) local = {w[3], w[4]};
                    if (op == 71 && w.size() == 4 && w[2] == 11 && (w[3] == 26 || w[3] == 28)) kind[w[1]] = w[3];
                    if (op == 43) constant[w[2]] = w[3];
                    if (op == 44) vector[w[2]] = {w.begin() + 3, w.end()};
                    if ((op == 65 || op == 66) && kind.count(w[3])) kind[w[2]] = kind[w[3]], component[w[2]] = int(constant.at(w[4]));
                    const bool loads = op == 61 && kind.count(w[3]) && !(component.count(w[3]) && component[w[3]] == 2);
                    if (!loads) {
                        if (o < own.size() && own[o] == w) ++o;
                        else require(op == 43 || op == 44, "an instruction of its own is changed");
                        continue;
                    }
                    require(i + 1 < now.size() && (now[i + 1][0] & 0xffffu) == 128 && now[i + 1][3] == w[2] && now[i + 1][1] == w[1], "a load of an id without its sum");
                    const auto& sum = now[++i];
                    std::vector<uint32_t> was = w;
                    was[2] = sum[2];
                    require(o < own.size() && own[o] == was, "a load of an id is not the module's own");
                    require(results.insert(w[2]).second && w[2] >= info.pCode[3] && w[2] < words[3], "a loaded id is not a new one within the bound");
                    ++o;
                    ++found;
                    const uint32_t each[2] = {kind[w[3]] == 28 ? base[0] * local[0] : base[0], kind[w[3]] == 28 ? base[1] * local[1] : base[1]};
                    if (component.count(w[3])) require(constant.at(sum[4]) == each[component[w[3]]], "a component's sum is not its base");
                    else {
                        const auto& v = vector.at(sum[4]);
                        require(v.size() == 3 && constant.at(v[0]) == each[0] && constant.at(v[1]) == each[1] && constant.at(v[2]) == 0, "a vector's sum is not the base");
                    }
                }
                require(o == own.size(), "an instruction of its own is missing");
                ++held;
                sums += found;
                idle += !found;
            } catch (const std::exception& e) {
                std::cerr << "vulkan-dispatch: " << name << " from " << base[0] << ", " << base[1] << ": " << e.what() << '\n';
                ++failures;
            }
        }
    // A kernel that comes to read its count needs a caller that keeps it whole, or its dispatch would be refused in the middle of a pass.
    for (const std::string& n : all)
        for (const char along : {'x', 'y'}) {
            const bool refused = (along == 'x' ? no_x : no_y).count(n) != 0;
            const bool listed = std::any_of(std::begin(kWhole), std::end(kWhole), [&](const Whole& w) { return w.along == along && names(w, n); });
            if (refused == listed) continue;
            std::cerr << "vulkan-dispatch: " << n << (refused ? " reads its workgroup count along " : " is listed but does not read its workgroup count along ") << along << (refused ? " and is not listed with the caller that keeps it whole\n" : "\n");
            ++failures;
        }
    for (const Whole& w : kWhole) {
        const auto builds = std::count_if(all.begin(), all.end(), [&](const std::string& n) { return names(w, n); });
        std::cout << "vulkan-dispatch: never cut along " << w.along << ": " << w.kernel << ", " << builds << " builds, kept whole by " << w.caller << '\n';
        if (!builds) ++failures;
    }
    if (!held) ++failures;
    std::cout << "vulkan-dispatch: " << held << " modules from a later workgroup, " << sums << " sums of an id, " << idle << " modules without one, " << failures << " failures\n";
    return failures;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--modules") return parts() + modules(argc > 2 ? argv[2] : nullptr) ? 1 : 0;
        return cuts() ? 1 : 0;
    } catch (const backend::VulkanUnavailable& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << "vulkan-dispatch: " << e.what() << '\n';
        return 1;
    }
}
