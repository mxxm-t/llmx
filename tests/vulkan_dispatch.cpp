// Include the implementation to lower the device's workgroup counts and to read every dispatch as it is recorded, without a model.
#include "backends/vulkan/vulkan_backend.cpp"
#include "plan_twins.hpp"
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>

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

// 48 rows of 32 query and 8 key heads through norm_rope_kv, 2304 workgroups, then attention over the rows it wrote: q and the attention's output.
Floats rope_and_attention(backend::Backend& b) {
    const size_t rows = 48, heads = 32, kv_heads = 8, dim = 32, half = dim / 2;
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
    b.norm_rope_kv({q.get(), 0}, heads * dim, heads, {norm.get(), 0}, {k.get(), 0}, {v.get(), 0}, kv_heads * dim, kv_heads, {norm.get(), 0}, rope, rows, 0, &view, 1);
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
        {"norm_rope_kv and attention", 1000, 0, true, rope_and_attention},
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
}  // namespace

int main() {
    try {
        return cuts() ? 1 : 0;
    } catch (const backend::VulkanUnavailable& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << "vulkan-dispatch: " << e.what() << '\n';
        return 1;
    }
}
