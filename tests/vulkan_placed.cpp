// Kernels over buffers off the device's storage offset alignment (docs/TESTS.md): what a launch binds, over the recording driver, and what a shifted module computes, on a software device.
#include "backends/vulkan/vulkan_backend.cpp"
#include <functional>
#include <iostream>

namespace backend {
namespace {
struct VulkanLifetimeTest {
    static std::shared_ptr<Device> device(VulkanBackend& b) { return b.dev_; }
    // Whether the receiver's kernel, in its own module, takes `buffer` from byte `offset` for every binding.
    static bool own_takes(VulkanBackend& b, Buffer& buffer, size_t offset) {
        const Kernel& k = b.kernel(K_FLAG_RECV);
        const std::vector<VkDescriptorBufferInfo> buffers(k.buffers, VkDescriptorBufferInfo{as_vulkan(buffer).handle(), offset, VK_WHOLE_SIZE});
        const std::vector<uint32_t> push(k.push / 4);
        try {
            b.bind_kernel(b.open(), K_FLAG_RECV, k, buffers.data(), push.data(), k.push);
        } catch (const std::logic_error&) {
            return false;
        }
        return true;
    }
    // The kernel of a pipeline and whether it is a shifted one.
    static std::pair<int, const Kernel*> kernel(const VulkanBackend& b, VkPipeline p) {
        for (int id = 0; id < K_COUNT; ++id)
            for (const Kernel& k : b.kernels_[id]) if (k.pipeline == p) return {id, &k};
        for (const auto& k : b.beside_) if (k.second.pipeline == p) return {int(k.first[0]), &k.second};
        return {-1, nullptr};
    }
    static bool in_arena(const VulkanBackend& b, VkBuffer h) {
        for (const auto& a : b.arena_) if (a.buffer && a.buffer->handle() == h) return true;
        return false;
    }
};
} // namespace
} // namespace backend

namespace {

using backend::KernelId;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// Offsets in floats whose remainders at 16, 64 and 256 bytes all differ from zero, another for each buffer.
size_t off(size_t i) { return 64 + (i * 26 + 21) % 64 / 4 * 4 + 1 + i % 3; }

// What each launch bound: its kernel and, for each buffer, the first byte its data has and the byte its range ends at, 0 for the buffer's own end.
struct Launches {
    std::vector<std::string> lines;
    size_t shifted = 0;
};
backend::VulkanBackend* watched = nullptr;
Launches* seen = nullptr;
VkPipeline pipeline = VK_NULL_HANDLE;
std::vector<std::vector<VkDescriptorBufferInfo>> bound;
std::vector<uint32_t> pushed;

VKAPI_ATTR void VKAPI_CALL watch_pipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline p) { pipeline = p; }
VKAPI_ATTR void VKAPI_CALL watch_buffers(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t n, const VkWriteDescriptorSet* w) {
    bound.clear();
    pushed.clear();
    for (uint32_t i = 0; i < n; ++i) bound.emplace_back(w[i].pBufferInfo, w[i].pBufferInfo + w[i].descriptorCount);
}
VKAPI_ATTR void VKAPI_CALL watch_push(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t at, uint32_t bytes, const void* data) {
    if (at) pushed.assign((const uint32_t*)data, (const uint32_t*)data + bytes / 4);
}
VKAPI_ATTR void VKAPI_CALL watch_dispatch(VkCommandBuffer, uint32_t x, uint32_t y, uint32_t z) {
    const auto [id, k] = backend::VulkanLifetimeTest::kernel(*watched, pipeline);
    if (!k) throw std::runtime_error("a launch of an unknown pipeline");
    const VkDeviceSize step = backend::VulkanLifetimeTest::device(*watched)->props.limits.minStorageBufferOffsetAlignment;
    std::string line = std::string(backend::kKernelNames[id]) + " " + std::to_string(x) + "x" + std::to_string(y) + "x" + std::to_string(z);
    const auto& p = k->placed;
    seen->shifted += p.words != 0;
    require(pushed.size() == p.words, line + ": pushes other words than its module reads");
    // A build without shifts reads what the kernel's own module declares; the shifted one says which bindings that is.
    const auto& source = backend::kKernels[id];
    const uint32_t declared = backend::place_module(source.words, source.bytes / 4, backend::spirv_push_bytes(source.words, source.bytes / 4)).bindings.declared;
    for (size_t i = 0; i < bound.size(); ++i)
        for (size_t j = 0; j < bound[i].size(); ++j) {
            const VkDescriptorBufferInfo& b = bound[i][j];
            require(b.offset % step == 0, line + ": binding " + std::to_string(i) + " off the alignment");
            if (!(declared >> i & 1)) continue;
            const uint32_t slot = p.slot[i] + uint32_t(j);
            const VkDeviceSize first = b.offset + (p.shifted >> i & 1 ? (pushed[slot / backend::kPlacedPerWord] >> backend::kPlacedBits * (slot % backend::kPlacedPerWord) & 63) * 4 : 0);
            line += backend::VulkanLifetimeTest::in_arena(*watched, b.buffer) ? std::string(" args") : " " + std::to_string(first) + "-" + (b.range == VK_WHOLE_SIZE ? "end" : std::to_string(b.offset + b.range));
        }
    seen->lines.push_back(line);
}

// The launches of row products of three outputs and of routed ones, every operand of the caller's at a float of its own, on a device of that alignment.
Launches launches(size_t alignment) {
    const backend::BackendPtr owner = backend::make_vulkan_backend(0, false, alignment);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*owner);
    Launches out;
    watched = &b, seen = &out;
    auto& fn = backend::VulkanLifetimeTest::device(b)->fn;
    fn.vkCmdBindPipeline = watch_pipeline;
    fn.vkCmdPushDescriptorSetKHR = watch_buffers;
    fn.vkCmdPushConstants = watch_push;
    fn.vkCmdDispatch = watch_dispatch;
    const size_t nin = 512, nout = 128, experts = 128, k = 2, rows = 1;
    const auto x = owner->alloc((off(0) + nin) * 4), ids = owner->alloc((off(1) + k) * 4), weights = owner->alloc((off(2) + k) * 4), scales = owner->alloc((off(3) + experts * 64) * 4);
    std::vector<backend::BufferPtr> kept;
    const auto matrix = [&](uint32_t type, size_t n) {
        kept.push_back(owner->alloc(quant::row_bytes(type, nin, n)));
        backend::WeightView w{type, {kept.back().get(), 0}};
        if (type == quant::GGML_TYPE_NVFP4) w.scales = {scales.get(), off(3)}, w.scale_count = n / nout;
        return w;
    };
    const auto place = [&](size_t i, size_t n) {
        kept.push_back(owner->alloc((off(i) + n) * 4));
        return backend::Slice{kept.back().get(), off(i)};
    };
    for (const uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_F16, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_NVFP4}) {
        if (!b.supports_type(type)) continue;
        const auto dense = [&](size_t i) { return backend::Projection{matrix(type, nout), place(4 + i, nout), nout}; };
        const auto routed = [&](size_t i) { return backend::Projection{matrix(type, nout * experts), place(7 + i, k * nout), nout}; };
        owner->matmul_group({dense(0), dense(1), dense(2)}, {x.get(), off(0)}, nin, rows, {}, backend::Dtype::f16);
        owner->matmul_experts({routed(0), routed(1)}, {x.get(), off(0)}, nin, rows, {{ids.get(), off(1)}, {weights.get(), off(2)}, k, experts}, {}, backend::Dtype::f16);
    }
    owner->sync();
    watched = nullptr, seen = nullptr;
    return out;
}

// Every alignment binds the data a device of 4 bytes binds, and that device alone runs no shifted module.
int binding_checks() {
    const Launches own = launches(1);
    require(!own.lines.empty() && !own.shifted, "a device that binds at any float ran a shifted module");
    for (const size_t alignment : {size_t(16), size_t(64), size_t(256)}) {
        const Launches got = launches(alignment);
        const std::string at = " at " + std::to_string(alignment) + " bytes";
        require(got.shifted, "no launch was shifted" + at);
        require(got.lines.size() == own.lines.size(), "other launches" + at);
        for (size_t i = 0; i < own.lines.size(); ++i) require(got.lines[i] == own.lines[i], "a launch reads other data" + at + "\n  has   " + got.lines[i] + "\n  wants " + own.lines[i]);
        std::cout << "vulkan-placed: " << got.lines.size() << " launches, " << got.shifted << " shifted, bind the same data" << at << "\n";
        const backend::BackendPtr owner = backend::make_vulkan_backend(0, false, alignment);
        auto& b = dynamic_cast<backend::VulkanBackend&>(*owner);
        const auto buffer = owner->alloc(2 * alignment);
        require(backend::VulkanLifetimeTest::own_takes(b, *buffer, alignment), "a kernel's own module refuses a buffer on the alignment" + at);
        require(!backend::VulkanLifetimeTest::own_takes(b, *buffer, 4), "a kernel's own module takes a buffer off the alignment" + at);
        std::cout << "vulkan-placed: a kernel's own module refuses a buffer off the alignment" << at << "\n";
    }
    return 0;
}

// One launch: the buffers' contents, each binding's buffers by index, and the floats a bound range has, 0 for the rest of the buffer.
struct Launch {
    std::string name;
    KernelId kernel;
    std::vector<uint32_t> push;
    std::vector<std::pair<uint32_t, uint32_t>> constants;
    uint32_t x = 1, y = 1;
    std::vector<std::vector<uint32_t>> buffers = {};
    struct View { size_t buffer; size_t floats = 0; };
    std::vector<View> views = {};
};

// A software Vulkan device, or none: the kernels' arithmetic is the driver's own, and every module of one launch runs on the same one.
class Software {
public:
    Software() {
#define LOAD(name) fn_.name = (PFN_##name)loader_.gipa(VK_NULL_HANDLE, #name);
        LLMX_VK_GLOBAL_FUNCTIONS(LOAD)
#undef LOAD
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ii.pApplicationInfo = &app;
        if (!fn_.vkCreateInstance || fn_.vkCreateInstance(&ii, nullptr, &instance_) != VK_SUCCESS) throw backend::VulkanUnavailable("the loader has no driver");
#define LOAD(name) fn_.name = (PFN_##name)loader_.gipa(instance_, #name);
        LLMX_VK_INSTANCE_FUNCTIONS(LOAD)
#undef LOAD
        uint32_t n = 0;
        fn_.vkEnumeratePhysicalDevices(instance_, &n, nullptr);
        std::vector<VkPhysicalDevice> all(n);
        fn_.vkEnumeratePhysicalDevices(instance_, &n, all.data());
        for (VkPhysicalDevice d : all) {
            fn_.vkGetPhysicalDeviceProperties(d, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) { physical_ = d; break; }
        }
        if (!physical_) throw backend::VulkanUnavailable("no software device among " + std::to_string(n));
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        fn_.vkGetPhysicalDeviceProperties2(physical_, &p2);
        lanes = sg.subgroupSize;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = &f12;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        fn_.vkGetPhysicalDeviceFeatures2(physical_, &f2);
        narrow = f2.features.shaderInt16 && f11.storageBuffer16BitAccess;
        const float priority = 1;
        VkDeviceQueueCreateInfo q{};
        q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.pNext = &f2;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &q;
        backend::check(fn_.vkCreateDevice(physical_, &di, nullptr, &device_), "vkCreateDevice");
#define LOAD(name) fn_.name = (PFN_##name)fn_.vkGetDeviceProcAddr(device_, #name);
        LLMX_VK_DEVICE_FUNCTIONS(LOAD)
#undef LOAD
#define LOAD(name) name = (PFN_##name)fn_.vkGetDeviceProcAddr(device_, #name);
        LOAD(vkCreateDescriptorPool) LOAD(vkDestroyDescriptorPool) LOAD(vkAllocateDescriptorSets) LOAD(vkUpdateDescriptorSets) LOAD(vkCmdBindDescriptorSets) LOAD(vkDeviceWaitIdle)
#undef LOAD
        fn_.vkGetDeviceQueue(device_, 0, 0, &queue_);
        fn_.vkGetPhysicalDeviceMemoryProperties(physical_, &memory_);
    }
    ~Software() {
        if (device_) fn_.vkDestroyDevice(device_, nullptr);
        if (instance_) fn_.vkDestroyInstance(instance_, nullptr);
    }

    // The launch's buffers after it, their data bound at `at(i)` floats and rounded down to `step` bytes, or the kernel's own module on data at 64 floats where `step` is 0.
    // `cut` runs each workgroup as a piece of its own, whose module begins at that workgroup (based_module), as a dispatch past the device's counts is cut.
    std::vector<std::vector<uint32_t>> run(const Launch& l, VkDeviceSize step, bool cut = false) {
        const auto& source = backend::kKernels[l.kernel];
        const size_t count = source.bytes / 4;
        const uint32_t push_bytes = backend::spirv_push_bytes(source.words, count);
        require(push_bytes == l.push.size() * 4, l.name + ": push constants of another size");
        // A piece's module and, off the alignment, the shifted module of that one, as VulkanBackend::kernel makes them.
        const auto module = [&](std::array<uint32_t, 2> base, backend::PlacedModule& moved) {
            std::vector<uint32_t> words(source.words, source.words + count);
            if (base[0] || base[1]) words = backend::based_module(source.words, count, base);
            if (step) moved = backend::place_module(words.data(), words.size(), push_bytes), words = moved.words;
            return words;
        };
        backend::PlacedModule moved;
        const std::vector<uint32_t> words = module({}, moved);
        std::vector<Memory> memory;
        const auto at = [&](size_t i) { return step ? off(i) : size_t(64); };
        for (size_t i = 0; i < l.buffers.size(); ++i) {
            memory.push_back(make((at(i) + l.buffers[i].size()) * 4));
            std::fill(memory[i].words, memory[i].words + at(i), 0x7fc0dead);
            std::copy(l.buffers[i].begin(), l.buffers[i].end(), memory[i].words + at(i));
        }
        std::vector<VkDescriptorBufferInfo> infos;
        for (const auto& v : l.views) infos.push_back({memory[v.buffer].buffer, at(v.buffer) * 4, v.floats ? v.floats * 4 : VK_WHOLE_SIZE});
        std::array<uint32_t, 32> between{};
        if (step) require(backend::place_buffers(moved.bindings, source.bindings, source.counts, step, infos.data(), between.data()), l.name + ": a buffer the shifted module does not take off the alignment");
        if (!cut) launch(l, words, source, infos, push_bytes, between.data(), moved.bindings.words, l.x, l.y);
        for (uint32_t y = 0; cut && y < l.y; ++y)
            for (uint32_t x = 0; x < l.x; ++x) {
                backend::PlacedModule piece;
                const std::vector<uint32_t> own = module({x, y}, piece);
                launch(l, own, source, infos, push_bytes, between.data(), piece.bindings.words, 1, 1);
            }
        std::vector<std::vector<uint32_t>> out;
        for (size_t i = 0; i < l.buffers.size(); ++i) {
            for (size_t j = 0; j < at(i); ++j) require(memory[i].words[j] == 0x7fc0dead, l.name + ": wrote before its data");
            out.emplace_back(memory[i].words + at(i), memory[i].words + at(i) + l.buffers[i].size());
            fn_.vkUnmapMemory(device_, memory[i].memory);
            fn_.vkDestroyBuffer(device_, memory[i].buffer, nullptr);
            fn_.vkFreeMemory(device_, memory[i].memory, nullptr);
        }
        return out;
    }

    VkPhysicalDeviceProperties props{};
    uint32_t lanes = 0;
    bool narrow = false;

private:
    struct Memory { VkBuffer buffer; VkDeviceMemory memory; uint32_t* words; };

    Memory make(size_t bytes) {
        Memory m{};
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        backend::check(fn_.vkCreateBuffer(device_, &bi, nullptr, &m.buffer), "vkCreateBuffer");
        VkMemoryRequirements need{};
        fn_.vkGetBufferMemoryRequirements(device_, m.buffer, &need);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = need.size;
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        while (!(need.memoryTypeBits >> ai.memoryTypeIndex & 1) || (memory_.memoryTypes[ai.memoryTypeIndex].propertyFlags & host) != host) require(++ai.memoryTypeIndex < memory_.memoryTypeCount, "no host memory");
        backend::check(fn_.vkAllocateMemory(device_, &ai, nullptr, &m.memory), "vkAllocateMemory");
        backend::check(fn_.vkBindBufferMemory(device_, m.buffer, m.memory, 0), "vkBindBufferMemory");
        backend::check(fn_.vkMapMemory(device_, m.memory, 0, VK_WHOLE_SIZE, 0, (void**)&m.words), "vkMapMemory");
        return m;
    }

    void launch(const Launch& l, const std::vector<uint32_t>& words, const backend::KernelSource& source, const std::vector<VkDescriptorBufferInfo>& infos, uint32_t push_bytes, const uint32_t* between, uint32_t added, uint32_t x, uint32_t y) {
        VkShaderModuleCreateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize = words.size() * 4;
        mi.pCode = words.data();
        VkShaderModule module = VK_NULL_HANDLE;
        backend::check(fn_.vkCreateShaderModule(device_, &mi, nullptr, &module), "vkCreateShaderModule");
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        std::vector<VkWriteDescriptorSet> writes;
        uint32_t first = 0;
        for (uint32_t i = 0; i < source.bindings; ++i) {
            const uint32_t n = source.counts ? source.counts[i] : 1;
            bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstBinding = i;
            w.descriptorCount = n;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = infos.data() + first;
            writes.push_back(w);
            first += n;
        }
        require(first == infos.size(), l.name + ": buffers for other bindings");
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = source.bindings;
        li.pBindings = bindings.data();
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        backend::check(fn_.vkCreateDescriptorSetLayout(device_, &li, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount = 1;
        pi.pSetLayouts = &set_layout;
        pi.pushConstantRangeCount = 1;
        pi.pPushConstantRanges = &range;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        backend::check(fn_.vkCreatePipelineLayout(device_, &pi, nullptr, &layout), "vkCreatePipelineLayout");
        std::vector<VkSpecializationMapEntry> entries;
        std::vector<uint32_t> values;
        for (const auto& c : l.constants) entries.push_back({c.first, uint32_t(values.size() * 4), 4}), values.push_back(c.second);
        const VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), values.size() * 4, values.data()};
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = &spec;
        ci.layout = layout;
        VkPipeline made = VK_NULL_HANDLE;
        backend::check(fn_.vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &made), "vkCreateComputePipelines");
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(infos.size())};
        VkDescriptorPoolCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        di.maxSets = 1;
        di.poolSizeCount = 1;
        di.pPoolSizes = &size;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        backend::check(vkCreateDescriptorPool(device_, &di, nullptr, &pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        backend::check(vkAllocateDescriptorSets(device_, &ai, &set), "vkAllocateDescriptorSets");
        for (auto& w : writes) w.dstSet = set;
        vkUpdateDescriptorSets(device_, uint32_t(writes.size()), writes.data(), 0, nullptr);
        VkCommandPoolCreateInfo ki{};
        ki.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        VkCommandPool commands = VK_NULL_HANDLE;
        backend::check(fn_.vkCreateCommandPool(device_, &ki, nullptr, &commands), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        bi.commandPool = commands;
        bi.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        backend::check(fn_.vkAllocateCommandBuffers(device_, &bi, &cmd), "vkAllocateCommandBuffers");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        backend::check(fn_.vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        fn_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, made);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        fn_.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, l.push.data());
        if (added) fn_.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, push_bytes, added * 4, between);
        fn_.vkCmdDispatch(cmd, x, y, 1);
        backend::check(fn_.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        backend::check(fn_.vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        backend::check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");
        fn_.vkDestroyCommandPool(device_, commands, nullptr);
        vkDestroyDescriptorPool(device_, pool, nullptr);
        fn_.vkDestroyPipeline(device_, made, nullptr);
        fn_.vkDestroyPipelineLayout(device_, layout, nullptr);
        fn_.vkDestroyDescriptorSetLayout(device_, set_layout, nullptr);
        fn_.vkDestroyShaderModule(device_, module, nullptr);
    }

    backend::Loader loader_;
    backend::Fn fn_;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_{};
};

uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}
std::vector<uint32_t> floats(size_t n, uint32_t seed) {
    std::vector<uint32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bits(float(int((i * 2654435761u + seed * 40503u) >> 12) % 4001 - 2000) / 1777.0f);
    return out;
}

// Row products of three projections, each output, weight and scale buffer at a float of its own; routed, their entries read other experts' rows.
Launch row_launch(const std::string& name, KernelId kernel, uint32_t lanes, uint32_t nin, const std::vector<uint32_t>& types, uint32_t spec_type, size_t scales, uint32_t wide) {
    const uint32_t cluster = std::min(lanes, 8u), per_group = 256 / cluster, experts = 8, entries = 5, nouts[3] = {40, 7, 33};
    Launch l{name, kernel, {}, {{0, 1}, {8, 0}, {9, 1}, {15, spec_type}, {17, 0}}};
    uint32_t start[3], groups = 0;
    for (int q = 0; q < 3; ++q) start[q] = groups, groups += (nouts[q] + per_group - 1) / per_group;
    l.push = {nin, 1, 0, 1, cluster, lanes / cluster, 3};
    for (int q = 0; q < 3; ++q) l.push.insert(l.push.end(), {nouts[q], types[q], wide, start[q]});
    l.push.insert(l.push.end(), {1, 1, 0, 0});
    l.x = groups, l.y = entries;
    for (int q = 0; q < 3; ++q) l.buffers.push_back(floats(size_t(entries) * nouts[q], 7 + q));
    for (int q = 0; q < 3; ++q) {
        // Codes of every value, their exponents kept in the middle so no sum leaves F32.
        std::vector<uint32_t> w = floats(size_t(nin) * nouts[q] * experts, 17 + q);
        if (types[q] != quant::GGML_TYPE_F32)
            for (size_t i = 0; i < w.size(); ++i) w[i] = uint32_t(i * 2654435761u + q * 977u) & 0xbbbbbbbbu;
        l.buffers.push_back(w);
    }
    // The last projection's matrices share one scale, the others have one each, as the length of what is bound tells the kernel.
    for (int q = 0; q < 3; ++q) l.buffers.push_back(floats(scales ? scales * nouts[q] * experts : q == 2 ? 1 : experts, 27 + q));
    l.buffers.push_back(floats(size_t(nin) * entries, 37));
    l.buffers.push_back({7, 0, 3, 6, 5});
    const size_t y = 0, w = 3, s = 6, x = 9, ids = 10;
    const bool ranged = spec_type != UINT32_MAX;
    for (size_t q = 0; q < 3; ++q) l.views.push_back({y + q});
    for (int view = 0; view < 2; ++view) for (size_t q = 0; q < 3; ++q) l.views.push_back({w + q});
    for (size_t q = 0; q < 3; ++q) l.views.push_back(ranged ? Launch::View{s + q, l.buffers[s + q].size()} : Launch::View{w + q});
    // Past each range stands a value no product may read.
    if (ranged) for (size_t q = 0; q < 3; ++q) l.buffers[s + q].insert(l.buffers[s + q].end(), 64, bits(1e30f));
    l.views.push_back({x});
    for (size_t q = 0; q < 3; ++q) l.views.push_back({w + q});
    for (int i = 0; i < 4; ++i) l.views.push_back({x});
    l.views.push_back({ids});
    l.views.push_back({x});
    return l;
}

std::vector<Launch> cases(const Software& d) {
    std::vector<Launch> all;
    for (const uint32_t members : {16u, 3u}) {
        Launch sum{"sum_rows of " + std::to_string(members), backend::K_SUM_ROWS, {300, members, 1}, {}, 2, 1};
        for (uint32_t i = 0; i < 18; ++i) sum.buffers.push_back(floats(300, i)), sum.views.push_back({i});
        all.push_back(sum);
    }
    const uint32_t n[3] = {300, 10, 257}, parts = 3;
    Launch reduce{"matmul_reduce", backend::K_MATMUL_REDUCE, {n[0], n[1], n[2], parts, 1, 2, 3}, {}, 5, 1};
    for (int q = 0; q < 3; ++q) reduce.buffers.push_back(floats(n[q], 50 + q)), reduce.views.push_back({size_t(q)});
    reduce.buffers.push_back(floats(size_t(parts) * (n[0] + n[1] + n[2]), 60));
    reduce.views.push_back({3});
    all.push_back(reduce);
    const auto one = [](uint32_t t) { return std::vector<uint32_t>(3, t); };
    all.push_back(row_launch("matmul_row_nvfp4", backend::K_MATMUL_ROW_NVFP4, d.lanes, 64, one(quant::GGML_TYPE_NVFP4), quant::GGML_TYPE_NVFP4, 0, 0));
    if (d.narrow) all.push_back(row_launch("matmul_row of F32, F16 and BF16", backend::K_MATMUL_ROW, d.lanes, 64, {quant::GGML_TYPE_F32, quant::GGML_TYPE_F16, quant::GGML_TYPE_BF16}, UINT32_MAX, 0, 0));
    all.push_back(row_launch("matmul_row_fp8", backend::K_MATMUL_ROW_FP8, d.lanes, 128, one(quant::GGML_TYPE_F8_E4M3), quant::GGML_TYPE_F8_E4M3, 1, 0));
    return all;
}

// Each launch leaves the bits of the kernel's own module in every buffer when all its buffers begin off the alignment, whole and cut into pieces of one workgroup.
int value_checks() {
    Software d;
    std::cout << "vulkan-placed: " << d.props.deviceName << ", " << d.lanes << " lanes, alignment " << d.props.limits.minStorageBufferOffsetAlignment << "\n";
    for (const Launch& l : cases(d)) {
        const auto want = d.run(l, 0);
        size_t changed = 0;
        for (size_t i = 0; i < want.size(); ++i) changed += want[i] != l.buffers[i];
        require(changed, l.name + ": the kernel's own module wrote nothing");
        for (const VkDeviceSize step : {16, 64, 256}) {
            if (step % d.props.limits.minStorageBufferOffsetAlignment) continue;
            for (const bool cut : {false, true}) {
                const auto got = d.run(l, step, cut);
                for (size_t i = 0; i < want.size(); ++i)
                    for (size_t j = 0; j < want[i].size(); ++j)
                        require(got[i][j] == want[i][j], l.name + (cut ? " cut into workgroups" : "") + ": buffer " + std::to_string(i) + " differs at float " + std::to_string(j) + " with an alignment of " + std::to_string(step) + " bytes");
            }
        }
        std::cout << "vulkan-placed: " << l.name << " gives the same bits over buffers off the alignment, whole and a workgroup at a time\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--bindings") return binding_checks();
        if (argc == 1) return value_checks();
        std::cerr << "usage: llmx-vulkan-placed-test [--bindings]\n";
        return 2;
    } catch (const backend::VulkanUnavailable& e) {
        std::cout << "vulkan-placed: skipped, " << e.what() << "\n";
        return 77;
    } catch (const std::exception& e) {
        std::cout << "vulkan-placed: " << e.what() << "\n";
        return 1;
    }
}
