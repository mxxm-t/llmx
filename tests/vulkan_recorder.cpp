// A Vulkan driver for tests, built as libvulkan.so.1 and found through LD_LIBRARY_PATH: it runs no kernel and lists the kernels launched and every binding off a storage offset alignment (docs/TESTS.md, vulkan-offsets).
// LLMX_RECORD_ALIGNMENT is the alignment its device reports; LLMX_RECORD_FILE takes one line for each kernel first launched, first launched "placed", and for each "kernel binding" first seen off it.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <vector>
// The kernel table is read from the backend's private headers and none of their functions is.
#pragma GCC diagnostic ignored "-Wunused-function"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "backends/vulkan/vulkan_placed.hpp"

namespace {

struct Memory { uint8_t* bytes; };
struct Buffer { VkDeviceSize size; Memory* memory = nullptr; VkDeviceSize at = 0; uint8_t* data() const { return memory->bytes + at; } };

std::mutex mutex;
std::map<uint64_t, std::string> modules, pipelines;
std::map<VkCommandBuffer, std::string> bound;
std::set<std::string> seen;
uint64_t handles = 0;

template <class T> T handle(uint64_t v) { return (T)(uintptr_t)v; }
template <class T> uint64_t number(T h) { return (uint64_t)(uintptr_t)h; }

VkDeviceSize alignment() {
    static const VkDeviceSize bytes = [] {
        const char* v = std::getenv("LLMX_RECORD_ALIGNMENT");
        return VkDeviceSize(v ? std::atoi(v) : 64);
    }();
    return bytes;
}

void record(const std::string& line) {
    if (!seen.insert(line).second) return;
    if (const char* path = std::getenv("LLMX_RECORD_FILE")) std::ofstream(path, std::ios::app) << line << "\n";
}

// Any call whose effect no check reads.
template <class F> struct Quiet;
template <class R, class... A> struct Quiet<R(VKAPI_PTR*)(A...)> {
    static VKAPI_ATTR R VKAPI_CALL call(A...) { return R(); }
};
// Any create call: a fresh handle.
template <class F> struct Make;
template <class I, class T> struct Make<VkResult(VKAPI_PTR*)(VkDevice, const I*, const VkAllocationCallbacks*, T*)> {
    static VKAPI_ATTR VkResult VKAPI_CALL call(VkDevice, const I*, const VkAllocationCallbacks*, T* out) {
        std::lock_guard<std::mutex> lock(mutex);
        *out = handle<T>(++handles);
        return VK_SUCCESS;
    }
};

VKAPI_ATTR VkResult VKAPI_CALL instance_version(uint32_t* v) { *v = VK_API_VERSION_1_2; return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL create_instance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* out) { *out = handle<VkInstance>(1); return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL devices(VkInstance, uint32_t* n, VkPhysicalDevice* out) {
    if (out && *n) out[0] = handle<VkPhysicalDevice>(1);
    *n = 1;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL properties(VkPhysicalDevice, VkPhysicalDeviceProperties* p) {
    *p = {};
    p->apiVersion = VK_API_VERSION_1_2;
    p->deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    std::strcpy(p->deviceName, "recorder");
    VkPhysicalDeviceLimits& l = p->limits;
    l.maxStorageBufferRange = UINT32_MAX;
    l.maxPushConstantsSize = 128;
    l.maxMemoryAllocationCount = UINT32_MAX;
    l.maxPerStageDescriptorStorageBuffers = l.maxDescriptorSetStorageBuffers = l.maxPerStageResources = 1u << 20;
    l.maxComputeSharedMemorySize = 65536;
    for (uint32_t& c : l.maxComputeWorkGroupCount) c = 65535;
    for (uint32_t& c : l.maxComputeWorkGroupSize) c = 1024;
    l.maxComputeWorkGroupInvocations = 1024;
    l.minMemoryMapAlignment = 64;
    l.minStorageBufferOffsetAlignment = alignment();
    l.nonCoherentAtomSize = 64;
    l.timestampPeriod = 1.0f;
}
VKAPI_ATTR void VKAPI_CALL properties2(VkPhysicalDevice d, VkPhysicalDeviceProperties2* p) {
    properties(d, &p->properties);
    for (auto* s = (VkBaseOutStructure*)p->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            auto& g = *(VkPhysicalDeviceSubgroupProperties*)s;
            g.subgroupSize = 32;
            g.supportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
            g.supportedOperations = 0xff;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES) {
            auto& m = *(VkPhysicalDeviceMaintenance3Properties*)s;
            m.maxPerSetDescriptors = 1u << 20;
            m.maxMemoryAllocationSize = VkDeviceSize(1) << 32;
        }
    }
}
VKAPI_ATTR void VKAPI_CALL features2(VkPhysicalDevice, VkPhysicalDeviceFeatures2* f) {
    auto* flags = (VkBool32*)&f->features;
    std::fill(flags, flags + sizeof(f->features) / sizeof(VkBool32), VK_TRUE);
    for (auto* s = (VkBaseOutStructure*)f->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) ((VkPhysicalDeviceVulkan11Features*)s)->storageBuffer16BitAccess = VK_TRUE;
        if (s->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) continue;
        auto& v = *(VkPhysicalDeviceVulkan12Features*)s;
        v.timelineSemaphore = v.shaderInt8 = v.shaderFloat16 = v.storageBuffer8BitAccess = VK_TRUE;
    }
}
VKAPI_ATTR void VKAPI_CALL families(VkPhysicalDevice, uint32_t* n, VkQueueFamilyProperties* out) {
    if (out && *n) out[0] = {VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 2, 64, {1, 1, 1}};
    *n = 1;
}
VKAPI_ATTR void VKAPI_CALL memory(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* m) {
    *m = {};
    m->memoryTypeCount = 3;
    m->memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    m->memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
    m->memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1};
    m->memoryHeapCount = 2;
    m->memoryHeaps[0] = {VkDeviceSize(4) << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m->memoryHeaps[1] = {VkDeviceSize(4) << 30, 0};
}
VKAPI_ATTR void VKAPI_CALL memory2(VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties2* m) { memory(d, &m->memoryProperties); }
VKAPI_ATTR VkResult VKAPI_CALL extensions(VkPhysicalDevice, const char*, uint32_t* n, VkExtensionProperties* out) {
    if (out && *n) {
        out[0] = {};
        std::strcpy(out[0].extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    *n = 1;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL create_device(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* out) { *out = handle<VkDevice>(1); return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL device_queue(VkDevice, uint32_t family, uint32_t index, VkQueue* out) { *out = handle<VkQueue>(1 + family * 16 + index); }
VKAPI_ATTR VkResult VKAPI_CALL command_buffers(VkDevice, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* out) {
    std::lock_guard<std::mutex> lock(mutex);
    for (uint32_t i = 0; i < info->commandBufferCount; ++i) out[i] = handle<VkCommandBuffer>(++handles);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL create_buffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* out) { *out = handle<VkBuffer>(number(new Buffer{info->size})); return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL destroy_buffer(VkDevice, VkBuffer b, const VkAllocationCallbacks*) { delete (Buffer*)(uintptr_t)number(b); }
VKAPI_ATTR void VKAPI_CALL requirements(VkDevice, VkBuffer b, VkMemoryRequirements* out) { *out = {(((Buffer*)(uintptr_t)number(b))->size + 255) / 256 * 256, 256, 7}; }
VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* out) {
    auto* bytes = (uint8_t*)std::calloc(info->allocationSize, 1);
    if (!bytes) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = handle<VkDeviceMemory>(number(new Memory{bytes}));
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL release(VkDevice, VkDeviceMemory m, const VkAllocationCallbacks*) {
    auto* memory = (Memory*)(uintptr_t)number(m);
    if (memory) std::free(memory->bytes);
    delete memory;
}
VKAPI_ATTR VkResult VKAPI_CALL bind_memory(VkDevice, VkBuffer b, VkDeviceMemory m, VkDeviceSize at) {
    auto& buffer = *(Buffer*)(uintptr_t)number(b);
    buffer.memory = (Memory*)(uintptr_t)number(m);
    buffer.at = at;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL map(VkDevice, VkDeviceMemory m, VkDeviceSize at, VkDeviceSize, VkMemoryMapFlags, void** out) { *out = ((Memory*)(uintptr_t)number(m))->bytes + at; return VK_SUCCESS; }
// Copies and fills run as they are recorded, which is the queue's order.
VKAPI_ATTR void VKAPI_CALL copy(VkCommandBuffer, VkBuffer from, VkBuffer to, uint32_t n, const VkBufferCopy* r) {
    for (uint32_t i = 0; i < n; ++i) std::memmove(((Buffer*)(uintptr_t)number(to))->data() + r[i].dstOffset, ((Buffer*)(uintptr_t)number(from))->data() + r[i].srcOffset, r[i].size);
}
VKAPI_ATTR void VKAPI_CALL fill(VkCommandBuffer, VkBuffer b, VkDeviceSize at, VkDeviceSize size, uint32_t word) {
    const auto& buffer = *(Buffer*)(uintptr_t)number(b);
    const VkDeviceSize end = size == VK_WHOLE_SIZE ? buffer.size : at + size;
    for (; at + sizeof(word) <= end; at += sizeof(word)) std::memcpy(buffer.data() + at, &word, sizeof(word));
}

// The kernels by their modules over buffers bound below their data.
const std::map<std::vector<uint32_t>, std::string>& placed_names() {
    static const std::map<std::vector<uint32_t>, std::string> names = [] {
        std::map<std::vector<uint32_t>, std::string> all;
        for (int i = 0; i < backend::K_COUNT; ++i) {
            const auto& k = backend::kKernels[i];
            if (backend::matrix_kernel(backend::KernelId(i))) continue;
            all[backend::place_module(k.words, k.bytes / 4, backend::spirv_push_bytes(k.words, k.bytes / 4)).words] = backend::kKernelNames[i];
            if (k.preserved_words) all[backend::place_module(k.preserved_words, k.preserved_bytes / 4, backend::spirv_push_bytes(k.preserved_words, k.preserved_bytes / 4)).words] = backend::kKernelNames[i];
        }
        return all;
    }();
    return names;
}

VKAPI_ATTR VkResult VKAPI_CALL create_module(VkDevice, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*, VkShaderModule* out) {
    std::string name = "unknown";
    for (int i = 0; i < backend::K_COUNT; ++i) {
        const auto& k = backend::kKernels[i];
        if ((k.bytes == info->codeSize && !std::memcmp(k.words, info->pCode, k.bytes)) ||
            (k.preserved_words && k.preserved_bytes == info->codeSize && !std::memcmp(k.preserved_words, info->pCode, k.preserved_bytes))) {
            name = backend::kKernelNames[i];
            break;
        }
    }
    if (name == "unknown") {
        const auto at = placed_names().find(std::vector<uint32_t>(info->pCode, info->pCode + info->codeSize / 4));
        if (at != placed_names().end()) name = at->second + " placed";
    }
    std::lock_guard<std::mutex> lock(mutex);
    modules[++handles] = name;
    *out = handle<VkShaderModule>(handles);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL create_pipelines(VkDevice, VkPipelineCache, uint32_t n, const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* out) {
    std::lock_guard<std::mutex> lock(mutex);
    for (uint32_t i = 0; i < n; ++i) {
        pipelines[++handles] = modules[number(info[i].stage.module)];
        out[i] = handle<VkPipeline>(handles);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL bind_pipeline(VkCommandBuffer c, VkPipelineBindPoint, VkPipeline p) {
    std::lock_guard<std::mutex> lock(mutex);
    bound[c] = pipelines[number(p)];
}
VKAPI_ATTR void VKAPI_CALL push(VkCommandBuffer c, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t n, const VkWriteDescriptorSet* w) {
    std::lock_guard<std::mutex> lock(mutex);
    record(bound[c]);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < w[i].descriptorCount; ++j)
            if (w[i].pBufferInfo[j].offset % alignment()) record(bound[c] + " " + std::to_string(w[i].dstBinding));
}

const std::map<std::string, PFN_vkVoidFunction>& calls() {
    static const std::map<std::string, PFN_vkVoidFunction> table = [] {
        std::map<std::string, PFN_vkVoidFunction> t;
#define QUIET(name) t[#name] = (PFN_vkVoidFunction)Quiet<PFN_##name>::call;
        LLMX_VK_INSTANCE_FUNCTIONS(QUIET)
        LLMX_VK_DEVICE_FUNCTIONS(QUIET)
#undef QUIET
#define MAKE(name) t[#name] = (PFN_vkVoidFunction)Make<PFN_##name>::call;
        MAKE(vkCreateCommandPool) MAKE(vkCreateSemaphore) MAKE(vkCreateDescriptorSetLayout) MAKE(vkCreatePipelineLayout) MAKE(vkCreateQueryPool)
#undef MAKE
        const auto put = [&](const char* name, auto f) { t[name] = (PFN_vkVoidFunction)f; };
        put("vkEnumerateInstanceVersion", instance_version);
        put("vkCreateInstance", create_instance);
        put("vkEnumeratePhysicalDevices", devices);
        put("vkGetPhysicalDeviceProperties", properties);
        put("vkGetPhysicalDeviceProperties2", properties2);
        put("vkGetPhysicalDeviceFeatures2", features2);
        put("vkGetPhysicalDeviceQueueFamilyProperties", families);
        put("vkGetPhysicalDeviceMemoryProperties", memory);
        put("vkGetPhysicalDeviceMemoryProperties2", memory2);
        put("vkEnumerateDeviceExtensionProperties", extensions);
        put("vkCreateDevice", create_device);
        put("vkGetDeviceQueue", device_queue);
        put("vkAllocateCommandBuffers", command_buffers);
        put("vkCreateBuffer", create_buffer);
        put("vkDestroyBuffer", destroy_buffer);
        put("vkGetBufferMemoryRequirements", requirements);
        put("vkAllocateMemory", allocate);
        put("vkFreeMemory", release);
        put("vkBindBufferMemory", bind_memory);
        put("vkMapMemory", map);
        put("vkCmdCopyBuffer", copy);
        put("vkCmdFillBuffer", fill);
        put("vkCreateShaderModule", create_module);
        put("vkCreateComputePipelines", create_pipelines);
        put("vkCmdBindPipeline", bind_pipeline);
        put("vkCmdPushDescriptorSetKHR", push);
        return t;
    }();
    return table;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_call(VkDevice, const char* name) {
    const auto it = calls().find(name);
    return it == calls().end() ? nullptr : it->second;
}

} // namespace

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char* name) {
    return std::strcmp(name, "vkGetDeviceProcAddr") ? device_call(VK_NULL_HANDLE, name) : (PFN_vkVoidFunction)device_call;
}
// The one symbol the backend looks up in the loader (Loader), as the type it calls it by.
static_assert(std::is_same_v<decltype(&vkGetInstanceProcAddr), PFN_vkGetInstanceProcAddr>);
