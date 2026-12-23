#ifdef _WIN32
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "RiverShare.hpp"

#include "RiverSolver.hpp"
#include "VulkanLog.hpp"

#include "threepp/objects/River.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <cstddef>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef APIENTRY
#define APIENTRY
#endif

using namespace threepp;
using namespace threepp::vulkan;

namespace {

#ifdef _WIN32
    using OsHandle                          = HANDLE;
    constexpr auto        kMemoryHandle     = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr auto        kSemaphoreHandle  = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr const char* kVkExtensions[]{"VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32"};
    constexpr const char* kGlExtensions[]{"GL_EXT_memory_object", "GL_EXT_memory_object_win32", "GL_EXT_semaphore", "GL_EXT_semaphore_win32"};
    constexpr unsigned    kGlHandle = 0x9587;// GL_HANDLE_TYPE_OPAQUE_WIN32_EXT
#else
    using OsHandle                          = int;
    constexpr auto        kMemoryHandle     = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr auto        kSemaphoreHandle  = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr const char* kVkExtensions[]{"VK_KHR_external_memory_fd", "VK_KHR_external_semaphore_fd"};
    constexpr const char* kGlExtensions[]{"GL_EXT_memory_object", "GL_EXT_memory_object_fd", "GL_EXT_semaphore", "GL_EXT_semaphore_fd"};
    constexpr unsigned    kGlHandle = 0x9586;// GL_HANDLE_TYPE_OPAQUE_FD_EXT
#endif

    constexpr unsigned kGlCopyReadBuffer       = 0x8F36;
    constexpr unsigned kGlCopyWriteBuffer      = 0x8F37;
    constexpr unsigned kGlDedicatedMemoryObject = 0x9581;
    constexpr unsigned kGlDeviceUuid           = 0x9597;
    constexpr unsigned kGlDriverUuid           = 0x9598;

    // Floats a vertex: position, normal, uv, uv2
    constexpr std::array<VkDeviceSize, 4> kFloats{3, 3, 2, 2};

    // The OpenGL entry points used here, from the context that is current. The core ones too, as they are a dozen.
    struct Gl {

        unsigned(APIENTRY* getError)();
        void(APIENTRY* flush)();
        void(APIENTRY* finish)();
        void(APIENTRY* getUnsignedBytev)(unsigned, std::uint8_t*);
        void(APIENTRY* getUnsignedBytei)(unsigned, unsigned, std::uint8_t*);
        void(APIENTRY* genBuffers)(int, unsigned*);
        void(APIENTRY* deleteBuffers)(int, const unsigned*);
        void(APIENTRY* bindBuffer)(unsigned, unsigned);
        void(APIENTRY* copyBufferSubData)(unsigned, unsigned, std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t);
        void(APIENTRY* createMemoryObjects)(int, unsigned*);
        void(APIENTRY* deleteMemoryObjects)(int, const unsigned*);
        void(APIENTRY* memoryObjectParameteriv)(unsigned, unsigned, const int*);
        void(APIENTRY* importMemory)(unsigned, std::uint64_t, unsigned, OsHandle);
        void(APIENTRY* bufferStorageMem)(unsigned, std::ptrdiff_t, unsigned, std::uint64_t);
        void(APIENTRY* genSemaphores)(int, unsigned*);
        void(APIENTRY* deleteSemaphores)(int, const unsigned*);
        void(APIENTRY* importSemaphore)(unsigned, unsigned, OsHandle);
        void(APIENTRY* waitSemaphore)(unsigned, unsigned, const unsigned*, unsigned, const unsigned*, const unsigned*);
        void(APIENTRY* signalSemaphore)(unsigned, unsigned, const unsigned*, unsigned, const unsigned*, const unsigned*);

        Gl() {
            if (!glfwGetCurrentContext()) throw std::runtime_error("the OpenGL context is not one of GLFW's");
            for (const char* extension : kGlExtensions) {
                if (!glfwExtensionSupported(extension)) throw std::runtime_error(std::string("OpenGL lacks ") + extension);
            }
            load(getError, "glGetError");
            load(flush, "glFlush");
            load(finish, "glFinish");
            load(getUnsignedBytev, "glGetUnsignedBytevEXT");
            load(getUnsignedBytei, "glGetUnsignedBytei_vEXT");
            load(genBuffers, "glGenBuffers");
            load(deleteBuffers, "glDeleteBuffers");
            load(bindBuffer, "glBindBuffer");
            load(copyBufferSubData, "glCopyBufferSubData");
            load(createMemoryObjects, "glCreateMemoryObjectsEXT");
            load(deleteMemoryObjects, "glDeleteMemoryObjectsEXT");
            load(memoryObjectParameteriv, "glMemoryObjectParameterivEXT");
            load(bufferStorageMem, "glBufferStorageMemEXT");
            load(genSemaphores, "glGenSemaphoresEXT");
            load(deleteSemaphores, "glDeleteSemaphoresEXT");
            load(waitSemaphore, "glWaitSemaphoreEXT");
            load(signalSemaphore, "glSignalSemaphoreEXT");
#ifdef _WIN32
            load(importMemory, "glImportMemoryWin32HandleEXT");
            load(importSemaphore, "glImportSemaphoreWin32HandleEXT");
#else
            load(importMemory, "glImportMemoryFdEXT");
            load(importSemaphore, "glImportSemaphoreFdEXT");
#endif
        }

        template<class F>
        static void load(F& function, const char* name) {
            function = reinterpret_cast<F>(glfwGetProcAddress(name));
            if (!function) throw std::runtime_error(std::string("OpenGL lacks ") + name);
        }
    };

    // Submissions of one river under way at most: what RiverState's rings are made for.
    constexpr std::size_t kInFlight = RiverState::kSlots - 1;

    // One river, on both sides.
    struct Shared {
        RiverState                    state;
        VkDeviceSize                  bytes      = 0;
        std::array<VkDeviceSize, 4>   at{};// where each attribute begins
        VkBuffer                      buffer     = VK_NULL_HANDLE;
        VkDeviceMemory                memory     = VK_NULL_HANDLE;
        VkSemaphore                   vkDone     = VK_NULL_HANDLE, glDone = VK_NULL_HANDLE;
        bool                          first      = true;// OpenGL has signalled nothing yet
        std::array<VkCommandBuffer, kInFlight> commands{};
        std::array<VkFence, kInFlight>         fences{};
        std::size_t                            slot = 0;

        unsigned glMemory = 0, glBuffer = 0, glVkDone = 0, glGlDone = 0;
        // Win32 handles stay open while the import is in use: closed right after importing, as the extension allows, they
        // left the buffer reading zeros on NVIDIA, with no error. An fd is OpenGL's once imported.
        std::vector<OsHandle> handles;
    };

}// namespace

struct RiverShare::Impl {

    Gl                           gl;
    VkInstance                   instance  = VK_NULL_HANDLE;
    VkPhysicalDevice             physical  = VK_NULL_HANDLE;
    VkDevice                     device    = VK_NULL_HANDLE;
    std::uint32_t                family    = 0;
    VkQueue                      queue     = VK_NULL_HANDLE;
    VkCommandPool                pool      = VK_NULL_HANDLE;
    VmaAllocator                 allocator = VK_NULL_HANDLE;
    std::unique_ptr<RiverSolver> solver;
    std::list<Shared>            rivers;

    Impl() {
        try {
            createDevice();
            VmaAllocatorCreateInfo vma{};
            vma.physicalDevice   = physical;
            vma.device           = device;
            vma.instance         = instance;
            vma.vulkanApiVersion = VK_API_VERSION_1_3;
            vma.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
            check(vmaCreateAllocator(&vma, &allocator), "vmaCreateAllocator");
            VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            info.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            info.queueFamilyIndex = family;
            check(vkCreateCommandPool(device, &info, nullptr, &pool), "vkCreateCommandPool");
            solver = std::make_unique<RiverSolver>(device, allocator, VK_NULL_HANDLE);
        } catch (...) {
            destroy();
            throw;
        }
    }

    ~Impl() { destroy(); }

    void destroy() {
        if (device) vkDeviceWaitIdle(device);
        while (!rivers.empty()) forget(rivers.begin());
        solver.reset();
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (allocator) vmaDestroyAllocator(allocator);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void createDevice() {

        VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        application.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instanceInfo.pApplicationInfo = &application;
        check(vkCreateInstance(&instanceInfo, nullptr, &instance), "vkCreateInstance");

        // The GPU and the driver the context runs on
        std::array<std::uint8_t, VK_UUID_SIZE> glDevice{}, glDriver{};
        gl.getUnsignedBytei(kGlDeviceUuid, 0, glDevice.data());
        gl.getUnsignedBytev(kGlDriverUuid, glDriver.data());
        std::uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(instance, &count, devices.data());
        for (const auto candidate : devices) {
            VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2  properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ids};
            vkGetPhysicalDeviceProperties2(candidate, &properties);
            if (properties.properties.apiVersion >= VK_API_VERSION_1_3 && std::memcmp(ids.deviceUUID, glDevice.data(), VK_UUID_SIZE) == 0 &&
                std::memcmp(ids.driverUUID, glDriver.data(), VK_UUID_SIZE) == 0) {
                physical = candidate;
                break;
            }
        }
        if (!physical) throw std::runtime_error("no Vulkan 1.3 device is the OpenGL context's GPU");

        vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> extensions(count);
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data());
        for (const char* wanted : kVkExtensions) {
            bool there = false;
            for (const auto& e : extensions) there = there || std::strcmp(e.extensionName, wanted) == 0;
            if (!there) throw std::runtime_error(std::string("Vulkan lacks ") + wanted);
        }

        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        if (family == count) throw std::runtime_error("Vulkan has no compute queue");

        const float             priority = 1.f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount       = 1;
        queueInfo.pQueuePriorities = &priority;
        // What river.comp asks for; Vulkan 1.3 has them all
        VkPhysicalDeviceVulkan13Features core13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        core13.synchronization2 = VK_TRUE;
        core13.maintenance4     = VK_TRUE;
        VkPhysicalDeviceVulkan12Features core12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &core13};
        core12.bufferDeviceAddress = VK_TRUE;
        core12.scalarBlockLayout   = VK_TRUE;
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &core12};
        deviceInfo.queueCreateInfoCount    = 1;
        deviceInfo.pQueueCreateInfos       = &queueInfo;
        deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(std::size(kVkExtensions));
        deviceInfo.ppEnabledExtensionNames = kVkExtensions;
        check(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
    }

    template<class F>
    [[nodiscard]] F deviceFunction(const char* name) const {
        const auto function = reinterpret_cast<F>(vkGetDeviceProcAddr(device, name));
        if (!function) throw std::runtime_error(std::string("Vulkan lacks ") + name);
        return function;
    }

    // A new handle, for OpenGL to import
    [[nodiscard]] OsHandle exported(Shared& s, VkSemaphore semaphore) const {
        OsHandle handle{};
#ifdef _WIN32
        if (semaphore) {
            VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
            info.semaphore  = semaphore;
            info.handleType = kSemaphoreHandle;
            check(deviceFunction<PFN_vkGetSemaphoreWin32HandleKHR>("vkGetSemaphoreWin32HandleKHR")(device, &info, &handle), "vkGetSemaphoreWin32HandleKHR");
        } else {
            VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
            info.memory     = s.memory;
            info.handleType = kMemoryHandle;
            check(deviceFunction<PFN_vkGetMemoryWin32HandleKHR>("vkGetMemoryWin32HandleKHR")(device, &info, &handle), "vkGetMemoryWin32HandleKHR");
        }
        s.handles.push_back(handle);
#else
        if (semaphore) {
            VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            info.semaphore  = semaphore;
            info.handleType = kSemaphoreHandle;
            check(deviceFunction<PFN_vkGetSemaphoreFdKHR>("vkGetSemaphoreFdKHR")(device, &info, &handle), "vkGetSemaphoreFdKHR");
        } else {
            VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
            info.memory     = s.memory;
            info.handleType = kMemoryHandle;
            check(deviceFunction<PFN_vkGetMemoryFdKHR>("vkGetMemoryFdKHR")(device, &info, &handle), "vkGetMemoryFdKHR");
        }
#endif
        return handle;
    }

    void share(const River& river) {

        auto& s = rivers.emplace_back();
        try {
            solver->create(river, s.state);

            for (std::size_t i = 0; i < 4; ++i) {
                s.at[i] = s.bytes;
                s.bytes += (s.state.vertices * kFloats[i] * sizeof(float) + 255u) & ~VkDeviceSize(255u);
            }
            VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external.handleTypes = kMemoryHandle;
            VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
            bufferInfo.size  = s.bytes;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            check(vkCreateBuffer(device, &bufferInfo, nullptr, &s.buffer), "vkCreateBuffer(river)");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, s.buffer, &requirements);
            VmaAllocationCreateInfo want{};
            want.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            std::uint32_t type = 0;
            check(vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &want, &type), "vmaFindMemoryTypeIndex(river)");

            // An allocation of its own; OpenGL is told the same on its side
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &flags};
            dedicated.buffer = s.buffer;
            VkExportMemoryAllocateInfo out{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
            out.handleTypes = kMemoryHandle;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &out};
            allocate.allocationSize  = requirements.size;
            allocate.memoryTypeIndex = type;
            check(vkAllocateMemory(device, &allocate, nullptr, &s.memory), "vkAllocateMemory(river)");
            check(vkBindBufferMemory(device, s.buffer, s.memory, 0), "vkBindBufferMemory(river)");

            VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            where.buffer        = s.buffer;
            const auto address  = vkGetBufferDeviceAddress(device, &where);
            s.state.outPosition = address + s.at[0];
            s.state.outNormal   = address + s.at[1];
            s.state.outWater    = address + s.at[2];
            s.state.outVelocity = address + s.at[3];

            VkExportSemaphoreCreateInfo exportable{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
            exportable.handleTypes = kSemaphoreHandle;
            const VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &exportable};
            check(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &s.vkDone), "vkCreateSemaphore(river)");
            check(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &s.glDone), "vkCreateSemaphore(river)");

            VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            commandInfo.commandPool        = pool;
            commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandInfo.commandBufferCount = static_cast<std::uint32_t>(kInFlight);
            check(vkAllocateCommandBuffers(device, &commandInfo, s.commands.data()), "vkAllocateCommandBuffers(river)");
            VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            for (auto& fence : s.fences) check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence(river)");

            while (gl.getError() != 0u) {}
            gl.createMemoryObjects(1, &s.glMemory);
            const int alone = 1;
            gl.memoryObjectParameteriv(s.glMemory, kGlDedicatedMemoryObject, &alone);
            gl.importMemory(s.glMemory, requirements.size, kGlHandle, exported(s, VK_NULL_HANDLE));
            gl.genBuffers(1, &s.glBuffer);
            gl.bindBuffer(kGlCopyReadBuffer, s.glBuffer);
            gl.bufferStorageMem(kGlCopyReadBuffer, static_cast<std::ptrdiff_t>(s.bytes), s.glMemory, 0);
            gl.bindBuffer(kGlCopyReadBuffer, 0);
            for (const auto& [semaphore, name] : {std::pair{s.vkDone, &s.glVkDone}, {s.glDone, &s.glGlDone}}) {
                gl.genSemaphores(1, name);
                gl.importSemaphore(*name, kGlHandle, exported(s, semaphore));
            }
            if (const unsigned error = gl.getError()) throw std::runtime_error("OpenGL refused Vulkan's memory with error " + std::to_string(error));
        } catch (...) {
            forget(std::prev(rivers.end()));
            throw;
        }
    }

    std::list<Shared>::iterator forget(std::list<Shared>::iterator it) {
        auto& s = *it;
        for (const auto fence : s.fences) {
            if (fence) vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        }
        gl.finish();
        if (s.glGlDone) gl.deleteSemaphores(1, &s.glGlDone);
        if (s.glVkDone) gl.deleteSemaphores(1, &s.glVkDone);
        if (s.glBuffer) gl.deleteBuffers(1, &s.glBuffer);
        if (s.glMemory) gl.deleteMemoryObjects(1, &s.glMemory);
#ifdef _WIN32
        for (const auto handle : s.handles) CloseHandle(handle);
#endif
        for (const auto fence : s.fences) {
            if (fence) vkDestroyFence(device, fence, nullptr);
        }
        if (s.commands[0]) vkFreeCommandBuffers(device, pool, static_cast<std::uint32_t>(kInFlight), s.commands.data());
        if (s.glDone) vkDestroySemaphore(device, s.glDone, nullptr);
        if (s.vkDone) vkDestroySemaphore(device, s.vkDone, nullptr);
        if (s.buffer) vkDestroyBuffer(device, s.buffer, nullptr);
        if (s.memory) vkFreeMemory(device, s.memory, nullptr);
        solver->destroy(s.state);
        return rivers.erase(it);
    }

    void solve(const River& river, const std::array<unsigned, 4>& buffers) {

        Shared* s = nullptr;
        for (auto it = rivers.begin(); it != rivers.end();) {
            const auto model = it->state.model.lock();
            if (model == river.impl()) s = &*it;
            if (model) ++it;
            else it = forget(it);
        }
        if (!s) {
            share(river);
            s = &rivers.back();
        }

        RiverSolver::takeWork(river, s->state);
        s->slot          = (s->slot + 1u) % kInFlight;
        const auto fence = s->fences[s->slot];
        const auto cb    = s->commands[s->slot];
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(river)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &begin), "vkBeginCommandBuffer(river)");
        const bool written = solver->record(cb, {&s->state});
        if (written) {
            // To the other API. It is not acquired back: the next frame writes all of it again.
            VkBufferMemoryBarrier2 release{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            release.srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            release.srcAccessMask       = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            release.srcQueueFamilyIndex = family;
            release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            release.buffer              = s->buffer;
            release.size                = VK_WHOLE_SIZE;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers    = &release;
            vkCmdPipelineBarrier2(cb, &dependency);
        }
        check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(river)");
        if (!written) return;

        check(vkResetFences(device, 1, &fence), "vkResetFences(river)");
        const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo               submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.waitSemaphoreCount   = s->first ? 0u : 1u;
        submit.pWaitSemaphores      = &s->glDone;
        submit.pWaitDstStageMask    = &waitStage;
        submit.commandBufferCount   = 1;
        submit.pCommandBuffers      = &cb;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores    = &s->vkDone;
        check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit(river)");
        s->first = false;

        gl.waitSemaphore(s->glVkDone, 1, &s->glBuffer, 0, nullptr, nullptr);
        gl.bindBuffer(kGlCopyReadBuffer, s->glBuffer);
        for (std::size_t i = 0; i < 4; ++i) {
            gl.bindBuffer(kGlCopyWriteBuffer, buffers[i]);
            gl.copyBufferSubData(kGlCopyReadBuffer, kGlCopyWriteBuffer, static_cast<std::ptrdiff_t>(s->at[i]), 0,
                                 static_cast<std::ptrdiff_t>(s->state.vertices * kFloats[i] * sizeof(float)));
        }
        gl.bindBuffer(kGlCopyReadBuffer, 0);
        gl.bindBuffer(kGlCopyWriteBuffer, 0);
        gl.signalSemaphore(s->glGlDone, 1, &s->glBuffer, 0, nullptr, nullptr);
        gl.flush();// or Vulkan may wait for a signal that is still queued here
    }
};

std::unique_ptr<RiverShare> RiverShare::create() {
    try {
        return std::unique_ptr<RiverShare>(new RiverShare(std::make_unique<Impl>()));
    } catch (const std::exception& e) {
        THREEPP_LOG(kLogInterop, Info) << "rivers are solved on the CPU: " << e.what();
        return nullptr;
    }
}

RiverShare::RiverShare(std::unique_ptr<Impl> impl): pimpl_(std::move(impl)) {}

RiverShare::~RiverShare() = default;

void RiverShare::solve(const River& river, const std::array<unsigned, 4>& buffers) {
    pimpl_->solve(river, buffers);
}
