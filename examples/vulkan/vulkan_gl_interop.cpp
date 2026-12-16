// A Vulkan compute shader waves a grid that the OpenGL renderer draws.
//
// The two APIs share device memory. Vulkan allocates a buffer it can export and
// the shader writes the vertices into it; OpenGL imports the same memory as a
// buffer of its own and copies it into the renderer's position and normal
// buffers. Nothing passes through the CPU. Two shared semaphores keep the two
// in step on the GPU:
//
//   Vulkan:  wait glDone -> dispatch -> signal vkDone
//   OpenGL:  wait vkDone -> copy     -> signal glDone
//
// The Vulkan side is compute only: no window, no swapchain and nothing of
// threepp's VulkanRenderer. It needs VK_KHR_external_memory and _semaphore, and
// GL_EXT_memory_object and GL_EXT_semaphore (Windows and Linux; macOS has no
// OpenGL side of this).
//
// --shot <file.png> [--frames N]  run without a window, save frame N, exit

#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/threepp.hpp"

#include <vulkan/vulkan.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#else
#define APIENTRY
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "threepp/renderers/vulkan/shaders/vulkan_gl_interop.comp.spv.h"

using namespace threepp;

// GLFW is part of threepp's link; this is all the example needs of it.
extern "C" void (*glfwGetProcAddress(const char* name))();
extern "C" int glfwExtensionSupported(const char* extension);

namespace {

    // What an exported object is called outside its API.
#ifdef _WIN32
    using OsHandle = HANDLE;
    constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr auto kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr const char* kVkExtensions[]{"VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32"};
    constexpr const char* kGlExtensions[]{"GL_EXT_memory_object", "GL_EXT_memory_object_win32",
                                          "GL_EXT_semaphore", "GL_EXT_semaphore_win32"};
    constexpr unsigned kGlHandle = 0x9587;// GL_HANDLE_TYPE_OPAQUE_WIN32_EXT
#else
    using OsHandle = int;
    constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr auto kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr const char* kVkExtensions[]{"VK_KHR_external_memory_fd", "VK_KHR_external_semaphore_fd"};
    constexpr const char* kGlExtensions[]{"GL_EXT_memory_object", "GL_EXT_memory_object_fd",
                                          "GL_EXT_semaphore", "GL_EXT_semaphore_fd"};
    constexpr unsigned kGlHandle = 0x9586;// GL_HANDLE_TYPE_OPAQUE_FD_EXT
#endif

    constexpr unsigned kGlCopyReadBuffer = 0x8F36;
    constexpr unsigned kGlCopyWriteBuffer = 0x8F37;
    constexpr unsigned kGlDedicatedMemoryObject = 0x9581;
    constexpr unsigned kGlDeviceUuid = 0x9597;
    constexpr unsigned kGlDriverUuid = 0x9598;

    using Uuid = std::array<std::uint8_t, VK_UUID_SIZE>;

    // The GL entry points used here, from the context that is current.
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
            for (const char* extension : kGlExtensions) {
                if (!glfwExtensionSupported(extension)) {
                    throw std::runtime_error(std::string("OpenGL lacks ") + extension);
                }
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

        // Which GPU and driver the context runs on, to pick the same in Vulkan.
        [[nodiscard]] Uuid deviceUuid() const {
            Uuid uuid{};
            getUnsignedBytei(kGlDeviceUuid, 0, uuid.data());
            return uuid;
        }

        [[nodiscard]] Uuid driverUuid() const {
            Uuid uuid{};
            getUnsignedBytev(kGlDriverUuid, uuid.data());
            return uuid;
        }
    };

    void check(VkResult result, const char* what) {
        if (result != VK_SUCCESS) {
            throw std::runtime_error(std::string(what) + " failed with VkResult " + std::to_string(result));
        }
    }

    // The Vulkan side: a compute-only device on the context's GPU, one shared
    // buffer, two shared semaphores and the wave pipeline.
    class WaveCompute {

    public:
        WaveCompute(const Uuid& glDevice, const Uuid& glDriver, std::uint32_t side, float spacing)
            : side_(side), spacing_(spacing), bytes_(VkDeviceSize{side} * side * 6 * sizeof(float)) {

            createDevice(glDevice, glDriver);
            createSharedBuffer();
            vkDone_ = createSharedSemaphore();
            glDone_ = createSharedSemaphore();
            createPipeline();
            createCommands();
        }

        WaveCompute(const WaveCompute&) = delete;
        WaveCompute& operator=(const WaveCompute&) = delete;

        ~WaveCompute() {
            vkDeviceWaitIdle(device_);
            vkDestroyFence(device_, fence_, nullptr);
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            vkDestroyPipeline(device_, pipeline_, nullptr);
            vkDestroyPipelineLayout(device_, layout_, nullptr);
            vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
            vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
            vkDestroySemaphore(device_, glDone_, nullptr);
            vkDestroySemaphore(device_, vkDone_, nullptr);
            vkDestroyBuffer(device_, buffer_, nullptr);
            vkFreeMemory(device_, memory_, nullptr);
            vkDestroyDevice(device_, nullptr);
            vkDestroyInstance(instance_, nullptr);
        }

        // Waits, on the GPU, until OpenGL is through with the buffer, writes the
        // grid as it is at `time` and signals vkDone. Every step() needs a
        // matching SharedInGl::copy, which signals what the next one waits for.
        void step(float time) {
            check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
            check(vkResetFences(device_, 1, &fence_), "vkResetFences");

            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(commands_, &begin), "vkBeginCommandBuffer");

            vkCmdBindPipeline(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
            vkCmdBindDescriptorSets(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
            const Push push{time, spacing_, side_};
            vkCmdPushConstants(commands_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            const std::uint32_t groups = (side_ + 7) / 8;
            vkCmdDispatch(commands_, groups, groups, 1);

            // Release the buffer to the other API. It is not acquired back: the
            // next dispatch overwrites all of it.
            VkBufferMemoryBarrier release{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            release.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            release.srcQueueFamilyIndex = family_;
            release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            release.buffer = buffer_;
            release.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 1, &release, 0, nullptr);
            check(vkEndCommandBuffer(commands_), "vkEndCommandBuffer");

            const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.waitSemaphoreCount = first_ ? 0 : 1;// OpenGL has signalled nothing yet
            submit.pWaitSemaphores = &glDone_;
            submit.pWaitDstStageMask = &waitStage;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &commands_;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = &vkDone_;
            check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
            first_ = false;
        }

        // Handles for the importer. A new one at every call.
        [[nodiscard]] OsHandle exportMemory() const {
#ifdef _WIN32
            VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
            info.memory = memory_;
            info.handleType = kMemoryHandle;
            const auto get = deviceFunction<PFN_vkGetMemoryWin32HandleKHR>("vkGetMemoryWin32HandleKHR");
#else
            VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
            info.memory = memory_;
            info.handleType = kMemoryHandle;
            const auto get = deviceFunction<PFN_vkGetMemoryFdKHR>("vkGetMemoryFdKHR");
#endif
            OsHandle handle{};
            check(get(device_, &info, &handle), "exporting the memory");
            return handle;
        }

        [[nodiscard]] OsHandle exportSemaphore(VkSemaphore semaphore) const {
#ifdef _WIN32
            VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
            info.semaphore = semaphore;
            info.handleType = kSemaphoreHandle;
            const auto get = deviceFunction<PFN_vkGetSemaphoreWin32HandleKHR>("vkGetSemaphoreWin32HandleKHR");
#else
            VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            info.semaphore = semaphore;
            info.handleType = kSemaphoreHandle;
            const auto get = deviceFunction<PFN_vkGetSemaphoreFdKHR>("vkGetSemaphoreFdKHR");
#endif
            OsHandle handle{};
            check(get(device_, &info, &handle), "exporting a semaphore");
            return handle;
        }

        [[nodiscard]] VkSemaphore vkDone() const { return vkDone_; }
        [[nodiscard]] VkSemaphore glDone() const { return glDone_; }
        // Bytes of vertices, and of the memory that holds them.
        [[nodiscard]] VkDeviceSize bytes() const { return bytes_; }
        [[nodiscard]] VkDeviceSize allocationSize() const { return allocationSize_; }
        [[nodiscard]] const std::string& deviceName() const { return name_; }

    private:
        // Mirrors the push constants of vulkan_gl_interop.comp.
        struct Push {
            float time, spacing;
            std::uint32_t side;
        };

        std::uint32_t side_;
        float spacing_;
        VkDeviceSize bytes_;
        VkDeviceSize allocationSize_ = 0;
        std::string name_;
        bool first_ = true;

        VkInstance instance_ = VK_NULL_HANDLE;
        VkPhysicalDevice physical_ = VK_NULL_HANDLE;
        VkDevice device_ = VK_NULL_HANDLE;
        std::uint32_t family_ = 0;
        VkQueue queue_ = VK_NULL_HANDLE;
        VkBuffer buffer_ = VK_NULL_HANDLE;
        VkDeviceMemory memory_ = VK_NULL_HANDLE;
        VkSemaphore vkDone_ = VK_NULL_HANDLE;
        VkSemaphore glDone_ = VK_NULL_HANDLE;
        VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
        VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
        VkDescriptorSet set_ = VK_NULL_HANDLE;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline pipeline_ = VK_NULL_HANDLE;
        VkCommandPool commandPool_ = VK_NULL_HANDLE;
        VkCommandBuffer commands_ = VK_NULL_HANDLE;
        VkFence fence_ = VK_NULL_HANDLE;

        template<class F>
        [[nodiscard]] F deviceFunction(const char* name) const {
            const auto function = reinterpret_cast<F>(vkGetDeviceProcAddr(device_, name));
            if (!function) throw std::runtime_error(std::string("Vulkan lacks ") + name);
            return function;
        }

        void createDevice(const Uuid& glDevice, const Uuid& glDriver) {
            VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            application.apiVersion = VK_API_VERSION_1_3;// the shader is SPIR-V 1.6
            VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            instanceInfo.pApplicationInfo = &application;
            check(vkCreateInstance(&instanceInfo, nullptr, &instance_), "vkCreateInstance");

            std::uint32_t count = 0;
            vkEnumeratePhysicalDevices(instance_, &count, nullptr);
            std::vector<VkPhysicalDevice> devices(count);
            vkEnumeratePhysicalDevices(instance_, &count, devices.data());
            for (const auto candidate : devices) {
                VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
                VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ids};
                vkGetPhysicalDeviceProperties2(candidate, &properties);
                if (std::memcmp(ids.deviceUUID, glDevice.data(), VK_UUID_SIZE) == 0 &&
                    std::memcmp(ids.driverUUID, glDriver.data(), VK_UUID_SIZE) == 0) {
                    physical_ = candidate;
                    name_ = properties.properties.deviceName;
                    break;
                }
            }
            if (!physical_) throw std::runtime_error("no Vulkan device is the OpenGL context's GPU");

            vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, families.data());
            while (family_ < count && !(families[family_].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family_;
            if (family_ == count) throw std::runtime_error("no compute queue");

            const float priority = 1.f;
            VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            queueInfo.queueFamilyIndex = family_;
            queueInfo.queueCount = 1;
            queueInfo.pQueuePriorities = &priority;
            VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
            deviceInfo.queueCreateInfoCount = 1;
            deviceInfo.pQueueCreateInfos = &queueInfo;
            deviceInfo.enabledExtensionCount = 2;
            deviceInfo.ppEnabledExtensionNames = kVkExtensions;
            check(vkCreateDevice(physical_, &deviceInfo, nullptr, &device_), "vkCreateDevice");
            vkGetDeviceQueue(device_, family_, 0, &queue_);
        }

        void createSharedBuffer() {
            VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external.handleTypes = kMemoryHandle;
            VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
            bufferInfo.size = bytes_;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            check(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer_), "vkCreateBuffer");

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, buffer_, &requirements);
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
            std::uint32_t type = 0;
            while (type < memory.memoryTypeCount &&
                   !((requirements.memoryTypeBits >> type & 1u) &&
                     (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) {
                ++type;
            }

            // An allocation of its own; OpenGL is told the same on its side.
            VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
            dedicated.buffer = buffer_;
            VkExportMemoryAllocateInfo exported{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
            exported.handleTypes = kMemoryHandle;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exported};
            allocate.allocationSize = allocationSize_ = requirements.size;
            allocate.memoryTypeIndex = type;
            check(vkAllocateMemory(device_, &allocate, nullptr, &memory_), "vkAllocateMemory");
            check(vkBindBufferMemory(device_, buffer_, memory_, 0), "vkBindBufferMemory");
        }

        [[nodiscard]] VkSemaphore createSharedSemaphore() const {
            VkExportSemaphoreCreateInfo exported{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
            exported.handleTypes = kSemaphoreHandle;
            VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &exported};
            VkSemaphore semaphore = VK_NULL_HANDLE;
            check(vkCreateSemaphore(device_, &info, nullptr, &semaphore), "vkCreateSemaphore");
            return semaphore;
        }

        void createPipeline() {
            VkDescriptorSetLayoutBinding binding{};
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo setLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            setLayoutInfo.bindingCount = 1;
            setLayoutInfo.pBindings = &binding;
            check(vkCreateDescriptorSetLayout(device_, &setLayoutInfo, nullptr, &setLayout_), "vkCreateDescriptorSetLayout");

            VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.setLayoutCount = 1;
            layoutInfo.pSetLayouts = &setLayout_;
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &range;
            check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &layout_), "vkCreatePipelineLayout");

            VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            moduleInfo.codeSize = sizeof(kWavesSpv);
            moduleInfo.pCode = kWavesSpv;
            VkShaderModule module = VK_NULL_HANDLE;
            check(vkCreateShaderModule(device_, &moduleInfo, nullptr, &module), "vkCreateShaderModule");

            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = layout_;
            const VkResult result = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline_);
            vkDestroyShaderModule(device_, module, nullptr);
            check(result, "vkCreateComputePipelines");

            VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
            VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            poolInfo.maxSets = 1;
            poolInfo.poolSizeCount = 1;
            poolInfo.pPoolSizes = &size;
            check(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_), "vkCreateDescriptorPool");

            VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            setInfo.descriptorPool = descriptorPool_;
            setInfo.descriptorSetCount = 1;
            setInfo.pSetLayouts = &setLayout_;
            check(vkAllocateDescriptorSets(device_, &setInfo, &set_), "vkAllocateDescriptorSets");

            VkDescriptorBufferInfo bufferInfo{buffer_, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = set_;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &bufferInfo;
            vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        }

        void createCommands() {
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = family_;
            check(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_), "vkCreateCommandPool");

            VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocate.commandPool = commandPool_;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(device_, &allocate, &commands_), "vkAllocateCommandBuffers");

            VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            check(vkCreateFence(device_, &fenceInfo, nullptr, &fence_), "vkCreateFence");
        }
    };

    // The OpenGL side: the same memory and semaphores, imported.
    class SharedInGl {

    public:
        SharedInGl(const Gl& gl, const WaveCompute& waves)
            : gl_(gl), half_(static_cast<std::ptrdiff_t>(waves.bytes() / 2)) {

            gl_.createMemoryObjects(1, &memory_);
            const int dedicated = 1;
            gl_.memoryObjectParameteriv(memory_, kGlDedicatedMemoryObject, &dedicated);
            gl_.importMemory(memory_, waves.allocationSize(), kGlHandle, keep(waves.exportMemory()));

            gl_.genBuffers(1, &buffer_);
            gl_.bindBuffer(kGlCopyReadBuffer, buffer_);
            gl_.bufferStorageMem(kGlCopyReadBuffer, static_cast<std::ptrdiff_t>(waves.bytes()), memory_, 0);

            vkDone_ = import(waves, waves.vkDone());
            glDone_ = import(waves, waves.glDone());

            if (const unsigned error = gl_.getError()) {
                throw std::runtime_error("importing into OpenGL failed with error " + std::to_string(error));
            }
        }

        SharedInGl(const SharedInGl&) = delete;
        SharedInGl& operator=(const SharedInGl&) = delete;

        ~SharedInGl() {
            gl_.finish();
            gl_.deleteSemaphores(1, &glDone_);
            gl_.deleteSemaphores(1, &vkDone_);
            gl_.deleteBuffers(1, &buffer_);
            gl_.deleteMemoryObjects(1, &memory_);
#ifdef _WIN32
            for (const auto handle : handles_) CloseHandle(handle);
#endif
        }

        // Waits, on the GPU, for the dispatch, copies its positions and normals
        // into the two buffers and hands the memory back.
        void copy(unsigned positions, unsigned normals) const {
            gl_.waitSemaphore(vkDone_, 1, &buffer_, 0, nullptr, nullptr);
            gl_.bindBuffer(kGlCopyReadBuffer, buffer_);
            gl_.bindBuffer(kGlCopyWriteBuffer, positions);
            gl_.copyBufferSubData(kGlCopyReadBuffer, kGlCopyWriteBuffer, 0, 0, half_);
            gl_.bindBuffer(kGlCopyWriteBuffer, normals);
            gl_.copyBufferSubData(kGlCopyReadBuffer, kGlCopyWriteBuffer, half_, 0, half_);
            gl_.signalSemaphore(glDone_, 1, &buffer_, 0, nullptr, nullptr);
            gl_.flush();// or Vulkan may wait for a signal that is still queued here
        }

    private:
        const Gl& gl_;
        std::ptrdiff_t half_;
        unsigned memory_ = 0;
        unsigned buffer_ = 0;
        unsigned vkDone_ = 0;
        unsigned glDone_ = 0;
        // Win32 handles stay open while the import is in use. The extension lets
        // them be closed right after importing, but on NVIDIA that left the
        // buffer reading zeros, with no GL error. An fd is GL's once imported.
        std::vector<OsHandle> handles_;

        OsHandle keep(OsHandle handle) {
            handles_.push_back(handle);
            return handle;
        }

        unsigned import(const WaveCompute& waves, VkSemaphore semaphore) {
            unsigned name = 0;
            gl_.genSemaphores(1, &name);
            gl_.importSemaphore(name, kGlHandle, keep(waves.exportSemaphore(semaphore)));
            return name;
        }
    };

    void run(const std::string& shot, int frames) {

        const bool capturing = !shot.empty();

        Canvas canvas(Canvas::Parameters()
                              .title("Vulkan compute, OpenGL draw")
                              .size(1280, 720)
                              .antialiasing(4)
                              .vsync(false)
                              .headless(capturing));
        GLRenderer renderer(canvas);
        renderer.toneMapping = ToneMapping::AgX;

        Scene scene;
        RGBELoader hdr;
        if (auto sky = hdr.load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
            scene.background = sky;
            scene.environment = sky;
        }

        constexpr std::uint32_t side = 512;// vertices along one edge
        constexpr float extent = 40.f;     // m
        const auto geometry = PlaneGeometry::create(extent, extent, side - 1, side - 1);
        geometry->rotateX(-math::PI / 2);
        const auto water = Mesh::create(geometry, MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                                                       .color(Color(0x0b3a46))
                                                                                       .roughness(0.15f)
                                                                                       .metalness(0.f)));
        water->frustumCulled = false;// the CPU's copy of the vertices stays flat
        scene.add(water);

        PerspectiveCamera camera(50, canvas.aspect(), 0.1f, 500);
        camera.position.set(-22, 8, 9);
        OrbitControls controls(camera, canvas);

        canvas.onWindowResize([&](WindowSize size) {
            camera.aspect = size.aspect();
            camera.updateProjectionMatrix();
            renderer.setSize(size);
        });

        // The first render uploads the geometry, so that its GL buffers exist.
        renderer.render(scene, camera);
        const auto positions = renderer.getGlBufferId(*geometry->getAttribute<float>("position"));
        const auto normals = renderer.getGlBufferId(*geometry->getAttribute<float>("normal"));
        if (!positions || !normals) throw std::runtime_error("the renderer made no buffers for the grid");

        const Gl gl;
        WaveCompute waves(gl.deviceUuid(), gl.driverUuid(), side, extent / static_cast<float>(side - 1));
        const SharedInGl shared(gl, waves);
        std::cout << "Vulkan compute on " << waves.deviceName() << ": " << side * side
                  << " vertices, drawn by OpenGL" << std::endl;

        Clock clock;
        int frame = 0;
        canvas.animate([&] {
            ++frame;
            waves.step(capturing ? static_cast<float>(frame) / 60.f : clock.getElapsedTime());
            shared.copy(*positions, *normals);
            renderer.render(scene, camera);

            if (capturing && frame == frames) {
                renderer.writeFramebuffer(shot);
                canvas.close();
            }
        });
    }

}// namespace

int main(int argc, char** argv) {

    std::string shot;
    int frames = 120;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--shot") == 0) shot = argv[++i];
        else if (std::strcmp(argv[i], "--frames") == 0) frames = std::stoi(argv[++i]);
    }

    try {
        run(shot, frames);
    } catch (const std::exception& e) {
        std::cerr << "vulkan_gl_interop: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
