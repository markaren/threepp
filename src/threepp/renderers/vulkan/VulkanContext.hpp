// VulkanContext — owns the Vulkan handles shared by every Vulkan-backed
// renderer / pipeline in threepp. Holds the instance, surface, physical
// device, logical device, queues, swapchain, and VMA allocator.
//
// Created once per VulkanRenderer; passed by reference into pipeline
// constructors. Recreated on swapchain-out-of-date (resize, minimize, etc.)
// via `recreateSwapchain()` which rebuilds chain + image views in place.

#ifndef THREEPP_VULKAN_CONTEXT_HPP
#define THREEPP_VULKAN_CONTEXT_HPP

#include "BackgroundPipelines.hpp"
#include "PipelineJobs.hpp"

#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// Every backend source that creates a shader module includes this header, so
// every vkCreateShaderModule of the backend goes through
// threeppVkCreateShaderModule (SpirvNoContraction.cpp). With
// vulkan::noContraction() off (NoContraction.hpp) that calls the real entry
// point with the caller's create info as given; on, it decorates the module's
// float arithmetic NoContraction first.
VkResult threeppVkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* createInfo,
                                     const VkAllocationCallbacks* allocator, VkShaderModule* module);
#define vkCreateShaderModule threeppVkCreateShaderModule

struct GLFWwindow;

namespace threepp::vulkan {

    class DxgiSwapchain;

    struct QueueFamilies {
        uint32_t graphics = UINT32_MAX;
        uint32_t present  = UINT32_MAX;
    };

    // A pipeline-cache file on disk: its size and its time of writing, zero
    // without one.
    struct CacheFileStamp {
        uint64_t bytes = 0;
        int64_t time = 0;
        bool operator==(const CacheFileStamp&) const = default;
    };

    class VulkanContext {

    public:
        // leaveDeviceAtExit: Canvas::Parameters::fastExit — the destructor skips
        // vkDestroyDevice and leaves device, surface and instance to process
        // exit (see ExitPolicy.hpp for why, and for the process-wide switch).
        //
        // requestedExtent: the size the canvas asked for. A headless canvas
        // renders at exactly that size, whatever the window system would grant
        // a window (see offscreen()).
        explicit VulkanContext(GLFWwindow* window, bool enableRayTracing, bool vsync = true,
                               bool preferHeadlessSurface = false, bool leaveDeviceAtExit = false,
                               VkExtent2D requestedExtent = {0, 0});
        ~VulkanContext();

        VulkanContext(const VulkanContext&) = delete;
        VulkanContext& operator=(const VulkanContext&) = delete;

        // Recreate swapchain and views (on resize / out-of-date).
        // Idle-waits on the device first; safe to call any time.
        void recreateSwapchain();
        // The size a headless canvas asks for now (its next recreate uses it).
        void setRequestedExtent(VkExtent2D extent) { requestedExtent_ = extent; }

        // Accessors --------------------------------------------------------
        VkInstance       instance() const { return instance_; }
        VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
        VkDevice         device() const { return device_; }
        VmaAllocator     allocator() const { return allocator_; }

        // Shared pipeline cache, loaded from disk at construction and saved at
        // destruction. Pass to every vkCreate{Graphics,Compute,RayTracing}
        // Pipelines call so repeat launches skip the (multi-second, esp. for
        // the deferred shade) cold pipeline compile. Purely an optimization —
        // the driver validates the on-disk blob against the device and it is
        // discarded if incompatible, so it can never affect correctness.
        VkPipelineCache pipelineCache() const { return pipelineCache_; }
        // Two more for the deferred shade, whose compiles are the long ones. A blob
        // can hold an entry the driver will not hand to this program: on
        // NVIDIA (621.14) it depends on the executable's NAME, and the Vulkan
        // tests fell in two groups. A cache holds one entry per pipeline, and
        // compiling into it neither replaces that entry nor changes the
        // cache's size, so such a program compiled at every launch.
        //   compiledCache(): what this run had to compile. Empty at start-up.
        //   secondCache(): the same of earlier runs, the newest first, kept in
        //   a file of its own beside the blob.
        // The save adds the compiles to the blob BEHIND what it holds and to
        // the second file AHEAD of what that holds (the first source wins an
        // entry both have). So the programs the blob serves keep it, the others
        // get theirs from the second file, and neither overwrites the other.
        // Programs that run at the same time share the two files. A save reads
        // what others have added since, and writes it with its own.
        VkPipelineCache secondCache() const { return secondCache_; }
        VkPipelineCache compiledCache() const { return compiledCache_; }
        // The keyed blob file the cache loads from and saves to (empty when
        // there is no temp directory).
        std::filesystem::path pipelineCacheFile() const;

        // Persist the cache during the run, not only at destruction. The
        // destructor save is the one a kill by PID never reaches, and killing
        // by PID is how this project measures, so a 95 s cold compile was
        // routinely paid and then thrown away. Called once per frame from the
        // renderer and throttled here: a size-only vkGetPipelineCacheData is
        // cheap, and the write happens only when that size has moved since the
        // last save, i.e. when a pipeline was genuinely compiled in this
        // process. The first check runs after the first frame, which is where
        // the startup compiles have all just landed. The write runs on a thread
        // of its own where shade variants compile on one
        // (backgroundShadeCompile()), so the picture does not stop for it.
        void savePipelineCacheIfChanged();
        // The same save, now and unthrottled (still a no-op when the size has
        // not moved): for a caller that has just compiled a batch on purpose.
        void savePipelineCacheNow() { savePipelineCache(/*wait*/ true); }

        // The start-up's pipelines, compiled side by side (PipelineJobs.hpp):
        // the renderer begins before its first pass and finishes after its last.
        PipelineJobs& pipelineJobs() { return pipelineJobs_; }

        // Shade variants compiled while frames keep drawing
        // (BackgroundPipelines.hpp), shared by the views.
        BackgroundPipelines& backgroundPipelines() { return backgroundPipelines_; }
        // Whether a shade variant first needed mid-run compiles there: on a
        // canvas that shows its frames. A headless one (films, tests, sensors)
        // compiles it where it is asked for, so every frame it reads back is
        // drawn with the kernel it asked for. THREEPP_VK_SHADE_BACKGROUND=0/1
        // overrides. The saves of the pipeline cache go by it too.
        bool backgroundShadeCompile() const { return backgroundShadeCompile_; }

        VkSurfaceKHR surface() const { return surface_; }
        VkQueue graphicsQueue() const { return graphicsQueue_; }
        VkQueue presentQueue() const { return presentQueue_; }
        const QueueFamilies& queueFamilies() const { return queueFamilies_; }

        VkSwapchainKHR     swapchain() const { return swapchain_; }
        VkFormat           swapchainFormat() const { return swapchainFormat_; }
        VkExtent2D         swapchainExtent() const { return swapchainExtent_; }
        const std::vector<VkImage>&     swapchainImages() const { return swapchainImages_; }
        const std::vector<VkImageView>& swapchainImageViews() const { return swapchainImageViews_; }
        // True when the surface allowed TRANSFER_SRC swapchain usage — the
        // precondition for every path that copies the presented image out
        // (readRGBPixels, scene capture). See createSwapchain.
        bool swapchainSupportsTransferSrc() const { return swapchainTransferSrc_; }
        // True when shaderStorageImageReadWithoutFormat was available and
        // enabled on the device — the precondition for a compute pass
        // imageLoad()-ing the BGRA8 swapchain through a format-less storage
        // image (GLSL has no bgra8 qualifier; rgba8 mismatches the view). The
        // event camera's Final source needs it; universal on desktop GPUs.
        bool storageImageReadWithoutFormat() const { return storageImageReadWithoutFormat_; }
        // depthClamp is enabled (the shadow-map pass pancakes the casters
        // behind a cascade's near plane onto it; without it the cascade's near
        // plane is pulled back instead).
        bool depthClampSupported() const { return depthClamp_; }
        // vkCmdDrawIndexedIndirectCount may be used (virtualized geometry).
        bool drawIndirectCountSupported() const { return drawIndirectCount_; }
        // A fragment shader may read what each of its triangle's vertices has (VK_KHR_fragment_shader_barycentric).
        bool fragmentBarycentricSupported() const { return fragmentBarycentric_; }

        bool rayTracingEnabled() const { return rayTracingEnabled_; }

        // True when this swapchain must never be presented to: a headless canvas
        // (nothing is displayed) that additionally asked for it via
        // THREEPP_VULKAN_SUPPRESS_PRESENT=1. Presenting to a hidden window costs
        // a host-side wait for the presented image's rendering to complete on
        // Windows/NVIDIA — 5.5-10.6 ms per frame, exactly the GPU frame
        // duration, so the CPU can never get a frame ahead. Off by default
        // because removing that stall measured SLOWER wherever GPU compute is
        // co-resident; see the derivation and the numbers at the assignment in
        // the constructor, and acquireOrReuseSwapchainImage (VulkanCoreFrame)
        // for what replaces the acquire/present cycle when it is on.
        bool presentSuppressed() const { return presentSuppressed_; }

        // True for a headless canvas whose driver has no
        // VK_EXT_headless_surface (Windows/NVIDIA): the "swapchain" is then a
        // ring of ordinary images this context owns, one per frame in flight,
        // at the size the canvas asked for. It used to be a real swapchain on
        // a hidden window, whose size the window system clamps to the desktop
        // (3840x2160 came back 3840x1181, silently). No surface image is ever
        // acquired or presented: presentSuppressed() is always true, image i
        // belongs to frame slot i. Where there is no window system either
        // (GLFW Null platform with NVIDIA's Linux driver) the same ring runs
        // with no VkSurfaceKHR and no swapchain extension: surface() is null.
        bool offscreen() const { return offscreen_; }
        // Set for a canvas with vsync in a window on Windows: its frames reach
        // the screen through DXGI (DxgiSwapchain.hpp has the reason), and there
        // is no Vulkan swapchain. Null otherwise, also where DXGI could not be
        // had. THREEPP_VULKAN_DXGI=0 asks for the Vulkan swapchain, for a tool
        // that needs to see one (RenderDoc) or to compare the two.
        DxgiSwapchain* dxgi() const { return dxgi_.get(); }
        // The images are this context's own, one per frame in flight: nothing
        // is acquired, and image i belongs to frame slot i.
        bool ownImages() const { return offscreen_ || dxgi_ != nullptr; }
        // The layout a finished frame's image rests in between frames:
        // PRESENT_SRC for a swapchain image, GENERAL for one of our own
        // (PRESENT_SRC is only for presentable images).
        VkImageLayout presentLayout() const {
            return ownImages() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        }
        // For the barrier that ends a frame's work on its image, and the one
        // that starts work on a finished frame: what is shown through DXGI
        // belongs to Direct3D in between. A frame that begins with a barrier
        // from UNDEFINED needs neither: it asks for nothing the image held.
        void releaseImage(VkImageMemoryBarrier2& barrier) const {
            if (!dxgi_) return;
            barrier.srcQueueFamilyIndex = queueFamilies_.graphics;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        }
        void takeBackImage(VkImageMemoryBarrier2& barrier) const {
            if (!dxgi_) return;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            barrier.dstQueueFamilyIndex = queueFamilies_.graphics;
        }

        // VK_KHR_ray_query plus acceleration structures: inline rays from
        // compute for shadows, GI, reflections, refraction and fog. False on a
        // device without them (or with THREEPP_VULKAN_NO_RT=1); the renderer
        // then builds no acceleration structures and shades with the
        // no-ray-query shader variants, where every ray misses. Always equal
        // to rayTracingEnabled(): the context runs one mode, not two.
        bool rayQuerySupported() const {
            return rayQuerySupported_;
        }

        // Pipeline stage and access bits that name ray tracing, for barriers.
        // A barrier may name them only on a device with ray tracing enabled.
        // Without it the ray-tracing shader stage becomes the compute stage
        // (the traced effects run as compute shaders there) and the
        // acceleration-structure build stage and accesses become none. With ray
        // tracing they are the plain constants, so the recorded barriers do not
        // change.
        VkPipelineStageFlagBits rtShaderStage() const {
            return rayTracingEnabled_ ? VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                                      : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        }
        VkPipelineStageFlags2 rtShaderStage2() const {
            return rayTracingEnabled_ ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                                      : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        }
        VkPipelineStageFlags2 asBuildStage2() const {
            return rayTracingEnabled_ ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                                      : VK_PIPELINE_STAGE_2_NONE;
        }
        VkAccessFlags2 asReadAccess2() const {
            return rayTracingEnabled_ ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : VK_ACCESS_2_NONE;
        }
        VkAccessFlags2 asWriteAccess2() const {
            return rayTracingEnabled_ ? VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR : VK_ACCESS_2_NONE;
        }

        // Exportable external memory (VK_KHR_external_memory_win32 / _fd) —
        // lets device-local buffers be shared zero-copy with CUDA (PhysX
        // soft-body tet positions). Optional; everything falls back to the
        // host-visible upload path without it.
        bool externalMemorySupported() const {
            return externalMemorySupported_;
        }

        // VK_KHR_pipeline_executable_properties — the DRIVER's own report of a
        // pipeline's register count / scratch (spill) usage / occupancy, which
        // is the only trustworthy way to tell whether a shader change moved
        // occupancy rather than just wall-clock. Opt-in via
        // THREEPP_VULKAN_PIPELINE_STATS=1 because capturing statistics forces
        // pipelines to be compiled with an extra flag (and defeats the pipeline
        // cache), so it is a diagnostic mode, not something to leave on.
        bool pipelineStatsEnabled() const {
            return pipelineStatsEnabled_;
        }

        // Print every executable's statistics for `pipe` to stdout, tagged with
        // `label`. No-op unless pipelineStatsEnabled(). Call right after
        // pipeline creation.
        void dumpPipelineStats(VkPipeline pipe, const char* label) const;

        // One statistic of `pipe`'s first executable, by its driver-given name
        // ("Register Count" on NVIDIA), as an integer; -1 when statistics are
        // off or the driver reports no integer statistic of that name.
        int64_t pipelineStat(VkPipeline pipe, const char* name) const;

        // Attach a debug-utils name to a Vulkan object so validation messages
        // and RenderDoc / Nsight reports identify it by label instead of by
        // raw uint64 handle. No-op when validation is off (the EXT extension
        // isn't loaded). Cheap; safe to call from any image-creation helper.
        void setObjectName(VkImage image, const char* name) const;
        void setObjectName(VkImageView view, const char* name) const;
        void setObjectName(VkBuffer buffer, const char* name) const;

        // Ray-tracing pipeline properties. Only valid when rayTracingEnabled().
        // Needed by callers building Shader Binding Tables.
        const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& rtPipelineProperties() const {
            return rtPipelineProperties_;
        }

        // KHR ray-tracing entry points loaded via vkGetDeviceProcAddr at
        // device creation. All members are non-null only when
        // rayTracingEnabled() is true.
        struct RtFunctions {
            PFN_vkCreateAccelerationStructureKHR        createAccelerationStructure        = nullptr;
            PFN_vkDestroyAccelerationStructureKHR       destroyAccelerationStructure       = nullptr;
            PFN_vkGetAccelerationStructureBuildSizesKHR getAccelerationStructureBuildSizes = nullptr;
            PFN_vkCmdBuildAccelerationStructuresKHR     cmdBuildAccelerationStructures     = nullptr;
            PFN_vkGetAccelerationStructureDeviceAddressKHR
                                                        getAccelerationStructureDeviceAddress = nullptr;
            PFN_vkCreateRayTracingPipelinesKHR          createRayTracingPipelines          = nullptr;
            PFN_vkGetRayTracingShaderGroupHandlesKHR    getRayTracingShaderGroupHandles    = nullptr;
            PFN_vkCmdTraceRaysKHR                       cmdTraceRays                       = nullptr;
            // BLAS compaction (the compacted-size query and the compacting
            // copy). Optional: null when the driver does not resolve them,
            // and the renderer then leaves every static BLAS uncompacted.
            PFN_vkCmdWriteAccelerationStructuresPropertiesKHR
                                                        cmdWriteAccelerationStructuresProperties = nullptr;
            PFN_vkCmdCopyAccelerationStructureKHR       cmdCopyAccelerationStructure       = nullptr;
        };
        const RtFunctions& rt() const { return rt_; }

    private:
        GLFWwindow* window_ = nullptr;

        VkInstance               instance_       = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
        VkSurfaceKHR             surface_        = VK_NULL_HANDLE;
        VkPhysicalDevice         physicalDevice_ = VK_NULL_HANDLE;
        VkDevice                 device_         = VK_NULL_HANDLE;
        VmaAllocator             allocator_      = VK_NULL_HANDLE;

        QueueFamilies queueFamilies_{};
        VkQueue graphicsQueue_ = VK_NULL_HANDLE;
        VkQueue presentQueue_  = VK_NULL_HANDLE;

        VkSwapchainKHR           swapchain_       = VK_NULL_HANDLE;
        VkFormat                 swapchainFormat_ = VK_FORMAT_UNDEFINED;
        VkExtent2D               swapchainExtent_{};
        std::vector<VkImage>     swapchainImages_;
        std::vector<VkImageView> swapchainImageViews_;
        bool                     swapchainTransferSrc_ = false;
        bool                     storageImageReadWithoutFormat_ = false;
        bool                     depthClamp_ = false;
        bool                     drawIndirectCount_ = false;
        bool                     fragmentBarycentric_ = false;

        bool vsync_ = true;// DXGI or FIFO when true, else MAILBOX/IMMEDIATE (see createSwapchain)
        bool dxgiWanted_ = false;// try DXGI first (see dxgi())
        std::unique_ptr<DxgiSwapchain> dxgi_;
        bool headlessSurface_ = false;// VK_EXT_headless_surface instead of a window surface
        bool presentSuppressed_ = false;// opt-in headless mode: acquire once per slot, never present
        bool offscreen_ = false;        // headless without VK_EXT_headless_surface: own image ring
        bool surfaceless_ = false;      // offscreen with no window system: no surface, no swapchain extension
        VkExtent2D requestedExtent_{0, 0};// the canvas's requested size (headless sizing)
        std::vector<VmaAllocation> offscreenAllocs_;// the offscreen ring's memory, by image
        bool rayTracingEnabled_ = false;
        bool rayQuerySupported_ = false;
        bool externalMemorySupported_ = false;
        bool pipelineStatsEnabled_ = false;
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtPipelineProperties_{};
        RtFunctions rt_{};
        // Non-null only when VK_EXT_debug_utils is enabled (i.e. validation
        // is on). Loaded via vkGetDeviceProcAddr at device creation.
        PFN_vkSetDebugUtilsObjectNameEXT setObjectNameFn_ = nullptr;

        VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
        VkPipelineCache secondCache_ = VK_NULL_HANDLE;
        VkPipelineCache compiledCache_ = VK_NULL_HANDLE;
        PipelineJobs pipelineJobs_;
        BackgroundPipelines backgroundPipelines_;
        bool backgroundShadeCompile_ = false;
        // pipelineCache_'s and compiledCache_'s sizes at the last successful
        // save (or keyed load), so a save is skipped when the driver reports
        // the same ones back.
        size_t savedPipelineCacheBytes_ = 0;
        size_t savedCompiledCacheBytes_ = 0;
        size_t emptyCacheBytes_ = 0;// compiledCache_ with nothing in it
        // The two files as they were when this program held all that was in
        // them. A save reads a file that has changed since.
        CacheFileStamp heldBlobFile_, heldSecondFile_;
        size_t pipelineCacheCapBytes_ = 0;// the size cap at the start
        struct CacheSave;
        std::unique_ptr<CacheSave> cacheSave_;// the one that runs in the background
        uint32_t pipelineCacheTick_ = 0;
        bool leaveDeviceAtExit_ = false;

        void createInstance(bool enableValidation);
        void createDebugMessenger();
        void createSurface();
        void pickPhysicalDevice();
        void createLogicalDevice();
        void createAllocator();
        // Load the on-disk pipeline cache (validated against this device) at
        // startup; persist it back to disk at shutdown.
        void createPipelineCache();
        // On this thread. `wait`: for another program that has the files. Without
        // it nothing is written while one has.
        void savePipelineCache(bool wait);
        // What a save has to write, or null when nothing has been compiled since
        // the last. `apart`: it runs while this thread goes on compiling.
        std::unique_ptr<CacheSave> prepareCacheSave(bool apart) const;
        void takeCacheSave(const CacheSave& save);
        // Takes over the save in the background. False while it runs (without
        // `wait`), and when it can no longer end.
        bool collectCacheSave(bool wait);
        void createSwapchain();
        bool createDxgiSwapchain();
        void createSwapchainImageViews();
        void destroySwapchainResources();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_CONTEXT_HPP
