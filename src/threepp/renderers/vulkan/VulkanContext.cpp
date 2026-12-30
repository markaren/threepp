#include "VulkanContext.hpp"

#include "threepp/renderers/vulkan/ValidationReport.hpp"

// kFramesInFlight: the suppressed-present swapchain must be deep enough for the
// frame loop to keep one acquired image per in-flight slot (see createSwapchain).
#include "VulkanImplCommon.hpp"
#include "DxgiSwapchain.hpp"
#include "EnvKnob.hpp"
#include "StartupTiming.hpp"
#include "VulkanLog.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include "threepp/renderers/vulkan/ExitPolicy.hpp"
#include "threepp/utils/FileLock.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

// For the process id that makes each pipeline-cache temp file unique. <process.h>
// and <unistd.h> are the two smallest headers that declare it; windows.h is not
// dragged into this TU for one integer.
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace threepp::vulkan {

    // VulkanResources.hpp (not included here: its check() collides with this
    // file's own). Registers the view for the render graph's descriptor shadow.
    VkResult createImageView(VkDevice device, const VkImageViewCreateInfo* info,
                             const VkAllocationCallbacks* allocator, VkImageView* view);
    // Also there: the small pipeline a new device compiles first.
    void primeShaderCompiler(VkPhysicalDevice physicalDevice, VkDevice device);

#if defined(THREEPP_WITH_DLSS)
    // Defined in DlssUpscaler.cpp (free function so this TU doesn't pull in
    // DlssUpscaler.hpp → VulkanResources.hpp, whose check() helper collides
    // with this file's local one).
    std::vector<const char*> dlssRequiredDeviceExtensions();
#endif

    namespace {

        constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

        constexpr std::array<const char*, 1> kBaseDeviceExtensions{
                VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        };

        constexpr std::array<const char*, 4> kRayTracingExtensions{
                VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
        };

        bool hasInstanceLayer(const char* name) {
            uint32_t n = 0;
            vkEnumerateInstanceLayerProperties(&n, nullptr);
            std::vector<VkLayerProperties> layers(n);
            vkEnumerateInstanceLayerProperties(&n, layers.data());
            for (const auto& l : layers) {
                if (std::strcmp(l.layerName, name) == 0) return true;
            }
            return false;
        }

        bool hasInstanceExtension(const char* name) {
            uint32_t n = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> exts(n);
            vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        }

        std::vector<VkExtensionProperties> deviceExtensions(VkPhysicalDevice dev) {
            uint32_t n = 0;
            vkEnumerateDeviceExtensionProperties(dev, nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> exts(n);
            vkEnumerateDeviceExtensionProperties(dev, nullptr, &n, exts.data());
            return exts;
        }

        bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        }

        // Validation tally behind threepp/renderers/vulkan/ValidationReport.hpp.
        //
        // Process-wide and atomic rather than VulkanContext members, for two
        // reasons: the layer reports instance-level violations before any context
        // exists (and object-lifetime ones after one is destroyed), and the
        // messenger callback is a C function pointer the loader may invoke from
        // whichever thread made the offending call.
        std::atomic<std::uint32_t> gValidationErrors{0};
        std::atomic<std::uint32_t> gValidationWarnings{0};
        std::atomic<bool>          gValidationActive{false};

        // THREEPP_VULKAN_STRICT_VALIDATION — turn a counted error into a nonzero
        // process exit, so every Vulkan-backed executable becomes a validation
        // gate with no edit of its own.
        //
        // Checked at normal termination rather than inside the callback, which
        // runs in the loader with a Vulkan call on the stack: throwing from there
        // would unwind through C frames, and aborting there would lose every
        // message after the first. Deferring costs nothing — the frames that
        // follow a violation are worth seeing, and often name the resource that
        // the first message only hinted at.
        void strictValidationExitCheck() {
            const auto errs  = gValidationErrors.load();
            const auto warns = gValidationWarnings.load();
            if (errs == 0) {
                THREEPP_LOG(kLogValidation, Info) << "strict validation: clean (" << warns << " warning(s))";
                return;
            }
            THREEPP_LOG(kLogValidation, Error) << "strict validation FAILED: " << errs
                                               << " validation error(s), " << warns << " warning(s). "
                                               << "Exiting " << kStrictValidationExitCode
                                               << " (THREEPP_VULKAN_STRICT_VALIDATION is set).";
            std::cerr.flush();
            std::cout.flush();
            // _Exit, not exit: this IS an atexit handler, so exit() here would
            // re-enter termination. Streams are flushed by hand just above,
            // since _Exit does not.
            std::_Exit(kStrictValidationExitCode);
        }

        VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
                VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                VkDebugUtilsMessageTypeFlagsEXT type,
                const VkDebugUtilsMessengerCallbackDataEXT* data,
                void*) {
            if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
                // Known third-party noise: FidelityFX FSR 3.1's own SPIR-V
                // declares its luma-history storage image Rgba8 while its own
                // runtime allocates it R16G16B16A16_SFLOAT
                // (Undefined-Value-StorageImage-FormatMismatch-ImageView, once
                // per FSR dispatch). Both sides live inside
                // amd_fidelityfx_vk.dll, so it is not fixable here and no
                // first-party code is involved — the resource name appears
                // nowhere outside that DLL, which is what makes this filter
                // safe. Drop it so validation output stays readable on FSR
                // runs. Note the layer's duplicate_message_limit still counts
                // the suppressed reports; a first-party instance of the same
                // VUID would surface among the first few reports regardless.
                if (data->pMessage && std::strstr(data->pMessage, "rw_luma_history")) {
                    return VK_FALSE;
                }
                // Counted AFTER the third-party filter above, so suppressed noise
                // cannot fail a gate, and BEFORE the print, so a message that is
                // counted is always also visible.
                //
                // An ERROR counts only when it carries the VALIDATION message
                // type — i.e. it is a spec violation. The messenger also hears
                // GENERAL-type errors, which describe the ENVIRONMENT rather
                // than this code: the instance-creation messenger surfaced the
                // loader failing to open a stale third-party layer manifest
                // (Rockstar's SocialClubVulkanLayer.json, registered but
                // deleted) the first time it ran. Gating on those would make
                // the verdict depend on which machine ran it. They are tallied
                // as warnings, so they stay visible without being fatal.
                const bool isSpecViolation =
                        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0 &&
                        (type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0;
                if (isSpecViolation) {
                    gValidationErrors.fetch_add(1, std::memory_order_relaxed);
                } else {
                    gValidationWarnings.fetch_add(1, std::memory_order_relaxed);
                }
                if (isSpecViolation) {
                    THREEPP_LOG(kLogValidation, Error) << data->pMessage;
                } else {
                    THREEPP_LOG(kLogValidation, Warn) << data->pMessage;
                }
            }
            return VK_FALSE;
        }

        void check(VkResult r, const char* what) {
            if (r != VK_SUCCESS) {
                throw std::runtime_error(std::string("[VulkanContext] ") + what + " failed: " + std::to_string(r));
            }
        }

        // One definition of what the messenger listens to, used twice: chained
        // into VkInstanceCreateInfo::pNext (covering vkCreateInstance /
        // vkDestroyInstance, which run before/after the persistent messenger
        // exists) and passed to vkCreateDebugUtilsMessengerEXT for everything in
        // between. Keeping them the same struct matters — a severity added
        // in one place but not the other would make instance-time coverage
        // silently diverge from runtime coverage.
        VkDebugUtilsMessengerCreateInfoEXT debugMessengerCreateInfo() {
            VkDebugUtilsMessengerCreateInfoEXT ci{};
            ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            ci.messageSeverity =
                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            ci.messageType =
                    VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                    VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            ci.pfnUserCallback = debugCallback;
            return ci;
        }

    }// namespace

    namespace {
        std::atomic<bool> g_processExiting{false};
    }

    // One save of the pipeline cache, with all it needs, so that run() may be
    // called on another thread. Defined up here for the constructor and the
    // destructor, which own one.
    struct VulkanContext::CacheSave {
        VkDevice device = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties props{};
        std::filesystem::path blob;
        size_t capBytes = 0;
        std::chrono::milliseconds lockWait{0};
        // pipelineCache_, secondCache_, and compiledCache_ or a copy of it (null
        // when the run has compiled nothing for it).
        VkPipelineCache loaded = VK_NULL_HANDLE;
        VkPipelineCache second = VK_NULL_HANDLE;
        VkPipelineCache compiled = VK_NULL_HANDLE;
        bool ownsCompiled = false;
        bool compiledIsNew = false;// since the last save: the second file is written too
        // The sizes it was prepared at.
        size_t loadedBytes = 0;
        size_t compiledBytes = 0;

        // In and out: heldBlobFile_ and heldSecondFile_.
        CacheFileStamp heldBlob, heldSecond;
        bool written = false;
        std::atomic<bool> done{false};
        std::thread thread;

        void run() noexcept;

    private:
        bool write();
    };

    void setProcessExiting(bool exiting) { g_processExiting.store(exiting); }
    bool processExiting() { return g_processExiting.load(); }

    VulkanContext::VulkanContext(GLFWwindow* window, bool enableRayTracing, bool vsync,
                                 bool preferHeadlessSurface, bool leaveDeviceAtExit,
                                 VkExtent2D requestedExtent)
        : window_(window), vsync_(vsync), leaveDeviceAtExit_(leaveDeviceAtExit),
          requestedExtent_(requestedExtent) {

        // Surface mode. A headless canvas prefers VK_EXT_headless_surface: the
        // swapchain and frame loop run unmodified, but the surface has no
        // window behind it, so no display server is needed — the requirement
        // that actually matters on cloud GPU instances, where a window surface
        // either can't be created at all (no X server) or lands on an X server
        // the GPU cannot present to (Xvfb). Mesa has it, NVIDIA's drivers do
        // not; when an ICD lacks it, fall back to the hidden-window
        // surface where a window system exists. Where none does (GLFW Null
        // platform: a compute node with NVIDIA's Linux driver, which has no
        // VK_EXT_headless_surface), run with no surface at all: the offscreen
        // image ring below never needed one.
        bool hiddenWindowFallback = false;
        if (preferHeadlessSurface) {
#ifdef GLFW_PLATFORM// 3.4+
            const bool haveWindowSystem = glfwGetPlatform() != GLFW_PLATFORM_NULL;
#else
            // GLFW before 3.4 has no Null platform, so glfwInit having succeeded
            // means a window system is there (see initGLfw in Canvas.cpp).
            const bool haveWindowSystem = true;
#endif
            if (hasInstanceExtension(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME)) {
                headlessSurface_ = true;
            } else if (haveWindowSystem) {
                // The window surface still picks the device and its queues;
                // the frames go to images this context owns, at the size the
                // canvas asked for (a window's size is the window system's to
                // clamp, a 3840x2160 headless canvas got 3840x1181).
                hiddenWindowFallback = true;
                offscreen_           = true;
                THREEPP_LOG(kLogDevice, Debug) << "VK_EXT_headless_surface is not available; "
                                                  "the headless canvas renders into offscreen images";
            } else {
                offscreen_   = true;
                surfaceless_ = true;
                THREEPP_LOG(kLogDevice, Debug) << "VK_EXT_headless_surface is not available and there is no "
                                                  "window system; the headless canvas renders into offscreen "
                                                  "images with no surface";
            }
        }

        // ── THREEPP_VULKAN_SUPPRESS_PRESENT: on by default for the hidden-window
        // fallback, opt-in for a real headless surface ──────────────────────
        // A headless canvas displays nothing, so it has nothing to present: its
        // swapchain is only an image ring for the frame loop and the capture
        // paths. Presenting anyway is NOT free. On Windows/NVIDIA,
        // vkQueuePresentKHR to a hidden (never-composited) window performs a
        // HOST-side wait for the presented image's rendering to complete, so the
        // CPU cannot get a frame ahead of the GPU. Measured on an RTX 4070 with
        // the granular-conveyor bench: frame.K3_present tracks gpuTotalMs 1:1
        // (5.5 ms at 2k grains, 10.6 ms at 78.4k), is unaffected by swapchain
        // image count (3 vs 8), moves wholesale into an explicit pre-present
        // fence wait when one is added, and vanishes (0.22 ms) the moment the
        // same window is shown. MAILBOX and IMMEDIATE behave identically; FIFO
        // does not block but pins the loop to the refresh rate, which is exactly
        // what vsync=off exists to escape. So no present mode is a fix — the
        // only fix is not presenting, which is what this flag does.
        //
        // It is OFF by default because removing the stall MEASURED SLOWER on
        // every population of that bench: 25k 68.0→62.9 fps, 50k 49.8→46.1, 78.4k
        // 34.2→30.1 (N=5 interleaved). The stall was doing unintended work — it
        // kept the app's PhysX GPU (CUDA) step from overlapping the Vulkan
        // command buffer, and when the CPU is freed to run ahead the two
        // time-slice on the same device instead: the whole-command-buffer GPU
        // span inflates 10.8→17.6 ms at 78.4k for identical graphics work (the
        // same effect as feedback_vulkan_async_same_family_timeslice).
        //
        // A frame loop with NO co-resident GPU compute has nothing to time-slice
        // against, and there it is the win the stall's size predicts:
        // VulkanMultiView_test --bench (headless, vsync off, pure renderer, N=5
        // interleaved) goes 1.419→1.144 ms/frame with no secondary views (-19%)
        // and 4.458→4.000 with three (-10%), with no overlap between the two
        // groups' samples. So this is a real capability with a real cost, and
        // which it is depends on the caller's GPU tenancy — hence a flag rather
        // than a default either way.
        //
        // That held until the exit was measured (2026-10-10). A present to a
        // window the compositor never shows does not complete; the driver
        // holds it for a deadline of ~23 s and vkDestroyDevice waits that out
        // (22-35 s on an RTX 4070 after 20 frames at 640x360 or 4 at
        // 1280x720; 31 ms with presents suppressed; sleeping 10 s before exit
        // took 10 s off the wait, so it is a deadline, not work). Every
        // headless run on Windows/NVIDIA — every capture batch and film —
        // paid it. So for the hidden-window fallback, where there is provably
        // nothing to present to, presents are suppressed unless the variable
        // says "0"; a real headless surface keeps the opt-in, since its
        // presents complete and the tenancy argument above still applies.
        presentSuppressed_ = false;
        if (offscreen_) {
            // Offscreen images are not presentable: there is nothing to
            // present, whatever the variable says.
            presentSuppressed_ = true;
        } else if (preferHeadlessSurface) {
            presentSuppressed_ = env::flag("THREEPP_VULKAN_SUPPRESS_PRESENT", hiddenWindowFallback);
            if (presentSuppressed_) {
                THREEPP_LOG(kLogDevice, Debug) << "presents suppressed (headless canvas): the frame "
                                                  "loop pins one swapchain image per in-flight slot";
            }
        }

#ifdef _WIN32
        dxgiWanted_ = vsync_ && !preferHeadlessSurface && env::flag("THREEPP_VULKAN_DXGI", true);
#endif

        // Validation defaults on in debug builds and off elsewhere, but
        // THREEPP_VULKAN_VALIDATION overrides either way ("0" forces off, any
        // other value forces on). Without the override, RelWithDebInfo — the
        // build everyone actually runs — could never report a VUID, so spec
        // violations went unnoticed there. Forcing the layer on at the
        // loader level (VK_LOADER_LAYERS_ENABLE=*validation*) is not a
        // substitute: the app then still skips VK_EXT_DEBUG_UTILS, which costs
        // the messenger callback and every setObjectName() label, leaving bare
        // handles in the layer's output.
        bool wantValidation =
#ifndef NDEBUG
                true;
#else
                false;
#endif
        wantValidation = env::flag("THREEPP_VULKAN_VALIDATION", wantValidation);
        const bool enableValidation = wantValidation && hasInstanceLayer(kValidationLayer);
        if (wantValidation && !enableValidation) {
            THREEPP_LOG(kLogValidation, Warn) << kValidationLayer << " is not installed; running without validation";
        }
        rayTracingEnabled_ = enableRayTracing;

        // A step below that throws leaves this object unconstructed, so the
        // destructor never runs: release what the steps before it made, newest
        // first, or a caller that catches the error (and falls back to another
        // renderer) keeps an instance and a device alive for good. The
        // destructor's order, without its pipeline-cache save (nothing was
        // compiled) and without leaving the device to process exit (the
        // process goes on).
        struct Unwind {
            VulkanContext& c;
            bool armed = true;
            ~Unwind() {
                if (!armed) return;
                if (c.device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(c.device_);
                c.destroySwapchainResources();
                c.dxgi_.reset();
                if (c.allocator_ != VK_NULL_HANDLE) vmaDestroyAllocator(c.allocator_);
                if (c.pipelineCache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(c.device_, c.pipelineCache_, nullptr);
                if (c.secondCache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(c.device_, c.secondCache_, nullptr);
                if (c.compiledCache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(c.device_, c.compiledCache_, nullptr);
                if (c.device_ != VK_NULL_HANDLE) vkDestroyDevice(c.device_, nullptr);
                if (c.surface_ != VK_NULL_HANDLE) vkDestroySurfaceKHR(c.instance_, c.surface_, nullptr);
                if (c.debugMessenger_ != VK_NULL_HANDLE) {
                    auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(
                            c.instance_, "vkDestroyDebugUtilsMessengerEXT"));
                    if (fn) fn(c.instance_, c.debugMessenger_, nullptr);
                }
                if (c.instance_ != VK_NULL_HANDLE) vkDestroyInstance(c.instance_, nullptr);
            }
        } unwind{*this};

        startupMark("context: begin");
        createInstance(enableValidation);
        startupMark("context: instance");
        if (enableValidation) {
            createDebugMessenger();
            gValidationActive.store(true);

            // Strict mode is armed here rather than at the env read above so it
            // can never be armed without a messenger to feed it: a process that
            // asked for strict validation but got no layer must not exit 0 as if
            // it had been checked. validationActive() is what tells a caller the
            // difference, and the arming message says which of the two happened.
            if (env::flag("THREEPP_VULKAN_STRICT_VALIDATION")) {
                static std::once_flag once;
                std::call_once(once, [] { std::atexit(strictValidationExitCheck); });
                THREEPP_LOG(kLogValidation, Info) << "strict validation armed: any validation error exits "
                                                  << kStrictValidationExitCode << " at termination";
            }
        } else if (env::flag("THREEPP_VULKAN_STRICT_VALIDATION")) {
            THREEPP_LOG(kLogValidation, Warn) << "THREEPP_VULKAN_STRICT_VALIDATION is set, but the validation layer "
                                                 "is not active, so nothing is checked";
        }
        createSurface();
        startupMark("context: surface");
        pickPhysicalDevice();
        startupMark("context: pick device");
        createLogicalDevice();
        startupMark("context: logical device");
        // preferHeadlessSurface is the canvas's headless flag. Not on Apple, as
        // PipelineJobs; the statistics mode builds without the caches.
        backgroundShadeCompile_ = kThreadedPipelineBuilds && !pipelineStatsEnabled_ &&
                                  env::flag("THREEPP_VK_SHADE_BACKGROUND", !preferHeadlessSurface);
        createPipelineCache();
        startupMark("context: pipeline cache");
        // Never before or beside the load of the cache files (VulkanResources.hpp).
        primeShaderCompiler(physicalDevice_, device_);
        startupMark("context: shader compiler primed");
        createAllocator();
        startupMark("context: allocator");
        createSwapchain();
        createSwapchainImageViews();
        startupMark("context: swapchain");
        unwind.armed = false;
    }

    VulkanContext::~VulkanContext() {
        pipelineJobs_.abandon(device_);// nothing left to join after a start-up that finished
        // A shade variant still compiling cannot be cancelled. A teardown that
        // goes on to destroy the device waits for it; one that leaves the device
        // to process exit (below) leaves the compile with it. The finished ones
        // are merged for the cache save.
        const bool leaveDevice = leaveDeviceAtExit_ || processExiting();
        const bool leftRunning = leaveDevice && backgroundPipelines_.busy();
        if (leftRunning) {
            THREEPP_LOG(kLogExit, Debug) << "context: a shade variant still compiling is left to process exit";
        } else if (backgroundPipelines_.busy()) {
            THREEPP_LOG(kLogExit, Info) << "waiting for a shade variant still compiling before destroying the device";
        }
        backgroundPipelines_.shutdown(device_, compiledCache_, leaveDevice);
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);

        // THREEPP_LOG=vulkan.exit:debug: the same per-section timing the
        // renderer's destructor prints, for the device and instance teardown.
        const bool exitTiming = kLogExit.enabled(log::Level::Debug);
        auto last = std::chrono::steady_clock::now();
        auto mark = [&](const char* what) {
            if (!exitTiming) return;
            const auto now = std::chrono::steady_clock::now();
            THREEPP_LOG(kLogExit, Debug) << "context: " << what << " "
                                         << std::chrono::duration<double, std::milli>(now - last).count() << " ms";
            last = now;
        };
        destroySwapchainResources();
        // Once the process is exiting, Direct3D's own teardown may have run.
        if (processExiting()) (void) dxgi_.release();
        dxgi_.reset();
        mark("swapchain");
        if (allocator_ != VK_NULL_HANDLE) vmaDestroyAllocator(allocator_);
        mark("allocator");
        if (pipelineCache_ != VK_NULL_HANDLE) {
            savePipelineCache(/*wait*/ true);
            mark("pipeline cache save");
            // A compile left running looks these two up: they stay with it.
            if (!leftRunning) {
                vkDestroyPipelineCache(device_, pipelineCache_, nullptr);
                if (secondCache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, secondCache_, nullptr);
            }
            if (compiledCache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, compiledCache_, nullptr);
            mark("pipeline cache destroy");
        }
        // A process on its way out leaves the device, surface and instance to
        // the OS. On Windows/NVIDIA vkDestroyDevice blocks until the driver's
        // deferred write of new shader binaries to its own cache would have
        // fired (~25 s after they were produced), then abandons that write:
        // measured 2026-10-10 on an RTX 4070, 20-22 s for a 2 s windowed run,
        // 13.5 s after idling 10 s first, 77 ms after idling 25 s, and 1.5 s
        // of total process wall with this skip on a dirty run that otherwise
        // waited 21.7 s. The write never lands from a short run either way,
        // so nothing is lost; mid-process teardown (the test suite, a second
        // renderer in one script) still destroys properly. The whole wait is
        // inside vkDestroyDevice: process teardown, DLL detach included, does
        // not pay it. THREEPP_LOG=vulkan.exit:debug shows it as "context: device".
        if (leaveDevice) {
            THREEPP_LOG(kLogExit, Debug) << "context: device left to process exit";
            return;
        }
        if (device_ != VK_NULL_HANDLE) vkDestroyDevice(device_, nullptr);
        mark("device");
        if (surface_ != VK_NULL_HANDLE) vkDestroySurfaceKHR(instance_, surface_, nullptr);

        if (debugMessenger_ != VK_NULL_HANDLE) {
            auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(
                    instance_, "vkDestroyDebugUtilsMessengerEXT"));
            if (fn) fn(instance_, debugMessenger_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
    }

    namespace {

        // A path for the log. string() throws at letters the code page has not.
        std::string shown(const std::filesystem::path& path) {
            const auto s = path.u8string();
            return {s.begin(), s.end()};
        }

        // The temp directory, where all threepp programs of the machine share
        // the files, and where the one that finds them over the cap drops the
        // others' pipelines too. THREEPP_VK_PIPELINE_CACHE_DIR gives a program
        // files of its own.
        std::filesystem::path pipelineCacheDir() {
            std::error_code ec;
#ifdef _WIN32
            const wchar_t* own = _wgetenv(L"THREEPP_VK_PIPELINE_CACHE_DIR");// a folder may have letters the code page has not
#else
            const char* own = std::getenv("THREEPP_VK_PIPELINE_CACHE_DIR");
#endif
            if (own && *own) {
                const std::filesystem::path dir{own};
                std::filesystem::create_directories(dir, ec);
                if (!ec) return dir;
                THREEPP_LOG_ONCE(kLogPipelineCache, Warn) << "the folder THREEPP_VK_PIPELINE_CACHE_DIR names, " << shown(dir)
                                                          << ", cannot be made: compiled pipelines are not kept";
                return {};
            }
            auto dir = std::filesystem::temp_directory_path(ec);
            if (ec) return {};
            return dir;
        }

        // The blob is keyed to the device that produced it. The driver already
        // refuses a foreign one, but a single shared file name means the two
        // devices of a dual-GPU box overwrite each other on every launch and
        // both then report COLD forever. pipelineCacheUUID is the driver's own
        // identity for "these binaries are still valid" — a driver update
        // changes it — so it is exactly the right key, and blobs for other
        // devices simply sit alongside instead of fighting over one name.
        std::string pipelineCacheKey(const uint8_t uuid[VK_UUID_SIZE]) {
            static constexpr char kHex[] = "0123456789abcdef";
            std::string s;
            s.reserve(VK_UUID_SIZE * 2);
            for (size_t i = 0; i < VK_UUID_SIZE; ++i) {
                s.push_back(kHex[(uuid[i] >> 4) & 0xF]);
                s.push_back(kHex[uuid[i] & 0xF]);
            }
            return s;
        }

        std::filesystem::path pipelineCachePath(const std::string& key) {
            const auto dir = pipelineCacheDir();
            if (dir.empty()) return {};
            return dir / ("threepp_pipeline_cache." + key + ".bin");
        }

        // The second blob's file (VulkanContext::secondCache()), beside `blob`.
        std::filesystem::path secondPipelineCachePath(const std::filesystem::path& blob) {
            if (blob.empty()) return {};
            return blob.parent_path() / (blob.stem().string() + ".second.bin");
        }

        // The unkeyed name older builds wrote. Read as a fallback so an
        // existing warm blob survives the rename, and deleted only once this
        // device has a keyed file of its own — i.e. after the migration has
        // actually landed, never on the run that still depends on it.
        std::filesystem::path legacyPipelineCachePath() {
            const auto dir = pipelineCacheDir();
            if (dir.empty()) return {};
            return dir / "threepp_pipeline_cache.bin";
        }

        // A save holds the lock on this file from its read of the cache files to
        // its write, so that no other program saves in between.
        std::filesystem::path pipelineCacheLockPath() {
            const auto dir = pipelineCacheDir();
            if (dir.empty()) return {};
            return dir / "threepp_pipeline_cache.lock";
        }

        // How long a save waits for the lock, but for one between two frames on
        // the render thread. A save of a 180 MB cache takes up to 2 s (RTX 4060
        // laptop, 2026-12-23), so this is ten programs that end together. After
        // it the save goes on without the lock: a program stopped in a debugger
        // may hold it for hours.
        constexpr std::chrono::seconds kPipelineCacheLockWait{20};

        // Process id, decimal, for the temp file name. <process.h> and
        // <unistd.h> spell it differently and nothing else in this TU needs it.
        std::string currentProcessIdString() {
#ifdef _WIN32
            return std::to_string(_getpid());
#else
            return std::to_string(static_cast<long long>(getpid()));
#endif
        }

        std::vector<char> readPipelineCacheFile(const std::filesystem::path& path) {
            std::vector<char> bytes;
            if (path.empty()) return bytes;
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) return bytes;
            const std::streamsize sz = f.tellg();
            if (sz <= 0) return bytes;
            bytes.resize(static_cast<size_t>(sz));
            f.seekg(0);
            if (!f.read(bytes.data(), sz)) bytes.clear();
            return bytes;
        }

        // Validate the cache header against THIS device — vendor/device/UUID
        // must match or the blob is from another GPU/driver and must be dropped
        // (some drivers reject foreign data outright). Header layout
        // (VkPipelineCacheHeaderVersionOne): u32 size, u32 version, u32 vendorID,
        // u32 deviceID, u8 uuid[VK_UUID_SIZE] — 32 bytes total. Note that the
        // leading u32 is the length of the HEADER, not of the blob, so no amount
        // of header checking can spot a truncated file; that is what the atomic
        // rename in writePipelineCacheFile is for.
        bool isPipelineCacheOf(const VkPhysicalDeviceProperties& props, const std::vector<char>& blob) {
            if (blob.size() < 32) return false;
            uint32_t hdrVersion = 0, vendorID = 0, deviceID = 0;
            std::memcpy(&hdrVersion, blob.data() + 4, 4);
            std::memcpy(&vendorID, blob.data() + 8, 4);
            std::memcpy(&deviceID, blob.data() + 12, 4);
            return hdrVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                   vendorID == props.vendorID && deviceID == props.deviceID &&
                   std::memcmp(blob.data() + 16, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
        }

        CacheFileStamp cacheFileStamp(const std::filesystem::path& path) {
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(path, ec);
            if (ec) return {};
            const auto time = std::filesystem::last_write_time(path, ec);
            if (ec) return {};
            return {static_cast<uint64_t>(bytes), static_cast<int64_t>(time.time_since_epoch().count())};
        }

        // Collect temps left behind by a save that was killed between the write
        // and the rename; nothing else ever removes them and each is the full
        // blob size. Called with the lock held, so none of them is a save in
        // progress, but for a program of an older build, which takes no lock.
        // Every filesystem call here takes the error_code overload and every
        // failure is ignored on purpose: on Windows a temp another process still
        // has open cannot be deleted, which is precisely the file that must not
        // be touched. On POSIX the unlink would succeed, but the writer's
        // descriptor stays valid and its rename then fails, so the worst case is
        // one lost save and never a damaged blob.
        void sweepPipelineCacheTemps() {
            const auto dir = pipelineCacheDir();
            if (dir.empty()) return;
            std::error_code ec;
            std::filesystem::directory_iterator it(dir, ec);
            const std::filesystem::directory_iterator end;
            while (!ec && it != end) {
                const auto p = it->path();
                const auto name = shown(p.filename());
                if (name.rfind("threepp_pipeline_cache.", 0) == 0 && p.extension() == ".tmp") {
                    std::error_code rmEc;
                    std::filesystem::remove(p, rmEc);
                }
                it.increment(ec);
            }
        }

        // Writes `sources` merged to `path`. Null ones are skipped, and an
        // entry two of them hold is taken from the earlier. False, with the
        // file as it was, when anything fails.
        bool writePipelineCacheFile(VkDevice device, const std::filesystem::path& path,
                                    std::initializer_list<VkPipelineCache> sources) {
            std::vector<VkPipelineCache> present;
            for (const VkPipelineCache source : sources) {
                if (source != VK_NULL_HANDLE) present.push_back(source);
            }
            if (present.empty() || path.empty()) return false;

            VkPipelineCache merged = VK_NULL_HANDLE;
            if (present.size() > 1) {
                VkPipelineCacheCreateInfo ci{};
                ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
                if (vkCreatePipelineCache(device, &ci, nullptr, &merged) != VK_SUCCESS) return false;
                if (vkMergePipelineCaches(device, merged, static_cast<uint32_t>(present.size()), present.data()) !=
                    VK_SUCCESS) {
                    vkDestroyPipelineCache(device, merged, nullptr);
                    return false;
                }
            }
            const VkPipelineCache out = merged != VK_NULL_HANDLE ? merged : present.front();
            size_t sz = 0;
            std::vector<char> data;
            VkResult got = vkGetPipelineCacheData(device, out, &sz, nullptr);
            if (got == VK_SUCCESS) {
                data.resize(sz);
                got = vkGetPipelineCacheData(device, out, &sz, data.data());
            }
            if (merged != VK_NULL_HANDLE) vkDestroyPipelineCache(device, merged, nullptr);
            if (got != VK_SUCCESS || sz == 0) return false;

            // Write a temp beside the blob and rename it into place instead of
            // truncating the blob itself. The blob runs to tens of megabytes,
            // so the write is wide enough that a kill lands inside it
            // regularly, and the loader cannot tell a fragment from a whole
            // file (see the header note in createPipelineCache) — it would
            // hand the fragment to the driver as initialData. The rename is
            // atomic, so a reader sees either the whole old blob or the whole
            // new one and never a splice of the two. The temp carries this
            // process's pid so two threepp processes saving at once (one of them
            // without the lock) write to separate files rather than interleaving
            // into one.
            const auto tmp = path.parent_path() /
                             (path.stem().string() + "." + currentProcessIdString() + ".tmp");
            {
                std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                if (!f) return false;
                f.write(data.data(), static_cast<std::streamsize>(sz));
                // Closed explicitly rather than by the destructor, because the
                // status of the final flush has to be read before deciding
                // whether to rename, and because Windows refuses both the
                // rename and the remove below while this process still holds
                // the file open.
                f.close();
                if (!f) {
                    // Out of space, most likely. Leave the previous blob alone
                    // and take the half-written temp with us.
                    std::error_code rmEc;
                    std::filesystem::remove(tmp, rmEc);
                    return false;
                }
            }

            // error_code overload, never the throwing one — this also runs
            // from ~VulkanContext, where an escaping exception terminates the
            // process. A rename can legitimately fail: on Windows, over a blob
            // another process has open. One that starts reads it for a tenth of
            // a second, so the rename is tried again for a while. When it still
            // fails the right answer is to keep the old blob and drop the temp:
            // a stale-but-whole cache costs a partial recompile, a half-written
            // one costs correctness.
            std::error_code ec;
            std::filesystem::rename(tmp, path, ec);
            for (int i = 0; ec && i < 100; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                std::filesystem::rename(tmp, path, ec);
            }
            if (ec) {
                std::error_code rmEc;
                std::filesystem::remove(tmp, rmEc);
                return false;
            }
            THREEPP_LOG(kLogPipelineCache, Debug) << "saved " << sz << " bytes to " << shown(path);
            return true;
        }

    }// namespace

    std::filesystem::path VulkanContext::pipelineCacheFile() const {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &props);
        return pipelineCachePath(pipelineCacheKey(props.pipelineCacheUUID));
    }

    void VulkanContext::createPipelineCache() {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &props);
        const auto path = pipelineCachePath(pipelineCacheKey(props.pipelineCacheUUID));

        // The reads below need no lock: a file is replaced as a whole.
        if (const utils::FileLock lock(pipelineCacheLockPath(), std::chrono::milliseconds(0)); lock.held()) {
            sweepPipelineCacheTemps();
        }

        // Before the reads: a file that another program replaces meanwhile then
        // counts as changed, and the next save reads it again.
        const CacheFileStamp blobFile = cacheFileStamp(path);
        // Read the previous run's blob, if any, preferring this device's own.
        std::vector<char> initial = readPipelineCacheFile(path);
        auto source = path;
        const auto legacy = legacyPipelineCachePath();
        // The legacy file is read as a fallback and otherwise left alone.
        // Older builds on the same machine still read and write it — a second
        // worktree, the wheel, a checkout of master — and deleting it from here
        // would put every one of them back to a cold compile on every run.
        if (initial.empty()) {
            initial = readPipelineCacheFile(legacy);
            if (!initial.empty()) source = legacy;
        }

        bool usable = isPipelineCacheOf(props, initial);

        // A pipeline cache only ever merges: there is no API to drop an entry,
        // so every shader edit appends the binary the driver compiled and the
        // one it replaced stays in the blob for good. Left alone the file had
        // reached 475 MB (2026-10-10) of which a run's live set was 7.5 MB,
        // and it cost ~0.5 s to load and as much again to write back, every
        // launch. Above the cap the blob is dropped and this run starts
        // empty, so what it saves is only what it actually used. That is
        // cheap when the driver's own on-disk cache of compiled shaders
        // (NVIDIA's GLCache) still holds them: a run with no blob at all
        // compiled the same scene in ~1 s against it. It is not cheap when the
        // driver cache is full (1 GB on the laptop, 2026-11-26): then every
        // dropped pipeline is compiled again by each process that needs it.
        // The cap was 64 MB, which every deferred-shade edit crossed once the
        // test suite's permutations were in the blob (about 2.5 MB each, ~30
        // MB per edit); the process after the one that crossed it dropped
        // them all, and every test then compiled them anew (about 6 minutes
        // each under ctest -j4). 256 MB holds several builds' worth.
        // THREEPP_VK_PIPELINE_CACHE_CAP_MB sets the cap; VulkanPipelineWarmup
        // lowers it for its first renderer, so that a compaction happens there,
        // before it builds every permutation again, and not inside a test.
        const size_t capBytes =
                static_cast<size_t>(std::max(1ll, env::integer("THREEPP_VK_PIPELINE_CACHE_CAP_MB").value_or(256))) << 20;
        pipelineCacheCapBytes_ = capBytes;
        const bool compact = usable && initial.size() > capBytes;
        if (compact) usable = false;

        VkPipelineCacheCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (usable) {
            ci.initialDataSize = initial.size();
            ci.pInitialData = initial.data();
        }
        if (vkCreatePipelineCache(device_, &ci, nullptr, &pipelineCache_) != VK_SUCCESS) {
            pipelineCache_ = VK_NULL_HANDLE;// non-fatal: pipelines just compile cold
        }
        // What the keyed path holds now, for savePipelineCache to compare
        // against. A legacy-sourced load counts as zero: the keyed file does
        // not exist yet, and the first check should write it.
        savedPipelineCacheBytes_ = (usable && source == path) ? initial.size() : 0;
        if (savedPipelineCacheBytes_ > 0 && pipelineCache_ != VK_NULL_HANDLE) heldBlobFile_ = blobFile;

        // The second blob and this run's compiles (see secondCache()). The
        // second blob passes the same two checks. Non-fatal too: without them
        // the shade compiles uncached.
        const auto secondPath = secondPipelineCachePath(path);
        const CacheFileStamp secondFile = cacheFileStamp(secondPath);
        const std::vector<char> second = readPipelineCacheFile(secondPath);
        const bool secondUsable = isPipelineCacheOf(props, second) && second.size() <= capBytes;
        VkPipelineCacheCreateInfo secondCi{};
        secondCi.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (secondUsable) {
            secondCi.initialDataSize = second.size();
            secondCi.pInitialData = second.data();
        }
        if (vkCreatePipelineCache(device_, &secondCi, nullptr, &secondCache_) != VK_SUCCESS) {
            secondCache_ = VK_NULL_HANDLE;
        } else if (secondUsable) {
            heldSecondFile_ = secondFile;
        }
        VkPipelineCacheCreateInfo emptyCi{};
        emptyCi.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (vkCreatePipelineCache(device_, &emptyCi, nullptr, &compiledCache_) != VK_SUCCESS) {
            compiledCache_ = VK_NULL_HANDLE;
        } else {
            vkGetPipelineCacheData(device_, compiledCache_, &emptyCacheBytes_, nullptr);
            savedCompiledCacheBytes_ = emptyCacheBytes_;
        }
        // A compaction is worth a line by default: every pipeline after it is
        // a compile unless the driver's own cache has it.
        if (compact) {
            THREEPP_LOG(kLogPipelineCache, Info)
                    << "compacting: dropped " << initial.size() << " bytes from " << shown(source) << " (over the "
                    << (capBytes >> 20) << " MB cap; this run writes back only what it uses)";
        } else {
            THREEPP_LOG(kLogPipelineCache, Debug)
                    << (usable ? "warm: loaded " : "cold: ignored ") << initial.size() << " bytes from "
                    << shown(source) << (usable ? " (pipelines reused)" : " (no matching cache; pipelines compile)");
        }
    }

    void VulkanContext::CacheSave::run() noexcept {
        try {
            written = write();
        } catch (...) {
            // Out of memory for the blob, most likely. The next check tries
            // again.
            written = false;
        }
        if (ownsCompiled) vkDestroyPipelineCache(device, compiled, nullptr);
        done.store(true, std::memory_order_release);
    }

    bool VulkanContext::CacheSave::write() {
        // From here to the end no other program saves.
        const utils::FileLock lock(pipelineCacheLockPath(), lockWait);
        if (lock.busy() && lockWait == std::chrono::milliseconds(0)) return false;

        // Writes `file` from `first`, `last` and what other programs have put in
        // it since `held`, which goes ahead of both or between them.
        const auto writeFile = [&](const std::filesystem::path& file, CacheFileStamp& held, bool othersFirst,
                                   VkPipelineCache first, VkPipelineCache last) {
            VkPipelineCache others = VK_NULL_HANDLE;
            const CacheFileStamp now = cacheFileStamp(file);
            // A file over the cap is what a start drops, and what a run that has
            // dropped it must not bring back.
            if (now.bytes > 0 && now != held && now.bytes <= capBytes) {
                const std::vector<char> data = readPipelineCacheFile(file);
                VkPipelineCacheCreateInfo ci{};
                ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
                ci.initialDataSize = data.size();
                ci.pInitialData = data.data();
                if (isPipelineCacheOf(props, data) &&
                    vkCreatePipelineCache(device, &ci, nullptr, &others) != VK_SUCCESS) {
                    others = VK_NULL_HANDLE;
                }
            }
            const bool ok = othersFirst ? writePipelineCacheFile(device, file, {others, first, last})
                                        : writePipelineCacheFile(device, file, {first, others, last});
            // With others' pipelines in it the file holds more than this program
            // does, so the next save reads it again.
            if (ok) held = others == VK_NULL_HANDLE && lock.held() ? cacheFileStamp(file) : CacheFileStamp{};
            if (others != VK_NULL_HANDLE) {
                vkDestroyPipelineCache(device, others, nullptr);
                THREEPP_LOG(kLogPipelineCache, Debug) << "merged with what another program saved in " << shown(file);
            }
            return ok;
        };

        // The order of the two merges is the point (see secondCache()): this
        // run's shade compiles go ahead in the second file and behind in the
        // blob.
        if (compiledIsNew && !writeFile(secondPipelineCachePath(blob), heldSecond, /*othersFirst*/ false, compiled, second)) {
            return false;
        }
        return writeFile(blob, heldBlob, /*othersFirst*/ true, loaded, compiled);
    }

    std::unique_ptr<VulkanContext::CacheSave> VulkanContext::prepareCacheSave(bool apart) const {
        if (pipelineCache_ == VK_NULL_HANDLE) return nullptr;
        size_t loadedSz = 0, compiledSz = 0;
        if (vkGetPipelineCacheData(device_, pipelineCache_, &loadedSz, nullptr) != VK_SUCCESS || loadedSz == 0) return nullptr;
        if (compiledCache_ != VK_NULL_HANDLE &&
            vkGetPipelineCacheData(device_, compiledCache_, &compiledSz, nullptr) != VK_SUCCESS) return nullptr;
        // Nothing compiled since the last write: the blob on disk is this one.
        // The gate lives here rather than only in savePipelineCacheIfChanged
        // because the destructor saves too, and without it every clean exit
        // rewrote the whole blob for a run that added nothing.
        if (loadedSz == savedPipelineCacheBytes_ && compiledSz == savedCompiledCacheBytes_) return nullptr;

        auto save = std::make_unique<CacheSave>();
        vkGetPhysicalDeviceProperties(physicalDevice_, &save->props);
        save->blob = pipelineCachePath(pipelineCacheKey(save->props.pipelineCacheUUID));
        if (save->blob.empty()) return nullptr;
        save->device = device_;
        save->capBytes = pipelineCacheCapBytes_;
        save->loaded = pipelineCache_;
        save->second = secondCache_;
        save->loadedBytes = loadedSz;
        save->compiledBytes = compiledSz;
        save->heldBlob = heldBlobFile_;
        save->heldSecond = heldSecondFile_;
        if (compiledSz > emptyCacheBytes_) {
            save->compiled = compiledCache_;
            save->compiledIsNew = compiledSz != savedCompiledCacheBytes_;
            if (apart) {
                // A copy: a finished background compile is merged into
                // compiledCache_, which Vulkan does not synchronise with a read
                // on another thread. It does so for the compiles into the other
                // two. This run's variants only, a few megabytes each.
                VkPipelineCacheCreateInfo ci{};
                ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
                VkPipelineCache copy = VK_NULL_HANDLE;
                if (vkCreatePipelineCache(device_, &ci, nullptr, &copy) != VK_SUCCESS) return nullptr;
                if (vkMergePipelineCaches(device_, copy, 1, &compiledCache_) != VK_SUCCESS) {
                    vkDestroyPipelineCache(device_, copy, nullptr);
                    return nullptr;
                }
                save->compiled = copy;
                save->ownsCompiled = true;
            }
        }
        return save;
    }

    void VulkanContext::takeCacheSave(const CacheSave& save) {
        // Also after a save that failed: it may have written the second file.
        heldBlobFile_ = save.heldBlob;
        heldSecondFile_ = save.heldSecond;
        if (!save.written) return;
        savedPipelineCacheBytes_ = save.loadedBytes;
        savedCompiledCacheBytes_ = save.compiledBytes;
    }

    bool VulkanContext::collectCacheSave(bool wait) {
        if (!cacheSave_) return true;
        if (!wait && !cacheSave_->done.load(std::memory_order_acquire)) return false;
        cacheSave_->thread.join();
        if (!cacheSave_->done.load(std::memory_order_acquire)) {
            // A context destroyed so late in the process's exit that its threads
            // are gone, this one with the save half done. It still has the lock,
            // so another save would only wait for it.
            (void) cacheSave_.release();
            return false;
        }
        takeCacheSave(*cacheSave_);
        cacheSave_.reset();
        return true;
    }

    void VulkanContext::savePipelineCache(bool wait) {
        if (!collectCacheSave(/*wait*/ true)) return;
        const auto save = prepareCacheSave(/*apart*/ false);
        if (!save) return;
        save->lockWait = wait ? std::chrono::milliseconds(kPipelineCacheLockWait) : std::chrono::milliseconds(0);
        save->run();
        takeCacheSave(*save);
    }

    void VulkanContext::savePipelineCacheIfChanged() {
        if (pipelineCache_ == VK_NULL_HANDLE) return;
        // One save at a time. What is compiled while it runs waits for the next.
        if (!collectCacheSave(/*wait*/ false)) return;
        // The first call lands right after the first frame, where the startup
        // compiles have all just finished; after that every 120th. The size
        // query is a driver call rather than free, and pipelines arrive in
        // bursts, so per-frame polling would buy nothing.
        const uint32_t tick = pipelineCacheTick_++;
        if (tick != 0 && tick % 120 != 0) return;
        // On this thread a save stops the picture: 0.3 to 1.3 s for files of 200
        // MB together (RTX 4060 laptop, 2026-12-23). A headless canvas has none
        // to stop, and a short script on one may end before a thread is done.
        if (!backgroundShadeCompile_) {
            savePipelineCache(/*wait*/ false);
            return;
        }
        auto save = prepareCacheSave(/*apart*/ true);
        if (!save) return;
        save->lockWait = kPipelineCacheLockWait;
        try {
            save->thread = std::thread([s = save.get()] { s->run(); });
        } catch (const std::system_error&) {
            // No thread to be had: here, then, but without waiting.
            save->lockWait = std::chrono::milliseconds(0);
            save->run();
            takeCacheSave(*save);
            return;
        }
        cacheSave_ = std::move(save);
    }

    void VulkanContext::createInstance(bool enableValidation) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "threepp";
        app.pEngineName = "threepp";
        app.apiVersion = VK_API_VERSION_1_3;

        std::vector<const char*> extensions;
        if (surfaceless_) {
            // No surface is created, so no surface extension is named. GLFW's
            // Null platform has none to report in any case.
        } else if (headlessSurface_) {
            // No window system involved: name the surface machinery directly
            // instead of asking GLFW, whose Null platform cannot create
            // surfaces and reports no extensions at all.
            extensions = {VK_KHR_SURFACE_EXTENSION_NAME,
                          VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
        } else {
            uint32_t glfwExtCount = 0;
            const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwExtCount);
            extensions.assign(glfwExts, glfwExts + glfwExtCount);
        }
        if (enableValidation) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        // A portability driver — MoltenVK, or any other non-conformant
        // implementation — is hidden by the Khronos loader unless the
        // application opts in. Without the opt-in vkCreateInstance fails with
        // VK_ERROR_INCOMPATIBLE_DRIVER outright, or (loader version depending)
        // succeeds and then enumerates zero physical devices. Queried rather
        // than keyed on __APPLE__ so it holds for any portability
        // implementation on any platform.
        //
        // This is spec compliance, not macOS support: the renderer still needs
        // KHR ray tracing, which MoltenVK does not provide (see
        // pickPhysicalDevice). It only buys a clearer failure further in.
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
        const bool portability =
                hasInstanceExtension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        if (portability) {
            extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        }
#endif

        std::vector<const char*> layers;
        if (enableValidation) layers.push_back(kValidationLayer);

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
        if (portability) ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
        ci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();
        ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ci.ppEnabledLayerNames = layers.data();

        // The persistent messenger (createDebugMessenger below) only exists once
        // the instance does, so vkCreateInstance / vkDestroyInstance themselves
        // would be the one stretch validation couldn't report on. Chaining the
        // same create-info through pNext is the spec's remedy: the layer runs a
        // messenger scoped to exactly those two calls.
        const auto dbgCi = debugMessengerCreateInfo();
        if (enableValidation) ci.pNext = &dbgCi;

        check(vkCreateInstance(&ci, nullptr, &instance_), "vkCreateInstance");
    }

    void VulkanContext::createDebugMessenger() {
        const auto ci = debugMessengerCreateInfo();
        auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(
                instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (fn) check(fn(instance_, &ci, nullptr, &debugMessenger_), "vkCreateDebugUtilsMessengerEXT");
    }

    void VulkanContext::createSurface() {
        if (surfaceless_) {
            THREEPP_LOG(kLogDevice, Debug) << "surface: none (offscreen images)";
            return;
        }
        if (headlessSurface_) {
            // Loaded via vkGetInstanceProcAddr — extension entry points are
            // not exported by every loader.
            auto fn = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
                    vkGetInstanceProcAddr(instance_, "vkCreateHeadlessSurfaceEXT"));
            if (!fn) {
                throw std::runtime_error(
                        "[VulkanContext] vkCreateHeadlessSurfaceEXT not found despite "
                        "VK_EXT_headless_surface being advertised");
            }
            VkHeadlessSurfaceCreateInfoEXT ci{};
            ci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
            check(fn(instance_, &ci, nullptr, &surface_), "vkCreateHeadlessSurfaceEXT");
            THREEPP_LOG(kLogDevice, Debug) << "surface: headless (VK_EXT_headless_surface)";
            return;
        }
        check(glfwCreateWindowSurface(instance_, window_, nullptr, &surface_),
              "glfwCreateWindowSurface");
    }

    void VulkanContext::pickPhysicalDevice() {
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance_, &n, nullptr);
        if (n == 0) throw std::runtime_error("[VulkanContext] no Vulkan-capable GPU found");
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(instance_, &n, devs.data());

        // THREEPP_VULKAN_NO_RT=1 runs the no-ray-tracing mode on any device, so
        // that mode can be exercised (and validated) on RT hardware.
        bool forcedOff = false;
        if (env::flag("THREEPP_VULKAN_NO_RT")) {
            forcedOff = rayTracingEnabled_;
            rayTracingEnabled_ = false;
        }

        // Prefer a discrete GPU, then one with the ray tracing extensions. A
        // device without them is accepted: the renderer then runs without
        // acceleration structures and every traced ray misses.
        auto deviceScore = [&](VkPhysicalDevice d) -> int {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);

            const auto exts = deviceExtensions(d);
            // The swapchain extension is for presenting to a surface; without
            // one it is neither required nor enabled (see createLogicalDevice).
            if (!surfaceless_) {
                for (const auto* base : kBaseDeviceExtensions) {
                    if (!hasExtension(exts, base)) return -1;
                }
            }
            int score = 0;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
            if (rayTracingEnabled_) {
                bool allRT = true;
                for (const auto* rt : kRayTracingExtensions) {
                    if (!hasExtension(exts, rt)) { allRT = false; break; }
                }
                if (allRT) score += 100;
            }
            return score;
        };

        int bestScore = -1;
        for (auto d : devs) {
            int s = deviceScore(d);
            if (s > bestScore) {
                bestScore = s;
                physicalDevice_ = d;
            }
        }
        if (physicalDevice_ == VK_NULL_HANDLE) {
            std::string msg = "[VulkanContext] no GPU with swapchain support found";
            msg += "\n[VulkanContext] devices seen:";
            for (auto d : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(d, &props);
                msg += "\n  - ";
                msg += props.deviceName;
            }
            throw std::runtime_error(msg);
        }

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &props);
        THREEPP_LOG(kLogDevice, Info) << "GPU: " << props.deviceName;

        if (rayTracingEnabled_) {
            const auto pickedExts = deviceExtensions(physicalDevice_);
            for (const auto* rt : kRayTracingExtensions) {
                if (!hasExtension(pickedExts, rt)) {
                    rayTracingEnabled_ = false;
                    break;
                }
            }
        }

        if (rayTracingEnabled_) {
            rtPipelineProperties_.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &rtPipelineProperties_;
            vkGetPhysicalDeviceProperties2(physicalDevice_, &props2);

            // Probe for VK_KHR_ray_query: lets compute shaders trace inline
            // rays (rayQueryEXT). Every traced effect goes through it:
            // deferred_shade.comp and its GI / reflection / water stages, the
            // probe and froxel updates, RTAO, particle lighting. A device with
            // the RT pipeline but no ray query runs in the no-ray-tracing mode
            // like a device with no RT at all (one mode, not two). The device
            // is real: NVIDIA's 575 driver on an H100 (IDUN, 2026-09-08)
            // exposes all four KHR ray tracing extensions but not ray query.
            const auto pickedExtsRq = deviceExtensions(physicalDevice_);
            if (hasExtension(pickedExtsRq, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
                VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{};
                rqFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
                VkPhysicalDeviceFeatures2 feat2{};
                feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feat2.pNext = &rqFeat;
                vkGetPhysicalDeviceFeatures2(physicalDevice_, &feat2);
                rayQuerySupported_ = rqFeat.rayQuery == VK_TRUE;
            }
            if (!rayQuerySupported_) rayTracingEnabled_ = false;
        }
        if (forcedOff) {
            THREEPP_LOG(kLogDevice, Info) << "ray tracing: forced off (THREEPP_VULKAN_NO_RT)";
        } else if (!rayTracingEnabled_) {
#ifdef __APPLE__
            constexpr const char* why = " (MoltenVK implements none of the KHR ray-tracing extensions)";
#else
            constexpr const char* why = "";
#endif
            THREEPP_LOG(kLogDevice, Info) << "ray tracing: unavailable on " << props.deviceName << why
                                          << "; ray-traced shadows, GI and reflections are off";
        }

        // Probe for exportable external memory (the platform handle extension;
        // VK_KHR_external_memory itself is core since 1.1). Lets device-local
        // buffers be exported as OS handles and imported by CUDA — the zero-copy
        // path for PhysX soft-body tet positions. Independent of ray tracing.
        {
            // Name spelled as a literal: the macro lives in the platform header
            // (vulkan_win32.h), which would drag windows.h into this TU.
            const auto exts = deviceExtensions(physicalDevice_);
#ifdef _WIN32
            externalMemorySupported_ = hasExtension(exts, "VK_KHR_external_memory_win32");
#else
            externalMemorySupported_ = hasExtension(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
#endif

            // Diagnostic only, and opt-in: capturing statistics changes how
            // pipelines are compiled, so it must never be on by default.
            if (env::flag("THREEPP_VULKAN_PIPELINE_STATS")) {
                pipelineStatsEnabled_ = hasExtension(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                if (pipelineStatsEnabled_) {
                    THREEPP_LOG(kLogPipelineStats, Info) << "pipeline statistics: on (diagnostic)";
                } else {
                    THREEPP_LOG(kLogPipelineStats, Warn) << "THREEPP_VULKAN_PIPELINE_STATS is set, but this device has no "
                                                            "VK_KHR_pipeline_executable_properties; no statistics";
                }
            }
        }

        // Find queue families.
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qn, qprops.data());
        for (uint32_t i = 0; i < qn; ++i) {
            const auto& q = qprops[i];
            if ((q.queueFlags & VK_QUEUE_GRAPHICS_BIT) && queueFamilies_.graphics == UINT32_MAX) {
                queueFamilies_.graphics = i;
            }
            VkBool32 presentSupport = VK_FALSE;
            if (!surfaceless_) {
                vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice_, i, surface_, &presentSupport);
            }
            if (presentSupport && queueFamilies_.present == UINT32_MAX) {
                queueFamilies_.present = i;
            }
        }
        // A headless surface has no real presentation engine; ICDs generally
        // report present support for it on the graphics family, but the
        // extension leaves that implementation-defined. Presenting there is a
        // no-op regardless, so route it through the graphics queue when the
        // driver declined to name a family.
        // With no surface nothing is presented at all; the present queue is
        // the graphics queue under another name.
        if ((headlessSurface_ || surfaceless_) && queueFamilies_.present == UINT32_MAX) {
            queueFamilies_.present = queueFamilies_.graphics;
        }
        if (queueFamilies_.graphics == UINT32_MAX || queueFamilies_.present == UINT32_MAX) {
            throw std::runtime_error("[VulkanContext] required queue families not present on GPU");
        }
    }

    void VulkanContext::createLogicalDevice() {
        const float prio = 1.0f;
        std::set<uint32_t> uniqueFams{queueFamilies_.graphics,
                                     queueFamilies_.present};
        std::vector<VkDeviceQueueCreateInfo> qcis;
        for (uint32_t fam : uniqueFams) {
            if (fam == UINT32_MAX) continue;
            VkDeviceQueueCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            ci.queueFamilyIndex = fam;
            ci.queueCount = 1;
            ci.pQueuePriorities = &prio;
            qcis.push_back(ci);
        }

        // VK_KHR_swapchain depends on VK_KHR_surface, which a surface-free
        // instance does not enable.
        std::vector<const char*> extensions;
        if (!surfaceless_) extensions.assign(kBaseDeviceExtensions.begin(), kBaseDeviceExtensions.end());
        if (rayTracingEnabled_) {
            extensions.insert(extensions.end(), kRayTracingExtensions.begin(), kRayTracingExtensions.end());
            if (rayQuerySupported_) {
                extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
            }
        }
        // Required by the spec (VUID-VkDeviceCreateInfo-pProperties-04451)
        // whenever the physical device advertises it: a portability
        // implementation must refuse vkCreateDevice without it. Spelled out as
        // a literal because VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME lives in
        // vulkan_beta.h, behind VK_ENABLE_BETA_EXTENSIONS.
        if (hasExtension(deviceExtensions(physicalDevice_), "VK_KHR_portability_subset")) {
            extensions.push_back("VK_KHR_portability_subset");
        }
        if (pipelineStatsEnabled_) {
            extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        }
        if (externalMemorySupported_) {
#ifdef _WIN32
            extensions.push_back("VK_KHR_external_memory_win32");// macro lives in vulkan_win32.h
#else
            extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
#endif
        }

        if (dxgiWanted_) {
            const auto avail = deviceExtensions(physicalDevice_);
            for (const char* n : DxgiSwapchain::deviceExtensions()) {
                const bool enabled = std::any_of(extensions.begin(), extensions.end(), [n](const char* e) { return std::strcmp(e, n) == 0; });
                if (!enabled && hasExtension(avail, n)) extensions.push_back(n);
            }
        }

#if defined(THREEPP_WITH_FSR)
        // AMD FidelityFX FSR 3.1's VK backend loads vkGetBufferMemoryRequirements2KHR
        // (and the image variant) by their KHR-SUFFIXED names via vkGetDeviceProcAddr.
        // On a core-1.1+ device those return NULL unless VK_KHR_get_memory_requirements2
        // is explicitly enabled, and the backend then calls the null pointer during
        // resource creation → an access-violation crash (execution at 0x0) deep inside
        // ffxCreateContext (FidelityFX-SDK issue #73). Enable it (+ dedicated
        // allocation, which the backend also probes) when the device advertises it —
        // Cauldron, the FFX sample framework, enables the same set.
        {
            const auto avail = deviceExtensions(physicalDevice_);
            auto has = [&](const char* n) {
                for (const auto& e : avail)
                    if (std::strcmp(e.extensionName, n) == 0) return true;
                return false;
            };
            if (has(VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME))
                extensions.push_back(VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME);
            if (has(VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME))
                extensions.push_back(VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME);
        }
#endif

#if defined(THREEPP_WITH_DLSS)
        // NVIDIA NGX/DLSS device extensions (VK_NVX_binary_import,
        // VK_NVX_image_view_handle, ...), queried from the NGX static lib —
        // no NGX init needed. Enable only the subset the device actually
        // supports and isn't already enabling: on non-NVIDIA hardware the NVX
        // extensions are absent, DLSS feature creation later fails cleanly, and
        // the FSR/TAA fallback runs. The instance extensions NGX asks for are
        // core in Vulkan 1.3 (this renderer's instance version).
        {
            const auto avail = deviceExtensions(physicalDevice_);
            auto supported = [&](const char* n) {
                for (const auto& e : avail)
                    if (std::strcmp(e.extensionName, n) == 0) return true;
                return false;
            };
            auto alreadyEnabled = [&](const char* n) {
                for (const char* e : extensions)
                    if (std::strcmp(e, n) == 0) return true;
                return false;
            };
            for (const char* n : dlssRequiredDeviceExtensions()) {
                // NGX still asks for VK_EXT_buffer_device_address, the
                // pre-promotion alias of what this device gets from
                // VkPhysicalDeviceVulkan12Features::bufferDeviceAddress below
                // (plus VK_KHR_buffer_device_address on the ray-tracing path).
                // Enabling the EXT alias alongside either is illegal —
                // VUID-VkDeviceCreateInfo-ppEnabledExtensionNames-03328 and
                // VUID-VkDeviceCreateInfo-pNext-04748 — and buys nothing: the
                // core 1.2 feature is what NGX actually consumes.
                if (std::strcmp(n, VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == 0) continue;
                if (supported(n) && !alreadyEnabled(n)) extensions.push_back(n);
            }
        }
#endif

        // Required core 1.2 / 1.3 features (BDA, dynamic rendering, sync2).
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.dynamicRendering = VK_TRUE;
        f13.synchronization2 = VK_TRUE;
        // Shaders are compiled with glslangValidator --target-env vulkan1.3,
        // which lowers `discard` (e.g. overlay_point.frag's round-point cutout)
        // to OpDemoteToHelperInvocation rather than OpKill. That op needs the
        // DemoteToHelperInvocation SPIR-V capability enabled at device creation,
        // else vkCreateShaderModule warns (VUID-VkShaderModuleCreateInfo-pCode-08740).
        // The feature is core in Vulkan 1.3 (apiVersion is VK_API_VERSION_1_3).
        f13.shaderDemoteToHelperInvocation = VK_TRUE;
        // The deferred shade asks the pipeline cache for a pipeline without
        // compiling it (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT).
        // Every Vulkan 1.3 device has it.
        f13.pipelineCreationCacheControl = VK_TRUE;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.bufferDeviceAddress = VK_TRUE;
        f12.descriptorIndexing = VK_TRUE;
        f12.runtimeDescriptorArray = VK_TRUE;
        // nonuniformEXT() on the bindless albedoMaps[] indices (gbuffer.frag,
        // deferred_shade.comp, closest_hit*.rahit/rchit). Per-hit/per-instance
        // material indices are wave-DIVERGENT; without this feature + qualifier
        // the descriptor load is spec-UB (may be hoisted wave-uniform → wrong
        // texture per wave, TAA-jitter-dependent → flicker). NOT implied by
        // descriptorIndexing above — it is a separate fine-grained feature bit.
        f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        f12.timelineSemaphore = VK_TRUE;// DxgiSwapchain's fences; every Vulkan 1.2 device has it
        f12.scalarBlockLayout = VK_TRUE;// GeometryDesc[] / MaterialDesc[] and the vertex streams are read with scalar layout
        f12.pNext = &f13;

        VkPhysicalDeviceAccelerationStructureFeaturesKHR fAS{};
        fAS.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        fAS.accelerationStructure = VK_TRUE;

        VkPhysicalDeviceRayTracingPipelineFeaturesKHR fRT{};
        fRT.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        fRT.rayTracingPipeline = VK_TRUE;

        // Inline ray query (rayQueryEXT in compute) for the raster-first
        // deferred shadow pass. Chained at the tail (after f13) when supported.
        VkPhysicalDeviceRayQueryFeaturesKHR fRQ{};
        fRQ.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        fRQ.rayQuery = VK_TRUE;

        if (rayTracingEnabled_) {
            fRT.pNext = &f12;
            fAS.pNext = &fRT;
            if (rayQuerySupported_) {
                fRQ.pNext = f13.pNext;// preserve any existing tail (currently null)
                f13.pNext = &fRQ;
            }
        }

        // Diagnostic (THREEPP_VULKAN_PIPELINE_STATS): chained at the head of
        // f13's tail so it coexists with the ray-query feature above.
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fPES{};
        fPES.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        fPES.pipelineExecutableInfo = VK_TRUE;
        if (pipelineStatsEnabled_) {
            fPES.pNext = f13.pNext;
            f13.pNext  = &fPES;
        }

        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.features.shaderInt64 = VK_TRUE;// uint64_t buffer-reference addresses in rchit
        features2.features.samplerAnisotropy = VK_TRUE;// material-tex sampler enables aniso filtering
        // Hybrid gbuf indirect-drawing path encodes the per-draw DrawInfo
        // index into VkDrawIndirectCommand::firstInstance; the VS reads
        // it back as gl_InstanceIndex. Without this feature, firstInstance
        // must be 0 and that encoding breaks.
        features2.features.drawIndirectFirstInstance = VK_TRUE;
        // gl_DrawIDARB / gl_BaseInstanceARB / gl_BaseVertexARB — not strictly
        // required by the current gbuf shader (it uses gl_InstanceIndex), but
        // pulling the feature in keeps the door open for future per-draw
        // pulls and is universally supported on RT-capable hardware.
        features2.features.multiDrawIndirect = VK_TRUE;
        // VK_POLYGON_MODE_LINE for the wireframe overlay pipeline.
        features2.features.fillModeNonSolid = VK_TRUE;
        // Storage-image writes without a format qualifier — lets shaders write
        // to BGRA8 swap targets without declaring rgba8 (which would mismatch
        // the underlying VkImageView format and produce a validation warning).
        features2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        // ...and READS without a format qualifier, for the one pass that loads
        // the BGRA8 swapchain back in (event_shade.comp's Final source). Not
        // mandatory like the write side — the renderer runs without it and
        // the event camera falls back to its G-buffer proxy — so query first
        // and enable only when the device has it (every desktop GPU and
        // lavapipe do).
        {
            VkPhysicalDeviceFeatures sup{};
            vkGetPhysicalDeviceFeatures(physicalDevice_, &sup);
            storageImageReadWithoutFormat_ = sup.shaderStorageImageReadWithoutFormat == VK_TRUE;
            features2.features.shaderStorageImageReadWithoutFormat =
                    storageImageReadWithoutFormat_ ? VK_TRUE : VK_FALSE;
            // Shadow maps (ShadowMapPass): the point lamps' cubes are one cube
            // array (core 1.0 feature, on every desktop GPU and lavapipe), and
            // depth clamp keeps a caster behind a cascade's near plane.
            if (sup.imageCubeArray != VK_TRUE) {
                throw std::runtime_error("[VulkanContext] the device lacks imageCubeArray (shadow maps)");
            }
            features2.features.imageCubeArray = VK_TRUE;
            depthClamp_ = sup.depthClamp == VK_TRUE;
            features2.features.depthClamp = depthClamp_ ? VK_TRUE : VK_FALSE;
            // The G-buffer vertex shaders write gl_ClipDistance[0]: the water's
            // mirror view (no ray query) clips what lies under the water plane
            // away; every other view passes a plane that keeps everything.
            // Core 1.0, on every desktop GPU and lavapipe.
            if (sup.shaderClipDistance != VK_TRUE) {
                throw std::runtime_error("[VulkanContext] the device lacks shaderClipDistance");
            }
            features2.features.shaderClipDistance = VK_TRUE;
        }
        // Per-attachment color-blend on the gbuffer MRT: the decal pipeline
        // blends only the albedo attachment (SRC_ALPHA) while the other targets
        // stay non-blended. Without independentBlend, all
        // VkPipelineColorBlendAttachmentState entries must be identical
        // (VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605). Core
        // 1.0, universally supported on RT-capable hardware.
        features2.features.independentBlend = VK_TRUE;
        if (rayTracingEnabled_) {
            features2.pNext = &fAS;
        } else {
            features2.pNext = &f12;
        }

        // Support for the optional features enabled below (FSR's 16-bit and
        // subgroup set, the cooperative-matrix set), so vkCreateDevice never asks
        // for a bit the device lacks.
        const bool coopMatExt = hasExtension(deviceExtensions(physicalDevice_), VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR supCM{};
        supCM.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        const bool barycentricExt = hasExtension(deviceExtensions(physicalDevice_), VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR supFSB{};
        supFSB.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        supFSB.pNext = coopMatExt ? &supCM : nullptr;
        VkPhysicalDeviceVulkan13Features supF13{};
        supF13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        supF13.pNext = barycentricExt ? static_cast<void*>(&supFSB) : supFSB.pNext;
        VkPhysicalDeviceVulkan12Features supF12{};
        supF12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        supF12.pNext = &supF13;
        VkPhysicalDeviceVulkan11Features supF11{};
        supF11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        supF11.pNext = &supF12;
        VkPhysicalDeviceFeatures2 sup2{};
        sup2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sup2.pNext = &supF11;
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &sup2);

        // The chain's one VkPhysicalDeviceVulkan11Features (a structure type may
        // appear only once), prepended so it doesn't disturb the tail.
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = features2.pNext;
        features2.pNext = &f11;

        // Tensor-core matrix multiplies for compute work that shares this device
        // (the Vulkan inference examples' VkInfer): VK_KHR_cooperative_matrix with
        // fp16 inputs needs the extension and its feature, the Vulkan memory model,
        // shaderFloat16 and 16-bit storage buffers. Enabled whenever the device has
        // all of them, which is what VkInfer relies on; no renderer shader uses them.
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fCM{};
        fCM.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        if (coopMatExt && supCM.cooperativeMatrix && supF12.vulkanMemoryModel && supF12.shaderFloat16 &&
            supF11.storageBuffer16BitAccess) {
            extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            fCM.cooperativeMatrix = VK_TRUE;
            fCM.pNext = features2.pNext;
            features2.pNext = &fCM;
            f12.vulkanMemoryModel = VK_TRUE;
            f12.vulkanMemoryModelDeviceScope = supF12.vulkanMemoryModelDeviceScope;
            f12.shaderFloat16 = VK_TRUE;
            f11.storageBuffer16BitAccess = VK_TRUE;
        }

        // The three vertices of a pixel's triangle, as the vertex shader left them (VisibilityPass).
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR fFSB{};
        fFSB.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        fragmentBarycentric_ = barycentricExt && supFSB.fragmentShaderBarycentric == VK_TRUE;
        if (fragmentBarycentric_) {
            extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
            fFSB.fragmentShaderBarycentric = VK_TRUE;
            fFSB.pNext = features2.pNext;
            features2.pNext = &fFSB;
        }

        // Virtualized geometry's draws (ClusterPass::draw): the device writes how many there are. Every desktop GPU and
        // lavapipe have it; without it the meshes are drawn the standard way.
        drawIndirectCount_ = supF12.drawIndirectCount == VK_TRUE;
        f12.drawIndirectCount = supF12.drawIndirectCount;

#if defined(THREEPP_WITH_FSR)
        // ── AMD FidelityFX FSR 3.1 device features ──────────────────────────
        // The FSR VK backend selects FP16 shader permutations when the device
        // advertises 16-bit float support, and its shaders use subgroup-size
        // control. Those SPIR-V capabilities must be ENABLED on the logical
        // device, or the backend creates pipelines using capabilities the device
        // never enabled and crashes (a null-path deref) inside ffxCreateContext.
        // All of these are core 1.1/1.2/1.3 feature bits — no extra device
        // extensions — and enabling them is inert for threepp's own shaders
        // (which don't use them). Query support first so vkCreateDevice never
        // fails on a GPU that lacks a bit; enable only the supported subset.
        f11.storageBuffer16BitAccess           = supF11.storageBuffer16BitAccess;
        f11.uniformAndStorageBuffer16BitAccess = supF11.uniformAndStorageBuffer16BitAccess;
        f12.shaderFloat16              = supF12.shaderFloat16;              // FP16 shader path
        f13.subgroupSizeControl        = supF13.subgroupSizeControl;        // required subgroup size
        f13.computeFullSubgroups       = supF13.computeFullSubgroups;
        features2.features.shaderInt16 = sup2.features.shaderInt16;
#endif

        VkDeviceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        ci.pNext = &features2;
        ci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
        ci.pQueueCreateInfos = qcis.data();
        ci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();

        check(vkCreateDevice(physicalDevice_, &ci, nullptr, &device_), "vkCreateDevice");

        vkGetDeviceQueue(device_, queueFamilies_.graphics, 0, &graphicsQueue_);
        vkGetDeviceQueue(device_, queueFamilies_.present, 0, &presentQueue_);

        // EXT_debug_utils object-name function — loaded once for the whole
        // app, used by setObjectName helpers. Null when the extension isn't
        // enabled (validation off); the helpers detect that and no-op.
        setObjectNameFn_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
                vkGetDeviceProcAddr(device_, "vkSetDebugUtilsObjectNameEXT"));

        if (rayTracingEnabled_) {
            auto load = [this](const char* name, void** dst) {
                *dst = reinterpret_cast<void*>(vkGetDeviceProcAddr(device_, name));
                if (!*dst) {
                    throw std::runtime_error(std::string("[VulkanContext] vkGetDeviceProcAddr(") +
                                             name + ") returned null");
                }
            };
            load("vkCreateAccelerationStructureKHR",        reinterpret_cast<void**>(&rt_.createAccelerationStructure));
            load("vkDestroyAccelerationStructureKHR",       reinterpret_cast<void**>(&rt_.destroyAccelerationStructure));
            load("vkGetAccelerationStructureBuildSizesKHR", reinterpret_cast<void**>(&rt_.getAccelerationStructureBuildSizes));
            load("vkCmdBuildAccelerationStructuresKHR",     reinterpret_cast<void**>(&rt_.cmdBuildAccelerationStructures));
            load("vkGetAccelerationStructureDeviceAddressKHR",
                 reinterpret_cast<void**>(&rt_.getAccelerationStructureDeviceAddress));
            load("vkCreateRayTracingPipelinesKHR",       reinterpret_cast<void**>(&rt_.createRayTracingPipelines));
            load("vkGetRayTracingShaderGroupHandlesKHR", reinterpret_cast<void**>(&rt_.getRayTracingShaderGroupHandles));
            load("vkCmdTraceRaysKHR",                    reinterpret_cast<void**>(&rt_.cmdTraceRays));
            // Not through `load`: a missing compaction entry point turns
            // compaction off instead of failing device creation.
            rt_.cmdWriteAccelerationStructuresProperties =
                    reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
                            vkGetDeviceProcAddr(device_, "vkCmdWriteAccelerationStructuresPropertiesKHR"));
            rt_.cmdCopyAccelerationStructure =
                    reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(
                            vkGetDeviceProcAddr(device_, "vkCmdCopyAccelerationStructureKHR"));
        }
    }

    namespace {
        // Shared body of the three setObjectName overloads — same call shape,
        // only objectType + handle differ. Validation-off path early-outs at
        // the null function-pointer check.
        void setObjectNameImpl(PFN_vkSetDebugUtilsObjectNameEXT fn,
                               VkDevice device, VkObjectType type,
                               uint64_t handle, const char* name) {
            if (!fn || handle == 0 || !name) return;
            VkDebugUtilsObjectNameInfoEXT info{};
            info.sType        = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
            info.objectType   = type;
            info.objectHandle = handle;
            info.pObjectName  = name;
            fn(device, &info);
        }
    }

    void VulkanContext::dumpPipelineStats(VkPipeline pipe, const char* label) const {
        if (!pipelineStatsEnabled_ || pipe == VK_NULL_HANDLE) return;

        auto getProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
                vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
        auto getStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
                vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
        if (!getProps || !getStats) return;

        VkPipelineInfoKHR pi{};
        pi.sType    = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        pi.pipeline = pipe;

        uint32_t nExec = 0;
        if (getProps(device_, &pi, &nExec, nullptr) != VK_SUCCESS || nExec == 0) return;
        std::vector<VkPipelineExecutablePropertiesKHR> execs(nExec);
        for (auto& e : execs) e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        getProps(device_, &pi, &nExec, execs.data());

        for (uint32_t i = 0; i < nExec; ++i) {
            VkPipelineExecutableInfoKHR ei{};
            ei.sType           = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
            ei.pipeline        = pipe;
            ei.executableIndex = i;

            uint32_t nStats = 0;
            if (getStats(device_, &ei, &nStats, nullptr) != VK_SUCCESS || nStats == 0) continue;
            std::vector<VkPipelineExecutableStatisticKHR> stats(nStats);
            for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            getStats(device_, &ei, &nStats, stats.data());

            THREEPP_LOG(kLogPipelineStats, Info) << label << " / " << execs[i].name << ":";
            for (const auto& s : stats) {
                log::Line line(kLogPipelineStats, log::Level::Info);
                line << "    " << s.name << " = ";
                switch (s.format) {
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                        line << (s.value.b32 ? "true" : "false"); break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                        line << s.value.i64; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                        line << s.value.u64; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                        line << s.value.f64; break;
                    default: line << "?"; break;
                }
            }
        }
    }

    int64_t VulkanContext::pipelineStat(VkPipeline pipe, const char* name) const {
        if (!pipelineStatsEnabled_ || pipe == VK_NULL_HANDLE) return -1;

        auto getStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
                vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
        if (!getStats) return -1;

        VkPipelineExecutableInfoKHR ei{};
        ei.sType           = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        ei.pipeline        = pipe;
        ei.executableIndex = 0;

        uint32_t nStats = 0;
        if (getStats(device_, &ei, &nStats, nullptr) != VK_SUCCESS || nStats == 0) return -1;
        std::vector<VkPipelineExecutableStatisticKHR> stats(nStats);
        for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        getStats(device_, &ei, &nStats, stats.data());

        for (const auto& s : stats) {
            if (std::strcmp(s.name, name) != 0) continue;
            switch (s.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:  return s.value.i64;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: return static_cast<int64_t>(s.value.u64);
                default: return -1;
            }
        }
        return -1;
    }

    void VulkanContext::setObjectName(VkImage image, const char* name) const {
        setObjectNameImpl(setObjectNameFn_, device_, VK_OBJECT_TYPE_IMAGE,
                          reinterpret_cast<uint64_t>(image), name);
    }

    void VulkanContext::setObjectName(VkImageView view, const char* name) const {
        setObjectNameImpl(setObjectNameFn_, device_, VK_OBJECT_TYPE_IMAGE_VIEW,
                          reinterpret_cast<uint64_t>(view), name);
    }

    void VulkanContext::setObjectName(VkBuffer buffer, const char* name) const {
        setObjectNameImpl(setObjectNameFn_, device_, VK_OBJECT_TYPE_BUFFER,
                          reinterpret_cast<uint64_t>(buffer), name);
    }

    void VulkanContext::createAllocator() {
        VmaAllocatorCreateInfo ci{};
        ci.physicalDevice = physicalDevice_;
        ci.device = device_;
        ci.instance = instance_;
        ci.vulkanApiVersion = VK_API_VERSION_1_3;
        // Unconditional: buffers are created with device-address usage in both
        // modes (geometry buffer references), and bufferDeviceAddress is core
        // in Vulkan 1.3.
        ci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        // The step by which memory is taken from the driver; VMA's default of
        // 256 MB left most of the last block unused. An allocation over half a
        // block gets memory of its own.
        ci.preferredLargeHeapBlockSize = 64ull << 20;
        check(vmaCreateAllocator(&ci, &allocator_), "vmaCreateAllocator");
    }

    void VulkanContext::createSwapchain() {
        if (offscreen_) {
            // A headless canvas with no headless surface: one image per frame
            // in flight, with the usages a swapchain image is given below plus
            // TRANSFER_SRC, at the requested size. Nothing about it depends on
            // the hidden window.
            int ww = 0, wh = 0;
            glfwGetFramebufferSize(window_, &ww, &wh);
            const VkExtent2D extent{requestedExtent_.width ? requestedExtent_.width : static_cast<uint32_t>(ww),
                                    requestedExtent_.height ? requestedExtent_.height : static_cast<uint32_t>(wh)};
            VkImageFormatProperties ifp{};
            const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (vkGetPhysicalDeviceImageFormatProperties(physicalDevice_, VK_FORMAT_B8G8R8A8_UNORM,
                                                         VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                                         &ifp) != VK_SUCCESS ||
                extent.width > ifp.maxExtent.width || extent.height > ifp.maxExtent.height) {
                throw std::runtime_error("[VulkanContext] headless canvas: " + std::to_string(extent.width) +
                                         "x" + std::to_string(extent.height) +
                                         " B8G8R8A8 storage images are not supported by this device");
            }
            swapchainFormat_      = VK_FORMAT_B8G8R8A8_UNORM;
            swapchainExtent_      = extent;
            swapchainTransferSrc_ = true;
            swapchainImages_.assign(impl::kFramesInFlight, VK_NULL_HANDLE);
            offscreenAllocs_.assign(impl::kFramesInFlight, VK_NULL_HANDLE);
            for (uint32_t i = 0; i < impl::kFramesInFlight; ++i) {
                VkImageCreateInfo ici{};
                ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ici.imageType     = VK_IMAGE_TYPE_2D;
                ici.format        = swapchainFormat_;
                ici.extent        = {extent.width, extent.height, 1};
                ici.mipLevels     = 1;
                ici.arrayLayers   = 1;
                ici.samples       = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
                ici.usage         = usage;
                ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VmaAllocationCreateInfo aci{};
                aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
                check(vmaCreateImage(allocator_, &ici, &aci, &swapchainImages_[i], &offscreenAllocs_[i], nullptr),
                      "vmaCreateImage(offscreen frame)");
                setObjectName(swapchainImages_[i], "offscreenFrame");
            }
            if (ww > 0 && wh > 0 && (static_cast<uint32_t>(ww) != extent.width ||
                                     static_cast<uint32_t>(wh) != extent.height)) {
                THREEPP_LOG(kLogDevice, Debug) << "headless canvas renders " << extent.width << "x" << extent.height
                                               << " offscreen (its hidden window got " << ww << "x" << wh << ")";
            }
            return;
        }
        if (dxgiWanted_ && createDxgiSwapchain()) return;

        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice_, surface_, &caps);

        uint32_t fmtN = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmtN, nullptr);
        std::vector<VkSurfaceFormatKHR> formats(fmtN);
        vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmtN, formats.data());

        VkSurfaceFormatKHR chosenFmt = formats[0];
        for (const auto& f : formats) {
            if (f.format == VK_FORMAT_B8G8R8A8_UNORM &&
                f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosenFmt = f;
                break;
            }
        }
        if (chosenFmt.format != VK_FORMAT_B8G8R8A8_UNORM) {
            // Every CPU readback (readRGBPixels, scene capture, view readback)
            // and the event-camera shaders assume BGRA byte order in the
            // swapchain image. No known desktop ICD omits BGRA8_UNORM, but if
            // one ever does, swapped channels should be diagnosable from the
            // log rather than from staring at pink screenshots.
            THREEPP_LOG(kLogDevice, Warn) << "the surface does not offer B8G8R8A8_UNORM; using VkFormat "
                                          << chosenFmt.format << ". CPU readbacks assume BGRA byte order, "
                                             "so their channels may come out swapped";
        }

        uint32_t pmN = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &pmN, nullptr);
        std::vector<VkPresentModeKHR> presentModes(pmN);
        vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &pmN, presentModes.data());
        // Honor the canvas vsync flag. vsync (default) -> FIFO: present blocks on
        // the display refresh, capping the render loop to the monitor rate instead
        // of spinning the GPU at 100% (and avoids starving
        // co-resident compute such as on-device inference). On Windows only where
        // DXGI (above) could not be had: its queue is long. vsync off -> prefer
        // MAILBOX (uncapped, no tearing) then IMMEDIATE, for lowest latency / fastest
        // progressive temporal (TAA/ReSTIR) convergence.
        VkPresentModeKHR chosenMode = VK_PRESENT_MODE_FIFO_KHR;// guaranteed; vsync-capped
        if (!vsync_) {
            bool hasMailbox = false, hasImmediate = false;
            for (auto m : presentModes) {
                if (m == VK_PRESENT_MODE_MAILBOX_KHR) hasMailbox = true;
                if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) hasImmediate = true;
            }
            if (hasMailbox) chosenMode = VK_PRESENT_MODE_MAILBOX_KHR;
            else if (hasImmediate) chosenMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
        THREEPP_LOG(kLogDevice, Debug) << "present mode: "
                                       << (chosenMode == VK_PRESENT_MODE_FIFO_KHR      ? "FIFO (vsync)"
                                           : chosenMode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX"
                                                                                       : "IMMEDIATE");

        VkExtent2D extent = caps.currentExtent;
        if (headlessSurface_ && requestedExtent_.width > 0 && requestedExtent_.height > 0) {
            // A headless surface has no window to define it: the canvas's own
            // request does, as on the offscreen path.
            extent.width  = std::clamp(requestedExtent_.width, caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(requestedExtent_.height, caps.minImageExtent.height, caps.maxImageExtent.height);
            if (extent.width != requestedExtent_.width || extent.height != requestedExtent_.height) {
                THREEPP_LOG(kLogDevice, Warn) << "the headless surface clamps the requested " << requestedExtent_.width
                                              << "x" << requestedExtent_.height << " to " << extent.width << "x" << extent.height;
            }
        } else if (extent.width == UINT32_MAX || headlessSurface_) {
            // No window defines the extent, so the canvas window size does.
            // The special "application chooses" value covers most of this, but
            // a headless surface needs the override unconditionally: nothing
            // pins its currentExtent to reality, and not every ICD returns the
            // special value there (SwiftShader reports a fixed 1280x720).
            int w, h;
            glfwGetFramebufferSize(window_, &w, &h);
            extent.width = std::clamp<uint32_t>(static_cast<uint32_t>(w),
                                                 caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp<uint32_t>(static_cast<uint32_t>(h),
                                                  caps.minImageExtent.height, caps.maxImageExtent.height);
        }

        uint32_t imageCount = caps.minImageCount + 1;
        if (presentSuppressed_) {
            // Suppressed presents mean the frame loop holds one acquired image
            // per frame-in-flight slot for the swapchain's whole lifetime, and
            // vkAcquireNextImageKHR may only be relied on to return without
            // blocking while at most (imageCount - minImageCount + 1) images are
            // app-owned. minImageCount + kFramesInFlight keeps that headroom at
            // one spare image no matter what the surface reports as its minimum.
            imageCount = caps.minImageCount + impl::kFramesInFlight;
        }
        if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
            imageCount = caps.maxImageCount;
        }

        VkSwapchainCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        ci.surface = surface_;
        ci.minImageCount = imageCount;
        ci.imageFormat = chosenFmt.format;
        ci.imageColorSpace = chosenFmt.colorSpace;
        ci.imageExtent = extent;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        // readRGBPixels()/addSceneCapturePass() copy straight from the swapchain
        // image, which is only legal when the image was created with
        // TRANSFER_SRC usage (VUID-vkCmdCopyImageToBuffer-srcImage-00186).
        // Every desktop WSI supports it in practice, but the spec only
        // guarantees COLOR_ATTACHMENT — request it conditionally and remember
        // the answer so the readback entry points can fail loudly instead of
        // issuing an invalid copy.
        swapchainTransferSrc_ = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        if (swapchainTransferSrc_) ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        ci.presentMode = chosenMode;
        ci.clipped = VK_TRUE;

        const uint32_t fams[] = {queueFamilies_.graphics, queueFamilies_.present};
        if (queueFamilies_.graphics != queueFamilies_.present) {
            ci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            ci.queueFamilyIndexCount = 2;
            ci.pQueueFamilyIndices = fams;
        } else {
            ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }

        check(vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_), "vkCreateSwapchainKHR");

        swapchainFormat_ = chosenFmt.format;
        swapchainExtent_ = extent;

        uint32_t imN = 0;
        vkGetSwapchainImagesKHR(device_, swapchain_, &imN, nullptr);
        swapchainImages_.resize(imN);
        vkGetSwapchainImagesKHR(device_, swapchain_, &imN, swapchainImages_.data());
    }

    // The window's images through DXGI: new ones for its present size. False,
    // for good, when this window cannot have them: it gets a Vulkan swapchain.
    bool VulkanContext::createDxgiSwapchain() {
        int w = 0, h = 0;
        glfwGetFramebufferSize(window_, &w, &h);
        const VkExtent2D extent{static_cast<uint32_t>(std::max(w, 1)), static_cast<uint32_t>(std::max(h, 1))};
        if (dxgi_) {
            // The renderer's descriptors count on the number of images it began
            // with, so there is no changing over to a Vulkan swapchain here.
            dxgi_->resize(extent);
        } else {
            std::string why;
            dxgi_ = DxgiSwapchain::create(physicalDevice_, device_, window_, extent, impl::kFramesInFlight, why);
            if (!dxgi_) {
                dxgiWanted_ = false;
                THREEPP_LOG(kLogDevice, Warn) << "vsync: no DXGI swap chain for this window (" << why
                                              << "); with a Vulkan swapchain the picture trails the input by several refreshes";
                return false;
            }
            THREEPP_LOG(kLogDevice, Debug) << "present mode: DXGI flip model (vsync)";
        }
        swapchainFormat_      = VK_FORMAT_B8G8R8A8_UNORM;
        swapchainExtent_      = extent;
        swapchainTransferSrc_ = true;
        swapchainImages_      = dxgi_->images();
        for (VkImage image : swapchainImages_) setObjectName(image, "windowFrame");
        return true;
    }

    void VulkanContext::createSwapchainImageViews() {
        swapchainImageViews_.resize(swapchainImages_.size());
        for (size_t i = 0; i < swapchainImages_.size(); ++i) {
            VkImageViewCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ci.image = swapchainImages_[i];
            ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ci.format = swapchainFormat_;
            ci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ci.subresourceRange.baseMipLevel = 0;
            ci.subresourceRange.levelCount = 1;
            ci.subresourceRange.baseArrayLayer = 0;
            ci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(device_, &ci, nullptr, &swapchainImageViews_[i]), "vkCreateImageView");
        }
    }

    void VulkanContext::destroySwapchainResources() {
        for (auto v : swapchainImageViews_) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(device_, v, nullptr);
        }
        swapchainImageViews_.clear();
        if (offscreen_) {
            for (size_t i = 0; i < swapchainImages_.size() && i < offscreenAllocs_.size(); ++i) {
                if (swapchainImages_[i] != VK_NULL_HANDLE) vmaDestroyImage(allocator_, swapchainImages_[i], offscreenAllocs_[i]);
            }
            offscreenAllocs_.clear();
        }
        if (swapchain_ != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device_, swapchain_, nullptr);
            swapchain_ = VK_NULL_HANDLE;
        }
        swapchainImages_.clear();
    }

    void VulkanContext::recreateSwapchain() {
        // First, on every path: the caller goes on to replace what the frames
        // in flight use (semaphores, render-extent images).
        vkDeviceWaitIdle(device_);
        // A minimised window's framebuffer is 0x0, and no swapchain can be made
        // at that extent: keep the current one, and leave the recreate to a
        // call made once the window is back (the renderer drops frames until
        // then). Never wait here for the window: that held whatever loop
        // called the renderer for as long as the window stayed minimised, and
        // a close while minimised hung. (A window's frames only: an offscreen
        // ring has no window to minimise.)
        if (!offscreen_) {
            int w = 0, h = 0;
            glfwGetFramebufferSize(window_, &w, &h);
            if (w == 0 || h == 0) return;
        }
        destroySwapchainResources();
        createSwapchain();
        createSwapchainImageViews();
    }

    // ── ValidationReport.hpp ────────────────────────────────────────────────
    // Defined here, next to the messenger callback that feeds them, so the
    // counters stay internal to this TU. The public declarations carry no Vulkan
    // types precisely so that a test can read them without the PRIVATE Vulkan /
    // VMA include paths.

    std::uint32_t validationErrorCount() {
        return gValidationErrors.load(std::memory_order_relaxed);
    }

    std::uint32_t validationWarningCount() {
        return gValidationWarnings.load(std::memory_order_relaxed);
    }

    bool validationActive() {
        return gValidationActive.load();
    }

}// namespace threepp::vulkan
