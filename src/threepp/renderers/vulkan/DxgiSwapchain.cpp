#include "DxgiSwapchain.hpp"

#include "PresentDepth.hpp"
#include "VulkanCpuPhaseProf.hpp"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <vulkan/vulkan_win32.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace threepp::vulkan {

    namespace {

        // One on the screen, up to PresentDepth::kMost - 1 waiting for it, and one to copy into.
        constexpr UINT kBuffers = PresentDepth::kMost + 1;
        constexpr DXGI_FORMAT kFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
        constexpr VkFormat kVkFormat = VK_FORMAT_B8G8R8A8_UNORM;
        constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        constexpr UINT kChainFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        constexpr DWORD kTurnTimeoutMs = 100;
        // Far beyond any frame: only a Vulkan device lost by itself, whose fence Direct3D would wait for without end.
        constexpr DWORD kIdleTimeoutMs = 5000;
        constexpr DWORD kPreciseTimer = 0x2;// CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, Windows 10 1803

        std::atomic<int> liveWindows{0};

        // The clock the swap chain's statistics are in.
        double milliseconds(LARGE_INTEGER ticks) {
            static const double perSecond = [] {
                LARGE_INTEGER f;
                QueryPerformanceFrequency(&f);
                return static_cast<double>(f.QuadPart);
            }();
            return 1000.0 * static_cast<double>(ticks.QuadPart) / perSecond;
        }

        double nowMs() {
            LARGE_INTEGER t;
            QueryPerformanceCounter(&t);
            return milliseconds(t);
        }

        std::string code(HRESULT hr) {
            char text[16];
            std::snprintf(text, sizeof text, "0x%08lx", static_cast<unsigned long>(hr));
            return text;
        }

        bool good(HRESULT hr, const char* what, std::string& why) {
            if (SUCCEEDED(hr)) return true;
            why = std::string(what) + " failed (" + code(hr) + ")";
            return false;
        }

        bool good(VkResult r, const char* what, std::string& why) {
            if (r == VK_SUCCESS) return true;
            why = std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")";
            return false;
        }

        struct Handle {
            HANDLE h = nullptr;
            Handle() = default;
            Handle(const Handle&) = delete;
            Handle& operator=(const Handle&) = delete;
            ~Handle() {
                if (h) CloseHandle(h);
            }
        };

        // Loaded when a window is first shown this way: threepp.dll does not depend on Direct3D, and a program
        // without such a window never loads it.
        template<class Fn>
        Fn systemFunction(const wchar_t* dll, const char* name) {
            const HMODULE module = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            return module ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(module, name))) : nullptr;
        }

        // Whether Vulkan can take Direct3D 12's textures and fences, and which graphics card it runs on.
        bool interopSupported(VkPhysicalDevice physicalDevice, LUID& luid, std::string& why) {

            VkPhysicalDeviceIDProperties id{};
            id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props.pNext = &id;
            vkGetPhysicalDeviceProperties2(physicalDevice, &props);
            if (!id.deviceLUIDValid) {
                why = "the Vulkan device is no graphics card Windows knows";
                return false;
            }
            static_assert(sizeof(LUID) == VK_LUID_SIZE);
            std::memcpy(&luid, id.deviceLUID, sizeof luid);

            VkPhysicalDeviceExternalImageFormatInfo externalImage{};
            externalImage.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
            externalImage.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
            VkPhysicalDeviceImageFormatInfo2 image{};
            image.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
            image.pNext = &externalImage;
            image.format = kVkFormat;
            image.type = VK_IMAGE_TYPE_2D;
            image.tiling = VK_IMAGE_TILING_OPTIMAL;
            image.usage = kUsage;
            VkExternalImageFormatProperties externalProps{};
            externalProps.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
            VkImageFormatProperties2 imageProps{};
            imageProps.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
            imageProps.pNext = &externalProps;
            if (vkGetPhysicalDeviceImageFormatProperties2(physicalDevice, &image, &imageProps) != VK_SUCCESS ||
                !(externalProps.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
                why = "the driver cannot draw into Direct3D 12 textures";
                return false;
            }

            VkSemaphoreTypeCreateInfo timeline{};
            timeline.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkPhysicalDeviceExternalSemaphoreInfo semaphore{};
            semaphore.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
            semaphore.pNext = &timeline;
            semaphore.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            VkExternalSemaphoreProperties semaphoreProps{};
            semaphoreProps.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
            vkGetPhysicalDeviceExternalSemaphoreProperties(physicalDevice, &semaphore, &semaphoreProps);
            if (!(semaphoreProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT)) {
                why = "the driver cannot wait for Direct3D 12 fences";
                return false;
            }
            return true;
        }

    }// namespace

    struct DxgiSwapchain::Impl {

        HWND window = nullptr;
        VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;
        PFN_vkGetMemoryWin32HandlePropertiesKHR memoryHandleProperties = nullptr;
        PFN_vkImportSemaphoreWin32HandleKHR importSemaphore = nullptr;

        ComPtr<ID3D12Device> d3d;
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<IDXGISwapChain3> chain;
        std::array<ComPtr<ID3D12Resource>, kBuffers> buffers;

        // The same fence twice: Direct3D's object and Vulkan's timeline semaphore.
        struct SharedFence {
            ComPtr<ID3D12Fence> fence;
            VkSemaphore semaphore = VK_NULL_HANDLE;
        };
        SharedFence drawn, copied;
        ComPtr<ID3D12Fence> idle;// the queue's own, behind its presents
        std::uint64_t idleValue = 0;
        Handle event;

        struct Picture {
            ComPtr<ID3D12Resource> texture;
            VkImage image = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            std::uint64_t value = 0;// of `copied`, once the window has its copy
        };
        std::uint32_t pictureCount = 0;
        std::vector<Picture> pictures;
        std::vector<VkImage> images;

        // The copy of each picture into each of the window's buffers, recorded once: a frame only submits one.
        struct Copy {
            ComPtr<ID3D12GraphicsCommandList> list;
            std::uint64_t value = 0;// of `copied`, once it is made
        };
        ComPtr<ID3D12CommandAllocator> copyMemory;
        std::vector<std::array<Copy, kBuffers>> copies;// by picture

        std::uint64_t drawnValue = 0; // given out by the last signalDrawn()
        std::uint64_t copiedValue = 0;// of the last picture presented

        // The turns. The swap chain's frame latency object is a semaphore: it holds one turn for each picture that may
        // be under way, gets one back when the window has taken a picture, and a frame takes one before it begins.
        // Counted here, so that a frame can ask for more or fewer under way than the frame before.
        Handle turn;
        std::uint64_t granted = 0;// turns there were at the start: all are taken at once
        std::uint64_t taken = 0;
        std::uint64_t shown = 0;// pictures presented
        bool stalled = false;   // the window takes none, and frames go on without a turn
        std::uint64_t ahead = PresentDepth::kMost;// pictures the last turn was taken with
        double turnMs = 0;      // when the window gave that turn back. 0: not known, it was there already

        HMONITOR monitor = nullptr;
        float refresh = 1000.f / 60.f;
        int refreshAge = 0;

        double syncMs = 0;   // a refresh of the window's monitor. 0: not known
        UINT syncCount = 0;  // its number
        double periodMs = 0; // from one refresh to the next, as measured
        int apart = 0;       // frames for which the desktop is taken to run at another monitor's pace
        bool holding = false;// pictures wait for the refresh, see waitForRefresh()
        Handle timer;

        bool counted = false;// in liveWindows

        ~Impl() {
            waitIdle();
            dropPictures();
            for (auto* f : {&drawn, &copied}) {
                if (f->semaphore) vkDestroySemaphore(device, f->semaphore, nullptr);
            }
            if (counted) --liveWindows;
        }

        void waitFor(ID3D12Fence* fence, std::uint64_t value) const {
            // Again after each wake, which may have been for an earlier wait that ran out of time. A lost device
            // completes every value.
            while (fence->GetCompletedValue() < value) {
                if (FAILED(fence->SetEventOnCompletion(value, event.h))) return;
                if (WaitForSingleObject(event.h, kIdleTimeoutMs) != WAIT_OBJECT_0) return;
            }
        }

        // Until Direct3D has nothing left to do, its presents included.
        void waitIdle() {
            if (!queue || !idle) return;
            if (SUCCEEDED(queue->Signal(idle.Get(), ++idleValue))) waitFor(idle.Get(), idleValue);
        }

        bool makeFence(SharedFence& f, std::string& why) {

            if (!good(d3d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&f.fence)), "ID3D12Device::CreateFence", why)) return false;
            Handle shared;
            if (!good(d3d->CreateSharedHandle(f.fence.Get(), nullptr, GENERIC_ALL, nullptr, &shared.h), "CreateSharedHandle(fence)", why)) return false;

            VkSemaphoreTypeCreateInfo type{};
            type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            ci.pNext = &type;
            if (!good(vkCreateSemaphore(device, &ci, nullptr, &f.semaphore), "vkCreateSemaphore(timeline)", why)) return false;
            VkImportSemaphoreWin32HandleInfoKHR import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
            import.semaphore = f.semaphore;
            import.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            import.handle = shared.h;
            return good(importSemaphore(device, &import), "vkImportSemaphoreWin32HandleKHR", why);
        }

        bool makePicture(Picture& p, VkExtent2D extent, std::string& why) {

            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            desc.Width = extent.width;
            desc.Height = extent.height;
            desc.DepthOrArraySize = 1;
            desc.MipLevels = 1;
            desc.Format = kFormat;
            desc.SampleDesc.Count = 1;
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (!good(d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                   IID_PPV_ARGS(&p.texture)),
                      "CreateCommittedResource(shared picture)", why)) return false;
            Handle shared;
            if (!good(d3d->CreateSharedHandle(p.texture.Get(), nullptr, GENERIC_ALL, nullptr, &shared.h), "CreateSharedHandle(picture)", why)) return false;

            VkExternalMemoryImageCreateInfo external{};
            external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
            external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.pNext = &external;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = kVkFormat;
            ci.extent = {extent.width, extent.height, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = kUsage;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (!good(vkCreateImage(device, &ci, nullptr, &p.image), "vkCreateImage(shared picture)", why)) return false;

            VkMemoryWin32HandlePropertiesKHR handleProps{};
            handleProps.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR;
            if (!good(memoryHandleProperties(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, shared.h, &handleProps),
                      "vkGetMemoryWin32HandlePropertiesKHR", why)) return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(device, p.image, &req);
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);
            const std::uint32_t allowed = req.memoryTypeBits & handleProps.memoryTypeBits;
            std::uint32_t type = UINT32_MAX;
            for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == UINT32_MAX; ++i) {
                if ((allowed >> i & 1u) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = i;
            }
            if (type == UINT32_MAX) {
                why = "no Vulkan memory type for a Direct3D 12 texture";
                return false;
            }

            VkMemoryDedicatedAllocateInfo dedicated{};
            dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            dedicated.image = p.image;
            VkImportMemoryWin32HandleInfoKHR import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
            import.pNext = &dedicated;
            import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
            import.handle = shared.h;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.pNext = &import;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            return good(vkAllocateMemory(device, &ai, nullptr, &p.memory), "vkAllocateMemory(shared picture)", why) &&
                   good(vkBindImageMemory(device, p.image, p.memory, 0), "vkBindImageMemory(shared picture)", why);
        }

        bool makePictures(VkExtent2D extent, std::string& why) {

            pictures.resize(pictureCount);
            for (auto& p : pictures) {
                if (!makePicture(p, extent, why)) return false;
                images.push_back(p.image);
            }
            return true;
        }

        void dropPictures() {

            for (auto& p : pictures) {
                if (p.image) vkDestroyImage(device, p.image, nullptr);
                if (p.memory) vkFreeMemory(device, p.memory, nullptr);
            }
            pictures.clear();
            images.clear();
        }

        bool takeBuffers(std::string& why) {

            for (UINT i = 0; i < kBuffers; ++i) {
                if (!good(chain->GetBuffer(i, IID_PPV_ARGS(&buffers[i])), "IDXGISwapChain::GetBuffer", why)) return false;
            }
            return true;
        }

        // After every change of the pictures or the buffers, with none of the copies on its way.
        bool recordCopies(std::string& why) {

            if (!good(copyMemory->Reset(), "ID3D12CommandAllocator::Reset", why)) return false;
            copies.resize(pictures.size());
            for (std::size_t i = 0; i < pictures.size(); ++i) {
                for (UINT b = 0; b < kBuffers; ++b) {
                    auto& list = copies[i][b].list;
                    const HRESULT open = list ? list->Reset(copyMemory.Get(), nullptr)
                                              : d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, copyMemory.Get(), nullptr, IID_PPV_ARGS(&list));
                    if (!good(open, "opening a command list", why)) return false;
                    D3D12_RESOURCE_BARRIER barrier{};
                    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    barrier.Transition.pResource = buffers[b].Get();
                    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
                    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                    list->ResourceBarrier(1, &barrier);
                    // The picture rests in COMMON, Vulkan's GENERAL, and a copy may read it from there.
                    list->CopyResource(buffers[b].Get(), pictures[i].texture.Get());
                    std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
                    list->ResourceBarrier(1, &barrier);
                    if (!good(list->Close(), "ID3D12GraphicsCommandList::Close", why)) return false;
                }
            }
            return true;
        }

        bool waitTurn(DWORD timeoutMs) const {
            return WaitForSingleObject(turn.h, timeoutMs) == WAIT_OBJECT_0;
        }

        // Asks the window when its monitor refreshed last.
        void readRefresh() {

            DXGI_FRAME_STATISTICS now{};
            if (FAILED(chain->GetFrameStatistics(&now)) || now.SyncQPCTime.QuadPart == 0) {
                syncMs = 0;
                return;
            }
            const double at = milliseconds(now.SyncQPCTime);
            const UINT refreshes = now.SyncRefreshCount - syncCount;
            if (syncMs > 0 && refreshes > 0 && refreshes < 10) {
                const double period = (at - syncMs) / refreshes;
                if (std::abs(period / refresh - 1.0) < 0.1) periodMs += 0.1 * (period - periodMs);
            }
            syncMs = at;
            syncCount = now.SyncRefreshCount;
        }

        // From the last turn to the refresh of the window's monitor that follows it. Negative: not known.
        [[nodiscard]] double refreshAfterTurn() const {

            // A window nobody sees has old statistics.
            if (syncMs == 0 || periodMs <= 0 || std::abs(turnMs - syncMs) > 10 * periodMs) return -1;
            const double since = turnMs - syncMs;
            return periodMs - (since - periodMs * std::floor(since / periodMs));
        }

        // With two monitors the desktop may keep the other one's pace. Its turn then comes at any time between two
        // refreshes of this window's monitor, and that time drifts. It still shows one picture per refresh of the
        // window's own monitor: of two that are finished between the same two refreshes, the second is a turn late.
        // At 60.00 and 59.95 Hz that made every other picture late for seconds, three times a minute, in a program
        // whose work ended about when the refresh came: now before it, now after.
        // So when the refresh comes soon after the turn, a picture that is ready earlier is held back until it has
        // passed. That costs no time: the desktop takes the picture at the same turn, and the program would have waited
        // for that anyway. When the refresh comes late after the turn, work short enough for one picture ahead is done
        // before it, and nothing is held back. Each change from one to the other makes one picture late, so the limits
        // lie apart.
        void waitForRefresh() {

            const double after = ahead == 1 && timer.h ? refreshAfterTurn() : -1;
            holding = after >= 0 && after < (holding ? 0.45 : 0.4) * periodMs;
            if (!holding) return;
            const double left = turnMs + after + 0.5 - nowMs();// half a millisecond: how far off `after` can be
            if (left <= 0) return;
            LARGE_INTEGER due;
            due.QuadPart = -static_cast<LONGLONG>(left * 1e4);
            if (SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer.h, kTurnTimeoutMs);
        }
    };

    std::vector<const char*> DxgiSwapchain::deviceExtensions() {

        return {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
    }

    std::unique_ptr<DxgiSwapchain> DxgiSwapchain::create(VkPhysicalDevice physicalDevice, VkDevice device, GLFWwindow* window,
                                                         VkExtent2D extent, std::uint32_t pictures, std::string& why) {

        auto s = std::make_unique<Impl>();
        s->window = glfwGetWin32Window(window);
        s->physicalDevice = physicalDevice;
        s->device = device;
        s->pictureCount = pictures;
        if (!s->window) {
            why = "it is no window of the Windows desktop";
            return nullptr;
        }
        LUID luid{};
        if (!interopSupported(physicalDevice, luid, why)) return nullptr;
        s->memoryHandleProperties = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(
                vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandlePropertiesKHR"));
        s->importSemaphore = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
                vkGetDeviceProcAddr(device, "vkImportSemaphoreWin32HandleKHR"));
        if (!s->memoryHandleProperties || !s->importSemaphore) {
            why = "the driver lacks VK_KHR_external_memory_win32 or VK_KHR_external_semaphore_win32";
            return nullptr;
        }

        const auto createFactory = systemFunction<HRESULT(WINAPI*)(UINT, REFIID, void**)>(L"dxgi.dll", "CreateDXGIFactory2");
        const auto createDevice = systemFunction<PFN_D3D12_CREATE_DEVICE>(L"d3d12.dll", "D3D12CreateDevice");
        if (!createFactory || !createDevice) {
            why = "this Windows has no Direct3D 12";
            return nullptr;
        }
        ComPtr<IDXGIFactory4> factory;
        if (!good(createFactory(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2", why)) return nullptr;
        ComPtr<IDXGIAdapter> adapter;
        if (!good(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "EnumAdapterByLuid", why)) return nullptr;
        if (!good(createDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&s->d3d)), "D3D12CreateDevice", why)) return nullptr;

        D3D12_COMMAND_QUEUE_DESC queueDesc{};
        queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        queueDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;// a finished picture goes before the next one's drawing
        if (!good(s->d3d->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&s->queue)), "CreateCommandQueue", why)) return nullptr;
        if (!good(s->d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&s->copyMemory)), "CreateCommandAllocator", why)) return nullptr;
        s->event.h = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!s->event.h) {
            why = "CreateEvent failed";
            return nullptr;
        }
        if (!good(s->d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s->idle)), "ID3D12Device::CreateFence", why)) return nullptr;
        if (!s->makeFence(s->drawn, why) || !s->makeFence(s->copied, why)) return nullptr;
        if (!s->makePictures(extent, why)) return nullptr;

        // Last, when nothing of the interop can fail any more: a window has room for one flip-model swap chain, and a
        // Vulkan swapchain made after a failure here needs it.
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = extent.width;
        desc.Height = extent.height;
        desc.Format = kFormat;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = kBuffers;
        desc.Scaling = DXGI_SCALING_STRETCH;// while the window is dragged larger, until the picture follows
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        desc.Flags = kChainFlags;
        ComPtr<IDXGISwapChain1> chain;
        if (!good(factory->CreateSwapChainForHwnd(s->queue.Get(), s->window, &desc, nullptr, nullptr, &chain), "CreateSwapChainForHwnd", why)) return nullptr;
        // The canvas has its own fullscreen, and its keys are the application's.
        factory->MakeWindowAssociation(s->window, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
        if (!good(chain.As(&s->chain), "IDXGISwapChain3", why)) return nullptr;
        if (!good(s->chain->SetMaximumFrameLatency(PresentDepth::kMost), "SetMaximumFrameLatency", why)) return nullptr;
        s->timer.h = CreateWaitableTimerExW(nullptr, nullptr, kPreciseTimer, TIMER_ALL_ACCESS);
        s->turn.h = s->chain->GetFrameLatencyWaitableObject();
        if (!s->turn.h) {
            why = "the swap chain has no frame latency object";
            return nullptr;
        }
        while (s->granted < PresentDepth::kMost && s->waitTurn(kTurnTimeoutMs)) ++s->granted;
        s->taken = s->granted;
        if (s->granted == 0) {
            why = "the swap chain gives no turns";
            return nullptr;
        }
        if (!s->takeBuffers(why) || !s->recordCopies(why)) return nullptr;

        ++liveWindows;
        s->counted = true;
        return std::unique_ptr<DxgiSwapchain>(new DxgiSwapchain(std::move(s)));
    }

    DxgiSwapchain::DxgiSwapchain(std::unique_ptr<Impl> impl): impl_(std::move(impl)) {}

    DxgiSwapchain::~DxgiSwapchain() = default;

    const std::vector<VkImage>& DxgiSwapchain::images() const { return impl_->images; }

    void DxgiSwapchain::resize(VkExtent2D extent) {

        auto& s = *impl_;
        s.waitIdle();
        s.dropPictures();
        for (auto& b : s.buffers) b.Reset();
        std::string why;
        if (!good(s.chain->ResizeBuffers(kBuffers, extent.width, extent.height, kFormat, kChainFlags), "IDXGISwapChain::ResizeBuffers", why) ||
            !s.takeBuffers(why) || !s.makePictures(extent, why) || !s.recordCopies(why)) {
            throw std::runtime_error("[DxgiSwapchain] " + std::to_string(extent.width) + "x" + std::to_string(extent.height) + ": " + why);
        }
    }

    VkSemaphoreSubmitInfo DxgiSwapchain::waitCopied(std::uint32_t i, VkPipelineStageFlags2 stages) const {

        VkSemaphoreSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        info.semaphore = impl_->copied.semaphore;
        info.value = impl_->pictures.at(i).value;
        info.stageMask = stages;
        return info;
    }

    VkSemaphoreSubmitInfo DxgiSwapchain::signalDrawn() {

        VkSemaphoreSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        info.semaphore = impl_->drawn.semaphore;
        info.value = ++impl_->drawnValue;
        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        return info;
    }

    void DxgiSwapchain::present(std::uint32_t i) {

        auto& s = *impl_;
        auto& picture = s.pictures.at(i);
        auto& copy = s.copies[i][s.chain->GetCurrentBackBufferIndex()];
        s.waitFor(s.copied.fence.Get(), copy.value);

        const auto check = [&](HRESULT hr, const char* what) {
            std::string why;
            if (good(hr, what, why)) return;
            const HRESULT lost = s.d3d->GetDeviceRemovedReason();
            throw std::runtime_error("[DxgiSwapchain] " + why + (FAILED(lost) ? ": the graphics device is lost, " + code(lost) : ""));
        };
        check(s.queue->Wait(s.drawn.fence.Get(), s.drawnValue), "ID3D12CommandQueue::Wait");
        ID3D12CommandList* const lists[] = {copy.list.Get()};
        s.queue->ExecuteCommandLists(1, lists);
        check(s.queue->Signal(s.copied.fence.Get(), s.drawnValue), "ID3D12CommandQueue::Signal");
        copy.value = picture.value = s.copiedValue = s.drawnValue;

        {
            THREEPP_CPUPROF("frame.K3_present.hold");
            s.waitForRefresh();
        }
        check(s.chain->Present(1, 0), "IDXGISwapChain::Present");
        ++s.shown;
        s.readRefresh();
    }

    void DxgiSwapchain::takeTurn(std::uint32_t ahead) {

        auto& s = *impl_;
        s.ahead = std::clamp<std::uint64_t>(ahead, 1, s.granted);
        // Of the turns there are, all but `ahead` stay on this side.
        const std::uint64_t kept = s.granted - s.ahead;
        const std::uint64_t wanted = s.shown + 1 + kept;
        while (s.taken < wanted && !s.stalled) {
            // Read before the wait: the window cannot have taken a picture that was still being drawn.
            const bool drawn = s.copied.fence->GetCompletedValue() >= s.copiedValue;
            const bool there = s.waitTurn(0);
            if (there || s.waitTurn(kTurnTimeoutMs)) {
                ++s.taken;
                s.turnMs = there ? 0 : nowMs();
            } else if (drawn) {
                s.stalled = true;
                s.taken = wanted;
            }
        }
        if (s.taken >= wanted) return;

        s.taken = wanted;
        if (!s.waitTurn(kTurnTimeoutMs)) return;
        // The window takes pictures again. Which of those shown in between give a turn back is not known, and one too
        // many would be a refresh of delay from here on. So the count starts afresh: every picture is drawn and seen,
        // no turn is left to come, and all are on this side, as at the start.
        s.waitFor(s.copied.fence.Get(), s.copiedValue);
        while (s.waitTurn(kTurnTimeoutMs)) {}
        s.stalled = false;
        s.taken = s.granted;
        s.shown = 0;
    }

    float DxgiSwapchain::refreshMs() {

        auto& s = *impl_;
        const HMONITOR now = MonitorFromWindow(s.window, MONITOR_DEFAULTTONEAREST);
        // Asked again now and then: the monitor's rate can be changed under a running program.
        if (now != s.monitor || ++s.refreshAge > 600) {
            s.monitor = now;
            s.refreshAge = 0;
            MONITORINFOEXW info{};
            info.cbSize = sizeof info;
            DEVMODEW mode{};
            mode.dmSize = sizeof mode;
            if (GetMonitorInfoW(now, &info) && EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) &&
                mode.dmDisplayFrequency > 1) {
                const float refresh = 1000.f / static_cast<float>(mode.dmDisplayFrequency);
                if (refresh != s.refresh || s.periodMs == 0) s.periodMs = refresh;
                s.refresh = refresh;
            }
        }
        return s.refresh;
    }

    float DxgiSwapchain::oneAheadMs() {

        auto& s = *impl_;
        const float refresh = refreshMs();
        // The desktop's turn comes right after a refresh of the monitor whose pace it keeps. When that is not this
        // window's, the time from the turn to the refresh here drifts. Now and then it is near zero all the same, so
        // one look is not enough: the answer holds for a minute.
        const double after = s.refreshAfterTurn();
        if (after > 0.5 && after < s.periodMs - 1.0) {
            s.apart = 3600;
        } else if (s.apart > 0) {
            --s.apart;
        }
        return s.apart > 0 ? 0.5f * refresh - 1.f : 0.8f * refresh;
    }

    int DxgiSwapchain::windows() { return liveWindows.load(); }

}// namespace threepp::vulkan

#else// no DXGI

#include <stdexcept>

namespace threepp::vulkan {

    struct DxgiSwapchain::Impl {
        std::vector<VkImage> images;
    };

    std::vector<const char*> DxgiSwapchain::deviceExtensions() { return {}; }

    std::unique_ptr<DxgiSwapchain> DxgiSwapchain::create(VkPhysicalDevice, VkDevice, GLFWwindow*, VkExtent2D, std::uint32_t,
                                                         std::string& why) {
        why = "only Windows has DXGI";
        return nullptr;
    }

    // None is ever made: the rest is here to link.
    DxgiSwapchain::DxgiSwapchain(std::unique_ptr<Impl> impl): impl_(std::move(impl)) {}
    DxgiSwapchain::~DxgiSwapchain() = default;
    const std::vector<VkImage>& DxgiSwapchain::images() const { return impl_->images; }
    void DxgiSwapchain::resize(VkExtent2D) { throw std::logic_error("[DxgiSwapchain] only Windows has DXGI"); }
    VkSemaphoreSubmitInfo DxgiSwapchain::waitCopied(std::uint32_t, VkPipelineStageFlags2) const { return {}; }
    VkSemaphoreSubmitInfo DxgiSwapchain::signalDrawn() { return {}; }
    void DxgiSwapchain::present(std::uint32_t) {}
    void DxgiSwapchain::takeTurn(std::uint32_t) {}
    float DxgiSwapchain::refreshMs() { return 1000.f / 60.f; }
    float DxgiSwapchain::oneAheadMs() { return 0.f; }
    int DxgiSwapchain::windows() { return 0; }

}// namespace threepp::vulkan

#endif
