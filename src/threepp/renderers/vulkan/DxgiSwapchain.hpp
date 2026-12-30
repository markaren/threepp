// DxgiSwapchain: shows a canvas's frames in its window through a DXGI flip-model swap chain, as DirectX programs do.
// Windows, canvases with vsync.
//
// Why not a Vulkan swapchain: a FIFO one keeps the screen fed from a queue the program cannot see the end of.
// NVIDIA's driver even passes its pictures on to a DXGI swap chain of its own, and with both queues full a picture
// is six refreshes old when the desktop takes it. Read off the desktop itself at 60 Hz (RTX 5080, driver 621.47):
//   Vulkan FIFO                                 101 ms    93 ms with 8 ms of graphics work
//   Vulkan FIFO, waiting with present_wait       34 ms    and frame starts 2 ms early or late
//   this, one picture ahead                      18 ms    19 ms
// The motion is even in all three, so frame times never showed it: the picture only trails the mouse.
//
// How: the frames are Direct3D 12 textures that Vulkan imports and draws into as it does into its own images. When
// Vulkan has finished one, Direct3D copies it to the window's next buffer and presents it. Two shared fences keep the
// order, both timeline semaphores to Vulkan: `drawn` (Vulkan signals, the copy waits) and `copied` (the copy signals,
// the next use of the same image waits). The swap chain's frame latency object tells when the window has taken
// a picture, and a frame begins right after that, so its clock and its input are as new as they can be.

#ifndef THREEPP_VULKAN_DXGI_SWAPCHAIN_HPP
#define THREEPP_VULKAN_DXGI_SWAPCHAIN_HPP

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct GLFWwindow;

namespace threepp::vulkan {

    class DxgiSwapchain {

    public:
        // What the device must have been created with, next to its timelineSemaphore feature. Empty where there is no
        // DXGI.
        [[nodiscard]] static std::vector<const char*> deviceExtensions();

        // Null when the window cannot be shown this way, and `why` says what is missing: the canvas then takes a
        // Vulkan swapchain. `pictures`: how many frames are drawn ahead, one image each.
        [[nodiscard]] static std::unique_ptr<DxgiSwapchain> create(VkPhysicalDevice physicalDevice, VkDevice device,
                                                                   GLFWwindow* window, VkExtent2D extent,
                                                                   std::uint32_t pictures, std::string& why);
        // The device must have finished with the images.
        ~DxgiSwapchain();

        DxgiSwapchain(const DxgiSwapchain&) = delete;
        DxgiSwapchain& operator=(const DxgiSwapchain&) = delete;

        // The images to draw into: BGRA8, in VK_IMAGE_LAYOUT_GENERAL and owned by VK_QUEUE_FAMILY_EXTERNAL from the
        // end of one frame on them to the start of the next.
        [[nodiscard]] const std::vector<VkImage>& images() const;

        // New images of another size. The device must have finished with the old ones, which are gone afterwards.
        // Throws when the window will not have them.
        void resize(VkExtent2D extent);

        // For a submit that draws or reads image i: the semaphore it waits for, at the stages that first touch the
        // image. Direct3D has copied the picture last presented in it by then.
        [[nodiscard]] VkSemaphoreSubmitInfo waitCopied(std::uint32_t i, VkPipelineStageFlags2 stages) const;
        // For the submit that draws an image: the semaphore it signals. One for every present().
        [[nodiscard]] VkSemaphoreSubmitInfo signalDrawn();

        // Shows image i, once the submit that carried the last signalDrawn() has finished, at the window's next
        // refresh. With one picture ahead it may wait for up to half a refresh, out of the time takeTurn() would.
        // Throws when the device is lost.
        void present(std::uint32_t i);

        // Waits for the next picture's turn: until fewer than `ahead` (1 to 3) of those presented have yet to be seen.
        // Returns at once when that turn is already taken. A window that takes no pictures (a locked screen, say)
        // holds it for a tenth of a second and no longer.
        void takeTurn(std::uint32_t ahead);

        // From one refresh to the next, of the monitor the window is on.
        [[nodiscard]] float refreshMs();
        // How long the work for a picture may take, from the turn on, to be on time when only one is ahead. Less for a
        // window that the desktop shows at another monitor's pace.
        [[nodiscard]] float oneAheadMs();

        // How many windows of this process are shown this way. A program that draws several in one loop must not wait
        // for each of them in turn at the end of its frame: every one would then cost a refresh.
        [[nodiscard]] static int windows();

    private:
        struct Impl;
        explicit DxgiSwapchain(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_DXGI_SWAPCHAIN_HPP
