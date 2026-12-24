// VulkanDlssScale_test: DLSS (Super Resolution, Ray Reconstruction off) at every
// render scale, while the scale changes.
//
// NGX evaluates a render extent only inside the range its feature was created
// for, and no range reaches below half the display size. A feature created at
// the display size was therefore refused at every scale under 0.5: a dozen
// frames of old or uninitialised memory, then DLSS was off.
//
//   scale    a square jumps to a new place every frame while the render scale
//            goes up and down through its whole range, between frames and from
//            inside an open one: every frame shows the square where that frame
//            put it, no evaluate is refused and DLSS stays on
//   fisheye  the same scales with a fisheye lens, whose side views have a DLSS
//            of their own
//   refused  the upscaler alone, made to refuse (a render extent it was not
//            created for): its output is this frame's colour, stretched, not
//            what the output image held before
//
//   VulkanDlssScale_test                  the checks
//   VulkanDlssScale_test --shot <dir>     and the frames that fail, as PPMs

#include "threepp/threepp.hpp"

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/DlssUpscaler.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/utils/Log.hpp"
#include "vulkan_test_util.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 640, kH = 400;
    constexpr int kHold = 5;// frames at each scale: more than the three refusals a recreate takes

    // Down and up again, across every quality preset and the edge at one half.
    constexpr float kScales[] = {0.67f, 0.25f, 0.32f, 1.f / 3.f, 0.4f, 0.45f, 0.48f, 0.5f, 0.6f, 0.8f,
                                 1.f, 0.45f, 0.5f, 0.3f, 1.f, 0.25f, 0.67f};

    std::string shotDir;
    std::atomic<int> refused{0};// evaluates NGX refused, from the log

    // The renderer.

    constexpr float kSquare = 2.f;  // world units, at the camera's distance below
    constexpr float kDistance = 8.f;
    constexpr float kFov = 50.f;

    // At least 59 px from where it was in any of the last six frames.
    float squareX(int frame) { return -3.3f + 1.1f * static_cast<float>(frame * 3 % 7); }

    struct Seen {
        float x = 0.f, area = 0.f;// of the pixels brighter than halfway
    };
    Seen look(const std::vector<unsigned char>& rgb) {
        double sx = 0;
        size_t n = 0;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const auto* p = &rgb[(static_cast<size_t>(y) * kW + x) * 3];
                if (p[0] + p[1] + p[2] < 3 * 110) continue;
                sx += x + 0.5;
                ++n;
            }
        }
        return {n ? static_cast<float>(sx / static_cast<double>(n)) : -1.f, static_cast<float>(n)};
    }

    struct Rig {
        vktest::HeadlessVulkan vk = vktest::openHeadlessVulkan("VulkanDlssScale_test", kW, kH);
        Scene scene;
        std::shared_ptr<PerspectiveCamera> camera = PerspectiveCamera::create(kFov, float(kW) / float(kH), 0.1f, 100.f);
        std::shared_ptr<Mesh> square;
        int frame = 0;

        Rig() {
            scene.background = Color(0.03f, 0.03f, 0.03f);
            auto material = MeshBasicMaterial::create();
            material->color = Color(0.6f, 0.6f, 0.6f);
            square = Mesh::create(PlaneGeometry::create(kSquare, kSquare), material);
            scene.add(square);
            camera->position.z = kDistance;
        }

        // One frame. A `next` scale is asked for while the frame is open.
        std::vector<unsigned char> draw(float next = 0.f) {
            auto& r = *vk.renderer;
            ++frame;
            square->position.x = squareX(frame);
            r.setSimTime(frame / 60.0);
            vk.canvas->animateOnce([&] {
                r.render(scene, *camera);
                if (next > 0.f) r.setRenderScale(next);
            });
            return r.readRGBPixels();
        }
    };

    void gateScale(Rig& rig) {
        std::printf("\n[scale] a square that jumps every frame\n");
        auto& r = *rig.vk.renderer;
        const float px = 0.5f * kH / (std::tan(0.5f * kFov * math::DEG2RAD) * kDistance);// per world unit
        const float side = kSquare * px;
        bool inside = false;// every second change is made inside an open frame
        for (const float scale : kScales) {
            const std::string name = "scale " + std::to_string(scale).substr(0, 5) + (inside ? " (set inside a frame)" : "");
            const int before = refused;
            if (inside) {
                (void) rig.draw(scale);
            } else {
                r.setRenderScale(scale);
            }
            int wrong = 0;
            float worstX = 0.f, worstArea = 0.f;
            bool on = true;
            for (int i = 0; i < kHold; ++i) {
                const auto rgb = rig.draw();
                const Seen s = look(rgb);
                const float offX = std::abs(s.x - (0.5f * kW + squareX(rig.frame) * px));
                const float offArea = std::abs(s.area / (side * side) - 1.f);
                worstX = std::max(worstX, offX);
                worstArea = std::max(worstArea, offArea);
                on = on && r.dlss();
                // Two render pixels at the lowest scale, and the ring those make around the square.
                if (offX > 8.f || offArea > 0.15f) {
                    if (!shotDir.empty()) {
                        vktest::writePpm(shotDir + "/frame" + std::to_string(rig.frame) + ".ppm", rgb, kW, kH);
                    }
                    ++wrong;
                }
            }
            std::printf("  %.3f  off by %.1f px at most, its area by %.0f %%\n", scale, worstX, 100.f * worstArea);
            check(wrong == 0, name + ": every frame shows the square where it is now");
            check(refused == before && on, name + ": DLSS takes every frame");
            inside = !inside;
        }
    }

    void gateFisheye(Rig& rig) {
        std::printf("\n[fisheye] the side views' own DLSS\n");
        auto& r = *rig.vk.renderer;
        rig.camera->fov = 100.f;
        rig.camera->updateProjectionMatrix();
        LensDistortion fisheye;
        fisheye.model = LensModel::Fisheye;
        r.setLensDistortion(fisheye);
        const int before = refused;
        for (const float scale : {0.67f, 0.3f, 0.45f, 0.5f, 0.25f}) {
            r.setRenderScale(scale);
            for (int i = 0; i < kHold; ++i) (void) rig.draw();
        }
        check(refused == before && r.dlss(), "no view's DLSS refuses a frame");
        r.setLensDistortion({});
    }

    // The upscaler alone.

    // One image, and a host buffer of RGBA16F pixels to fill it from and read it into.
    struct Picture {
        vulkan::VulkanContext& ctx;
        vulkan::Image2D img;
        vulkan::Buffer host;

        Picture(vulkan::VulkanContext& c, uint32_t w, uint32_t h, VkFormat format): ctx(c) {
            const bool depth = format == VK_FORMAT_D32_SFLOAT;
            img.width = w;
            img.height = h;
            img.format = format;
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = format;
            ici.extent = {w, h, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_STORAGE_BIT);
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            vulkan::check(vmaCreateImage(ctx.allocator(), &ici, &aci, &img.image, &img.alloc, nullptr), "vmaCreateImage");
            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = img.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = format;
            vci.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
            vulkan::check(vulkan::createImageView(ctx.device(), &vci, nullptr, &img.view), "createImageView");
            host = vulkan::createBuffer(ctx.allocator(), ctx.device(), VkDeviceSize(w) * h * 8u,
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
        }
        ~Picture() {
            vulkan::destroyImage2D(ctx.allocator(), ctx.device(), img);
            vulkan::destroyBuffer(ctx.allocator(), host);
        }
        Picture(const Picture&) = delete;
        Picture& operator=(const Picture&) = delete;

        [[nodiscard]] VkBufferImageCopy whole() const {
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {img.width, img.height, 1};
            return copy;
        }
        // Into the image, which is left in GENERAL.
        void fill(VkCommandBuffer cb, const std::vector<uint16_t>& rgba16f) const {
            vulkan::uploadHostVisible(ctx.allocator(), host, rgba16f.data(), rgba16f.size() * 2);
            vulkan::broadTransition(cb, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
            const auto copy = whole();
            vkCmdCopyBufferToImage(cb, host.handle, img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            vulkan::broadTransition(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        void recordRead(VkCommandBuffer cb) const {
            vulkan::broadTransition(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
            const auto copy = whole();
            vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, host.handle, 1, &copy);
        }
        [[nodiscard]] std::vector<uint16_t> read() const {
            std::vector<uint16_t> out(size_t(img.width) * img.height * 4);
            void* mapped = nullptr;
            vulkan::check(vmaMapMemory(ctx.allocator(), host.alloc, &mapped), "vmaMapMemory");
            vulkan::invalidateHostReads(ctx.allocator(), host.alloc);
            std::memcpy(out.data(), mapped, out.size() * 2);
            vmaUnmapMemory(ctx.allocator(), host.alloc);
            return out;
        }
    };

    template<class F>
    void submit(vulkan::VulkanContext& ctx, VkCommandPool pool, F&& record) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        vulkan::check(vkAllocateCommandBuffers(ctx.device(), &ai, &cb), "vkAllocateCommandBuffers");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vulkan::check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
        record(cb);
        vulkan::check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vulkan::check(vkQueueSubmit(ctx.graphicsQueue(), 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        vulkan::check(vkQueueWaitIdle(ctx.graphicsQueue()), "vkQueueWaitIdle");
        vkFreeCommandBuffers(ctx.device(), pool, 1, &cb);
    }

    // Four quarters, black, red, green and yellow, in half floats (0x3C00 is 1).
    std::vector<uint16_t> quarters(uint32_t w, uint32_t h) {
        std::vector<uint16_t> px(size_t(w) * h * 4);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                auto* p = &px[(size_t(y) * w + x) * 4];
                p[0] = x >= w / 2 ? 0x3C00 : 0;
                p[1] = y >= h / 2 ? 0x3C00 : 0;
                p[3] = 0x3C00;
            }
        }
        return px;
    }

    void gateRefused() {
        std::printf("\n[refused] a render extent the feature was not created for\n");
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        GLFWwindow* window = glfwCreateWindow(64, 64, "VulkanDlssScale_test", nullptr, nullptr);
        // Left to the exit of the test, as destroying a device waits for the driver for seconds.
        vulkan::VulkanContext ctx{window, /*enableRayTracing*/ false, /*vsync*/ false, /*preferHeadlessSurface*/ true,
                                  /*leaveDeviceAtExit*/ true};
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = ctx.queueFamilies().graphics;
        VkCommandPool pool = VK_NULL_HANDLE;
        vulkan::check(vkCreateCommandPool(ctx.device(), &pci, nullptr, &pool), "vkCreateCommandPool");
        {
            constexpr uint32_t rw = 320, rh = 200;// the frames' render extent; the feature gets half of it
            vulkan::DlssUpscaler dlss(ctx, 1);
            bool made = false;
            submit(ctx, pool, [&](VkCommandBuffer cb) { made = dlss.create(cb, kW, kH, rw / 2, rh / 2); });
            check(made, "a feature for 160x100 -> 640x400");

            Picture colour(ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT), motion(ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT),
                    depth(ctx, rw, rh, VK_FORMAT_D32_SFLOAT), output(ctx, kW, kH, VK_FORMAT_R16G16B16A16_SFLOAT);
            const int before = refused;
            submit(ctx, pool, [&](VkCommandBuffer cb) {
                colour.fill(cb, quarters(rw, rh));
                motion.fill(cb, std::vector<uint16_t>(size_t(rw) * rh * 4, 0));
                output.fill(cb, std::vector<uint16_t>(size_t(kW) * kH * 4, 0x4000));// an older frame: 2.0 everywhere
                vulkan::broadTransition(cb, depth.img.image, VK_IMAGE_LAYOUT_UNDEFINED,
                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
                vulkan::DlssUpscaler::DispatchInputs in{};
                in.cmd = cb;
                in.colorImage = colour.img.image;
                in.colorView = colour.img.view;
                in.colorFormat = colour.img.format;
                in.depthImage = depth.img.image;
                in.depthView = depth.img.view;
                in.depthFormat = depth.img.format;
                in.motionImage = motion.img.image;
                in.motionView = motion.img.view;
                in.motionFormat = motion.img.format;
                in.motionLayout = VK_IMAGE_LAYOUT_GENERAL;
                in.outputImage = output.img.image;
                in.outputView = output.img.view;
                in.outputFormat = output.img.format;
                in.renderWidth = rw;
                in.renderHeight = rh;
                in.displayWidth = kW;
                in.displayHeight = kH;
                in.reset = true;
                dlss.recordDispatch(in);
                output.recordRead(cb);
            });
            // The check below says nothing about a frame DLSS took.
            check(refused == before + 1, "DLSS refuses 320x200");

            const auto want = quarters(kW, kH), got = output.read();
            size_t wrong = 0;
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    // The quarters' edges are soft: a render pixel, two here, to either side.
                    if (std::abs(x - kW / 2) <= 2 || std::abs(y - kH / 2) <= 2) continue;
                    const size_t i = (size_t(y) * kW + x) * 4;
                    if (!std::equal(want.begin() + i, want.begin() + i + 4, got.begin() + i)) ++wrong;
                }
            }
            check(wrong == 0, "the output is this frame's colour, stretched (" + std::to_string(wrong) + " pixels are not)");
        }
        vkDestroyCommandPool(ctx.device(), pool, nullptr);
    }

}// namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--shot") == 0) shotDir = argv[i + 1];
    }
    log::setSink([](const log::Record& r) {
        std::printf("    [%.*s] %.*s\n", int(r.category.size()), r.category.data(), int(r.message.size()), r.message.data());
        if (r.message.find("evaluate failed") != std::string_view::npos) ++refused;
    });

    Rig rig;
    if (!rig.vk) return vktest::kSkipCode;
    auto& r = *rig.vk.renderer;
    r.setDlssRayReconstruction(false);
    r.setAutoExposure(false);
    (void) rig.draw();
    if (!r.dlss()) {
        std::printf("[skip] no DLSS on this device\n");
        return vktest::kSkipCode;
    }

    gateScale(rig);
    gateFisheye(rig);
    gateRefused();

    std::printf("\n%s\n", vktest::failures ? "FAILED" : "passed");
    return vktest::failures ? 1 : 0;
}
