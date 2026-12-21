// CoreState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns the canvas and its size, the clear colour, scissor and split-screen pane, and the Vulkan
// context with the frame-local transient memory pools everything else allocates from.
//
// The members, their comments and their relative order are as they were in Impl;
// Impl's methods and the VulkanCore*.cpp TUs reach them unqualified, as before.
#ifndef THREEPP_VULKAN_STATE_CORESTATE_HPP
#define THREEPP_VULKAN_STATE_CORESTATE_HPP

#include "StateCommon.hpp"

namespace threepp::vulkan::impl {

    struct CoreState {
        Canvas& canvas;
        // The canvas keeps the frame-end callback the VulkanRenderer constructor gives it for as long as it
        // lives, and the callback names the renderer. It holds this weakly: once the Impl is gone (dispose(),
        // the destructor) the link has expired and the callback does nothing.
        std::shared_ptr<void> frameEndLink = std::make_shared<char>();
        WindowSize size;
        // Canvas size render() last responded to. The resize predicate compares
        // against THIS, not `size`: `size` is pinned to the swapchain extent,
        // and the platform can grant a different extent than the canvas asked
        // for (Windows enforces a minimum window width on the hidden-window
        // headless fallback), so asked-for vs granted can disagree permanently.
        WindowSize lastCanvasSize;
        Color clearColor{0.f, 0.f, 0.f};
        float clearAlpha = 1.f;
        Vector4 scissor;
        bool scissorTest = false;
        // setScissor has been called. Until then the scissor rect is the whole
        // frame, as GL starts with it, so the scissor test alone cuts nothing.
        bool scissorSet = false;
        // setViewport's rect, GL convention (x, y from the bottom-left). The
        // camera maps it; the picture lands in the pane (paneRect), and a pane
        // that is only part of the viewport shows that part of it (see
        // VulkanRenderer::render). Zero area = the whole frame, which is also
        // what setSize resets it to, as GL does.
        Vector4 viewport;
        bool autoClear_ = true;// mirrored from Renderer::autoClear each render()

        // The split-screen pane: the part of a frameW x frameH frame one
        // render() draws into, x and yBottom from its bottom-left corner.
        // With the scissor test on, the scissor rect; with it off, the
        // viewport, clipped to the frame, as GL places the picture. Whole: no
        // pane, the picture fills the frame (the scissor test off and the
        // viewport unset, covering the frame or the canvas's own size).
        // Empty: nothing to draw into (an empty scissor, a viewport off the
        // frame).
        enum class Pane { Whole, Rect, Empty };
        struct PaneRect {
            int x = 0, yBottom = 0, w = 0, h = 0;
        };
        [[nodiscard]] Pane paneRect(uint32_t frameW, uint32_t frameH, PaneRect& out) const {
            if (frameW == 0 || frameH == 0) return Pane::Whole;
            const int fw = static_cast<int>(frameW);
            const int fh = static_cast<int>(frameH);
            if (scissorTest && scissorSet) {
                if (!(scissor.z >= 1.f && scissor.w >= 1.f)) return Pane::Empty;
                // x is capped at fw - 1 (not fw) so the width clamp always has
                // hi = fw - x >= 1: std::clamp with lo > hi is UB.
                out.x       = std::clamp(static_cast<int>(scissor.x), 0, fw - 1);
                out.w       = std::clamp(static_cast<int>(scissor.z), 1, fw - out.x);
                out.h       = std::clamp(static_cast<int>(scissor.w), 1, fh);
                out.yBottom = std::clamp(static_cast<int>(scissor.y), 0, fh - out.h);
                return Pane::Rect;
            }
            if (!(viewport.z >= 1.f && viewport.w >= 1.f)) return Pane::Whole;
            // The canvas's size names the whole frame even where the platform
            // granted a larger surface (a minimum window width).
            const WindowSize cs = canvas.size();
            if (viewport.x == 0.f && viewport.y == 0.f && viewport.z == static_cast<float>(cs.width()) &&
                viewport.w == static_cast<float>(cs.height())) {
                return Pane::Whole;
            }
            const int x0 = std::max(0, static_cast<int>(std::floor(viewport.x)));
            const int y0 = std::max(0, static_cast<int>(std::floor(viewport.y)));
            const int x1 = std::min(fw, static_cast<int>(std::floor(viewport.x + viewport.z)));
            const int y1 = std::min(fh, static_cast<int>(std::floor(viewport.y + viewport.w)));
            if (x1 <= x0 || y1 <= y0) return Pane::Empty;
            if (x0 == 0 && y0 == 0 && x1 == fw && y1 == fh) return Pane::Whole;
            out = {x0, y0, x1 - x0, y1 - y0};
            return Pane::Rect;
        }
        // paneRect for this frame's swapchain.
        [[nodiscard]] Pane framePane(PaneRect& out) const {
            const VkExtent2D ext = ctx ? ctx->swapchainExtent() : VkExtent2D{0u, 0u};
            return paneRect(ext.width, ext.height, out);
        }
        [[nodiscard]] bool paneActive() const {
            PaneRect unused;
            return framePane(unused) == Pane::Rect;
        }

        std::unique_ptr<VulkanContext> ctx;
        // Device memory shared by frame-local scratch images (TransientPool):
        // declared right after ctx so it outlives every pass that binds images
        // into it and dies before the allocator. transientPool_ holds the
        // frame-local images — uv, sceneHdr, the filter / post / tail scratch,
        // the shadow maps (ShadowMapPass) —
        // each with the span of TransientPhases it is live in (images whose
        // spans do not meet alias each other, and so do frame-in-flight slots
        // and views); gbufMsPool_ holds the
        // multisampled G-buffer, whose only aliasing is across slots (it is in
        // use from the G-buffer pass to the shade, alongside shade scratch).
        std::unique_ptr<vulkan::TransientPool> transientPool_;
        std::unique_ptr<vulkan::TransientPool> gbufMsPool_;

        explicit CoreState(Canvas& c) : canvas(c), size(c.size()), lastCanvasSize(c.size()) {}
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_CORESTATE_HPP
