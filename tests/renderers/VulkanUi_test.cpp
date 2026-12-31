// The interface (threepp/ui) as VulkanRenderer draws it: the same pixels the
// CPU rasterizer makes of the list, in each of the three ways to get one into
// the picture: over a scene in the canvas's loop, alone in the loop, and after
// a render() outside it (headless). And the fast mode's switch in the panel of
// the renderer's settings.
//
// Plain exit-code program like VulkanGolden_test; exits 42 (CTest "Skipped")
// without a Vulkan GPU.

#include "vulkan_test_util.hpp"

#include "../ui/ui_parity.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/ui/RendererSettings.hpp"

#include <vulkan/vulkan.h>

using namespace threepp;
using namespace vktest;

namespace {

    // The checkbox in the row of that name, or null.
    ui::Checkbox* switchNamed(const ui::Element& in, const std::string& name) {
        const auto& parts = in.children();
        if (in.type() == "row" && parts.size() == 2 && parts[0]->text() == name) return dynamic_cast<ui::Checkbox*>(parts[1].get());
        for (const auto& part : parts) {
            if (auto* found = switchNamed(*part, name)) return found;
        }
        return nullptr;
    }

    const ui::Element* rowNamed(const ui::Element& in, const std::string& name) {
        const auto& parts = in.children();
        if (in.type() == "row" && !parts.empty() && parts[0]->text() == name) return &in;
        for (const auto& part : parts) {
            if (const auto* found = rowNamed(*part, name)) return found;
        }
        return nullptr;
    }

}// namespace

int main() {

    auto vk = openHeadlessVulkan(Canvas::Parameters().title("VulkanUi_test").size(ui_parity::kWidth, ui_parity::kHeight).antialiasing(1));
    if (!vk) return kSkipCode;
    auto& renderer = *vk.renderer;
    pinNativeOutput(renderer);

    const auto colour = ui::Rgba(ui_parity::kBackground[0] / 255.f, ui_parity::kBackground[1] / 255.f, ui_parity::kBackground[2] / 255.f).toColor();
    auto scene = Scene::create();
    scene->background = colour;
    renderer.setClearColor(colour);
    auto camera = PerspectiveCamera::create(60, 4.f / 3.f, 0.1f, 10);

    const auto doc = ui_parity::everything();
    const auto judge = [&](const char* what) {
        const auto d = ui_parity::compare(doc->update(0.f), renderer.readRGBPixels());
        check(d.worst <= 3 && d.beyond < 40, std::string(what) + ": worst channel off by " + std::to_string(d.worst) + ", " + std::to_string(d.beyond) + " off by more than 2");
    };

    for (int frame = 0; frame < 4; ++frame) {
        vk.canvas->animateOnce([&] {
            renderer.render(*scene, *camera);
            renderer.renderUi(doc->update(0.f));
            if (frame == 3) judge("over a scene, in the loop");
        });
    }
    vk.canvas->animateOnce([&] {
        renderer.renderUi(doc->update(0.f));
        judge("alone, in the loop");
    });
    // Another interface, drawn by the overlay callback: it covers what was drawn
    // before, and what is asked to be last lies over it.
    renderer.setOverlayCallback([](void* commandBuffer) {
        VkClearAttachment plain{};
        plain.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        for (int i = 0; i < 3; ++i) plain.clearValue.color.float32[i] = ui_parity::kBackground[i] / 255.f;
        plain.clearValue.color.float32[3] = 1.f;
        const VkClearRect all{{{0, 0}, {ui_parity::kWidth, ui_parity::kHeight}}, 0, 1};
        vkCmdClearAttachments(static_cast<VkCommandBuffer>(commandBuffer), 1, &plain, 1, &all);
    });
    ui::Document under(static_cast<float>(ui_parity::kWidth), static_cast<float>(ui_parity::kHeight));
    under.add<ui::Element>().setStyle("width: 100%; height: 100%; background: #ff0000");
    for (int frame = 0; frame < 3; ++frame) {
        vk.canvas->animateOnce([&] {
            renderer.render(*scene, *camera);
            renderer.renderUi(doc->update(0.f), true);// when it is asked for does not matter
            renderer.renderUi(under.update(0.f));
            if (frame == 2) judge("last, over what the overlay callback draws");
        });
    }
    renderer.setOverlayCallback(nullptr);
    vk.canvas->animateOnce([&] {
        renderer.render(*scene, *camera);
        renderer.renderUi(under.update(0.f));
        renderer.renderUi(doc->update(0.f), true);
        renderer.renderUi(under.update(0.f));
        const auto rgb = renderer.readRGBPixels();
        check(rgb[0] > 250 && rgb[1] < 5 && rgb[(30 * ui_parity::kWidth + 40) * 3 + 2] > 20, "last without an overlay callback, too");
    });
    renderer.render(*scene, *camera);
    renderer.renderUi(doc->update(0.f));
    judge("after render(), outside the loop");
    // And a frame after it has its own picture again.
    renderer.render(*scene, *camera);
    const auto rgb = renderer.readRGBPixels();
    check(std::abs(rgb[0] - ui_parity::kBackground[0]) <= 2 && std::abs(rgb[(30 * ui_parity::kWidth + 40) * 3] - ui_parity::kBackground[0]) <= 2, "the next frame starts clean");

    // The window changes size, and the interface with it.
    ui::Document interface(*vk.canvas);
    interface.setScale(1.f);
    ui_parity::addCornerMark(interface);
    vk.canvas->onWindowResize([&](WindowSize size) { renderer.setSize(size); });
    for (const auto& [width, height] : {std::pair{500, 400}, std::pair{260, 200}}) {
        vk.canvas->setSize({width, height});
        bool there = false;
        for (int frame = 0; frame < 4; ++frame) {
            vk.canvas->animateOnce([&] {
                renderer.render(*scene, *camera);
                interface.render(renderer, 0.f);
                if (frame == 3) there = ui_parity::markInCorner(renderer.readRGBPixels(), width, height);
            });
        }
        check(there && interface.size().w == static_cast<float>(width) && interface.size().h == static_cast<float>(height),
              "resized to " + std::to_string(width) + " x " + std::to_string(height));
    }

    // It sets what is asked for, and shows what the program asks for.
    ui::Document panel(400.f, 900.f);
    auto& settings = panel.add<ui::RendererSettings>(renderer, "Renderer settings", true);
    panel.update(0.f);
    auto* fast = switchNamed(settings, "Fast mode");
    check((fast != nullptr) == renderer.rayTracingSupported(), "a fast mode switch where rays are traced");
    if (fast) {
        const auto click = [&] {
            panel.pointerMove(fast->bounds().center());
            panel.pointerDown();
            panel.pointerUp();
        };
        click();
        check(renderer.fastMode(), "a click turns the fast mode on");
        click();
        check(!renderer.fastMode(), "and off");
        renderer.setFastMode(true);
        panel.update(0.f);
        check(fast->value(), "turned on by the program, it is shown on");
        renderer.setFastMode(false);
    }

    // The scene's height fog is there with a scene, its shape with a layer.
    auto& ofScene = panel.add<ui::RendererSettings>(renderer, *scene, "With the scene", true);
    check(!rowNamed(settings, "Height fog density") && rowNamed(ofScene, "Height fog density"), "the scene's fog where there is a scene");
    if (const auto* falloff = rowNamed(ofScene, "Falloff (m)")) {
        panel.update(0.f);
        check(!falloff->visible(), "no shape without a layer");
        scene->heightFog.emplace();
        panel.update(0.f);
        check(falloff->visible(), "and one with it");
    } else {
        check(false, "a row for the falloff");
    }

    return failures ? 1 : 0;
}
