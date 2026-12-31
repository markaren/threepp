// What a renderer can be set to while the program runs, as rows of a panel: the
// tone map and the exposure, and for VulkanRenderer the upscaler, the lighting, the
// camera, the effects and the timings. Folded until it is opened.
//
//   auto& panel = ui.add<ui::Panel>("Lights");
//   panel.slider("Sun", sun->intensity, 0, 10);
//   panel.body().add<ui::RendererSettings>(*renderer);
//
// It asks the renderer for each value every frame and sets one only when the user
// changes it, so what the program sets stays, and is shown.

#ifndef THREEPP_UI_RENDERERSETTINGS_HPP
#define THREEPP_UI_RENDERERSETTINGS_HPP

#include "threepp/ui/Widgets.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    class Renderer;
    class Scene;

}// namespace threepp

namespace threepp::ui {

    // Type "settings": a line with the frame rate, and a section with the rest.
    class RendererSettings: public Fields {

    public:
        explicit RendererSettings(Renderer& renderer, std::string title = "Renderer settings", bool open = false);

        // With the scene, whose height fog (Scene::heightFog) is then among them.
        RendererSettings(Renderer& renderer, Scene& scene, std::string title = "Renderer settings", bool open = false);

        // The section the settings are in, to add rows of your own to.
        [[nodiscard]] Section& section() const { return *section_; }

        void update(float dt) override;

    private:
        Renderer& renderer_;
        Scene* scene_{nullptr};
        Section* section_{nullptr};
        float seconds_{0.f}, frames_{0.f}, rate_{0.f};
        // Asked every frame: rows that are only there in some states, and the like.
        std::vector<std::function<void()>> watch_;

        void when(Element& control, std::function<bool()> shown);
        void build(Fields& into);
        RendererSettings(Renderer& renderer, Scene* scene, std::string title, bool open);

        void buildGL(Fields& into);
        void buildVulkan(Fields& into);
        void toneMap(Fields& into, std::function<bool()> automatic);
        void heightFog(Fields& into, bool glow);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_RENDERERSETTINGS_HPP
