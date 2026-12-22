
// Keeps the generated meshes and lights of each authored factory hall in step with its FactoryHallConfig.
//
// The config is what an edit, undo or redo changes; the meshes follow it here, one sync later. A hall
// takes about a second to make, so it waits until the widget that is being dragged is let go. The light
// follows at once, and what only concerns collisions changes nothing here.
//
// A hall seen for the first time that has its meshes keeps them: the document, the factory or the original
// of a duplicate made them from the config it also carries.

#include "EditorApp.hpp"

#include "threepp/extras/editor/FactoryHallConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif
#include "threepp/scenes/Scene.hpp"

#include <imgui.h>

#include <algorithm>

using namespace threepp;
using namespace threepp::editor;

void EditorApp::syncFactoryHalls() {

    // The play copy's halls keep the meshes they were copied with.
    if (isPlaying()) return;

    static thread_local std::vector<Object3D*> owners;
    owners.clear();
    document_.scene().traverse([this](Object3D& object) {
        if (!document_.isEditorOnly(object) && FactoryHallConfig::isHall(object)) owners.push_back(&object);
    });
    std::erase_if(factoryHalls_, [](const FactoryHallRecord& r) { return std::ranges::find(owners, r.owner) == owners.end(); });

    for (auto* owner : owners) {
        const auto encoded = codec::readString(*owner, FactoryHallConfig::userDataKey);
        const auto* group = FactoryHallConfig::derivedGroup(*owner);
        const bool whole = group && !group->children.empty();

        auto record = std::ranges::find(factoryHalls_, owner, &FactoryHallRecord::owner);
        if (record == factoryHalls_.end()) {
            factoryHalls_.push_back({owner, whole ? encoded : std::string{}});
            record = std::prev(factoryHalls_.end());
        }
        if (whole && record->encoded == encoded) continue;

        const auto config = FactoryHallConfig::decode(encoded).value_or(FactoryHallConfig{});
        const auto built = FactoryHallConfig::decode(record->encoded).value_or(FactoryHallConfig{});
        if (whole && built.sameBuilding(config)) {
            const bool sameLight = built.lampIntensity == config.lampIntensity && built.daylight == config.daylight && built.lights == config.lights;
            if (!sameLight) config.syncLight(*owner);
        } else {
            if (ImGui::IsAnyItemActive()) continue;
            config.syncDerived(*owner);
        }
        dropDetachedSelection();
        record->encoded = encoded;
    }
}

void EditorApp::clearFactoryHalls() {

    factoryHalls_.clear();
}

FactoryHallConfig::Lights EditorApp::hallLightsHere() const {

#ifdef THREEPP_WITH_VULKAN
    if (const auto* vulkan = dynamic_cast<const VulkanRenderer*>(renderer_.get())) {
        return vulkan->rayTracingSupported() ? FactoryHallConfig::Lights::None : FactoryHallConfig::Lights::Bounced;
    }
#endif
    return FactoryHallConfig::Lights::All;
}
