// Keeps the generated meshes of each authored rock in step with its RockConfig.
//
// The config is what an edit, undo or redo changes; the meshes follow it here, one sync later. A rock
// takes about a second to make, so it waits until the widget that is being dragged is let go. What does
// not shape the rock (its collisions, or whether it lies loose) makes no new one.
//
// A rock seen for the first time that has its meshes keeps them: the document, the factory or the original
// of a duplicate made them from the config it also carries.

#include "EditorApp.hpp"

#include "threepp/extras/editor/RockConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/scenes/Scene.hpp"

#include <imgui.h>

#include <algorithm>

using namespace threepp;
using namespace threepp::editor;

void EditorApp::syncRocks() {

    // The play session has the play copy's rocks bound to bodies.
    if (isPlaying()) return;

    static thread_local std::vector<Object3D*> owners;
    owners.clear();
    document_.scene().traverse([this](Object3D& object) {
        if (!document_.isEditorOnly(object) && RockConfig::isRock(object)) owners.push_back(&object);
    });
    std::erase_if(rocks_, [](const RockRecord& r) { return std::ranges::find(owners, r.owner) == owners.end(); });

    for (auto* owner : owners) {
        const auto encoded = codec::readString(*owner, RockConfig::userDataKey);
        const auto* node = RockConfig::derived(*owner);
        const bool whole = node && !node->getLevels().empty();

        auto record = std::ranges::find(rocks_, owner, &RockRecord::owner);
        if (record == rocks_.end()) {
            rocks_.push_back({owner, whole ? encoded : std::string{}});
            record = std::prev(rocks_.end());
        }
        if (whole && record->encoded == encoded) continue;

        const auto config = RockConfig::decode(encoded).value_or(RockConfig{});
        const auto built = RockConfig::decode(record->encoded).value_or(RockConfig{});
        if (whole && built.params() == config.params()) {
            config.place(*owner);
        } else {
            if (ImGui::IsAnyItemActive()) continue;
            config.syncDerived(*owner);
            dropDetachedSelection();
        }
        record->encoded = encoded;
    }
}

void EditorApp::clearRocks() {

    rocks_.clear();
}
