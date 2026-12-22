// Keeps the generated meshes of each authored pallet rack in step with its PalletRackConfig.
//
// The config is what an edit, undo or redo changes; the meshes follow it here, one sync later. A rack
// seen for the first time that has its meshes keeps them: the document, or the factory, made them from
// the config it also carries.

#include "EditorApp.hpp"

#include "threepp/extras/editor/PalletRackConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/scenes/Scene.hpp"

#include <algorithm>

using namespace threepp;
using namespace threepp::editor;

void EditorApp::syncPalletRacks() {

    // The play session has the meshes of the play copy bound to bodies.
    if (isPlaying()) return;

    static thread_local std::vector<Object3D*> owners;
    owners.clear();
    document_.scene().traverse([this](Object3D& object) {
        if (!document_.isEditorOnly(object) && PalletRackConfig::isRack(object)) owners.push_back(&object);
    });
    std::erase_if(palletRacks_, [](const PalletRackRecord& r) { return std::ranges::find(owners, r.owner) == owners.end(); });

    for (auto* owner : owners) {
        const auto encoded = codec::readString(*owner, PalletRackConfig::userDataKey);
        const auto* parts = PalletRackConfig::derivedGroup(*owner);
        const bool whole = parts && !parts->children.empty();

        auto record = std::ranges::find(palletRacks_, owner, &PalletRackRecord::owner);
        if (record == palletRacks_.end()) {
            palletRacks_.push_back({owner, whole ? encoded : std::string{}});
            record = std::prev(palletRacks_.end());
        }
        if (whole && record->encoded == encoded) continue;

        record->encoded = encoded;
        PalletRackConfig::decode(encoded).value_or(PalletRackConfig{}).syncDerived(*owner);
        dropDetachedSelection();
    }
}

void EditorApp::clearPalletRacks() {

    palletRacks_.clear();
}
