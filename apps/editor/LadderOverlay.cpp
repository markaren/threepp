// Keeps the generated meshes of each authored ladder in step with its LadderConfig.
//
// The config is what an edit, undo or redo changes; the meshes follow it here, one sync later. A ladder
// seen for the first time that has its meshes keeps them: the document, or the factory, made them from
// the config it also carries.

#include "EditorApp.hpp"

#include "threepp/extras/editor/LadderConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/scenes/Scene.hpp"

#include <algorithm>

using namespace threepp;
using namespace threepp::editor;

void EditorApp::syncLadders() {

    // The play session has the meshes of the play copy bound to bodies.
    if (isPlaying()) return;

    static thread_local std::vector<Object3D*> owners;
    owners.clear();
    document_.scene().traverse([this](Object3D& object) {
        if (!document_.isEditorOnly(object) && LadderConfig::isLadder(object)) owners.push_back(&object);
    });
    std::erase_if(ladders_, [](const LadderRecord& r) { return std::ranges::find(owners, r.owner) == owners.end(); });

    for (auto* owner : owners) {
        const auto encoded = codec::readString(*owner, LadderConfig::userDataKey);
        const auto* parts = LadderConfig::derivedGroup(*owner);
        const bool whole = parts && !parts->children.empty();

        auto record = std::ranges::find(ladders_, owner, &LadderRecord::owner);
        if (record == ladders_.end()) {
            ladders_.push_back({owner, whole ? encoded : std::string{}});
            record = std::prev(ladders_.end());
        }
        if (whole && record->encoded == encoded) continue;

        record->encoded = encoded;
        LadderConfig::decode(encoded).value_or(LadderConfig{}).syncDerived(*owner);
        dropDetachedSelection();
    }
}

void EditorApp::clearLadders() {

    ladders_.clear();
}
