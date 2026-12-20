#include "threepp/extras/character/HumanoidModel.hpp"

#include "threepp/extras/character/HumanoidGlb.hpp"// generated from src/resources/humanoid.glb

#include "threepp/loaders/AssetSource.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/objects/Mesh.hpp"

#include <stdexcept>

using namespace threepp;

std::vector<std::uint8_t> HumanoidModel::glb() {

    return {std::begin(embedded::HumanoidGlb), std::end(embedded::HumanoidGlb)};
}

std::shared_ptr<Group> HumanoidModel::create() { return create(Look{}); }

std::shared_ptr<Group> HumanoidModel::create(const Look& look) {

    auto result = GLTFLoader().load(glb());
    if (!result || !result->scene) throw std::runtime_error("HumanoidModel: the embedded model did not load");

    auto model = result->scene;
    model->name = "Humanoid";
    setAssetSource(*model, builtinHumanoid);
    model->traverseType<Mesh>([&](Mesh& mesh) {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        const auto material = mesh.material();
        if (!material) return;
        if (auto* m = dynamic_cast<MaterialWithColor*>(material.get())) {
            if (material->name == "shell") m->color = look.shell;
            if (material->name == "accent") m->color = look.accent;
        }
        if (auto* m = dynamic_cast<MaterialWithEmissive*>(material.get()); m && material->name == "glow") {
            m->emissive = look.glow;
        }
    });
    return model;
}
