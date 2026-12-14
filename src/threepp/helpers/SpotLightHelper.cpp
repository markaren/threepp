
#include "threepp/helpers/SpotLightHelper.hpp"

#include "threepp/lights/SpotLight.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/objects/LineSegments.hpp"

#include <cmath>

using namespace threepp;


SpotLightHelper::SpotLightHelper(SpotLight& light, std::optional<Color> color)
    : light(light), color(color) {

    this->matrixAutoUpdate = false;

    auto geometry = BufferGeometry::create();

    std::vector<float> positions{
            0, 0, 0, 0, 0, 1,
            0, 0, 0, 1, 0, 1,
            0, 0, 0, -1, 0, 1,
            0, 0, 0, 0, 1, 1,
            0, 0, 0, 0, -1, 1};

    for (unsigned i = 0, j = 1, l = 32; i < l; i++, j++) {

        const auto p1 = (static_cast<float>(i) / static_cast<float>(l)) * math::PI * 2;
        const auto p2 = (static_cast<float>(j) / static_cast<float>(l)) * math::PI * 2;

        positions.insert(positions.end(),
                         {std::cos(p1), std::sin(p1), 1,
                          std::cos(p2), std::sin(p2), 1});
    }

    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));

    auto material = LineBasicMaterial::create();
    material->fog = false;
    material->toneMapped = false;

    auto _cone = LineSegments::create(geometry, material);
    this->cone = _cone.get();
    this->add(_cone);

    this->update();
}

std::shared_ptr<SpotLightHelper> SpotLightHelper::create(SpotLight& light, std::optional<Color> color) {

    return std::shared_ptr<SpotLightHelper>(new SpotLightHelper(light, color));
}

void SpotLightHelper::updateMatrixWorld(bool force) {

    if (const auto* light = this->light.get()) this->matrix->copy(*light->matrixWorld);

    Object3D::updateMatrixWorld(force);
}

void SpotLightHelper::update() {

    auto* light = this->light.get();
    if (!light) return;

    light->updateMatrixWorld();
    this->matrix->copy(*light->matrixWorld);

    const auto coneLength = (light->distance > 0) ? light->distance : 1000;
    const auto coneWidth = coneLength * std::tan(light->angle);

    this->cone->scale.set(coneWidth, coneWidth, coneLength);

    static thread_local Vector3 _vector;
    _vector.setFromMatrixPosition(*light->target().matrixWorld);

    this->cone->lookAt(_vector);

    if (this->color) {

        this->cone->materialAs<MaterialWithColor>()->color.copy(*this->color);

    } else {

        this->cone->materialAs<MaterialWithColor>()->color.copy(light->color);
    }
}
