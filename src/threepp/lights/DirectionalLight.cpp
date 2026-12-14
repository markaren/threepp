
#include "threepp/lights/DirectionalLight.hpp"

#include "threepp/lights/DirectionalLightShadow.hpp"


using namespace threepp;


DirectionalLight::DirectionalLight(const Color& color, std::optional<float> intensity)
    : Light(color, intensity), LightWithShadow(DirectionalLightShadow::create()) {

    this->position.copy(Object3D::defaultUp);
    this->updateMatrix();
}


const std::string& DirectionalLight::type() const {

    static const std::string typeName = "DirectionalLight";
    return typeName;
}

void DirectionalLight::dispose() {

    this->shadow->dispose();
}

void DirectionalLight::updateMatrixWorld(bool force) {

    Light::updateMatrixWorld(force);

    shareTarget(this);
}

void DirectionalLight::copy(const Object3D& source, bool recursive) {
    Light::copy(source, recursive);

    if (const auto l = source.as<DirectionalLight>()) {

        shadow->copy(*l->shadow);
        copyTarget(*l, source, *this, recursive);
    }
}

std::shared_ptr<DirectionalLight> DirectionalLight::create(const Color& color, std::optional<float> intensity) {

    return std::shared_ptr<DirectionalLight>(new DirectionalLight(color, intensity));
}
