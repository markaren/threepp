// What the hall examples add to a hall's own lights where light is not traced.

#ifndef THREEPP_EXAMPLES_HALL_LIGHT_HPP
#define THREEPP_EXAMPLES_HALL_LIGHT_HPP

#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <memory>

// Part of the lamps' light straight down with shadows, which area lights do not cast on OpenGL.
inline void addShadows(threepp::Object3D& lights, const threepp::industrial::FactoryHall& hall) {

    using namespace threepp;
    constexpr float share = 0.45f;
    float down = 0.f;
    for (auto* child : lights.children) {
        if (auto* area = child->as<RectAreaLight>()) {
            down += share * area->intensity * area->width * area->height;
            area->intensity *= 1.f - share;
        }
    }
    const float length = hall.innerLength(), width = hall.innerWidth(), top = hall.params().clearHeight - 0.2f;
    auto light = DirectionalLight::create(Color(1.f, 0.985f, 0.95f), 0.8f * math::PI * down / (length * width));
    // From under the trusses: what is over the shadow camera casts nothing.
    light->position.set(0.f, top, 0.f);
    light->castShadow = true;
    light->shadow->mapSize.set(4096, 4096);
    light->shadow->radius = 5.f;
    light->shadow->bias = -0.0005f;
    light->shadow->normalBias = 0.02f;
    auto* camera = light->shadow->camera->as<OrthographicCamera>();
    const float half = std::max(length, width) * 0.5f;
    camera->left = camera->bottom = -half;
    camera->right = camera->top = half;
    camera->nearPlane = 0.01f;
    camera->farPlane = top + 0.5f;
    lights.add(light);
}

// The sun in the sky of kloofendal_48d_partly_cloudy_puresky, with shadows over `half` metres each way.
inline std::shared_ptr<threepp::DirectionalLight> makeSun(float half) {

    using namespace threepp;
    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.86f), 5.f);
    sun->position.set(50.f, 74.f, 45.f);
    sun->castShadow = true;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    sun->shadow->normalBias = 0.03f;
    auto* view = sun->shadow->camera->as<OrthographicCamera>();
    view->left = view->bottom = -half;
    view->right = view->top = half;
    view->nearPlane = 20.f;
    view->farPlane = 180.f;
    return sun;
}

#endif//THREEPP_EXAMPLES_HALL_LIGHT_HPP
