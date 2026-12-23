#include "BuggyShade.hpp"

#include "threepp/core/Shader.hpp"
#include "threepp/materials/Material.hpp"

#include <functional>
#include <string>
#include <utility>

using namespace threepp;
using namespace threepp::vehicle;

namespace {

    // What the car hides from a level place, by the rays that one sends up evenly over the sky: its body as a flat
    // piece 0.6 m up, and its tyres, dark in the wedges before and behind the foot. The numbers are fitted to rays
    // cast against the car itself, which they meet to a twentieth of the sky.
    const std::string kLight = R"(
#ifndef BUGGY_SHADE
#define BUGGY_SHADE
float buggyCorner(vec2 p) {
    vec2 k = inversesqrt(1.0 + p * p);
    return 0.15915 * (p.x * k.x * atan(p.y * k.x) + p.y * k.y * atan(p.x * k.y));
}
float buggyLight(vec3 p, mat4 tyres) {
    if (abs(p.x) > 5.0 || abs(p.z) > 6.0 || p.y > 2.5 || p.y < -8.0) return 1.0;
    float up = max(0.6 - p.y, 0.05);
    vec2 a = (vec2(-1.0, -1.85) - p.xz) / up, b = (vec2(1.0, 1.85) - p.xz) / up;
    float light = 1.0 - buggyCorner(b) + buggyCorner(vec2(a.x, b.y)) + buggyCorner(vec2(b.x, a.y)) - buggyCorner(a);
    for (int i = 0; i < 4; ++i) {
        vec4 foot = tyres[i];
        vec2 at = p.xz - foot.xz, way = vec2(sin(foot.w), cos(foot.w));
        float ahead = dot(at, way) / 0.21, aside = abs(at.x * way.y - at.y * way.x);
        float off = max(aside - 0.14, 0.0) / 0.71, under = max(foot.y - p.y, 0.0) / 0.2;
        light *= 1.0 - (1.0 - 0.86 * smoothstep(0.11, 0.17, aside)) / ((1.0 + off * off + ahead * ahead * ahead * ahead) * (1.0 + under * under));
    }
    return light;
}
#endif
)";

    void replace(std::string& in, const std::string& what, const std::string& with) {
        if (const auto at = in.find(what); at != std::string::npos) in.replace(at, what.size(), with);
    }

    struct Hook {
        std::function<void(Shader&)> before;// the material's own
        std::string at, car, tyres;
        std::shared_ptr<BuggyShade::Place> place;// customUniforms only points at it

        void operator()(Shader& s) const {
            if (before) before(s);
            replace(s.vertexShader, "#include <common>", "#include <common>\nuniform mat4 " + car + ";\nvarying vec3 " + at + ";");
            replace(s.vertexShader, "#include <begin_vertex>", "#include <begin_vertex>\n" + at + " = (" + car + " * (modelMatrix * vec4(transformed, 1.0))).xyz;");
            replace(s.fragmentShader, "#include <common>", "#include <common>\nuniform mat4 " + tyres + ";\nvarying vec3 " + at + ";" + kLight);
            replace(s.fragmentShader, "#include <aomap_fragment>",
                    "#include <aomap_fragment>\n{\n    float open = buggyLight(" + at + ", " + tyres + ");\n    reflectedLight.indirectDiffuse *= open;\n    reflectedLight.indirectSpecular *= open;\n}");
        }
    };

}// namespace

BuggyShade::BuggyShade() { leave(); }

BuggyShade::~BuggyShade() { leave(); }

void BuggyShade::add(const std::shared_ptr<Material>& ground) {

    if (!ground) return;
    // the cars it knows already
    int n = 0;
    while (ground->customUniforms.contains("uBuggy" + std::to_string(n))) {
        if (ground->customUniforms.at("uBuggy" + std::to_string(n)).value<Matrix4*>() == &place_->inCar) return;
        ++n;
    }
    const std::string number = std::to_string(n);
    Hook hook{ground->onBeforeCompile, "vBuggy" + number, "uBuggy" + number, "uBuggyTyres" + number, place_};
    // a hook without a key has a program of its own, and keeps it
    auto& key = ground->customProgramCacheKey;
    if (hook.before && key.empty()) key = ground->uuid();
    key += (key.empty() ? "" : "+") + std::string("threepp.buggy");// VulkanCoreScene.cpp knows it by its first word
    ground->customUniforms[hook.car] = Uniform(&place_->inCar);
    ground->customUniforms[hook.tyres] = Uniform(&place_->tyres);
    ground->onBeforeCompile = std::move(hook);
    ground->needsUpdate();
}

void BuggyShade::move(const Matrix4& car, const std::array<Vector4, 4>& feet) {

    place_->inCar.copy(car).invert();
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 4; ++k) place_->tyres.elements[4 * i + k] = feet[i][k];
    }
}

void BuggyShade::leave() { place_->inCar.identity().setPosition(1e7f, 0.f, 0.f); }
