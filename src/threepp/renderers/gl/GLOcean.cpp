
#include "GLOcean.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/objects/Water.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // The water mesh moves with the camera in steps of this, so its vertices
    // stay where they are while the camera moves less.
    constexpr float kStep = 2.f;

    // The deep water's own light, as a share of the material's body tint and of
    // its scattering albedo. Set by eye against the Vulkan renderer's ocean.
    constexpr float kBody = 0.3f;
    constexpr float kScatter = 9.f;

    // The ocean's material, read as a body of water: what the deep sends back,
    // how far one sees into it, and which colours die first on the way.
    void applyLook(const Ocean& ocean, UniformMap& uniforms) {

        const auto material = std::dynamic_pointer_cast<MeshPhysicalMaterial>(ocean.material());
        if (!material || !(material->attenuationDistance > 0.f)) return;

        const auto sigma = [&](float transmitted) {
            return -std::log(std::clamp(transmitted, 1e-3f, 0.999f)) / material->attenuationDistance;
        };
        const Color& attenuation = material->attenuationColor;
        Vector3 extinction(sigma(attenuation.r), sigma(attenuation.g), sigma(attenuation.b));

        // The Vulkan deep body's tint: attenuationColor over twice the crossing depth.
        const float power = 2.f * material->thickness / material->attenuationDistance;
        const auto tint = [&](float channel) { return std::pow(std::max(channel, 1e-6f), power) * kBody; };
        Color body(tint(attenuation.r), tint(attenuation.g), tint(attenuation.b));

        // Matter in the water (glacial silt) throws light back as well as taking it.
        if (material->scatterDistance > 0.f) {
            const Color& scatter = material->scatterColor;
            const Vector3 scattered = Vector3(scatter.r, scatter.g, scatter.b) / material->scatterDistance;
            extinction += scattered;
            body.r += kScatter * scattered.x / extinction.x;
            body.g += kScatter * scattered.y / extinction.y;
            body.b += kScatter * scattered.z / extinction.z;
        }

        const float visibility = 1.f / std::max(std::min({extinction.x, extinction.y, extinction.z}), 1e-3f);
        uniforms.at("visibility").setValue(visibility);
        uniforms.at("absorption").setValue(extinction * visibility);
        uniforms.at("waterColor").setValue(body);
    }

}// namespace

GLOcean& GLOcean::of(Ocean& ocean) {

    if (const auto mine = dynamic_cast<GLOcean*>(ocean.standIn.get())) return *mine;

    auto made = std::make_shared<GLOcean>();
    auto& result = *made;
    ocean.standIn = std::move(made);
    return result;
}

void GLOcean::update(Ocean& ocean, const Camera& camera, float time) {

    const Matrix4& world = *ocean.matrixWorld;
    Vector3 level, scale, eye;
    level.setFromMatrixPosition(world);
    scale.setFromMatrixScale(world);
    eye.setFromMatrixPosition(*camera.matrixWorld);

    // An open sea reaches past the corners of the far plane, which then cuts
    // it in a straight line. Water with an edge is covered from the point of
    // it nearest the camera.
    const float halfX = ocean.lod.halfX, halfZ = ocean.lod.halfZ;
    const bool bounded = halfX > 0.f && halfZ > 0.f;
    Matrix4 inverse;
    inverse.copy(world).invert();
    Vector3 centre = eye;
    float reach = 1.5f * camera.farPlane;
    if (bounded) {
        centre.applyMatrix4(inverse);
        centre.set(std::clamp(centre.x, -halfX, halfX), 0.f, std::clamp(centre.z, -halfZ, halfZ));
        centre.applyMatrix4(world);
        reach = 2.f * std::hypot(halfX * scale.x, halfZ * scale.z) + kStep;
    }
    centre.set(std::round(centre.x / kStep) * kStep, level.y, std::round(centre.z / kStep) * kStep);

    // The disc only grows, so that two cameras do not rebuild it in turn.
    const float radius = std::exp2(std::ceil(std::log2(std::clamp(reach, 32.f, 131072.f))));
    if (!surface_ || radius > radius_) {
        radius_ = radius;
        Water::Options options;
        options.fog = true;
        options.textureWidth = options.textureHeight = 1024;
        surface_ = Water::create(Water::seaGeometry(radius), options);
        surface_->rotation.x = -math::PI / 2.f;
        surface_->frustumCulled = false;
        // What vessels leave on the water moves with it, before it is drawn.
        surface_->onBeforeRender = RenderCallback([this, &ocean, waves = *surface_->onBeforeRender](void* renderer, auto scene, auto view, auto geometry, auto drawn, auto group) {
            auto& uniforms = drawn->template as<ShaderMaterial>()->uniforms;
            if (vessels_) wake_.simulate(*static_cast<Renderer*>(renderer), ocean, uniforms.at("time").template value<float>(), uniforms);
            waves(renderer, scene, view, geometry, drawn, group);
        });
        vessels_ = false;
    }

    surface_->position.copy(centre);
    surface_->layers = ocean.layers;
    surface_->receiveShadow = ocean.receiveShadow;
    // First of the transparent things: spray and smoke over the water draw after it.
    surface_->renderOrder = ocean.renderOrder - 1;
    surface_->updateMatrixWorld();

    const auto material = surface_->materialAs<ShaderMaterial>();
    material->visible = !ocean.material() || ocean.material()->visible;
    auto& uniforms = material->uniforms;
    const auto& p = ocean.params;
    uniforms.at("time").setValue(time);
    uniforms.at("windSpeed").setValue(p.windSpeed);
    uniforms.at("windDirection").setValue(p.windTheta);
    // The Choppy Wave Model draws choppiness 1 under a fold limiter, which
    // Water does not have.
    uniforms.at("choppiness").setValue(ocean.cwmOn() ? 1.f : std::clamp(p.choppiness, 0.f, 1.f));
    uniforms.at("fetch").setValue(p.fetch);
    uniforms.at("swellHeight").setValue(p.swellHeight);
    uniforms.at("swellPeriod").setValue(p.swellPeriod);
    uniforms.at("swellDirection").setValue(p.swellTheta);
    uniforms.at("swellSpread").setValue(p.swellSpread);
    uniforms.at("waveScale").setValue(p.waveScale);
    uniforms.at("longestWave").setValue(bounded ? 2.f * std::max(halfX * scale.x, halfZ * scale.z) : 0.f);
    uniforms.at("lightAir").setValue(1.f);
    // As the Vulkan deep body: darkest looking down into the column.
    uniforms.at("bodyFade").setValue(0.6f);
    uniforms.at("boundsHalf").setValue(bounded ? Vector2(halfX, halfZ) : Vector2(0.f, 0.f));
    uniforms.at("boundsInverse").setValue(inverse);
    uniforms.at("foam").setValue(std::clamp(p.foamAmount, 0.f, 1.f));

    // The part of the shader that reads vessels comes in with the first of them, and stays.
    if (!vessels_ && WaterWake::wanted(ocean)) {
        vessels_ = true;
        material->defines["VESSELS"] = "";
        material->needsUpdate();
    }
    if (vessels_) {
        WaterWake::setHulls(ocean, uniforms, [&](float x, float z) { return Water::seaSpacing(std::hypot(x - centre.x, z - centre.z)); });
    }
    applyLook(ocean, uniforms);
}

void GLOcean::air(const GLParticleVolumes::Air& air) {

    if (!surface_) return;

    const auto material = surface_->materialAs<ShaderMaterial>();
    const bool mapped = air.map != nullptr;
    if (mapped != (material->defines.count("AIR_MAP") > 0)) {
        if (mapped) {
            material->defines["AIR_MAP"] = "";
            material->defines["ENVMAP_TYPE_CUBE_UV"] = "";
        } else {
            material->defines.erase("AIR_MAP");
            material->defines.erase("ENVMAP_TYPE_CUBE_UV");
        }
        material->needsUpdate();
    }
    auto& uniforms = material->uniforms;
    uniforms.at("airOfSun").setValue(0.f);
    uniforms.at("airLight").setValue(air.light);
    uniforms.at("airMap").setValue(air.map);
    uniforms.at("airToMap").setValue(air.toMap);
    uniforms.at("airIntensity").setValue(air.intensity);
}

void GLOcean::light(const std::vector<Light*>& lights) {

    if (!surface_) return;

    DirectionalLight* sun = nullptr;
    float strongest = 0.f;
    for (const auto light : lights) {
        const auto directional = light->as<DirectionalLight>();
        if (!directional) continue;
        const Color& c = directional->color;
        const float strength = (0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b) * directional->intensity;
        if (strength > strongest) {
            strongest = strength;
            sun = directional;
        }
    }

    // No sun: a dim light from nowhere in particular, and no glint.
    Vector3 direction(0.f, -1.f, 0.f);
    Color color(0.5f, 0.5f, 0.5f);
    if (sun) {
        Vector3 from, to;
        from.setFromMatrixPosition(*sun->matrixWorld);
        to.setFromMatrixPosition(*sun->target().matrixWorld);
        direction.subVectors(from, to).normalize();
        // A white surface lit by intensity pi shows white.
        color.copy(sun->color).multiplyScalar(sun->intensity / math::PI);
    }
    auto& uniforms = surface_->materialAs<ShaderMaterial>()->uniforms;
    uniforms.at("sunDirection").setValue(direction);
    uniforms.at("sunColor").setValue(color);
}

void GLOcean::sampleHeights(const float* x, const float* z, float* out, size_t count) const {

    if (surface_) {
        surface_->sampleHeights(x, z, out, count);
    } else {
        std::fill(out, out + count, 0.f);
    }
}
