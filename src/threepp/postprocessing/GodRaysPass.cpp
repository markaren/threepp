
#include "threepp/postprocessing/GodRaysPass.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/LightShadow.hpp"
#include "threepp/materials/MeshDepthMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/postprocessing/shaders/GodRaysShader.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/common/AirMedium.hpp"
#include "threepp/renderers/gl/GLShadowMap.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DepthTexture.hpp"

#include <algorithm>

using namespace threepp;

namespace {

    std::shared_ptr<ShaderMaterial> materialOf(const Shader& shader) {

        auto material = ShaderMaterial::create();
        material->uniforms = shader.uniforms;
        material->vertexShader = shader.vertexShader;
        material->fragmentShader = shader.fragmentShader;
        material->depthTest = false;
        material->depthWrite = false;
        material->blending = Blending::None;
        return material;
    }

    Vector3 positionOf(const Object3D& o) {

        Vector3 p;
        p.setFromMatrixPosition(*o.matrixWorld);
        return p;
    }

}// namespace


GodRaysPass::GodRaysPass(Scene& scene, Camera& camera, DirectionalLight& light)
    : scene_(&scene), camera_(&camera), light_(&light) {

    // As BokehPass: packed depth in a colour target, point sampled.
    RenderTarget::Options depthOptions;
    depthOptions.minFilter = Filter::Nearest;
    depthOptions.magFilter = Filter::Nearest;
    depthOptions.generateMipmaps = false;
    depthTarget_ = RenderTarget::create(1, 1, depthOptions);
    depthTarget_->texture->name = "GodRaysPass.depth";

    RenderTarget::Options raysOptions;
    raysOptions.type = Type::HalfFloat;
    raysOptions.minFilter = Filter::Nearest;
    raysOptions.magFilter = Filter::Nearest;
    raysOptions.depthBuffer = false;
    raysOptions.generateMipmaps = false;
    raysTarget_ = RenderTarget::create(1, 1, raysOptions);
    raysTarget_->texture->name = "GodRaysPass.rays";

    depthMaterial_ = MeshDepthMaterial::create();
    depthMaterial_->depthPacking = DepthPacking::RGBA;
    depthMaterial_->blending = Blending::None;

    marchMaterial_ = materialOf(shaders::godRaysShader());
    marchMaterial_->defines["SHADOW_KIND"] = "1";
    marchMaterial_->defines["HEIGHT_FOG"] = "0";
    marchMaterial_->uniforms.at("tDepth").setValue(depthTarget_->texture.get());

    compositeMaterial_ = materialOf(shaders::godRaysCompositeShader());
    compositeMaterial_->defines["PERSPECTIVE_CAMERA"] = dynamic_cast<OrthographicCamera*>(&camera) ? "0" : "1";
    compositeMaterial_->uniforms.at("tDepth").setValue(depthTarget_->texture.get());
    compositeMaterial_->uniforms.at("tRays").setValue(raysTarget_->texture.get());

    fsQuad_ = std::make_unique<FullScreenQuad>(marchMaterial_);
}

void GodRaysPass::setSize(unsigned int width, unsigned int height) {

    const auto w = std::max(1u, (width + 1) / 2);
    const auto h = std::max(1u, (height + 1) / 2);

    depthTarget_->setSize(width, height);
    raysTarget_->setSize(w, h);
    compositeMaterial_->uniforms.at("raysSize").setValue(Vector2(static_cast<float>(w), static_cast<float>(h)));
}

void GodRaysPass::render(GLRenderer& renderer, RenderTarget* writeBuffer, RenderTarget* readBuffer, float, bool) {

    Color oldClearColor;
    renderer.getClearColor(oldClearColor);
    const float oldClearAlpha = renderer.getClearAlpha();
    const bool oldAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    auto& marched = marchMaterial_->uniforms;

    // The map the RenderPass before this one has drawn. Without it (no shadows,
    // or the light casts none) the air is lit all over.
    Texture* shadowMap = nullptr;
    std::string kind = "0";
    const auto shadow = light_->shadow;
    if (renderer.shadowMap().enabled && light_->castShadow && shadow && shadow->map) {
        if (const auto& depth = shadow->map->depthTexture) {
            shadowMap = depth.get();
            kind = depth->compareFunction ? "1" : "0";
        } else {
            shadowMap = shadow->map->texture.get();
            kind = "2";
        }
    }

    // Depth, cleared to the far plane: a background's colour would be read as a
    // distance. The shadow maps stand as they are.
    const bool shadowsUpdate = renderer.shadowMap().autoUpdate;
    renderer.shadowMap().autoUpdate = false;
    auto oldOverrideMaterial = scene_->overrideMaterial;
    const auto oldBackground = scene_->background;
    scene_->overrideMaterial = depthMaterial_;
    scene_->background = Background();
    renderer.setClearColor(Color(0xffffff), 1.f);
    renderer.setRenderTarget(depthTarget_.get());
    renderer.clear();
    renderer.render(*scene_, *camera_);
    scene_->overrideMaterial = oldOverrideMaterial;
    scene_->background = oldBackground;
    renderer.shadowMap().autoUpdate = shadowsUpdate;

    const auto medium = airMediumOf(*scene_);
    const bool layered = medium.active() && medium.layer;
    for (const auto& [name, value] : {std::pair<const char*, std::string>{"SHADOW_KIND", kind}, {"HEIGHT_FOG", layered ? "1" : "0"}}) {
        if (marchMaterial_->defines[name] == value) continue;
        marchMaterial_->defines[name] = value;
        marchMaterial_->needsUpdate();
    }

    auto toLight = positionOf(*light_);
    toLight.sub(positionOf(light_->target()));
    toLight.normalize();

    marched.at("tShadow").setValue(shadowMap);
    marched.at("shadowMatrix").setValue(shadow ? shadow->matrix : Matrix4());
    marched.at("shadowIntensity").setValue(shadowMap ? shadow->intensity : 0.f);
    marched.at("inverseProjection").setValue(camera_->projectionMatrixInverse);
    marched.at("cameraWorld").setValue(*camera_->matrixWorld);
    marched.at("toLight").setValue(toLight);
    Vector3 lightColor(light_->color.r, light_->color.g, light_->color.b);
    lightColor.multiplyScalar(light_->visible ? light_->intensity : 0.f);
    marched.at("maxDistance").setValue(maxDistance);
    marched.at("anisotropy").setValue(std::clamp(anisotropy, -0.95f, 0.95f));
    if (layered) {
        const auto& layer = *medium.layer;
        lightColor.multiply(Vector3(medium.colour.r, medium.colour.g, medium.colour.b));
        if (renderer.useLegacyLights) lightColor.multiplyScalar(math::PI);
        marched.at("density").setValue(medium.density);
        marched.at("baseHeight").setValue(layer.baseY);
        marched.at("heightFalloff").setValue(layer.falloff);
        marched.at("evenAir").setValue(medium.air);
        marched.at("topNoise").setValue(Vector2(layer.topNoise, 1.f / layer.topNoiseScale));
        marched.at("topOffset").setValue(topNoiseOffset(layer, kLayerWind, airSeconds(renderer.simTime())));
    } else {
        marched.at("density").setValue(std::max(density, 0.f));
        marched.at("baseHeight").setValue(baseHeight);
        marched.at("heightFalloff").setValue(heightFalloff);
    }
    marched.at("lightColor").setValue(lightColor);
    marched.at("gain").setValue(intensity);
    marched.at("steps").setValue(std::max(steps, 1));

    renderer.setRenderTarget(raysTarget_.get());
    fsQuad_->setMaterial(marchMaterial_);
    fsQuad_->render(renderer);

    auto& composed = compositeMaterial_->uniforms;
    composed.at("tColor").setValue(readBuffer ? readBuffer->texture.get() : static_cast<Texture*>(nullptr));
    composed.at("nearClip").setValue(camera_->nearPlane);
    composed.at("farClip").setValue(camera_->farPlane);

    if (renderToScreen) {
        renderer.setRenderTarget(nullptr);
    } else {
        renderer.setRenderTarget(writeBuffer);
        renderer.clear();
    }
    fsQuad_->setMaterial(compositeMaterial_);
    fsQuad_->render(renderer);

    renderer.setClearColor(oldClearColor, oldClearAlpha);
    renderer.autoClear = oldAutoClear;
}

GodRaysPass::~GodRaysPass() = default;
