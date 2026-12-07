
#include <memory>

#include "threepp/objects/Water.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/Shader.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/renderers/shaders/UniformsLib.hpp"
#include "threepp/renderers/shaders/UniformsUtil.hpp"
#include "threepp/utils/ScopeExit.hpp"


using namespace threepp;

namespace {

    Shader mirrorShader() {

        auto& uniformsLib = shaders::UniformsLib::instance();

        static Shader mirrorShader{

                shaders::mergeUniforms({uniformsLib.fog, uniformsLib.lights,
                                        UniformMap{
                                                {"normalSampler", Uniform()},
                                                {"mirrorSampler", Uniform()},
                                                {"alpha", Uniform(1.f)},
                                                {"time", Uniform(0.f)},
                                                {"size", Uniform(1.f)},
                                                {"distortionScale", Uniform(20.f)},
                                                {"textureMatrix", Uniform(Matrix4())},
                                                {"sunColor", Uniform(Color{0x7F7F7F})},
                                                {"sunDirection", Uniform(Vector3{0.70707f, 0.70707f, 0})},
                                                {"eye", Uniform(Vector3())},
                                                {"waterColor", Uniform(Color{0x555555})},
                                        }}),

                R"(
                uniform mat4 textureMatrix;
                uniform float time;
                varying vec4 mirrorCoord;
                varying vec4 worldPosition;
                #include <common>
                #include <fog_pars_vertex>
                #include <shadowmap_pars_vertex>
                #include <logdepthbuf_pars_vertex>
                void main() {
                    mirrorCoord = modelMatrix * vec4( position, 1.0 );
                    worldPosition = mirrorCoord.xyzw;
                    mirrorCoord = textureMatrix * mirrorCoord;
                    vec4 mvPosition =  modelViewMatrix * vec4( position, 1.0 );
                    gl_Position = projectionMatrix * mvPosition;
                    #include <beginnormal_vertex>
                    #include <defaultnormal_vertex>
                    #include <logdepthbuf_vertex>
                    #include <fog_vertex>
                    #include <shadowmap_vertex>
                })",

                R"(
                uniform sampler2D mirrorSampler;
                uniform float alpha;
                uniform float time;
                uniform float size;
                uniform float distortionScale;
                uniform sampler2D normalSampler;
                uniform vec3 sunColor;
                uniform vec3 sunDirection;
                uniform vec3 eye;
                uniform vec3 waterColor;
                varying vec4 mirrorCoord;
                varying vec4 worldPosition;
                vec4 getNoise( vec2 uv ) {
                    vec2 uv0 = ( uv / 103.0 ) + vec2(time / 17.0, time / 29.0);
                    vec2 uv1 = uv / 107.0-vec2( time / -19.0, time / 31.0 );
                    vec2 uv2 = uv / vec2( 8907.0, 9803.0 ) + vec2( time / 101.0, time / 97.0 );
                    vec2 uv3 = uv / vec2( 1091.0, 1027.0 ) - vec2( time / 109.0, time / -113.0 );
                    vec4 noise = texture2D( normalSampler, uv0 ) +
                    texture2D( normalSampler, uv1 ) +
                    texture2D( normalSampler, uv2 ) +
                    texture2D( normalSampler, uv3 );
                    return noise * 0.5 - 1.0;
                }
                void sunLight( const vec3 surfaceNormal, const vec3 eyeDirection, float shiny, float spec, float diffuse, inout vec3 diffuseColor, inout vec3 specularColor ) {
                    vec3 reflection = normalize( reflect( -sunDirection, surfaceNormal ) );
                    float direction = max( 0.0, dot( eyeDirection, reflection ) );
                    specularColor += pow( direction, shiny ) * sunColor * spec;
                    diffuseColor += max( dot( sunDirection, surfaceNormal ), 0.0 ) * sunColor * diffuse;
                }
                #include <common>
                #include <packing>
                #include <bsdfs>
                #include <fog_pars_fragment>
                #include <logdepthbuf_pars_fragment>
                #include <lights_pars_begin>
                #include <shadowmap_pars_fragment>
                #include <shadowmask_pars_fragment>
                void main() {
                    #include <logdepthbuf_fragment>
                    vec4 noise = getNoise( worldPosition.xz * size );
                    vec3 surfaceNormal = normalize( noise.xzy * vec3( 1.5, 1.0, 1.5 ) );
                    vec3 diffuseLight = vec3(0.0);
                    vec3 specularLight = vec3(0.0);
                    vec3 worldToEye = eye-worldPosition.xyz;
                    vec3 eyeDirection = normalize( worldToEye );
                    sunLight( surfaceNormal, eyeDirection, 100.0, 2.0, 0.5, diffuseLight, specularLight );
                    float distance = length(worldToEye);
                    vec2 distortion = surfaceNormal.xz * ( 0.001 + 1.0 / distance ) * distortionScale;
                    vec3 reflectionSample = vec3( texture2D( mirrorSampler, mirrorCoord.xy / mirrorCoord.w + distortion ) );
                    float theta = max( dot( eyeDirection, surfaceNormal ), 0.0 );
                    float rf0 = 0.3;
                    float reflectance = rf0 + ( 1.0 - rf0 ) * pow( ( 1.0 - theta ), 5.0 );
                    vec3 scatter = max( 0.0, dot( surfaceNormal, eyeDirection ) ) * waterColor;
                    vec3 albedo = mix( ( sunColor * diffuseLight * 0.3 + scatter ) * getShadowMask(), ( vec3( 0.1 ) + reflectionSample * 0.9 + reflectionSample * specularLight ), reflectance);
                    vec3 outgoingLight = albedo;
                    gl_FragColor = vec4( outgoingLight, alpha );
                    #include <tonemapping_fragment>
                    #include <encodings_fragment>
                    #include <fog_fragment>
                })"

        };

        return mirrorShader;
    }

}// namespace

struct Water::Impl {

    Impl(Water& water, const Water::Options& options)
        : water_(water),
          clipBias(options.clipBias.value_or(0.f)),
          eye(options.eye.value_or(Vector3{0, 0, 0})) {

        options_ = options;

        unsigned int textureWidth = options.textureWidth.value_or(512);
        unsigned int textureHeight = options.textureHeight.value_or(512);

        float alpha = options.alpha.value_or(1.f);
        float time = options.time.value_or(0.f);
        float distortionScale = options.distortionScale.value_or(20.f);

        Vector3 sunDirection = options.sunDirection.value_or(Vector3{0.70707f, 0.70707f, 0.f});

        Color sunColor{options.sunColor.value_or(0xffffff)};
        Color waterColor{options.waterColor.value_or(0x7f7f7f)};

        waterNormals = options.waterNormals;

        Shader shader = mirrorShader();

        RenderTarget::Options parameters;
        parameters.minFilter = Filter::Linear;
        parameters.magFilter = Filter::Linear;
        // The mirror holds scene-linear HDR, un-tone-mapped (three.js r154+):
        // half float, as three.js r186, so a bright sky or sun glint survives
        // into the reflection and is tone-mapped once, by the water shader.
        parameters.format = Format::RGBA;
        parameters.type = Type::HalfFloat;

        renderTarget = RenderTarget::create(textureWidth, textureHeight, parameters);

        if (!math::isPowerOfTwo(static_cast<int>(textureWidth)) || !math::isPowerOfTwo(static_cast<int>(textureHeight))) {

            renderTarget->texture->generateMipmaps = false;
        }

        auto material = ShaderMaterial::create();
        material->uniforms = shader.uniforms;
        material->fragmentShader = shader.fragmentShader;
        material->vertexShader = shader.vertexShader;
        material->lights = true;
        material->transparent = true;
        material->side = options.side.value_or(Side::Front);
        material->fog = options.fog.value_or(false);

        material->uniforms["mirrorSampler"].setValue(renderTarget->texture.get());
        material->uniforms["textureMatrix"].setValue(&textureMatrix);
        material->uniforms["alpha"].setValue(alpha);
        material->uniforms["time"].setValue(time);
        material->uniforms["normalSampler"].setValue(waterNormals.get());
        material->uniforms["sunColor"].setValue(sunColor);
        material->uniforms["waterColor"].setValue(waterColor);
        material->uniforms["sunDirection"].setValue(sunDirection);
        material->uniforms["distortionScale"].setValue(distortionScale);
        material->uniforms["eye"].setValue(&eye);

        water_.onBeforeRender = RenderCallback([this, material](void* renderer, auto scene, auto camera, auto, auto, auto) {
            mirrorWorldPosition.setFromMatrixPosition(*water_.matrixWorld);
            cameraWorldPosition.setFromMatrixPosition(*camera->matrixWorld);
            rotationMatrix.extractRotation(*water_.matrixWorld);
            normal.set(0, 0, 1);
            normal.applyMatrix4(rotationMatrix);
            view.subVectors(mirrorWorldPosition, cameraWorldPosition);// Avoid rendering when mirror is facing away

            if (view.dot(normal) > 0) return;
            view.reflect(normal).negate();
            view.add(mirrorWorldPosition);
            rotationMatrix.extractRotation(*camera->matrixWorld);
            lookAtPosition.set(0, 0, -1);
            lookAtPosition.applyMatrix4(rotationMatrix);
            lookAtPosition.add(cameraWorldPosition);
            target.subVectors(mirrorWorldPosition, lookAtPosition);
            target.reflect(normal).negate();
            target.add(mirrorWorldPosition);
            mirrorCamera->position.copy(view);
            mirrorCamera->up.set(0, 1, 0);
            mirrorCamera->up.applyMatrix4(rotationMatrix);
            mirrorCamera->up.reflect(normal);
            mirrorCamera->lookAt(target);
            mirrorCamera->farPlane = camera->farPlane;// Used in WebGLBackground

            mirrorCamera->updateMatrixWorld();
            mirrorCamera->projectionMatrix.copy(camera->projectionMatrix);// Update the texture matrix

            auto _renderer = static_cast<Renderer*>(renderer);

            textureMatrix.set(0.5f, 0.f, 0.f, 0.5f,
                              0.f, 0.5f, 0.f, 0.5f,
                              0.f, 0.f, 0.5f, 0.5f,
                              0.f, 0.f, 0.f, 1.f);
            textureMatrix.multiply(mirrorCamera->projectionMatrix);
            textureMatrix.multiply(mirrorCamera->matrixWorldInverse);

            // GL render targets have UV (0,0) at bottom-left, so no flip is needed
            // there and this branch is inert today. Kept for a backend whose
            // render targets are top-left-origin: flip the Y row of the
            // textureMatrix (new_row1 = row3 - row1) so UV.y' / w = 1 - UV.y / w.
            if (_renderer->renderTargetFlipY()) {
                auto& e = textureMatrix.elements;
                e[1]  = e[3]  - e[1];
                e[5]  = e[7]  - e[5];
                e[9]  = e[11] - e[9];
                e[13] = e[15] - e[13];
            }

            // Now update projection matrix with new clip plane, implementing code from: http://www.terathon.com/code/oblique.html
            // Paper explaining this technique: http://www.terathon.com/lengyel/Lengyel-Oblique.pdf

            mirrorPlane.setFromNormalAndCoplanarPoint(normal, mirrorWorldPosition);
            mirrorPlane.applyMatrix4(mirrorCamera->matrixWorldInverse);
            clipPlane.set(mirrorPlane.normal.x, mirrorPlane.normal.y, mirrorPlane.normal.z, mirrorPlane.constant);
            auto& projectionMatrix = mirrorCamera->projectionMatrix;
            q.x = (static_cast<float>(math::sgn(clipPlane.x)) + projectionMatrix.elements[8]) / projectionMatrix.elements[0];
            q.y = (static_cast<float>(math::sgn(clipPlane.y)) + projectionMatrix.elements[9]) / projectionMatrix.elements[5];
            q.z = -1.0;
            q.w = (1.f + projectionMatrix.elements[10]) / projectionMatrix.elements[14];// Calculate the scaled plane vector

            clipPlane.multiplyScalar(2.f / clipPlane.dot(q));// Replacing the third row of the projection matrix

            projectionMatrix.elements[2] = clipPlane.x;
            projectionMatrix.elements[6] = clipPlane.y;
            projectionMatrix.elements[10] = clipPlane.z + 1.f - clipBias;
            projectionMatrix.elements[14] = clipPlane.w;
            eye.setFromMatrixPosition(*camera->matrixWorld);// Render

            const auto currentRenderTarget = _renderer->getRenderTarget();
            const auto currentShadowAutoUpdate = _renderer->shadowMap().autoUpdate;
            water_.visible = false;
            // Put back on every way out of the mirror's render, a throw included.
            utils::ScopeExit restore([&] {
                water_.visible = true;
                _renderer->shadowMap().autoUpdate = currentShadowAutoUpdate;
                _renderer->setRenderTarget(currentRenderTarget);// Restore viewport
            });

            _renderer->shadowMap().autoUpdate = false;// Avoid re-computing shadows

            _renderer->setRenderTarget(renderTarget.get());
            _renderer->setDepthMask(true);// make sure the depth buffer is writable so it can be properly cleared, see #18897

            if (!_renderer->autoClear) _renderer->clear();
            _renderer->render(*scene, *mirrorCamera);
        });

        water_.materials_[0] = material;
    }

    // The uniforms that read this water's own mirror.
    void bindMirror(ShaderMaterial& material) {

        material.uniforms["mirrorSampler"].setValue(renderTarget->texture.get());
        material.uniforms["textureMatrix"].setValue(&textureMatrix);
        material.uniforms["eye"].setValue(&eye);
    }

    // Runs after Mesh::copy, which left the water drawing the source's material.
    void copyFrom(const Impl& source) {

        options_ = source.options_;
        clipBias = source.clipBias;
        waterNormals = source.waterNormals;
        renderTarget->setSize(source.renderTarget->width, source.renderTarget->height);
        renderTarget->texture->generateMipmaps = source.renderTarget->texture->generateMipmaps;

        if (const auto shared = std::dynamic_pointer_cast<ShaderMaterial>(water_.material())) {

            const auto own = shared->clone<ShaderMaterial>();
            bindMirror(*own);
            water_.setMaterial(own);
        }
    }

    Water::Options options_;

    ~Impl() = default;

private:
    Water& water_;

    float clipBias;
    Vector3 eye;

    Plane mirrorPlane;
    Vector3 normal;
    Vector3 mirrorWorldPosition;
    Vector3 cameraWorldPosition;
    Matrix4 rotationMatrix;
    Vector3 lookAtPosition{0, 0, -1};
    Vector4 clipPlane;
    Vector3 view;
    Vector3 target;
    Vector4 q;
    Matrix4 textureMatrix;
    std::shared_ptr<Texture> waterNormals;

    std::shared_ptr<PerspectiveCamera> mirrorCamera = PerspectiveCamera::create();
    std::shared_ptr<RenderTarget> renderTarget;
};

Water::Water(const std::shared_ptr<BufferGeometry>& geometry, const Water::Options& options)
    : Mesh(geometry, nullptr), pimpl_(std::make_unique<Impl>(*this, options)) {}

const std::string& threepp::Water::type() const {

    static const std::string typeName = "Water";
    return typeName;
}

std::shared_ptr<Water> threepp::Water::create(
        const std::shared_ptr<BufferGeometry>& geometry,
        const Water::Options& options) {

    return std::make_shared<Water>(geometry, options);
}

void Water::copy(const Object3D& source, bool recursive) {

    Mesh::copy(source, recursive);

    if (const auto water = dynamic_cast<const Water*>(&source)) pimpl_->copyFrom(*water->pimpl_);
}

std::shared_ptr<Object3D> Water::createDefault() {

    return create(geometry_, pimpl_->options_);
}

threepp::Water::~Water() = default;
