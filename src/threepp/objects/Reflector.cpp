
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <utility>

#include "threepp/cameras/Camera.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Reflector.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/ScopeExit.hpp"

using namespace threepp;

namespace {

    Shader reflectorShader() {

        static Shader reflectorShader{

                UniformMap{
                        {"color", Uniform()},
                        {"tDiffuse", Uniform()},
                        {"textureMatrix", Uniform()}},

                R"(
                uniform mat4 textureMatrix;
                varying vec4 vUv;

                void main() {
                    vUv = textureMatrix * vec4( position, 1.0 );
                    gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
                })",

                R"(
                uniform vec3 color;
                uniform sampler2D tDiffuse;
                varying vec4 vUv;

                float blendOverlay( float base, float blend ) {
                    return( base < 0.5 ? ( 2.0 * base * blend ) : ( 1.0 - 2.0 * ( 1.0 - base ) * ( 1.0 - blend ) ) );
                }

                vec3 blendOverlay( vec3 base, vec3 blend ) {
                    return vec3( blendOverlay( base.r, blend.r ), blendOverlay( base.g, blend.g ), blendOverlay( base.b, blend.b ) );
                }

                void main() {
                    vec4 base = texture2DProj( tDiffuse, vUv );
                    gl_FragColor = vec4( blendOverlay( base.rgb, color ), 1.0 );
                    // The mirror texture is scene-linear HDR (the renderer never
                    // tone-maps into a target), so the reflection is tone-mapped
                    // and encoded here, once, like every other surface on screen
                    // (three.js r186 Reflector). On a backend with an sRGB
                    // swapchain the encode is a no-op because the hardware does it.
                    #include <tonemapping_fragment>
                    #include <encodings_fragment>
                })"

        };

        return reflectorShader;
    }

}// namespace

struct Reflector::Impl {

    Impl(Reflector& reflector, Reflector::Options options)
        : reflector_(reflector), clipBias(options.clipBias.value_or(0.f)) {

        options_ = options;

        Color color{options.color.value_or(0x7f7f7f)};
        unsigned int textureWidth = (options.textureWidth) ? *options.textureWidth : 512;
        unsigned int textureHeight = (options.textureHeight) ? *options.textureHeight : 512;
        Shader shader = options.shader.value_or(reflectorShader());

        RenderTarget::Options parameters;
        parameters.minFilter = Filter::Linear;
        parameters.magFilter = Filter::Linear;
        parameters.format = Format::RGBA;
        // Scene-linear HDR, as three.js r186: a highlight brighter than 1 must
        // reach the Reflector shader's tone mapping intact.
        parameters.type = Type::HalfFloat;

        renderTarget = std::make_unique<RenderTarget>(textureWidth, textureHeight, parameters);

        if (!math::isPowerOfTwo(static_cast<int>(textureWidth)) || !math::isPowerOfTwo(static_cast<int>(textureHeight))) {

            renderTarget->texture->generateMipmaps = false;
        }

        auto material = ShaderMaterial::create();
        material->uniforms = shader.uniforms;
        material->fragmentShader = shader.fragmentShader;
        material->vertexShader = shader.vertexShader;

        (material->uniforms)["tDiffuse"].setValue(renderTarget->texture.get());
        (material->uniforms)["color"].setValue(color);
        (material->uniforms)["textureMatrix"].setValue(&textureMatrix);

        reflector.onBeforeRender = RenderCallback([this, material](void* renderer, auto scene, auto camera, auto, auto, auto) {
            reflectorWorldPosition.setFromMatrixPosition(*reflector_.matrixWorld);
            cameraWorldPosition.setFromMatrixPosition(*camera->matrixWorld);
            rotationMatrix.extractRotation(*reflector_.matrixWorld);
            normal.set(0, 0, 1);
            normal.applyMatrix4(rotationMatrix);
            view.subVectors(reflectorWorldPosition, cameraWorldPosition);// Avoid rendering when reflector is facing away

            if (view.dot(normal) > 0) return;
            view.reflect(normal).negate();
            view.add(reflectorWorldPosition);
            rotationMatrix.extractRotation(*camera->matrixWorld);
            lookAtPosition.set(0, 0, -1);
            lookAtPosition.applyMatrix4(rotationMatrix);
            lookAtPosition.add(cameraWorldPosition);
            target.subVectors(reflectorWorldPosition, lookAtPosition);
            target.reflect(normal).negate();
            target.add(reflectorWorldPosition);
            auto& reflectionCamera = this->reflectionCamera(*camera);
            reflectionCamera.position.copy(view);
            reflectionCamera.up.set(0, 1, 0);
            reflectionCamera.up.applyMatrix4(rotationMatrix);
            reflectionCamera.up.reflect(normal);
            reflectionCamera.lookAt(target);
            reflectionCamera.farPlane = camera->farPlane;// Used in WebGLBackground

            reflectionCamera.updateMatrixWorld();
            reflectionCamera.projectionMatrix.copy(camera->projectionMatrix);
            // The reflection is mirrored horizontally, so the view offset must be mirrored as well.
            reflectionCamera.projectionMatrix.elements[8] *= -1;
            reflectionCamera.projectionMatrix.elements[12] *= -1;

            // Update the texture matrix
            textureMatrix.set(0.5f, 0.f, 0.f, 0.5f,
                              0.f, 0.5f, 0.f, 0.5f,
                              0.f, 0.f, 0.5f, 0.5f,
                              0.f, 0.f, 0.f, 1.f);
            textureMatrix.multiply(reflectionCamera.projectionMatrix);
            textureMatrix.multiply(reflectionCamera.matrixWorldInverse);
            textureMatrix.multiply(*reflector_.matrixWorld);// Now update projection matrix with new clip plane, implementing code from: http://www.terathon.com/code/oblique.html
            // Paper explaining this technique: http://www.terathon.com/lengyel/Lengyel-Oblique.pdf

            reflectorPlane.setFromNormalAndCoplanarPoint(normal, reflectorWorldPosition);
            reflectorPlane.applyMatrix4(reflectionCamera.matrixWorldInverse);
            clipPlane.set(reflectorPlane.normal.x, reflectorPlane.normal.y, reflectorPlane.normal.z, reflectorPlane.constant);
            auto& projectionMatrix = reflectionCamera.projectionMatrix;
            q.x = (static_cast<float>(math::sgn(clipPlane.x)) + projectionMatrix.elements[8]) / projectionMatrix.elements[0];
            q.y = (static_cast<float>(math::sgn(clipPlane.y)) + projectionMatrix.elements[9]) / projectionMatrix.elements[5];
            q.z = -1.f;
            q.w = (1.f + projectionMatrix.elements[10]) / projectionMatrix.elements[14];// Calculate the scaled plane vector

            clipPlane.multiplyScalar(2.f / clipPlane.dot(q));// Replacing the third row of the projection matrix

            projectionMatrix.elements[2] = clipPlane.x;
            projectionMatrix.elements[6] = clipPlane.y;
            projectionMatrix.elements[10] = clipPlane.z + 1.f - clipBias;
            projectionMatrix.elements[14] = clipPlane.w;// Render

            auto _renderer = static_cast<Renderer*>(renderer);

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

            reflector_.visible = false;
            const auto currentRenderTarget = _renderer->getRenderTarget();
            const auto currentShadowAutoUpdate = _renderer->shadowMap().autoUpdate;
            // Put back on every way out of the mirror's render, a throw included.
            utils::ScopeExit restore([&] {
                _renderer->shadowMap().autoUpdate = currentShadowAutoUpdate;
                _renderer->setRenderTarget(currentRenderTarget);// Restore viewport

                reflector_.visible = true;
            });

            _renderer->shadowMap().autoUpdate = false;// Avoid re-computing shadows

            _renderer->setRenderTarget(renderTarget.get());
            _renderer->setDepthMask(true);// make sure the depth buffer is writable so it can be properly cleared, see #18897

            if (!_renderer->autoClear) _renderer->clear();
            _renderer->render(*scene, reflectionCamera);
        });

        reflector.materials_[0] = material;
    }

    // The uniforms that read this reflector's own mirror.
    void bindMirror(ShaderMaterial& material) {

        material.uniforms["tDiffuse"].setValue(renderTarget->texture.get());
        material.uniforms["textureMatrix"].setValue(&textureMatrix);
    }

    // Runs after Mesh::copy, which left the reflector drawing the source's material.
    void copyFrom(const Impl& source) {

        options_ = source.options_;
        clipBias = source.clipBias;
        setSize(source.renderTarget->width, source.renderTarget->height);

        if (const auto shared = std::dynamic_pointer_cast<ShaderMaterial>(reflector_.material())) {

            const auto own = shared->clone<ShaderMaterial>();
            bindMirror(*own);
            reflector_.setMaterial(own);
        }
    }

    Reflector::Options options_;

    ~Impl() = default;

    // One reflection camera per viewing camera, cloned from it on first sight,
    // like three.js' WeakMap. Keyed by the camera's id, which no other Object3D
    // ever gets, so a camera that dies and a new one at its address are kept
    // apart; the dead camera's clone lingers, which is a camera's worth of bytes.
    Camera& reflectionCamera(Camera& camera) {

        auto& slot = reflectionCameras[camera.id];
        if (!slot) {
            slot = camera.clone<Camera>(false);
        }
        return *slot;
    }

    void setSize(unsigned int width, unsigned int height) {

        renderTarget->setSize(width, height);
        renderTarget->texture->generateMipmaps = math::isPowerOfTwo(static_cast<int>(width)) && math::isPowerOfTwo(static_cast<int>(height));
    }

private:
    Reflector& reflector_;

    float clipBias;

    Plane reflectorPlane;
    Vector3 normal;
    Vector3 reflectorWorldPosition;
    Vector3 cameraWorldPosition;
    Matrix4 rotationMatrix;
    Vector3 lookAtPosition{0, 1, 0};
    Vector4 clipPlane;
    Vector3 view;
    Vector3 target;
    Vector4 q;
    Matrix4 textureMatrix;

    std::unordered_map<unsigned int, std::shared_ptr<Camera>> reflectionCameras;
    std::unique_ptr<RenderTarget> renderTarget;
};

Reflector::Reflector(const std::shared_ptr<BufferGeometry>& geometry, Reflector::Options options)
    : Mesh(geometry, nullptr), pimpl_(std::make_unique<Impl>(*this, std::move(options))) {}


Camera& Reflector::getReflectionCamera(Camera& camera) {

    return pimpl_->reflectionCamera(camera);
}

void Reflector::setSize(unsigned int textureWidth, unsigned int textureHeight) {

    pimpl_->setSize(std::max(1u, textureWidth), std::max(1u, textureHeight));
}

const std::string& threepp::Reflector::type() const {

    static const std::string typeName = "Reflector";
    return typeName;
}

std::shared_ptr<Reflector> Reflector::create(const std::shared_ptr<BufferGeometry>& geometry, Reflector::Options options) {

    return std::make_shared<Reflector>(geometry, std::move(options));
}

void Reflector::copy(const Object3D& source, bool recursive) {

    Mesh::copy(source, recursive);

    if (const auto reflector = dynamic_cast<const Reflector*>(&source)) pimpl_->copyFrom(*reflector->pimpl_);
}

std::shared_ptr<Object3D> Reflector::createDefault() {

    return create(geometry_, pimpl_->options_);
}

Reflector::~Reflector() = default;
