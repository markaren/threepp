// A fragment shader run over every texel of a render target: what the GL
// water's simulations are made of. Private to the water.

#ifndef THREEPP_WATERPASS_HPP
#define THREEPP_WATERPASS_HPP

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/ScopeExit.hpp"

#include <memory>
#include <string>
#include <utility>

namespace threepp {

    class WaterPass {

    public:
        static std::shared_ptr<ShaderMaterial> shader(std::string fragmentShader) {

            auto material = ShaderMaterial::create();
            material->vertexShader = "void main() { gl_Position = vec4( position.xy, 0.0, 1.0 ); }";
            material->fragmentShader = std::move(fragmentShader);
            material->blending = Blending::None;
            material->depthTest = false;
            material->depthWrite = false;
            return material;
        }

        // Runs `passes`, which draw(), and puts the renderer's target and autoClear back as they were.
        template<class Passes>
        static void run(Renderer& renderer, Passes&& passes) {

            const auto previousTarget = renderer.getRenderTarget();
            const auto previousAutoClear = renderer.autoClear;
            utils::ScopeExit restore([&] {
                renderer.autoClear = previousAutoClear;
                renderer.setRenderTarget(previousTarget);
            });
            renderer.autoClear = false;// every pass writes every texel
            std::forward<Passes>(passes)();
        }

        void draw(Renderer& renderer, const std::shared_ptr<ShaderMaterial>& material, RenderTarget* target) {

            if (!scene_) {
                scene_ = Scene::create();
                camera_ = OrthographicCamera::create();
                quad_ = Mesh::create(PlaneGeometry::create(2, 2), material);
                quad_->frustumCulled = false;
                scene_->add(quad_);
            }
            material->uniformsNeedUpdate = true;
            quad_->setMaterial(material);
            renderer.setRenderTarget(target);
            renderer.render(*scene_, *camera_);
        }

    private:
        std::shared_ptr<Scene> scene_;
        std::shared_ptr<OrthographicCamera> camera_;
        std::shared_ptr<Mesh> quad_;
    };

}// namespace threepp

#endif//THREEPP_WATERPASS_HPP
