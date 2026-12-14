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
        // For a pass that changes what it kept in half floats by a little every
        // step (a decay, a count-down): rounded toward zero that goes too fast
        // the shorter the step is, and to the nearest it stops. halfRound goes to
        // one of the two half floats round x, the nearer the likelier, so it is
        // right on average and the target has nothing left to round; what a half
        // float holds stays as it is. Under 2^-4 the step stays what it is there.
        // half_round.glsl of the Vulkan renderer. KEEP IN SYNC.
        static constexpr auto halfRoundSource = R"(
        // Four numbers in [0, 1), the same for the same key (pcg4d, Jarzynski and Olano 2020).
        vec4 halfRoundNoise( uvec4 v ) {
            v = v * 1664525u + 1013904223u;
            v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
            v ^= v >> 16u;
            v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
            return vec4( v >> 8u ) * ( 1.0 / 16777216.0 );
        }
        vec4 halfRound( vec4 x, vec4 noise ) {
            uvec4 e = max( ( floatBitsToUint( x ) >> 23u ) & 0xffu, uvec4( 123u ) );
            vec4 unit = uintBitsToFloat( ( e - 10u ) << 23u );
            vec4 q = x / unit;
            vec4 k = floor( q );
            return ( k + vec4( lessThan( noise, q - k ) ) ) * unit;
        }
)";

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
