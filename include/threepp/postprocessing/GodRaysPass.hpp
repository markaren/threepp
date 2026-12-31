// God rays: the light a hazy air scatters toward the camera, with the shafts
// that whatever stands in the sun cuts out of it. In the spirit of three.js'
// GodraysNode (and three-good-godrays): marched through the light's shadow map.

#ifndef THREEPP_POSTPROCESSING_GODRAYSPASS_HPP
#define THREEPP_POSTPROCESSING_GODRAYSPASS_HPP

#include "threepp/postprocessing/Pass.hpp"

namespace threepp {

    class Camera;
    class DirectionalLight;
    class MeshDepthMaterial;
    class RenderTarget;
    class Scene;
    class ShaderMaterial;

    // Sun shafts for GLRenderer. The view ray of every pixel is walked to what
    // it hits (at most maxDistance) and gathers the light's share at each step,
    // looked up in the light's shadow map: the sun may be beside or behind the
    // camera, which a radial blur of the bright sky cannot do. Marched at half
    // resolution and brought up along the depth's edges.
    //
    // The light has to cast shadows, with a shadow camera that covers the
    // air to be seen: outside it all air is lit. Goes after the RenderPass, on
    // scene-linear colour, before any OutputPass. Renders the scene's depth
    // once more, as BokehPass does.
    //
    // In a scene with a Scene::heightFog the air is that layer, its noisy top and
    // Scene::fog's even air under it included, and density, baseHeight and
    // heightFalloff are not read. The fog has the light of its suns in it
    // already, the same everywhere; the pass takes this light's share out again
    // as far as maxDistance and puts back what the shadows and the phase leave.
    class GodRaysPass: public Pass {

    public:
        // Share of light scattered out of a ray per metre. 0 is clear air: the
        // image passes through unchanged.
        float density = 0.015f;

        // Scale on the light the air sends to the camera; 1 is the light's own.
        float intensity = 1.f;

        // How far the rays are walked, in world units.
        float maxDistance = 80.f;

        // Henyey-Greenstein g: 0 scatters evenly, toward 1 the haze glows
        // around the sun and fades away from it.
        float anisotropy = 0.6f;

        // With a falloff above 0 the haze thins with height: it has its full
        // density at and below baseHeight and 1/e of it falloff higher up.
        float baseHeight = 0.f;
        float heightFalloff = 0.f;

        // Steps along a ray.
        int steps = 48;

        GodRaysPass(Scene& scene, Camera& camera, DirectionalLight& light);

        void setSize(unsigned int width, unsigned int height) override;

        void render(GLRenderer& renderer,
                    RenderTarget* writeBuffer,
                    RenderTarget* readBuffer,
                    float deltaTime,
                    bool maskActive) override;

        ~GodRaysPass() override;

    private:
        Scene* scene_;
        Camera* camera_;
        DirectionalLight* light_;

        std::unique_ptr<RenderTarget> depthTarget_;
        std::unique_ptr<RenderTarget> raysTarget_;
        std::shared_ptr<MeshDepthMaterial> depthMaterial_;
        std::shared_ptr<ShaderMaterial> marchMaterial_;
        std::shared_ptr<ShaderMaterial> compositeMaterial_;
        std::unique_ptr<FullScreenQuad> fsQuad_;
    };

}// namespace threepp

#endif//THREEPP_POSTPROCESSING_GODRAYSPASS_HPP
