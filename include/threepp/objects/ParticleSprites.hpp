// A pool of soft, camera-facing sprites that the caller drives: powder kicked up by a foot,
// dust behind a wheel, drifting snow, smoke. Write each sprite's centre, size, opacity and
// colour as often as you like, then commit() once per frame.
//
// It starts and ends no particles by itself: examples/objects/particle_system.cpp has an
// emitter with bursts and curves over a particle's life. Weather and other effects that run on
// without end are cheaper as a ParticleField, whose particles the CPU never walks.
//
// Both renderers draw it: GLRenderer with the material below, VulkanRenderer with its particle
// pass. With Normal blending the sprites are lit by the scene's lights and its environment on
// both (colour is the albedo, and the anisotropy below says how the light depends on the view).
// With Additive blending they are emissive.

#ifndef THREEPP_PARTICLESPRITES_HPP
#define THREEPP_PARTICLESPRITES_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"

#include <memory>

namespace threepp {

    class Mesh;
    class Texture;
    class BufferGeometry;

    // The name of the billboard mesh's material. VulkanRenderer has no general ShaderMaterial
    // path: it knows the mesh by this name and draws it in its particle pass.
    inline constexpr const char* kParticleMaterialName = "__threepp_particle__";

    class ParticleSprites: public Object3D {

    public:
        // `texture` is the sprite's image (white = the sprite's colour; its alpha shapes it);
        // nullptr uses softDisc().
        static std::shared_ptr<ParticleSprites> create(size_t capacity, std::shared_ptr<Texture> texture = nullptr);

        [[nodiscard]] size_t capacity() const;

        // Sprite i: its centre (in this object's space), its diameter in world units, its
        // opacity (0 hides it) and colour, and a spin of the image in radians.
        void set(size_t i, const Vector3& centre, float size, float opacity,
                 const Color& color = Color(1, 1, 1), float angle = 0.f);

        void hide(size_t i);

        void hideAll();

        // How the sprites scatter light, as a Henyey-Greenstein g in [-0.9, 0.9]. Positive
        // (the default, 0.35) brightens them looking toward the sun, as thin haze and single
        // grains do. A dense billow is lit like a body instead, brightest with the sun behind
        // the viewer: give it a small negative value. 0 is the same from every side.
        void setAnisotropy(float g);

        [[nodiscard]] float anisotropy() const;

        // How much of the light from one direction (the sun, a lamp) a sprite keeps from
        // itself, in [0, 0.95]. A sprite takes that light over its whole disc. A thin puff
        // does (0, the default). A dense billow does not: its far side is in its own shade.
        // Light from all round (sky, ambient) is not reduced, since a white body lit evenly
        // from every side is as bright as its albedo. So a dense billow keeps a snow-white
        // colour, and still does not glare in the sun or go dark in a shadow.
        void setSelfShadowing(float k);

        [[nodiscard]] float selfShadowing() const;

        // Sends this frame's writes to the GPU.
        void commit();

        // The billboard mesh; its material's blending picks lit (Normal) or emissive (Additive).
        [[nodiscard]] Mesh& mesh() const;

        // A round puff, opaque at the centre and fading to nothing at the edge.
        static std::shared_ptr<Texture> softDisc(int size = 64);

        // A clone holds sprites of its own, placed as the source's are.
        void copy(const Object3D& source, bool recursive = true) override;

        [[nodiscard]] bool isOwnPart(const Object3D& child) const override;

        ~ParticleSprites() override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        explicit ParticleSprites(size_t capacity, std::shared_ptr<Texture> texture);

        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_PARTICLESPRITES_HPP
