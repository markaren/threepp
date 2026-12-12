
#ifndef THREEPP_GLPARTICLEVOLUMES_HPP
#define THREEPP_GLPARTICLEVOLUMES_HPP

#include "threepp/objects/ParticleField.hpp"
#include "threepp/textures/DataTexture3D.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class Camera;
    class RenderTarget;
    class ShaderMaterial;

}// namespace threepp

namespace threepp::gl {

    // The density volume of a ParticleField on GL: the particles the CPU
    // submitted, splatted into a grid over DensityRepr's world box. It is kept on
    // the field (ParticleField::standIn), so every view of it reads one grid.
    class GLParticleDensity final: public ParticleField::StandIn {

    public:
        // Whether GL marches the field (ParticleField.hpp, ON GL).
        [[nodiscard]] static bool draws(const ParticleField& field);

        // The field's, made on first use.
        static GLParticleDensity& of(ParticleField& field);

        // Takes the field's particles and box; the grid is filled again only when one of them changed.
        void update(const ParticleField& field);

        // Extinction, 1/m. Null until the first update().
        [[nodiscard]] DataTexture3D* texture() const { return texture_.get(); }

        [[nodiscard]] std::uint32_t resolution() const { return resolution_; }

    private:
        std::shared_ptr<DataTexture3D> texture_;
        std::uint32_t resolution_ = 0;// latched at the first update, as on Vulkan
        std::vector<float> grid_;

        // One particle in the grid: its first voxel and its share of the four from there, along each axis.
        struct Stamp {
            int first[3];
            float share[3][4];
        };
        std::vector<Stamp> stamps_;

        struct Source {
            std::uint64_t particles = 0, attributes = 0;
            std::uint32_t live = 0;
            Matrix4 world;
            Vector3 center, halfExtent;
            float sigma = 0.f;

            bool operator==(const Source&) const = default;
        } source_;

        void splat(const ParticleField& field);
    };

    // The marched media of one render: all its density volumes together, so that
    // a flame and the smoke round it lie in each other as they do in the air. The
    // march runs once per pixel into a target of its own, after the opaque
    // objects and up to their depth. Two quads among the transparent objects then
    // lay it over the picture: the veil dims what is behind, the glow adds what
    // the media send to the camera.
    class GLParticleVolumes {

    public:
        // As on Vulkan; a field past this many is not drawn.
        static constexpr int maxVolumes = 8;

        GLParticleVolumes();
        GLParticleVolumes(const GLParticleVolumes&) = delete;
        GLParticleVolumes& operator=(const GLParticleVolumes&) = delete;
        ~GLParticleVolumes();

        // A new render: no field yet.
        void clear();

        void add(ParticleField& field, int groupOrder);

        // Lays the fields out for the camera. False when none of them is in view.
        bool prepare(const Camera& camera);

        // The sky's light on the media: an even one, or a prefiltered
        // environment (GLPMREM's atlas) and the turn from the world into it.
        struct Air {
            Color light{0, 0, 0};
            Texture* map = nullptr;
            Matrix3 toMap;
            float intensity = 1.f;
        };
        void air(const Air& air);

        // Where the march goes: a target the size of the view. `x` and `y` are the view's corner in the frame.
        RenderTarget& target(int x, int y, int width, int height);

        // What the march stops at: the frame's depth, or null where there is none.
        void depth(Texture* texture);

        // The colours the media are laid over, where the frame is a picture
        // (tone-mapped, encoded); null where it is linear light.
        void picture(Texture* texture);

        // Draws the march into target().
        [[nodiscard]] Mesh& march() const { return *march_; }

        // Draw the result into the frame, in this order.
        [[nodiscard]] Mesh& veil() const { return *veil_; }
        [[nodiscard]] Mesh& glow() const { return *glow_; }

        [[nodiscard]] int groupOrder() const { return groupOrder_; }
        // The middle of the media on the camera's z axis, in normalised device coordinates.
        [[nodiscard]] float z() const { return z_; }

    private:
        std::vector<ParticleField*> fields_;
        int groupOrder_ = 0;
        float z_ = 0.f;

        std::shared_ptr<Mesh> march_, veil_, glow_;
        std::unique_ptr<RenderTarget> target_;

        int slots_ = 0;// the volumes the shaders are built for
        bool airMap_ = false;

        void build(int slots);
        void setAll(const char* name, const UniformValue& value) const;
    };

}// namespace threepp::gl

#endif//THREEPP_GLPARTICLEVOLUMES_HPP
