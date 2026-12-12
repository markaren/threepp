
#ifndef THREEPP_GLPARTICLEFIELD_HPP
#define THREEPP_GLPARTICLEFIELD_HPP

#include "threepp/objects/ParticleField.hpp"

#include <memory>
#include <vector>

namespace threepp {

    class Light;

}// namespace threepp

namespace threepp::gl {

    // What GLRenderer draws for a ParticleField with a device emitter: its
    // billboards, one instanced quad per slot. The emitter is closed form, so
    // the vertex shader evaluates the trajectory where the quad is built and no
    // particle is ever stored. It is kept on the field (ParticleField::standIn).
    class GLParticleField final: public ParticleField::StandIn {

    public:
        // Whether GL has anything to draw for the field (ParticleField.hpp, ON GL).
        [[nodiscard]] static bool draws(const ParticleField& field);

        // The field's, made on first use.
        static GLParticleField& of(ParticleField& field);

        // Takes the field's emitter, clock, look and place.
        void update(const ParticleField& field);

        // What BillboardRepr::lit takes: the strongest directional light and the ambient ones.
        void light(const std::vector<Light*>& lights, bool legacyLights);

        // Null until the first update().
        [[nodiscard]] Mesh* sprites() const { return sprites_.get(); }

    private:
        std::shared_ptr<Mesh> sprites_;
        std::shared_ptr<Texture> white_;// for a field without a texture
    };

}// namespace threepp::gl

#endif//THREEPP_GLPARTICLEFIELD_HPP
