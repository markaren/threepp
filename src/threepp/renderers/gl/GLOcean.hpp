
#ifndef THREEPP_GLOCEAN_HPP
#define THREEPP_GLOCEAN_HPP

#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/WaterWake.hpp"
#include "threepp/renderers/gl/GLParticleVolumes.hpp"

#include <memory>
#include <vector>

namespace threepp {

    class Camera;
    class Light;
    class Ocean;
    class Water;

}// namespace threepp

namespace threepp::gl {

    // What GLRenderer draws for a threepp::Ocean: a Water laid over the ocean's
    // extent, raising the sea the ocean's params describe in the colours of its
    // material. It is kept on the ocean (DisplacedMesh::standIn).
    class GLOcean final: public DisplacedMesh::StandIn {

    public:
        // The ocean's, made on first use.
        static GLOcean& of(Ocean& ocean);

        // Lays the water round the camera and hands it the ocean's sea, look and the time.
        void update(Ocean& ocean, const Camera& camera, float time);

        // The sun the water glints with: the strongest directional light.
        void light(const std::vector<Light*>& lights);

        // Null until the first update().
        [[nodiscard]] Water* surface() const { return surface_.get(); }

        // The light the sky sheds on its foam.
        void air(const GLParticleVolumes::Air& air);

        void sampleHeights(const float* x, const float* z, float* out, size_t count) const override;

    private:
        std::shared_ptr<Water> surface_;
        float radius_ = 0.f;
        bool vessels_ = false;
        WaterWake wake_;
    };

}// namespace threepp::gl

#endif//THREEPP_GLOCEAN_HPP
