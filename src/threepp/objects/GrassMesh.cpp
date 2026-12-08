#include "threepp/objects/GrassMesh.hpp"

namespace threepp {

    GrassMesh::GrassMesh(const std::shared_ptr<BufferGeometry>& geometry,
                         const std::shared_ptr<Material>& material)
        : Mesh(geometry, material) {}

    const std::string& GrassMesh::type() const {
        static const std::string typeName = "GrassMesh";
        return typeName;
    }

    void GrassMesh::copy(const Object3D& source, bool recursive) {
        Mesh::copy(source, recursive);

        if (const auto grass = source.as<GrassMesh>()) params = grass->params;
    }

    std::shared_ptr<Object3D> GrassMesh::createDefault() {
        // copy() puts the source's geometry and materials in place of these.
        return create(geometry(), material());
    }

}// namespace threepp
