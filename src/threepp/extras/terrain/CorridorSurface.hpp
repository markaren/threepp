// Triangles under way: what CorridorMeshes.cpp and CorridorFurniture.cpp put their meshes together from.

#ifndef THREEPP_CORRIDORSURFACE_HPP
#define THREEPP_CORRIDORSURFACE_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::terrain {

    // Hot-dip galvanised steel after some years: dull, and in patches. A metre to each round of its texture.
    [[nodiscard]] std::shared_ptr<MeshStandardMaterial> galvanisedSteel();
    // Grey from the sun and the rain, its grain along v.
    [[nodiscard]] std::shared_ptr<MeshStandardMaterial> weatheredWood();

    struct Surface {
        std::vector<float> position, normal, uv;
        std::vector<unsigned int> index;

        unsigned int add(const Vector3& p, const Vector3& n, float u, float v) {
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            uv.insert(uv.end(), {u, v});
            return static_cast<unsigned int>(position.size() / 3 - 1);
        }

        // a, b, c, d round the four sides; the way round that faces up is found here.
        void quad(unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
            triangle(a, b, c);
            triangle(a, c, d);
        }

        void triangle(unsigned int a, unsigned int b, unsigned int c) {
            const auto at = [&](unsigned int i) { return Vector3(position[3 * i], position[3 * i + 1], position[3 * i + 2]); };
            const Vector3 p = at(a);
            Vector3 q = at(b) - p;
            const Vector3 r = at(c) - p;
            const float up = q.z * r.x - q.x * r.z;
            if (std::abs(up) < 1e-9f && q.cross(r).lengthSq() < 1e-14f) return;
            if (up < 0.f) std::swap(b, c);
            index.insert(index.end(), {a, b, c});
        }

        // As it is given: anticlockwise from the side it is seen from.
        void face(unsigned int a, unsigned int b, unsigned int c) { index.insert(index.end(), {a, b, c}); }

        [[nodiscard]] std::shared_ptr<Mesh> mesh(const std::shared_ptr<Material>& material, const std::string& name) const {
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            geometry->setIndex(index);
            auto out = Mesh::create(geometry, material);
            out->name = name;
            out->receiveShadow = true;
            return out;
        }
    };

    // A round bar from a to b.
    inline void bar(Surface& to, const Vector3& a, const Vector3& b, float ra, float rb, int sides, float uScale = 1.f) {
        Vector3 way = b - a;
        const float length = way.length();
        if (length < 1e-4f) return;
        way.multiplyScalar(1.f / length);
        Vector3 p = std::abs(way.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(1, 0, 0);
        p.cross(way).normalize();
        Vector3 q = way;
        q.cross(p);
        const auto first = static_cast<unsigned int>(to.position.size() / 3);
        for (int i = 0; i <= sides; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(sides), g = 2 * math::PI * t;
            const Vector3 n = p * std::cos(g) + q * std::sin(g);
            to.add(a + n * ra, n, t * uScale, 0.f);
            to.add(b + n * rb, n, t * uScale, length);
        }
        for (unsigned int i = 0; i < static_cast<unsigned int>(sides); ++i) {
            const unsigned int k = first + 2 * i;
            to.index.insert(to.index.end(), {k, k + 2, k + 1, k + 1, k + 2, k + 3});
        }
        for (const bool end : {false, true}) {// the two ends
            const auto centre = to.add(end ? b : a, end ? way : way * -1.f, 0.5f, end ? length : 0.f);
            for (int i = 0; i < sides; ++i) {
                const float g = 2 * math::PI * static_cast<float>(i) / static_cast<float>(sides);
                to.add((end ? b : a) + (p * std::cos(g) + q * std::sin(g)) * (end ? rb : ra), end ? way : way * -1.f, 0.5f, end ? length : 0.f);
            }
            for (int i = 0; i < sides; ++i) {
                const unsigned int u = centre + 1 + i, v = centre + 1 + (i + 1) % sides;
                if (end) to.index.insert(to.index.end(), {centre, u, v});
                else to.index.insert(to.index.end(), {centre, v, u});
            }
        }
    }

}// namespace threepp::terrain

#endif//THREEPP_CORRIDORSURFACE_HPP
