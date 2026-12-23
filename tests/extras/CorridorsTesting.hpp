// The lands that the tests of Corridors lay their roads and trails on, and ways to look at the meshes that come of it.

#ifndef THREEPP_CORRIDORSTESTING_HPP
#define THREEPP_CORRIDORSTESTING_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace threepp::terrain::testing {

    using Height = float (*)(float, float);

    inline float flat(float, float) { return 0.f; }

    inline float hills(float x, float z) {
        return 9.f * std::sin(x * 0.021f + 0.6f) * std::cos(z * 0.017f) + 4.f * std::sin(x * 0.05f - z * 0.043f) +
               1.2f * std::sin(x * 0.13f) * std::sin(z * 0.11f + 1.f);
    }

    inline float hillside(float x, float z) {// 30 degrees, with folds
        return 0.577f * z + 2.f * std::sin(x * 0.06f) + 0.8f * std::sin(z * 0.2f + x * 0.1f);
    }

    inline std::shared_ptr<Mesh> terrainOf(Height height, int cells, float size = 320.f) {
        auto g = PlaneGeometry::create(size, size, cells, cells);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        for (int i = 0; i < p->count(); ++i) p->setY(i, height(p->getX(i), p->getZ(i)));
        g->computeVertexNormals();
        return Mesh::create(g, MeshBasicMaterial::create());
    }

    // A mesh's triangles by where they are on the map.
    class Seen {

    public:
        explicit Seen(Mesh& mesh) {
            mesh.updateWorldMatrix(true, false);
            const auto g = mesh.geometry();
            const auto* p = g->getAttribute<float>("position");
            const auto& index = g->getIndex()->array();
            for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
                std::array<Vector3, 3> v;
                for (int k = 0; k < 3; ++k) {
                    p->setFromBufferAttribute(v[k], index[t + k]);
                    v[k].applyMatrix4(*mesh.matrixWorld);
                }
                add(v);
            }
        }

        // The height there of the highest triangle, and how many there are.
        std::pair<float, int> at(float x, float z) const {
            float top = -1e9f;
            int n = 0;
            const auto found = squares_.find({of(x), of(z)});
            if (found == squares_.end()) return {top, n};
            for (const int t : found->second) {
                const auto& [a, b, c] = triangles_[t];
                const float d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                if (std::abs(d) < 1e-9f) continue;
                const float u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / d;
                const float v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / d;
                if (u < 0 || v < 0 || u + v > 1) continue;
                top = std::max(top, u * a.y + v * b.y + (1 - u - v) * c.y);
                ++n;
            }
            return {top, n};
        }

        // The area on the map, with its sign: a triangle that faces down counts against it.
        double area = 0, down = 0;

    private:
        std::vector<std::array<Vector3, 3>> triangles_;
        std::map<std::pair<int, int>, std::vector<int>> squares_;

        static int of(float v) { return static_cast<int>(std::floor(v / 4.f)); }

        void add(const std::array<Vector3, 3>& v) {
            const auto& [a, b, c] = v;
            const double s = 0.5 * (static_cast<double>(b.z - a.z) * (c.x - a.x) - static_cast<double>(b.x - a.x) * (c.z - a.z));
            area += s;
            if (s < 0) down -= s;
            const auto [x0, x1] = std::minmax({a.x, b.x, c.x});
            const auto [z0, z1] = std::minmax({a.z, b.z, c.z});
            for (int iz = of(z0); iz <= of(z1); ++iz) {
                for (int ix = of(x0); ix <= of(x1); ++ix) squares_[{ix, iz}].push_back(static_cast<int>(triangles_.size()));
            }
            triangles_.push_back(v);
        }
    };

    // Each edge inside the terrain has a triangle on both sides, so there is no gap between fine cells and coarse.
    inline bool watertight(const BufferGeometry& g, float half) {
        const auto* p = g.getAttribute<float>("position");
        const auto& index = g.getIndex()->array();
        std::map<std::pair<unsigned int, unsigned int>, int> edges;
        for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
            for (int k = 0; k < 3; ++k) {
                const unsigned int a = index[t + k], b = index[t + (k + 1) % 3];
                ++edges[{std::min(a, b), std::max(a, b)}];
            }
        }
        return std::all_of(edges.begin(), edges.end(), [&](const auto& e) {
            const auto [a, b] = e.first;
            const auto rim = [&](auto get) { return std::abs(std::abs(get(a)) - half) < 1e-2f && std::abs(get(a) - get(b)) < 1e-2f; };
            const bool border = rim([&](auto i) { return p->getX(i); }) || rim([&](auto i) { return p->getZ(i); });
            return e.second == (border ? 1 : 2);
        });
    }

    inline std::vector<Mesh*> named(Object3D& in, const std::string& name) {
        std::vector<Mesh*> out;
        in.traverseType<Mesh>([&](Mesh& m) {
            if (m.name == name) out.push_back(&m);
        });
        return out;
    }

}// namespace threepp::terrain::testing

#endif//THREEPP_CORRIDORSTESTING_HPP
