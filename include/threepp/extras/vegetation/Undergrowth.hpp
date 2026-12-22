// The low plants of a forest floor: grass, bilberry, fern and flowers, each one tuft of a few hundred
// triangles from a seed. Sizes are in metres, the foot at the origin; colours are in the vertices.
//
// Make a few of each and instance them (InstancedMesh::sway bends them with Scene::wind). The normals
// point up: a plant is lit as the ground under it, from either side, which keeps a field of them even.

#ifndef THREEPP_EXTRAS_VEGETATION_UNDERGROWTH_HPP
#define THREEPP_EXTRAS_VEGETATION_UNDERGROWTH_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::vegetation {

    namespace detail {

        inline float plantHash(int x, int y, int z = 0) {
            uint32_t n = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u +
                         static_cast<uint32_t>(z) * 1274126177u;
            n = (n ^ (n >> 13)) * 1274126177u;
            return static_cast<float>((n ^ (n >> 16)) & 0xffffffu) / static_cast<float>(0xffffff);
        }

        struct PlantMesher {
            std::vector<float> position, normal, color;
            std::vector<unsigned int> index;

            // Lit mostly as the ground under it is, from either side.
            void vertex(const Vector3& p, const std::array<float, 3>& c) {
                position.insert(position.end(), {p.x, p.y, p.z});
                normal.insert(normal.end(), {0.f, 1.f, 0.f});
                color.insert(color.end(), c.begin(), c.end());
            }
            [[nodiscard]] unsigned int next() const { return static_cast<unsigned int>(position.size() / 3); }
            void triangle(const Vector3& a, const Vector3& b, const Vector3& c, const std::array<float, 3>& ca,
                          const std::array<float, 3>& cb, const std::array<float, 3>& cc) {
                const auto i = next();
                vertex(a, ca);
                vertex(b, cb);
                vertex(c, cc);
                index.insert(index.end(), {i, i + 1u, i + 2u});
            }
            // A ribbon through the points, w0 wide at the foot, to a point.
            void ribbon(const std::vector<Vector3>& points, const Vector3& across, float w0,
                        const std::array<float, 3>& foot, const std::array<float, 3>& tip) {
                const auto base = next();
                const auto n = points.size() - 1;
                for (size_t i = 0; i < n; ++i) {
                    const float t = static_cast<float>(i) / static_cast<float>(n);
                    const std::array<float, 3> c{foot[0] + (tip[0] - foot[0]) * t, foot[1] + (tip[1] - foot[1]) * t, foot[2] + (tip[2] - foot[2]) * t};
                    for (const float side : {-0.5f, 0.5f}) {
                        Vector3 p = points[i];
                        p.addScaledVector(across, side * w0 * (1.f - 0.6f * t));
                        vertex(p, c);
                    }
                }
                vertex(points.back(), tip);
                for (unsigned int i = 0; i + 1 < n; ++i) {
                    const auto a = base + 2 * i;
                    index.insert(index.end(), {a, a + 1u, a + 2u, a + 1u, a + 3u, a + 2u});
                }
                const auto a = base + 2 * static_cast<unsigned int>(n - 1);
                index.insert(index.end(), {a, a + 1u, a + 2u});
            }
            [[nodiscard]] std::shared_ptr<BufferGeometry> geometry() const {
                auto g = BufferGeometry::create();
                g->setIndex(index);
                g->setAttribute("position", FloatBufferAttribute::create(position, 3));
                g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
                g->setAttribute("color", FloatBufferAttribute::create(color, 3));
                return g;
            }
        };

    }// namespace detail

    // Curved blades from one foot; `dry` turns most of them to straw.
    inline std::shared_ptr<BufferGeometry> makeGrassTuft(int seed, bool dry = false) {
        detail::PlantMesher m;
        for (int b = 0; b < 22; ++b) {
            const float a = 6.2831853f * detail::plantHash(seed, b, 1), lean = 0.15f + 0.75f * detail::plantHash(seed, b, 2);
            const float h = 0.14f + 0.26f * detail::plantHash(seed, b, 3);
            const Vector3 out{std::cos(a), 0.f, std::sin(a)}, across{-out.z, 0.f, out.x};
            const float from = 0.22f * std::sqrt(detail::plantHash(seed, b, 4)), round = 6.2831853f * detail::plantHash(seed, b, 8);
            Vector3 foot{from * std::cos(round), -0.02f, from * std::sin(round)};
            std::vector<Vector3> points{foot};
            for (int s = 1; s <= 2; ++s) {
                const float t = static_cast<float>(s) / 2.f, bend = lean * (0.4f + t);
                foot.addScaledVector(out, h / 2.f * std::sin(bend));
                foot.y += h / 2.f * std::cos(bend);
                points.push_back(foot);
            }
            const bool straw = detail::plantHash(seed, b, 5) < (dry ? 0.75f : 0.12f);
            const float v = 0.8f + 0.45f * detail::plantHash(seed, b, 6);
            m.ribbon(points, across, 0.012f + 0.008f * detail::plantHash(seed, b, 7),
                     straw ? std::array<float, 3>{0.10f * v, 0.08f * v, 0.025f * v} : std::array<float, 3>{0.060f * v, 0.110f * v, 0.022f * v},
                     straw ? std::array<float, 3>{0.42f * v, 0.31f * v, 0.10f * v} : std::array<float, 3>{0.27f * v, 0.40f * v, 0.085f * v});
        }
        return m.geometry();
    }

    // Bilberry and heather: a low dome of small leaves.
    inline std::shared_ptr<BufferGeometry> makeBilberry(int seed) {
        detail::PlantMesher m;
        for (int i = 0; i < 140; ++i) {
            const float a = 6.2831853f * detail::plantHash(seed, i, 1), r = 0.24f * std::sqrt(detail::plantHash(seed, i, 2));
            const float top = 0.25f * (1.f - (r / 0.27f) * (r / 0.27f));
            const Vector3 c{r * std::cos(a), top * (0.35f + 0.65f * detail::plantHash(seed, i, 3)) + 0.01f, r * std::sin(a)};
            const float t = 6.2831853f * detail::plantHash(seed, i, 4), size = 0.022f + 0.016f * detail::plantHash(seed, i, 5);
            const Vector3 u{std::cos(t) * size, (detail::plantHash(seed, i, 6) - 0.5f) * size, std::sin(t) * size};
            const Vector3 v{-u.z * 0.55f, (detail::plantHash(seed, i, 7) - 0.3f) * size, u.x * 0.55f};
            const bool red = detail::plantHash(seed, i, 8) < 0.16f;
            const float k = 0.6f + 1.4f * c.y / 0.2f;
            const std::array<float, 3> col = red ? std::array<float, 3>{0.11f * k, 0.035f * k, 0.018f * k}
                                                 : std::array<float, 3>{0.030f * k, 0.085f * k, 0.022f * k};
            Vector3 p0 = c, p1 = c, p2 = c;
            p0.sub(u);
            p1.add(v);
            p2.add(u);
            m.triangle(p0, p1, p2, col, col, col);
            Vector3 p3 = c;
            p3.sub(v);
            m.triangle(p2, p3, p0, col, col, col);
        }
        return m.geometry();
    }

    // Arching fronds with their leaflets.
    inline std::shared_ptr<BufferGeometry> makeFern(int seed) {
        detail::PlantMesher m;
        for (int f = 0; f < 9; ++f) {
            const float a = 6.2831853f * (static_cast<float>(f) + 0.8f * detail::plantHash(seed, f, 1)) / 9.f;
            const float reach = 0.26f + 0.3f * detail::plantHash(seed, f, 2), rise = 0.2f + 0.24f * detail::plantHash(seed, f, 3);
            const Vector3 out{std::cos(a), 0.f, std::sin(a)}, across{-out.z, 0.f, out.x};
            // Up from the crown and over, the tip hanging.
            const auto along = [&](float t) {
                return Vector3{out.x * reach * t, rise * std::sin(2.6f * t), out.z * reach * t};
            };
            const float v = 0.75f + 0.5f * detail::plantHash(seed, f, 4);
            const std::array<float, 3> stem{0.04f * v, 0.06f * v, 0.012f * v}, leaf{0.040f * v, 0.115f * v, 0.020f * v},
                    pale{0.095f * v, 0.21f * v, 0.040f * v};
            m.ribbon({along(0.f), along(0.33f), along(0.66f), along(1.f)}, across, 0.008f, stem, stem);
            for (int l = 2; l < 16; ++l) {
                const float t = static_cast<float>(l) / 16.f, w = 0.085f * std::sin(3.14159f * (0.1f + 0.86f * t));
                for (const float side : {-1.f, 1.f}) {
                    Vector3 root0 = along(t - 0.022f), root1 = along(t + 0.026f), tip = along(t + 0.06f);
                    tip.addScaledVector(across, side * w * (0.8f + 0.4f * detail::plantHash(seed, f * 20 + l, 5)));
                    tip.y -= 0.35f * w;
                    m.triangle(root0, root1, tip, leaf, leaf, pale);
                }
            }
        }
        return m.geometry();
    }

    // Thin stems with small heads.
    inline std::shared_ptr<BufferGeometry> makeFlowers(int seed, const std::array<float, 3>& petal) {
        detail::PlantMesher m;
        const std::array<float, 3> stem{0.05f, 0.10f, 0.02f}, eye{0.55f, 0.36f, 0.03f};
        for (int s = 0; s < 7; ++s) {
            const float a = 6.2831853f * detail::plantHash(seed, s, 1), r = 0.16f * std::sqrt(detail::plantHash(seed, s, 2));
            const float h = 0.24f + 0.2f * detail::plantHash(seed, s, 3);
            const Vector3 foot{r * std::cos(a), 0.f, r * std::sin(a)};
            const Vector3 head{foot.x + 0.04f * (detail::plantHash(seed, s, 4) - 0.5f), h, foot.z + 0.04f * (detail::plantHash(seed, s, 5) - 0.5f)};
            m.ribbon({foot, head}, {1.f, 0.f, 0.f}, 0.006f, stem, stem);
            const float size = 0.026f + 0.016f * detail::plantHash(seed, s, 6), turn = 6.2831853f * detail::plantHash(seed, s, 7);
            for (int p = 0; p < 5; ++p) {
                const float b = turn + 1.2566f * static_cast<float>(p);
                const Vector3 left{head.x + size * std::cos(b - 0.55f), head.y + 0.45f * size, head.z + size * std::sin(b - 0.55f)};
                const Vector3 right{head.x + size * std::cos(b + 0.55f), head.y + 0.45f * size, head.z + size * std::sin(b + 0.55f)};
                m.triangle(head, left, right, eye, petal, petal);
            }
        }
        return m.geometry();
    }

    // For all of them.
    inline std::shared_ptr<MeshStandardMaterial> makeUndergrowthMaterial() {
        auto material = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.9f).metalness(0.f));
        material->vertexColors = true;
        material->side = Side::Double;
        material->envMapIntensity = 0.6f;
        return material;
    }

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_UNDERGROWTH_HPP
