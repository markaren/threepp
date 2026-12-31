// Sixteen plates with the same normal map on UVs that run every way round, for
// the GL and Vulkan tests of which way a renderer reads a normal map there
// (GLMirroredNormalMap_test, VulkanMirroredNormalMap_test).
//
// A normal map is a picture: its red channel leans the surface to the
// picture's right (the way u grows) and its green one up the picture. Up the
// picture is the way v grows where the rows were stored bottom-up
// (Texture::flipY, TextureLoader's default) and the other way where they were
// stored top-down, as every glTF image is. On a plate whose picture stands
// mirrored that is not the third axis of a right-handed frame: a renderer that
// takes it for one leans half of a symmetric model the wrong way.
//
// The plates lie in the XY plane, face +Z and carry one uniform map, so each
// of them has one normal, and four lights tell which. Two ways u can run, two
// for v, two row orders, and the plate itself as it is or scaled by -1 along x.

#ifndef THREEPP_TESTS_RENDERERS_MIRRORED_RELIEF_PLATES_HPP
#define THREEPP_TESTS_RENDERERS_MIRRORED_RELIEF_PLATES_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace reliefplates {

    using namespace threepp;

    // The normal the map holds: to the picture's right, up it, out of it.
    constexpr float kRight = 0.36f, kUp = 0.48f, kOut = 0.8f;

    constexpr int kSide = 4;// plates along each side of the grid, which is 2 x 2 m about the origin

    struct Plate {
        bool uTurned;  // u grows to the left on the plate
        bool vTurned;  // v grows downward on it
        bool topDown;  // the rows of its map are stored top row first
        bool scaled;   // the plate is scaled by -1 along x

        explicit Plate(int index)
            : uTurned(index & 1), vTurned(index & 2), topDown(index & 4), scaled(index & 8) {}

        // Which way the picture's right and its top lie in the world.
        [[nodiscard]] float right() const { return uTurned != scaled ? -1.f : 1.f; }
        [[nodiscard]] float up() const { return vTurned != topDown ? -1.f : 1.f; }
        [[nodiscard]] bool mirrored() const { return right() * up() < 0.f; }

        [[nodiscard]] Vector3 normal() const { return {right() * kRight, up() * kUp, kOut}; }

        [[nodiscard]] std::string name() const {
            return std::string("u ") + (uTurned ? "left " : "right") + ", v " + (vTurned ? "down" : "up  ") + ", rows " +
                   (topDown ? "top-down " : "bottom-up") + (scaled ? ", scaled -1" : "           ") + (mirrored() ? " (mirrored)" : "");
        }
    };

    inline std::shared_ptr<Texture> map(bool topDown) {
        const auto byte = [](float n) { return static_cast<unsigned char>(n * 127.5f + 127.5f + 0.5f); };
        std::vector<unsigned char> texels;
        for (int i = 0; i < 16; ++i) texels.insert(texels.end(), {byte(kRight), byte(kUp), byte(kOut), 255});
        auto texture = Texture::create(Image(std::move(texels), 4, 4));
        texture->colorSpace = ColorSpace::Linear;
        texture->flipY = !topDown;
        texture->needsUpdate();
        return texture;
    }

    inline Vector3 middleOf(int index) {
        const float step = 2.f / kSide;
        return {-1.f + step * (static_cast<float>(index % kSide) + 0.5f), 1.f - step * (static_cast<float>(index / kSide) + 0.5f), 0.f};
    }

    inline void addTo(Scene& scene, Side side = Side::Front) {
        const std::shared_ptr<Texture> maps[2]{map(false), map(true)};
        for (int i = 0; i < kSide * kSide; ++i) {
            const Plate plate(i);
            const float h = 1.f / kSide, l = plate.uTurned ? 1.f : 0.f, b = plate.vTurned ? 1.f : 0.f, r = 1.f - l, t = 1.f - b;
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create({-h, -h, 0, h, -h, 0, h, h, 0, -h, h, 0}, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create({l, b, r, b, r, t, l, t}, 2));
            geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 0, 2, 3});
            auto material = MeshStandardMaterial::create();
            material->color = Color(1, 1, 1);
            material->roughness = 1.f;
            material->metalness = 0.f;
            material->side = side;
            material->normalMap = maps[plate.topDown];
            auto mesh = Mesh::create(geometry, material);
            mesh->position.copy(middleOf(i));
            if (plate.scaled) mesh->scale.x = -1.f;
            scene.add(mesh);
        }
    }

    // From the right, the left, above and below, as steep as the map leans.
    inline Vector3 towardsLight(int which) {
        return {which == 0 ? 0.6f : which == 1 ? -0.6f : 0.f, which == 2 ? 0.6f : which == 3 ? -0.6f : 0.f, 0.8f};
    }

    // How bright each plate is under each of the four lights.
    struct Seen {
        double lit[kSide * kSide][4]{};

        // The way the plate's normal leans, by the light that finds it brighter: the difference over the sum of two
        // opposite lights is 0.6 n.x / (0.8 n.z), whatever the lamp's strength.
        [[nodiscard]] double leansRight(int plate) const { return ratio(lit[plate][0], lit[plate][1]); }
        [[nodiscard]] double leansUp(int plate) const { return ratio(lit[plate][2], lit[plate][3]); }

    private:
        static double ratio(double a, double b) { return a + b > 0. ? (a - b) / (a + b) : 0.; }
    };

    constexpr double kLeanRight = 0.6 * kRight / (0.8 * kOut), kLeanUp = 0.6 * kUp / (0.8 * kOut);

    // The mean of `value(x, y)` over the middle of a plate, in a square picture of the grid `size` pixels wide.
    template<class Value>
    double middle(int plate, int size, Value value) {
        const int cell = size / kSide, x0 = plate % kSide * cell, y0 = plate / kSide * cell;
        double sum = 0.;
        int n = 0;
        for (int y = y0 + cell / 4; y < y0 + 3 * cell / 4; ++y)
            for (int x = x0 + cell / 4; x < x0 + 3 * cell / 4; ++x) sum += value(x, y), ++n;
        return sum / n;
    }

}// namespace reliefplates

#endif//THREEPP_TESTS_RENDERERS_MIRRORED_RELIEF_PLATES_HPP
