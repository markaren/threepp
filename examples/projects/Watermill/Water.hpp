// The stream's water and the flume's.
//
// The stream is a River over the real bed: the ground with every boulder standing on it, walled by the bridge's piers,
// the wheel's pier and the mill. Water comes in at the top, the wheel's tail water comes in under the wheel, and it leaves
// past the pool below the falls. The flume's water and the buckets' wear its material, whose ripples and foam run with the
// velocity in "uv2", by the foam and the depth in "uv".

#ifndef THREEPP_EXAMPLE_WATERMILL_WATER_HPP
#define THREEPP_EXAMPLE_WATERMILL_WATER_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/River.hpp"

#include "Site.hpp"

#include <vector>

namespace mill {

    // ---- the water's material -----------------------------------------------------------------------------------------
    // tea-coloured, as a forest stream is: the bed browns and darkens with depth, blue goes first
    inline std::shared_ptr<threepp::MeshPhysicalMaterial> makeWaterMaterial() {
        auto m = threepp::River::streamMaterial(threepp::Color(0.66f, 0.46f, 0.25f), 0.45f);
        m->fog = false;// what is seen through it and in it has the valley's air already (Atmosphere.hpp)
        return m;
    }

    // ---- the stream ---------------------------------------------------------------------------------------------------
    namespace creek {
        constexpr float x0 = -16.f, z0 = -42.f, width = 25.5f, length = 98.f;// to z 56, past the falls and their pool
        constexpr float flow = 2.8f;// m3/s in at the top (early summer: good water, as the photos show it)
        constexpr int top = 0, wheel = 1;// its inflows: the creek itself, and what the wheel lets fall into its pit
    }// namespace creek

    // the walls in the water: the bridge's piers (battered: wider at the foot), the wheel's pier, the mill
    inline bool walled(float x, float z) {
        using namespace site;
        for (float px : bridgePiers)
            if (std::abs(x - px) < pierHalfX + 0.12f && std::abs(z - bridgeZ) < pierHalfZ + 0.12f) return true;
        return (x > pierX0 - 0.03f && x < pierX1 + 0.03f && z > pierZ0 - 0.03f && z < pierZ1 + 0.03f) || inMill(x, z, 0.02f);
    }

    inline std::shared_ptr<threepp::River> makeStream(threepp::Object3D& rocks, const std::shared_ptr<threepp::Material>& material) {
        threepp::River::Site s;
        s.x0 = creek::x0, s.z0 = creek::z0;
        s.width = creek::width, s.length = creek::length;
        s.cellSize = 0.125f;
        s.bed = [](float x, float z) { return site::groundHeight(x, z); };
        s.obstacles = {&rocks};
        s.level = [](float, float z) { return site::nominalWater(z) - 0.08f; };
        s.reach = [](float x, float z) {
            if (walled(x, z)) return false;
            float cx, hw;
            site::streamAt(z, cx, hw);
            // the channel and a margin for the water to rise into
            const float half = site::bankHalfWidth(z, hw, x < cx ? -1.f : 1.f);
            return (std::abs(x - cx) < half + 2.2f || site::inWheelPit(x, z)) && site::groundHeight(x, z) < site::nominalWater(z) + 0.7f;
        };
        const float x1 = s.x0 + s.width, z1 = s.z0 + s.length;
        s.inflows = {{s.x0, s.z0 + 0.25f, x1, s.z0 + 0.75f, creek::flow},
                     {site::wheelX - 0.45f, site::wheelZ + 0.6f, site::wheelX + 0.45f, site::wheelZ + 1.8f, 0.1f}};
        s.outflows = {{s.x0, z1 - 0.6f, x1, z1, site::nominalWater(z1 - 0.4f) - 0.05f}};
        auto river = threepp::River::create(s, material);
        river->settle(30.f);
        return river;
    }

    // ---- the flume's water ------------------------------------------------------------------------------------------
    // a steady sheet in the trough, running at `speed` toward the wheel, `depth` deep
    inline std::shared_ptr<threepp::Mesh> makeFlumeWater(const std::shared_ptr<threepp::Material>& material, float depth, float speed) {
        using namespace site;
        std::vector<float> pos, nor, vel, uv;
        std::vector<unsigned int> index;
        const int across = 4;
        const float hw = 0.5f * flumeInner - 0.012f;
        int rows = 0;
        for (float z = flumeStartZ; z <= flumeEndZ + 1e-3f; z += 0.25f, ++rows) {
            // over the last metre the water speeds up and thins toward the lip
            const float toLip = flumeEndZ - z;
            const float d = depth * (0.72f + 0.28f * smooth(0.f, 1.2f, toLip));
            for (int k = 0; k <= across; ++k) {
                const float x = flumeX - hw + 2.f * hw * static_cast<float>(k) / static_cast<float>(across);
                pos.insert(pos.end(), {x, flumeFloor(z) + d, z});
                nor.insert(nor.end(), {0.f, 1.f, 0.f});
                const float v = speed * depth / d;
                vel.insert(vel.end(), {0.f, v});
                uv.insert(uv.end(), {0.04f, d});
            }
        }
        const int w = across + 1;
        for (int r = 0; r + 1 < rows; ++r)
            for (int k = 0; k < across; ++k) {
                const unsigned a = r * w + k, b = a + 1, c = a + w, d = c + 1;
                index.insert(index.end(), {a, c, b, b, c, d});
            }
        auto g = threepp::BufferGeometry::create();
        g->setAttribute("position", threepp::FloatBufferAttribute::create(pos, 3));
        g->setAttribute("normal", threepp::FloatBufferAttribute::create(nor, 3));
        g->setAttribute("uv", threepp::FloatBufferAttribute::create(uv, 2));
        g->setAttribute("uv2", threepp::FloatBufferAttribute::create(vel, 2));
        g->setIndex(index);
        auto mesh = threepp::Mesh::create(g, material);
        mesh->receiveShadow = true;
        return mesh;
    }

}// namespace mill

#endif
