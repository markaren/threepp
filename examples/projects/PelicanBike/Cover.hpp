// What grows on the island: short grass over the turf, taller tufts along the verges and on the dunes, and thrift, the
// pink flower of every Norwegian shore, where the turf gives way to rock. Laid by the ground (Island.hpp), never at
// random, and swaying with the scene's wind.
//
// Grass is drawn a square metre at a time. The land is cut into cells; a cell near the eye shows its patches blade by
// blade, one further off a coarser patch of the same colour, and the two fade into each other.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_COVER_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_COVER_HPP

#include "Island.hpp"

namespace pb {

    struct Blade {
        Vector3 root;
        float yaw, lean, height, width;
        V3 foot, tip;
    };

    inline void addBlade(MeshBuild& mb, const Blade& b, int seg) {
        const Vector3 dir(std::cos(b.yaw), 0.f, std::sin(b.yaw)), side(-dir.z, 0.f, dir.x);
        const unsigned base = mb.vertexCount();
        for (int k = 0; k <= seg; ++k) {
            const float t = float(k) / float(seg);
            const Vector3 p = b.root + dir * (b.height * b.lean * t * t) + Vector3(0.f, b.height * (t - 0.35f * b.lean * t * t), 0.f);
            // both faces take the light the turf takes, leaning a little their own way
            const Vector3 n = (Vector3(0.f, 1.f, 0.f) - dir * (0.35f * (1.f - t)) + side * 0.12f).normalize();
            const V3 c = mill::mix(b.foot, b.tip, std::pow(t, 0.8f));
            const float w = 0.5f * b.width * (1.f - 0.95f * std::pow(t, 1.7f));
            if (k == seg) mb.vertex(p, n, 0.5f, t, c);
            else mb.vertex(p - side * w, n, 0.f, t, c), mb.vertex(p + side * w, n, 1.f, t, c);
        }
        for (int k = 0; k + 1 < seg; ++k) {
            const unsigned a = base + 2 * k;
            mb.index.insert(mb.index.end(), {a, a + 1, a + 2, a + 1, a + 3, a + 2});
        }
        const unsigned a = base + 2 * (seg - 1);
        mb.index.insert(mb.index.end(), {a, a + 1, a + 2});
    }

    inline std::shared_ptr<BufferGeometry> geometryOf(const MeshBuild& mb) {
        return mb.mesh(standard(Color(1, 1, 1), 0.8f), true)->geometry();
    }

    // a square metre of short grass; `detail` 1 near, 0 far: fewer and wider blades that cover as much
    inline std::shared_ptr<BufferGeometry> turfPatch(uint32_t seed, bool detail) {
        Rng rng(seed);
        MeshBuild mb;
        const int tufts = detail ? 46 : 20;
        for (int t = 0; t < tufts; ++t) {
            const float x = rng.range(-0.56f, 0.56f), z = rng.range(-0.56f, 0.56f), dry = rng(), tall = rng.range(0.6f, 1.25f);
            const int blades = detail ? 12 : 5;
            for (int b = 0; b < blades; ++b) {
                const float yaw = rng.range(0.f, TAU), r = 0.055f * std::sqrt(rng());
                const float straw = smooth(0.55f, 0.95f, 0.6f * dry + 0.5f * rng());
                const V3 tip = mill::mix(srgb(158, 166, 78), srgb(222, 200, 132), straw) * rng.range(0.85f, 1.15f), foot = mill::mix(srgb(88, 96, 42), srgb(140, 122, 70), straw);
                addBlade(mb, {Vector3(x + r * std::cos(yaw), -0.035f, z + r * std::sin(yaw)), yaw + 0.6f * rng.normal(), rng.range(0.25f, 1.f), tall * rng.range(0.13f, 0.34f), detail ? rng.range(0.004f, 0.0075f) : rng.range(0.014f, 0.024f), foot, tip}, detail ? 4 : 2);
            }
        }
        return geometryOf(mb);
    }

    // lyme grass and marram: a stand of long blades arching over
    inline std::shared_ptr<BufferGeometry> tallTuft(uint32_t seed) {
        Rng rng(seed);
        MeshBuild mb;
        for (int b = 0; b < 85; ++b) {
            const float yaw = rng.range(0.f, TAU), r = 0.11f * std::sqrt(rng()), straw = smooth(0.35f, 0.9f, rng());
            const V3 tip = mill::mix(srgb(146, 152, 84), srgb(214, 192, 128), straw), foot = mill::mix(srgb(82, 90, 44), srgb(142, 122, 72), straw);
            addBlade(mb, {Vector3(r * std::cos(yaw), -0.05f, r * std::sin(yaw)), yaw + 0.5f * rng.normal(), rng.range(0.15f, 1.05f), rng.range(0.28f, 0.68f), rng.range(0.0045f, 0.009f), foot, tip}, 6);
        }
        return geometryOf(mb);
    }

    // a cushion of thrift: thin stalks out of a low mat of leaves, a pink head on each
    inline std::shared_ptr<BufferGeometry> thrift(uint32_t seed) {
        Rng rng(seed);
        MeshBuild mb;
        for (int b = 0; b < 90; ++b) {
            const float yaw = rng.range(0.f, TAU), r = 0.10f * std::sqrt(rng());
            addBlade(mb, {Vector3(r * std::cos(yaw), -0.02f, r * std::sin(yaw)), yaw, rng.range(0.4f, 1.1f), rng.range(0.05f, 0.09f), 0.0045f, srgb(50, 66, 34), srgb(104, 124, 62)}, 2);
        }
        for (int s = 0; s < 17; ++s) {
            const float yaw = rng.range(0.f, TAU), r = 0.10f * std::sqrt(rng()), lean = rng.range(0.f, 0.35f), h = rng.range(0.11f, 0.20f);
            const Vector3 root(r * std::cos(yaw), 0.f, r * std::sin(yaw));
            addBlade(mb, {root, yaw, lean, h, 0.0035f, srgb(92, 104, 58), srgb(138, 116, 88)}, 3);
            const Vector3 top = root + Vector3(std::cos(yaw) * h * lean, h * (1.f - 0.35f * lean), std::sin(yaw) * h * lean);
            const V3 pink = mill::mix(srgb(214, 112, 156), srgb(238, 164, 190), rng());
            const float R = rng.range(0.010f, 0.015f);
            const unsigned base = mb.vertexCount();
            for (int i = 0; i <= 5; ++i)
                for (int k = 0; k <= 9; ++k) {
                    const float a = PI * float(i) / 5, c = TAU * float(k % 9) / 9;
                    const Vector3 d(std::sin(a) * std::cos(c), std::cos(a), std::sin(a) * std::sin(c));
                    mb.vertex(top + Vector3(d.x, 0.78f * d.y, d.z) * (R * ((i + k) % 2 ? 1.f : 0.80f)), d, 0.f, 1.f, pink * (0.75f + 0.35f * std::max(d.y, 0.f)));
                }
            for (int i = 0; i < 5; ++i)
                for (int k = 0; k < 9; ++k) {
                    const unsigned a = base + i * 10 + k, b2 = a + 1, c = a + 10, d = c + 1;
                    mb.index.insert(mb.index.end(), {a, b2, c, b2, d, c});
                }
        }
        return geometryOf(mb);
    }

    struct Cover {
        static constexpr float cell = 22.f, nearEnd = 34.f, farEnd = 150.f, band = 9.f;
        struct Cell {
            Vector3 middle;
            std::vector<std::shared_ptr<InstancedMesh>> close, far;
        };
        std::vector<Cell> cells;
        std::shared_ptr<Group> root = Group::create();
        std::size_t patches = 0, plants = 0;

        explicit Cover(const Island& land) {
            auto mat = MeshStandardMaterial::create();
            mat->vertexColors = true;
            mat->side = Side::Double;
            mat->roughness = 0.75f;
            mat->metalness = 0.f;
            mat->translucency = 0.45f;// light through the blades
            mat->translucencyColor = lin(196, 206, 96);
            std::vector<std::shared_ptr<BufferGeometry>> turf, coarse, tall, pink;
            for (uint32_t k = 0; k < 4; ++k) turf.push_back(turfPatch(300 + k, true)), coarse.push_back(turfPatch(300 + k, false));
            for (uint32_t k = 0; k < 4; ++k) tall.push_back(tallTuft(320 + k));
            for (uint32_t k = 0; k < 3; ++k) pink.push_back(thrift(340 + k));

            const int cx = int(Island::W / cell), cz = int(Island::D / cell);
            struct Laid {
                std::vector<Matrix4> turf[4], tall[4], pink[3];
                std::vector<float> tint[4];
            };
            std::vector<Laid> laid(std::size_t(cx) * cz);
            mill::forRows(cx * cz, [&](int c) {
                Rng rng(900 + c);
                Laid& L = laid[c];
                const float x0 = float(c % cx) * cell - Island::W / 2, z0 = float(c / cx) * cell - Island::D / 2;
                const auto put = [&](std::vector<Matrix4>& to, float x, float y, float z, float sx, float sy, float upright) {
                    Vector3 up = land.normal(x, z, 0.35f);
                    up = lerp3(up, Vector3(0, 1, 0), upright).normalize();
                    Quaternion q, t;
                    q.setFromAxisAngle(Vector3(0, 1, 0), rng.range(0.f, TAU));
                    t.setFromUnitVectors(Vector3(0, 1, 0), up);
                    Matrix4 m;
                    m.compose(Vector3(x, y, z), t.multiply(q), Vector3(sx, sy, sx));
                    to.push_back(m);
                };
                const auto rocky = [&](float x, float z, const Island::Ground& g) { return g.rock + 0.35f * fbm2(x / 1.9f, z / 1.9f, 5, 32); };// as it is painted
                for (int i = 0; i < int(cell / 0.9f); ++i)
                    for (int j = 0; j < int(cell / 0.9f); ++j) {
                        const float x = x0 + (float(i) + rng()) * 0.9f, z = z0 + (float(j) + rng()) * 0.9f;
                        const auto g = land.ground(x, z);
                        const float off = std::abs(g.away) - Road::half;
                        if (g.y < 1.7f || off < 0.52f || rocky(x, z, g) > 0.30f || g.sand > 0.35f) continue;
                        const float damp = fbm2(x / 11.f, z / 11.f, 4, 31), s = rng.range(0.85f, 1.15f);
                        const int k = int(rng.next() % 4u);
                        // cropped short beside the road, long in the hollows
                        const float h = mill::lerpf(0.45f, 0.85f + 0.55f * smooth(-0.3f, 0.4f, -damp), smooth(0.5f, 2.2f, off)) * rng.range(0.8f, 1.2f);
                        put(L.turf[k], x, g.y, z, s, h, 0.25f);
                        const float dry = smooth(-0.4f, 0.4f, damp);
                        L.tint[k].insert(L.tint[k].end(), {0.86f + 0.22f * dry, 0.92f + 0.08f * dry, 0.90f - 0.05f * dry});
                    }
                for (int i = 0; i < 900; ++i) {
                    const float x = x0 + rng() * cell, z = z0 + rng() * cell;
                    const auto g = land.ground(x, z);
                    const float off = std::abs(g.away) - Road::half, patch = fbm2(x / 5.f, z / 5.f, 3, 35);
                    if (g.y < 1.15f || off < 0.75f) continue;
                    const float rock = rocky(x, z, g);
                    // on the dunes, in drifts, and along the ditch
                    const float dunes = smooth(0.05f, 0.5f, g.sand) * smooth(1.1f, 1.7f, g.y) * smooth(-0.15f, 0.3f, patch) * 0.8f;
                    const float ditch = smooth(1.7f, 0.9f, off) * smooth(0.05f, 0.35f, patch) * 0.55f * (1.f - smooth(0.2f, 0.3f, rock));
                    if (rng() < std::max(dunes, ditch)) put(L.tall[rng.next() % 4u], x, g.y, z, rng.range(0.8f, 1.25f), rng.range(0.7f, 1.2f), 0.7f);
                    // where turf thins to rock, facing the sea
                    const float brim = smooth(0.16f, 0.26f, rock) * smooth(0.50f, 0.36f, rock) * smooth(1.8f, 2.4f, g.y) * smooth(-0.1f, 0.25f, fbm2(x / 7.f, z / 7.f, 3, 36));
                    if (g.sand < 0.1f && rng() < 0.55f * brim) put(L.pink[rng.next() % 3u], x, g.y, z, rng.range(0.8f, 1.5f), rng.range(0.8f, 1.2f), 0.5f);
                }
            });
            const auto add = [&](std::vector<std::shared_ptr<InstancedMesh>>& to, const std::shared_ptr<BufferGeometry>& geo, const std::vector<Matrix4>& ms, const std::vector<float>* tint, float lean, bool shadow) {
                if (ms.empty()) return;
                auto inst = InstancedMesh::create(geo, mat, ms.size());
                for (std::size_t i = 0; i < ms.size(); ++i) inst->setMatrixAt(i, ms[i]);
                if (tint) inst->setColors(0, ms.size(), tint->data());
                inst->castShadow = shadow;
                inst->receiveShadow = true;
                InstanceSway sway;
                sway.lean = lean;
                sway.flutter = 0.10f;
                sway.flutterHz = 1.7f;
                inst->sway = sway;
                root->add(inst);
                to.push_back(inst);
            };
            for (int c = 0; c < cx * cz; ++c) {
                const Laid& L = laid[c];
                Cell k;
                k.middle = Vector3((float(c % cx) + 0.5f) * cell - Island::W / 2, 0.f, (float(c / cx) + 0.5f) * cell - Island::D / 2);
                k.middle.y = land.height(k.middle.x, k.middle.z);
                for (int i = 0; i < 4; ++i) {
                    add(k.close, turf[i], L.turf[i], &L.tint[i], 0.22f, true);
                    add(k.far, coarse[i], L.turf[i], &L.tint[i], 0.22f, false);
                    add(k.close, tall[i], L.tall[i], nullptr, 0.34f, true);
                    patches += L.turf[i].size(), plants += L.tall[i].size();
                }
                for (int i = 0; i < 3; ++i) add(k.close, pink[i], L.pink[i], nullptr, 0.16f, true), plants += L.pink[i].size();
                if (!k.close.empty()) cells.push_back(std::move(k));
            }
        }

        // what each cell shows from here
        void update(const Vector3& eye) const {
            for (const auto& c : cells) {
                const float d = std::hypot(c.middle.x - eye.x, c.middle.z - eye.z, c.middle.y - eye.y);
                const float in = std::round(16.f * (1.f - smooth(nearEnd - band, nearEnd + band, d))) / 16.f;
                const float out = std::round(16.f * smooth(farEnd + band, farEnd - band, d)) / 16.f;
                for (const auto& m : c.close) {
                    m->visible = in > 0.f;
                    m->setFade(in);
                }
                for (const auto& m : c.far) {
                    m->visible = in < 1.f && out > 0.f;
                    if (in > 0.f) m->setFade(1.f - in, true);
                    else m->setFade(out);
                }
            }
        }
    };

}// namespace pb

#endif
