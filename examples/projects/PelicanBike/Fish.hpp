// The day's catch: mackerel on crushed ice in the basket, one SoftMesh for all of them. Each is lofted and painted here (the dark wavy
// bars on a blue-green back, the mirror of the flanks, a pearl belly), its fins part of the same skin, and the solver
// fills it with flesh: they slump over one another, lean on the wicker, shake with the road, and now and then one of
// them remembers the sea.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_FISH_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_FISH_HPP

#include "Feathers.hpp"

#include "threepp/objects/SoftMesh.hpp"

namespace pb {

    // u from the snout to the tail's root over the first 0.86, the fins' rays in what is left; v round the body from the
    // belly up one flank, over the back (0.5) and down the other
    inline TexSet mackerelTexture(uint32_t seed) {
        const int W = 1024, H = 512;
        Maps m(W, H, 0.40f, 0.20f);
        mill::forRows(H, [&](int y) {
            const float v = (float(y) + 0.5f) / float(H);
            for (int x = 0; x < W; ++x) {
                const float u = (float(x) + 0.5f) / float(W);
                const std::size_t i = m.at(x, y);
                const float n = fbm2(u * 9.f, v * 5.f, 4, seed), fine = fbm2(u * 90.f, v * 50.f, 3, seed + 1);
                if (u > 0.86f) {// fins: rays between a thin dusky skin
                    const float ray = 0.5f + 0.5f * std::cos(v * 6.2831853f * 26.f);
                    m.albedo[i] = mill::mix(srgb(74, 84, 84), srgb(132, 138, 128), ray * (0.7f + 0.3f * n));
                    m.height[i] = 0.0003f * ray;
                    m.rough[i] = 0.42f;
                    m.metal[i] = 0.f;
                    continue;
                }
                const float t = u / 0.86f, up = 1.f - std::abs(v - 0.5f) * 2.f;// 0 the belly .. 1 the back
                const float back = smooth(0.52f, 0.62f, up + 0.02f * n), belly = smooth(0.30f, 0.14f, up);
                V3 c = mill::mix(srgb(206, 214, 214), srgb(30, 92, 104), back);
                // the flanks turn from pink to brass as they curve
                c = mill::mix(c, mill::mix(srgb(222, 190, 178), srgb(206, 206, 160), smooth(0.36f, 0.50f, up)), 0.40f * (1.f - back) * (1.f - belly));
                c = mill::mix(c, srgb(240, 240, 234), belly);
                // the bars: over the back, wavering, never two alike
                const float phase = t * 27.f + 0.55f * std::sin(up * 13.f + 9.f * t) + 0.8f * fbm2(t * 7.f, v * 6.f, 3, seed + 2);
                const float bar = smooth(-0.05f, 0.35f, std::sin(phase * 6.2831853f)) * smooth(0.56f, 0.66f, up + 0.035f * std::sin(phase * 2.4f)) * smooth(0.16f, 0.22f, t);
                c = mill::mix(c, srgb(10, 24, 30), 0.92f * bar);
                // the head: plain dark top, the gill cover's edge
                c = mill::mix(c, srgb(24, 50, 56), smooth(0.21f, 0.15f, t) * smooth(0.50f, 0.64f, up));
                const float gill = std::exp(-std::pow((t - 0.205f - 0.03f * std::pow(up - 0.4f, 2.f) * 4.f) / 0.005f, 2.f)) * smooth(0.72f, 0.6f, up);
                c = c * (1.f - 0.6f * gill);
                const float mouth = std::exp(-std::pow((up - 0.42f - 0.9f * t) / 0.016f, 2.f)) * smooth(0.075f, 0.05f, t);
                c = c * (1.f - 0.7f * mouth);
                const float line = std::exp(-std::pow((up - 0.56f + 0.03f * t) / 0.007f, 2.f)) * smooth(0.2f, 0.25f, t);
                c = c * (1.f - 0.25f * line) * (0.95f + 0.1f * fine);
                m.albedo[i] = c;
                m.metal[i] = 0.55f * (1.f - belly) * (1.f - bar) * (1.f - 0.6f * back);
                m.rough[i] = 0.30f + 0.10f * fine + 0.1f * belly;
                m.height[i] = 0.00012f * fine - 0.0008f * gill - 0.0006f * mouth;
            }
        });
        return m.finish(1.f, true, false);
    }

    // one fish, its middle at `at`, its length along x and its back up
    inline void addMackerel(MeshBuild& out, std::vector<float>& part, int number, const Vector3& at, float length) {
        const float k = length / 0.36f;
        const auto close = [&] { part.resize(out.vertexCount(), float(number)); };
        Loft L;
        const auto P = [&](float x, float y) { return Vector3((x - 0.17f) * k, y * k, 0.f) + at; };
        L.spine.build({P(0.f, 0.f), P(0.08f, 0.003f), P(0.17f, 0.f), P(0.25f, -0.001f), P(0.31f, 0.f)}, 200);
        L.stations = {{0.00f, 0.0022f * k, 0.0025f * k, 0.0025f * k, 2.1f, 0.f}, {0.05f, 0.0125f * k, 0.0155f * k, 0.0145f * k, 2.1f, 0.f}, {0.17f, 0.0215f * k, 0.0275f * k, 0.0265f * k, 2.1f, 0.f}, {0.38f, 0.0265f * k, 0.0340f * k, 0.0335f * k, 2.1f, 0.f}, {0.64f, 0.0190f * k, 0.0255f * k, 0.0245f * k, 2.1f, 0.f}, {0.88f, 0.0065f * k, 0.0085f * k, 0.0085f * k, 2.1f, 0.f}, {1.00f, 0.0040f * k, 0.0060f * k, 0.0060f * k, 2.f, 0.f}};
        const int rings = 64, around = 36;
        const unsigned base = out.vertexCount();
        for (int i = 0; i <= rings; ++i)
            for (int j = 0; j <= around; ++j) {
                const float t = float(i) / rings, a = -0.5f * PI + TAU * float(j) / around;
                Vector3 n;
                const Vector3 p = L.surface(t, a, &n);
                out.vertex(p, n, 0.86f * t, float(j) / around, V3(1, 1, 1));
            }
        const unsigned row = around + 1;
        for (int i = 0; i < rings; ++i)
            for (int j = 0; j < around; ++j) {
                const unsigned a = base + i * row + j, b = a + 1, c = a + row, d = c + 1;
                out.index.insert(out.index.end(), {a, c, b, b, c, d});
            }
        // a fin: a sheet from its root line to its free edge, both sides
        const auto fin = [&](const std::function<Vector3(float, float)>& f, int nu, int nv) {
            for (int side = 0; side < 2; ++side) {
                const unsigned b0 = out.vertexCount();
                for (int i = 0; i <= nu; ++i)
                    for (int j = 0; j <= nv; ++j) {
                        const float u = float(i) / nu, v = float(j) / nv;
                        const Vector3 p = f(u, v), du = f(std::min(u + 0.01f, 1.f), v) - f(std::max(u - 0.01f, 0.f), v), dv = f(u, std::min(v + 0.01f, 1.f)) - f(u, std::max(v - 0.01f, 0.f));
                        Vector3 n = Vector3(du).cross(dv);
                        n = n.lengthSq() > 1e-16f ? n.normalize() : Vector3(0, 0, 1);
                        if (side) n.multiplyScalar(-1.f);
                        out.vertex(p + at + n * 0.0003f, n, 0.875f + 0.11f * u, v, V3(1, 1, 1));
                    }
                for (int i = 0; i < nu; ++i)
                    for (int j = 0; j < nv; ++j) {
                        const unsigned a = b0 + i * (nv + 1) + j, b = a + 1, c = a + nv + 1, d = c + 1;
                        if (side) out.index.insert(out.index.end(), {a, b, c, b, d, c});
                        else out.index.insert(out.index.end(), {a, c, b, b, c, d});
                    }
            }
        };
        // the forked tail: rays that start together, the outer ones long and swept
        fin([&](float u, float v) {
            const float q = 2.f * v - 1.f, r = mill::lerpf(0.017f, 0.066f, std::pow(std::abs(q), 1.35f)), a = q * 0.78f;
            return Vector3(0.137f + u * r * std::cos(a * (1.f - 0.25f * u)), 0.005f * q * (1.f - u) + u * r * std::sin(a) * 0.98f, 0.f) * k;
        }, 8, 16);
        const auto on = [&](float x, bool top) {// the back's line, or the belly's
            const Station s = stationAt(L.stations, x / 0.31f);
            return top ? s.up / k : -s.down / k;
        };
        const auto standing = [&](float x0, float x1, float height, bool top) {
            fin([&, x0, x1, height, top](float u, float v) {
                const float x = mill::lerpf(x0, x1, v), h = height * std::pow(1.f - v, 0.7f) * smooth(0.f, 0.12f, v + 0.02f);
                return Vector3(x - 0.17f + 0.55f * u * height, on(x, top) + (top ? 1.f : -1.f) * (u * h - 0.002f), 0.f) * k;
            }, 4, 12);
        };
        standing(0.105f, 0.150f, 0.024f, true);
        standing(0.190f, 0.225f, 0.015f, true);
        standing(0.195f, 0.230f, 0.015f, false);
        for (int i = 0; i < 5; ++i) {// finlets
            standing(0.238f + 0.012f * float(i), 0.245f + 0.012f * float(i), 0.006f, true);
            standing(0.240f + 0.012f * float(i), 0.247f + 0.012f * float(i), 0.006f, false);
        }
        for (float s : {1.f, -1.f})
            fin([&, s](float u, float v) { return Vector3(0.068f - 0.17f + 0.034f * u + 0.004f * v, -0.001f + 0.013f * (v - 0.5f) * (1.f - 0.5f * u), s * (0.0215f + 0.010f * u)) * k; }, 4, 6);
        // the eye: a domed disc, painted by its own ring
        for (float s : {1.f, -1.f}) {
            const unsigned b0 = out.vertexCount();
            const Vector3 c = Vector3(0.0235f - 0.17f, 0.0060f, s * 0.0125f) * k + at, n0 = Vector3(-0.25f, 0.18f, s).normalize();
            const Vector3 e1 = Vector3(1, 0, 0) - n0 * n0.x, e2 = Vector3(n0).cross(e1);
            for (int i = 0; i <= 7; ++i)
                for (int j = 0; j <= 20; ++j) {
                    const float r = float(i) / 7.f, a = TAU * float(j) / 20.f;
                    const Vector3 d = e1 * std::cos(a) + e2 * std::sin(a), n = (n0 + d * (0.9f * r)).normalize();
                    const V3 col = r < 0.45f ? V3(0.01f, 0.01f, 0.012f) : (r < 0.9f ? srgb(214, 204, 156) : srgb(30, 36, 36));
                    out.vertex(c + d * (0.0058f * k * r) + n0 * (0.0030f * k * (1.f - r * r)), n, 0.60f, 0.0f, col);
                }
            for (int i = 0; i < 7; ++i)
                for (int j = 0; j < 20; ++j) {
                    const unsigned a = b0 + i * 21 + j, b = a + 1, e = a + 21, d = e + 1;
                    if (s > 0) out.index.insert(out.index.end(), {a, e, b, b, e, d});
                    else out.index.insert(out.index.end(), {a, b, e, b, d, e});
                }
        }
        close();
    }

    struct Catch {
        std::shared_ptr<SoftMesh> fish;
        int in = 0;
        static constexpr int count = 9;
        static constexpr float iceTop = 0.142f;
        std::array<Matrix4, count> lie;
        std::array<Vector3, count> middle;
        bool laid = false;
        float flop = 3.f, calm = 0.f;

        // `fine`: the cage that holds the shape best; the coarse one is for a processor to solve
        explicit Catch(bool fine) {
            MeshBuild mb;
            std::vector<float> part;
            Rng rng(8);
            std::array<float, count> size{};
            for (int i = 0; i < count; ++i) {
                size[i] = i < 7 ? rng.range(0.255f, 0.280f) : rng.range(0.290f, 0.305f);
                // side by side along their own length, so that the muscle's wave finds each at another moment
                middle[i].set(0.55f * float(i), 0.f, 0.f);
                addMackerel(mb, part, i, middle[i], size[i]);
            }
            const auto tex = mackerelTexture(77);
            auto mat = MeshPhysicalMaterial::create();
            mat->map = tex.albedo;
            mat->normalMap = tex.normal;
            mat->roughnessMap = mat->metalnessMap = tex.orm;
            mat->roughness = mat->metalness = 1.f;
            mat->clearcoat = 0.8f;// wet
            mat->clearcoatRoughness = 0.10f;
            mat->vertexColors = true;
            auto g = mb.mesh(mat)->geometry();
            g->setAttribute("part", FloatBufferAttribute::create(part, 1));
            SoftMesh::Params p;
            p.cells = fine ? 20 : 13;
            p.youngsModulus = 9.0e4f;
            p.damping = 3.f;
            p.viscosity = 0.004f;
            p.iterations = 6;
            p.partContact = true;
            fish = SoftMesh::create(g, mat, p);
            fish->castShadow = fish->receiveShadow = true;
            layIce(rng);
            fish->frustumCulled = false;

            // the basket, in its own frame: a floor and four walls that lean outward, and go on leaning above the rim,
            // where they keep the top of the heap from sliding off
            in = fish->addFrame();
            const auto wall = [&](const Vector3& at, const Vector3& normal) {
                SoftMesh::Collider c;
                c.shape = SoftMesh::Collider::Shape::Plane;
                c.a = at;
                c.b = Vector3(normal).normalize();
                c.friction = 0.45f;
                c.frame = in;
                fish->colliders.push_back(c);
            };
            wall({0.f, iceTop, 0.f}, {0.f, 1.f, 0.f});
            for (float s : {1.f, -1.f}) {
                wall({s * 0.099f, 0.095f, 0.f}, {-s, (0.118f - 0.095f) / 0.19f, 0.f});
                wall({0.f, 0.095f, s * 0.136f}, {0.f, (0.158f - 0.128f) / 0.19f, -s});
                for (float r : {1.f, -1.f}) wall({s * 0.079f, 0.095f, r * 0.114f}, {-s, 0.18f, -0.8f * r});// the round corners
            }

            // four side by side, three over them, and the two biggest on top; heads and tails about
            for (int i = 0; i < count; ++i) {
                const int layer = i < 4 ? 0 : i < 7 ? 1 : 2, k = i - (i < 4 ? 0 : i < 7 ? 4 : 7);
                const float way = (i + layer) % 2 ? 1.f : -1.f;
                const Vector3 at(layer == 0 ? -0.069f + 0.046f * float(k) : layer == 1 ? -0.050f + 0.050f * float(k) : k ? -0.036f : 0.034f, iceTop + 0.030f + 0.056f * float(layer), 0.010f * rng.normal());
                const Vector3 along = layer < 2 ? Vector3(0.10f * rng.normal(), 0.f, way).normalize() : Vector3(k ? 0.24f : -0.20f, k ? 0.12f : -0.08f, way).normalize();
                // lying on the flank, more or less
                const float roll = 0.5f * PI * (rng() < 0.5f ? 1.f : -1.f) + 0.35f * rng.normal();
                Vector3 up = Vector3(0.f, 1.f, 0.f), side = Vector3(along).cross(up).normalize();
                up = Vector3(side).cross(along);
                const Vector3 back = up * std::cos(roll) + side * std::sin(roll);
                Matrix4 m;
                m.makeBasis(along, back, Vector3(along).cross(back));
                m.setPosition(at);
                lie[i] = m.multiply(Matrix4().makeTranslation(-middle[i].x, -middle[i].y, -middle[i].z));
            }
        }

        std::shared_ptr<InstancedMesh> ice;// for the basket

        void layIce(Rng& rng) {
            // splinters of a block: a ball with flats knocked on it
            MeshBuild mb;
            const auto ball = IcosahedronGeometry::create(1.f, 2);
            const auto* p = ball->getAttribute<float>("position");
            std::array<Vector3, 11> flat;
            for (auto& f : flat) f = Vector3(rng.normal(), rng.normal(), rng.normal()).normalize() * rng.range(1.15f, 1.75f);
            const auto cut = [&](Vector3 v) {
                float r = 1.f;
                for (const auto& f : flat) r = std::min(r, 0.62f * f.length() / std::max(v.dot(Vector3(f).normalize()), 1e-3f));
                return v * r;
            };
            for (int i = 0; i + 2 < p->count(); i += 3) {
                const Vector3 a = cut({p->getX(i), p->getY(i), p->getZ(i)}), b = cut({p->getX(i + 1), p->getY(i + 1), p->getZ(i + 1)}), c = cut({p->getX(i + 2), p->getY(i + 2), p->getZ(i + 2)});
                const Vector3 n = Vector3(b - a).cross(c - a).normalize();
                const unsigned base = mb.vertexCount();
                for (const auto& v : {a, b, c}) mb.vertex(v, n, 0.f, 0.f, V3(1, 1, 1));
                mb.index.insert(mb.index.end(), {base, base + 1, base + 2});
            }
            auto mat = physical(lin(226, 238, 244), 0.16f);
            mat->clearcoat = 1.f;
            mat->clearcoatRoughness = 0.05f;
            mat->translucency = 0.6f;
            mat->translucencyColor = lin(206, 232, 244);
            const int n = 620;
            ice = InstancedMesh::create(mb.mesh(mat)->geometry(), mat, n);
            for (int i = 0; i < n; ++i) {
                const float y = iceTop - 0.004f - 0.034f * rng(), f = y / 0.19f, size = rng.range(0.006f, 0.0135f);
                float u, v;
                do u = rng.range(-1.f, 1.f), v = rng.range(-1.f, 1.f);
                while (u * u + v * v > 1.f && std::pow(std::abs(u), 3.2f) + std::pow(std::abs(v), 3.2f) > 1.f);// the corners are round
                const Vector3 at(u * (mill::lerpf(0.088f, 0.110f, f) - size), y, v * (mill::lerpf(0.121f, 0.149f, f) - size));
                Matrix4 m;
                m.compose(at, Quaternion().setFromEuler(Euler(rng.range(0.f, TAU), rng.range(0.f, TAU), rng.range(0.f, TAU))), Vector3(size, size * rng.range(0.6f, 1.f), size));
                ice->setMatrixAt(i, m);
            }
            ice->castShadow = ice->receiveShadow = true;
            ice->frustumCulled = false;
        }

        void step(const Object3D& basket, const Vector3& velocity, float dt) {
            const Matrix4& at = *basket.matrixWorld;
            fish->setFrame(in, at);
            if (!laid) {
                for (int i = 0; i < count; ++i) fish->place(Matrix4(at).multiply(lie[i]), i, velocity);
                laid = true;
                fish->step(0.f);// from here on
                return;
            }
            // a flop every few seconds: a wave that runs down the flanks and dies
            flop -= dt;
            if (flop < 0.f) calm = 0.9f, flop = 5.5f + 2.5f * std::sin(17.f * fish->muscles[0].phase);
            calm = std::max(calm - dt, 0.f);
            for (auto& muscle : fish->muscles) {
                muscle.phase += 26.f * dt;
                muscle.waveNumber = 11.f;
                muscle.curvature = 4.5f * smooth(0.f, 0.3f, calm) * smooth(0.9f, 0.75f, calm);
            }
            fish->step(dt);
        }
    };

}// namespace pb

#endif
