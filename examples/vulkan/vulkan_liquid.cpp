// Vulkan deferred — SOLVED water in a tiled tank (ParticleField::GridLiquid).
//
// The water is a particle liquid solved on the device: APIC particles carry it,
// a staggered grid over the tank does the pressure, and the cells no particle is
// in are air. Each frame the solver also meshes the water's surface on the
// device (ParticleField::createGridLiquidSurface: marching cubes into a scene
// mesh's own buffers, drawn the same frame), which is drawn with a water
// material, so the renderer's ray-traced glass path does the refraction and the
// reflections. Nothing is read back.
//
// The ocean scene (and --points) reads the solver back instead and meshes on the
// CPU: its surface is cut at the ocean's hole and blended to the sea there. The
// surface drawn in a frame is then the one the previous frame's solve left, so
// moving things are drawn where they were then too.
//
// Scenes (--scene):
//   dam   a column of water released at one end of the tank onto a wet floor
//   ball  a ball dropped into a still pool
//   jet   a jet poured into a still pool
//   waves a wave train that comes in through the tank's open left end and leaves through its open right end
//         (GridLiquid::Ocean: the tank as a piece of a sea)
//   ocean a 6 m box of the FFT ocean round a rock, open on every side and below: the sea's waves come in, break
//         on the rock and leave; the ocean is not drawn over the box (DisplacedMesh::holes) and the box's surface
//         is drawn with the ocean's own material, as the sea's surface
//   glass a carafe lifted off a table, pouring into a tumbler and set down again (GridLiquid::Vessel, the carafe
//         one moved and tipped), at 1.5 mm cells, where surface tension (on by default, water's) is stronger than
//         gravity at a cell's scale. The pour takes 8 s; in a --shot or --film the camera moves with it.
//   prop  a propeller on a pod drive in a small glass tank on the glass scene's table, spun up to --rpm from 0.3 s:
//         the propeller a body that turns (GridLiquid::Body::angularVelocity), the pod and its strut capsules, at
//         2 mm cells.
//
// Whitewater (spray, foam, bubbles) is on; --no-white turns it off. Its sizes are the tanks'; in the glass only its
// bubbles are drawn, as bubbles of air in the water's mesh (Whitewater::bubblesInSurface).
//
// Headless:  vulkan_liquid --shot out.png [--t SECONDS] [--scene S] [--res N] [--cam x,y,z --look x,y,z]
//            vulkan_liquid --film DIR [--seconds S] [--fps F]    consecutive PNG frames
//            vulkan_liquid --bench                              the solver's cost
//            --points    draw the particles instead of the surface (coloured by speed)
//            --tension S surface tension, N/m (default water's 0.0728; 0 for none)
//            --step S    the solver's step, seconds (default 1/240)
//            --corr C    the density correction (default 0.3)
//            --bare      the glass scene without its drawn glass
//            --rpm R     the prop scene's propeller, turns a minute (default 600)
//            --pt N      path trace each --shot / --film frame at N samples a pixel, the water held where the frame's
//                        solve left it (water seen through a glass: the frame's own shade leaves it noisy)

#include "capture_util.hpp"

#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/CapsuleGeometry.hpp"
#include "threepp/geometries/LatheGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>

using namespace threepp;

namespace {

    // The tank: the solver's box, 2 m long, 1.25 m high and 1 m deep, standing on the ground. A dam break's run-up
    // climbs the far wall past a metre.
    const Vector3 kTankCenter(0.f, 0.625f, 0.f), kTankHalf(1.f, 0.625f, 0.5f);

    // 10 cm off-white tiles with grey grout, for the tank's floor: what the water refracts.
    std::shared_ptr<DataTexture> tileTexture() {
        constexpr int kN = 256, kTile = 64, kGrout = 3;
        std::vector<unsigned char> px(kN * kN * 4);
        for (int y = 0; y < kN; ++y)
            for (int x = 0; x < kN; ++x) {
                const bool  grout = (x % kTile) < kGrout || (y % kTile) < kGrout;
                const int   tile  = (x / kTile) * 7 + (y / kTile) * 13;
                const float shade = 0.93f + 0.04f * float((tile * 2654435761u >> 28) & 3u) / 3.f;
                const float r = grout ? 0.52f : 0.86f * shade, g = grout ? 0.54f : 0.90f * shade,
                            b = grout ? 0.55f : 0.92f * shade;
                unsigned char* p = &px[(y * kN + x) * 4];
                p[0]             = static_cast<unsigned char>(r * 255.f);
                p[1]             = static_cast<unsigned char>(g * 255.f);
                p[2]             = static_cast<unsigned char>(b * 255.f);
                p[3]             = 255;
            }
        auto t             = DataTexture::create(ImageData{std::move(px)}, kN, kN);
        t->colorSpace      = ColorSpace::sRGB;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        t->magFilter       = Filter::Linear;
        t->minFilter       = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->needsUpdate();
        return t;
    }

    // The glass scene's room, made here as an equirectangular map of radiance: a warm wall with a window behind the set
    // to the left (sky above, a garden's greens below, out of focus in the picture), and what a photographer puts round
    // glass: soft boxes whose reflections are the bright lines down its sides, dark flags that draw its edges. All in
    // degrees: the azimuth from -z (where the camera looks) toward +x, the elevation up from the horizon.
    std::shared_ptr<DataTexture> studioRoom() {
        constexpr int kW = 2048, kH = 1024;
        struct Rgb {
            float r, g, b;
        };
        const auto mix = [](Rgb a, Rgb b, float t) { return Rgb{a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; };
        const auto step = [](float a, float b, float x) {
            const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
            return t * t * (3.f - 2.f * t);
        };
        std::vector<float> px(std::size_t(kW) * kH * 4, 1.f);
        for (int y = 0; y < kH; ++y) {
            const float el = (float(y) + 0.5f) / float(kH) * 180.f - 90.f;// the first row is straight down
            for (int x = 0; x < kW; ++x) {
                float az = (float(x) + 0.5f) / float(kW) * 360.f - 90.f;// u = 0.5 + atan(z, x) / 2 pi
                if (az >= 180.f) az -= 360.f;
                // A rectangle on the map, its edges `soft` degrees either way.
                const auto rect = [&](float a0, float a1, float e0, float e1, float soft) {
                    return step(a0 - soft, a0 + soft, az) * (1.f - step(a1 - soft, a1 + soft, az)) *
                           step(e0 - soft, e0 + soft, el) * (1.f - step(e1 - soft, e1 + soft, el));
                };
                // Smooth noise, a value every `size` degrees.
                const auto noise = [&](float size, std::uint32_t seed) {
                    const float u = (az + 180.f) / size, v = (el + 90.f) / size;
                    const int   i = int(u), j = int(v);
                    const auto  at = [&](int a, int b) {
                        std::uint32_t h = std::uint32_t(a) * 374761393u + std::uint32_t(b) * 668265263u + seed * 2246822519u;
                        h               = (h ^ (h >> 13)) * 1274126177u;
                        return float((h ^ (h >> 16)) & 0xffffu) / 65535.f;
                    };
                    const float fu = step(0.f, 1.f, u - float(i)), fv = step(0.f, 1.f, v - float(j));
                    return (at(i, j) * (1.f - fu) + at(i + 1, j) * fu) * (1.f - fv) +
                           (at(i, j + 1) * (1.f - fu) + at(i + 1, j + 1) * fu) * fv;
                };
                // The wall, darker up to the ceiling and down to the floor, lit round the window.
                Rgb c = mix({0.135f, 0.112f, 0.094f}, {0.085f, 0.08f, 0.076f}, step(20.f, 75.f, el));
                c     = mix(c, {0.062f, 0.048f, 0.038f}, 1.f - step(-24.f, -3.f, el));
                const float da = (az + 12.f) / 42.f, de = (el - 8.f) / 38.f;
                const float lit = 1.f + 1.7f * std::exp(-da * da - de * de);
                c               = {c.r * lit, c.g * lit, c.b * lit};
                // The window: its frame, two upright bars and one across, the sill under it, and outside it the sky
                // over a garden.
                const Rgb   sky   = mix({2.6f, 2.8f, 2.9f}, {1.7f, 2.1f, 2.7f}, step(8.f, 30.f, el));
                const float leaf  = 0.6f * noise(2.2f, 1u) + 0.4f * noise(5.f, 2u);
                const Rgb   green = mix({0.18f, 0.3f, 0.12f}, {1.15f, 1.45f, 0.7f}, step(0.35f, 0.75f, leaf));
                const Rgb   out   = mix(sky, green, 1.f - step(-1.f, 7.f, el + 9.f * (noise(7.f, 3u) - 0.5f)));
                const float panes = rect(-31.f, 11.f, -7.f, 33.f, 0.5f) * (1.f - rect(-18.f, -16.4f, -10.f, 36.f, 0.35f)) *
                                    (1.f - rect(-3.6f, -2.f, -10.f, 36.f, 0.35f)) * (1.f - rect(-34.f, 14.f, 11.f, 12.5f, 0.35f));
                c = mix(c, {0.42f, 0.38f, 0.33f}, rect(-33.f, 13.f, -9.f, 35.f, 0.5f));
                c = mix(c, out, panes);
                c = mix(c, {0.75f, 0.68f, 0.58f}, rect(-35.f, 15.f, -11.2f, -9.f, 0.4f));
                // The soft boxes: a tall one right and a narrower one left, a fill behind the camera, one overhead, and
                // a thin strip each side just out of the picture.
                const auto add = [&](float w, Rgb l) { c = {c.r + w * l.r, c.g + w * l.g, c.b + w * l.b}; };
                add(rect(66.f, 80.f, -8.f, 48.f, 2.5f), {3.2f, 3.1f, 2.9f});
                add(rect(-96.f, -86.f, -5.f, 40.f, 2.f), {1.4f, 1.45f, 1.55f});
                add(std::max(rect(130.f, 190.f, 5.f, 45.f, 8.f), rect(-190.f, -150.f, 5.f, 45.f, 8.f)), {0.75f, 0.72f, 0.68f});
                add(step(62.f, 72.f, el), {0.7f, 0.68f, 0.65f});
                add(rect(50.f, 54.f, -10.f, 40.f, 0.8f), {2.2f, 2.15f, 2.05f});
                add(rect(-60.f, -56.f, -10.f, 36.f, 0.8f), {1.2f, 1.25f, 1.3f});
                // The flags.
                const float dim = 1.f - 0.82f * std::max(rect(84.f, 128.f, -6.f, 50.f, 4.f), rect(-132.f, -100.f, -6.f, 50.f, 4.f));
                float*      p   = &px[(std::size_t(y) * kW + x) * 4];
                p[0] = c.r * dim, p[1] = c.g * dim, p[2] = c.b * dim;
            }
        }
        auto t             = DataTexture::create(ImageData{std::move(px)}, kW, kH);
        t->type            = Type::Float;
        t->colorSpace      = ColorSpace::Linear;
        t->mapping         = Mapping::EquirectangularReflection;
        t->wrapS           = TextureWrapping::Repeat;
        t->magFilter       = Filter::Linear;
        t->minFilter       = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->needsUpdate();
        return t;
    }

    // The ball's drop: free fall from `y0` at `t0` until it rests on the floor. Closed form, so its velocity is exact
    // (the solver needs it: a solid's surface velocity is what the water takes on).
    struct Track {
        Vector3 position;
        Vector3 velocity;
    };
    Track ballAt(double t, double t0, float y0, float radius) {
        Track       k;
        const float x = 0.25f, z = 0.f;
        if (t <= t0) {
            k.position.set(x, y0, z);
            return k;
        }
        const double tf   = t - t0;
        const double drop = 0.5 * 9.81 * tf * tf;
        const double yEnd = radius + 0.002;
        double       y    = y0 - drop;
        double       v    = -9.81 * tf;
        if (y <= yEnd) {
            y = yEnd;
            v = 0.0;
        }
        k.position.set(x, float(y), z);
        k.velocity.set(0.f, float(v), 0.f);
        return k;
    }

    // The solver's surface -> a closed triangle mesh: the signed distance is negated (inside positive) and padded
    // with a layer of "outside" all round, so the water closes against the tank's walls, then meshed at zero. Each
    // triangle is wound counter-clockwise seen from outside (the deferred glass path traces the water's chord, and
    // needs to know which side is in).
    //
    // `clip` (min x, min z, max x, max z), when given, cuts the mesh at that rectangle: what lies outside it is left
    // out, and a triangle across it is cut along it (its normals interpolated as its positions are). The ocean scene
    // cuts the box's surface at its hole in the ocean, where the ocean's own mesh meets it.
    std::size_t meshSurface(const VulkanRenderer::GridLiquidState& s, float outside, std::vector<float>& pos,
                            std::vector<float>& nrm, std::size_t capVerts, const float* clip = nullptr) {
        const int   rx = s.resolution[0], ry = s.resolution[1], rz = s.resolution[2];
        ScalarField f;
        f.nx       = rx + 2;
        f.ny       = ry + 2;
        f.nz       = rz + 2;
        f.cellSize = s.cellSize;
        f.origin   = Vector3(s.boxMin.x - 0.5f * s.cellSize, s.boxMin.y - 0.5f * s.cellSize, s.boxMin.z - 0.5f * s.cellSize);
        f.data.assign(std::size_t(f.nx) * f.ny * f.nz, -outside);
        for (int k = 0; k < rz; ++k)
            for (int j = 0; j < ry; ++j)
                for (int i = 0; i < rx; ++i)
                    f.data[std::size_t(i + 1) + std::size_t(f.nx) * (std::size_t(j + 1) + std::size_t(f.ny) * (k + 1))] =
                            -s.surface[std::size_t(i) + std::size_t(rx) * (std::size_t(j) + std::size_t(ry) * k)];
        const IsoMesh m = marchingCubes(f, 0.f);

        struct V {
            Vector3 p, q;
        };
        std::size_t n    = 0;
        const auto  emit = [&](const V& a, const V& b, const V& c) {
            if (n + 3 > capVerts) return;
            for (const V* v : {&a, &b, &c}) {
                const Vector3 q = v->q.clone().normalize();
                pos[n * 3 + 0]  = v->p.x;
                pos[n * 3 + 1]  = v->p.y;
                pos[n * 3 + 2]  = v->p.z;
                nrm[n * 3 + 0]  = q.x;
                nrm[n * 3 + 1]  = q.y;
                nrm[n * 3 + 2]  = q.z;
                ++n;
            }
        };
        // How far inside clip edge e (0 min x, 1 min z, 2 max x, 3 max z) a point lies.
        const auto inside = [&](const Vector3& p, int e) {
            return e == 0 ? p.x - clip[0] : e == 1 ? p.z - clip[1] : e == 2 ? clip[2] - p.x : clip[3] - p.z;
        };
        for (std::size_t t = 0; t + 2 < m.positions.size(); t += 3) {
            const Vector3 &a = m.positions[t], &b = m.positions[t + 1], &c = m.positions[t + 2];
            const Vector3  g = Vector3().subVectors(b, a).cross(Vector3().subVectors(c, a));
            const Vector3  sum(m.normals[t].x + m.normals[t + 1].x + m.normals[t + 2].x,
                               m.normals[t].y + m.normals[t + 1].y + m.normals[t + 2].y,
                               m.normals[t].z + m.normals[t + 1].z + m.normals[t + 2].z);
            const bool     flip = g.dot(sum) < 0.f;
            const V        tri[3] = {{m.positions[t], m.normals[t]},
                                     {m.positions[flip ? t + 2 : t + 1], m.normals[flip ? t + 2 : t + 1]},
                                     {m.positions[flip ? t + 1 : t + 2], m.normals[flip ? t + 1 : t + 2]}};
            if (!clip) {
                emit(tri[0], tri[1], tri[2]);
                continue;
            }
            // Sutherland-Hodgman against the four edges; what is left is fanned back into triangles.
            V   poly[10], next[10];
            int np = 3;
            for (int k = 0; k < 3; ++k) poly[k] = tri[k];
            for (int e = 0; e < 4 && np > 0; ++e) {
                int nn = 0;
                for (int k = 0; k < np; ++k) {
                    const V&    u  = poly[k];
                    const V&    w  = poly[(k + 1) % np];
                    const float du = inside(u.p, e), dw = inside(w.p, e);
                    if (du >= 0.f) next[nn++] = u;
                    if ((du >= 0.f) != (dw >= 0.f)) {
                        const float r = du / (du - dw);
                        next[nn++]    = {u.p.clone().lerp(w.p, r), u.q.clone().lerp(w.q, r)};
                    }
                }
                np = nn;
                for (int k = 0; k < np; ++k) poly[k] = next[k];
            }
            for (int k = 1; k + 1 < np; ++k) emit(poly[0], poly[k], poly[k + 1]);
        }
        return n;
    }

    // A box about the origin, `half` its half-extents: 8 corners, 12 triangles wound counter-clockwise from outside.
    ParticleField::GridLiquid::Body boxTriangles(const Vector3& half) {
        ParticleField::GridLiquid::Body b;
        for (int k = 0; k < 8; ++k)
            b.positions.emplace_back(k & 1 ? half.x : -half.x, k & 2 ? half.y : -half.y, k & 4 ? half.z : -half.z);
        const std::uint32_t faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
        for (const auto& f : faces)
            for (const auto& t : {std::array<std::uint32_t, 3>{f[0], f[1], f[2]}, std::array<std::uint32_t, 3>{f[0], f[2], f[3]}}) {
                const Vector3 &a = b.positions[t[0]], &c = b.positions[t[1]], &d = b.positions[t[2]];
                const bool     out = Vector3().subVectors(c, a).cross(Vector3().subVectors(d, a)).dot(a + c + d) >= 0.f;
                b.indices.insert(b.indices.end(), {t[0], out ? t[1] : t[2], out ? t[2] : t[1]});
            }
        return b;
    }

    // A box of wood the water carries: moved every frame by the water's push on it (GridLiquidState::bodyForce, and
    // bodyTorque about its middle) and its weight, and handed back to the water as a body that turns. The push read is
    // the mean over the frame's move, half a frame behind the box, so it is carried on by its change since the frame
    // before; the water the box drags as it speeds up or turns pushes back a frame late, so a stand-in for it (half
    // the water it could put aside, and that water's inertia) is given its own last acceleration back and the late part
    // cancels. Frames of 1/240 s: at 30 a second a light board's roll, fed by the late push, grew until it turned over.
    struct Floater {
        ParticleField::GridLiquid::Body local;// its triangles about its middle
        Vector3                         half; // its half-extents
        double                          mass = 0.0, addedMass = 0.0;
        Vector3                         inertia, addedInertia;// about its middle, in its own frame
        Vector3                         x, v, w, aLast, alphaLast, fLast, tLast;
        Quaternion                      q;
        bool                            first = true;

        Floater(const Vector3& halfExtents, double density) : local(boxTriangles(halfExtents)), half(halfExtents) {
            const double vol = 8.0 * double(half.x) * double(half.y) * double(half.z);
            mass             = density * vol;
            addedMass        = 0.5 * 1000.0 * vol;
            const auto sq    = [](float a) { return double(a) * double(a); };
            inertia.set(float(mass / 3.0 * (sq(half.y) + sq(half.z))), float(mass / 3.0 * (sq(half.x) + sq(half.z))),
                        float(mass / 3.0 * (sq(half.x) + sq(half.y))));
            addedInertia = inertia * float(0.5 * 1000.0 / density);
        }
        // Its motion over dt from the water's push (F0, and t0 about its middle) and gravity (semi-implicit Euler).
        void step(const Vector3& F0, const Vector3& t0, const Vector3& gravity, double dt) {
            const Vector3 F = first ? F0 : F0 * 1.5f - fLast * 0.5f, tau = first ? t0 : t0 * 1.5f - tLast * 0.5f;
            fLast = F0, tLast = t0, first = false;
            const Vector3 a = (F + gravity * float(mass) + aLast * float(addedMass)) * float(1.0 / (mass + addedMass));
            aLast           = a;
            v += a * float(dt);
            x += v * float(dt);
            const Quaternion back = q.clone().invert();
            const Vector3    wb = Vector3(w).applyQuaternion(back), tb = Vector3(tau).applyQuaternion(back);
            const Vector3    lb = Vector3(alphaLast).applyQuaternion(back);
            const Vector3    gyro = Vector3(wb).cross(Vector3(wb.x * inertia.x, wb.y * inertia.y, wb.z * inertia.z));
            const Vector3    I = inertia + addedInertia;
            const Vector3    ab((tb.x - gyro.x + addedInertia.x * lb.x) / I.x, (tb.y - gyro.y + addedInertia.y * lb.y) / I.y,
                                (tb.z - gyro.z + addedInertia.z * lb.z) / I.z);
            alphaLast = Vector3(ab).applyQuaternion(q);
            w += alphaLast * float(dt);
            if (const float turn = w.length() * float(dt); turn > 0.f) {
                Quaternion dq;
                dq.setFromAxisAngle(Vector3(w).normalize(), turn);
                q.premultiply(dq).normalize();
            }
        }
        // Kept between lo and hi (a tank's inside): a corner past a wall puts the box back inside and turns its speed
        // into the wall back out at a third.
        void walls(const Vector3& lo, const Vector3& hi) {
            for (int a = 0; a < 3; ++a) {
                float under = 0.f, over = 0.f;
                for (int k = 0; k < 8; ++k) {
                    const Vector3 c = x + Vector3(k & 1 ? half.x : -half.x, k & 2 ? half.y : -half.y, k & 4 ? half.z : -half.z).applyQuaternion(q);
                    under = std::max(under, lo[a] - c[a]);
                    over  = std::max(over, c[a] - hi[a]);
                }
                if (under > 0.f) {
                    x[a] += under;
                    if (v[a] < 0.f) v[a] *= -0.3f;
                }
                if (over > 0.f) {
                    x[a] -= over;
                    if (v[a] > 0.f) v[a] *= -0.3f;
                }
            }
        }
        // Where the water meets it, as a body turning about its middle.
        void pose(ParticleField::GridLiquid::Body& b) const {
            b.indices = local.indices;
            b.positions.resize(local.positions.size());
            for (std::size_t k = 0; k < local.positions.size(); ++k) b.positions[k] = x + Vector3(local.positions[k]).applyQuaternion(q);
            b.angularVelocity = w;
            b.pivot           = x;
        }
    };

    // A ship's propeller in its own frame, its shaft along x and its disc's centre at the origin, `radius` to its tips:
    // `blades` blades round a hub of `hubRadius`, each a lens-shaped section (its trailing edge the thinner) wrapped on
    // the cylinder at each radius along the pitch's helix (`pitchRatio` diameters a turn), widest a little past half way
    // out, skewed back 20 degrees at the tip, its root a millimetre and a half into the hub. The hub runs forward of
    // the blades (+x, where a pod meets it) and tapers aft to a point. Each part is closed and wound counter-clockwise
    // seen from outside (by its signed volume), so the same triangles are the water's body and the drawn propeller.
    // Turned about +x (its blades' leading edges ahead), it drives the water toward -x. No blade is thinner than
    // `minThick` mid-chord: the grid takes a cell as the solid's only where no water is in it, so a blade thinner than
    // a cell, with water on both sides, is no wall to the solve and turns through the water without driving it.
    ParticleField::GridLiquid::Body propeller(float radius, float hubRadius, int blades, float pitchRatio, float minThick) {
        ParticleField::GridLiquid::Body b;
        auto&                           P = b.positions;
        auto&                           I = b.indices;
        // A part's triangles from `first` on, turned round if its volume came out negative (wound inward).
        const auto outward = [&](std::size_t first) {
            double v = 0.0;
            for (std::size_t k = first; k < I.size(); k += 3) v += double(P[I[k]].dot(P[I[k + 1]].clone().cross(P[I[k + 2]])));
            if (v < 0.0)
                for (std::size_t k = first; k < I.size(); k += 3) std::swap(I[k + 1], I[k + 2]);
        };
        // `rings` rings of `n` points from `base` (ring r's point i at base + r n + i) joined in quads, the first
        // closed to the point `start` and the last to `end`.
        const auto stitch = [&](std::uint32_t base, int rings, int n, std::uint32_t start, std::uint32_t end) {
            const auto at = [&](int r, int i) { return base + std::uint32_t(r * n + i % n); };
            for (int r = 0; r + 1 < rings; ++r)
                for (int i = 0; i < n; ++i)
                    I.insert(I.end(), {at(r, i), at(r, i + 1), at(r + 1, i + 1), at(r, i), at(r + 1, i + 1), at(r + 1, i)});
            for (int i = 0; i < n; ++i) {
                I.insert(I.end(), {start, at(0, i + 1), at(0, i)});
                I.insert(I.end(), {end, at(rings - 1, i), at(rings - 1, i + 1)});
            }
        };
        // The hub: a solid of revolution about x through this outline (x in radii, its radius in the hub's).
        {
            const std::vector<Vector2> outline{{0.4f, 0.f}, {0.4f, 1.f}, {-0.3f, 1.f}, {-0.48f, 0.82f}, {-0.6f, 0.5f}, {-0.66f, 0.f}};
            constexpr int              kAround = 48;
            const std::size_t          first   = I.size();
            const auto                 start   = std::uint32_t(P.size());
            P.emplace_back(outline.front().x * radius, 0.f, 0.f);
            const auto base = std::uint32_t(P.size());
            for (std::size_t k = 1; k + 1 < outline.size(); ++k)
                for (int i = 0; i < kAround; ++i) {
                    const float a = 2.f * math::PI * float(i) / float(kAround), rr = outline[k].y * hubRadius;
                    P.emplace_back(outline[k].x * radius, rr * std::cos(a), rr * std::sin(a));
                }
            const auto end = std::uint32_t(P.size());
            P.emplace_back(outline.back().x * radius, 0.f, 0.f);
            stitch(base, int(outline.size()) - 2, kAround, start, end);
            outward(first);
        }
        // The blades.
        const float   pitch = pitchRatio * 2.f * radius, s0 = -0.0015f / (radius - hubRadius);
        constexpr int kSections = 22, kAround = 28;
        for (int k = 0; k < blades; ++k) {
            const float blade = 2.f * math::PI * float(k) / float(blades);
            // A point of the section at fraction s of the way out from the hub: u along its chord (+ toward its
            // leading edge), v across it, on the cylinder at its radius.
            const auto at = [&](float s, float u, float v) {
                const float r    = hubRadius + s * (radius - hubRadius);
                const float beta = std::atan2(pitch, 2.f * math::PI * r);// the helix's angle to the disc
                const float xi = u * std::cos(beta) - v * std::sin(beta), zeta = u * std::sin(beta) + v * std::cos(beta);
                const float sk = std::max(s, 0.f);
                const float a  = blade - math::degToRad(20.f) * sk * sk + xi / r;
                return Vector3(zeta, r * std::cos(a), r * std::sin(a));
            };
            const auto chord = [&](float s) {
                const float q = std::clamp(s, 0.f, 1.f);
                return 0.926f * radius * std::sqrt(std::max(0.f, 1.f - std::pow(q, 2.5f))) * (0.62f + 0.55f * q);
            };
            const auto        thick = [&](float s) { return std::max(radius * (0.12f - 0.07f * std::clamp(s, 0.f, 1.f)), minThick); };
            const std::size_t first = I.size();
            const auto        start = std::uint32_t(P.size());
            P.push_back(at(s0, 0.f, 0.f));
            const auto base = std::uint32_t(P.size());
            for (int j = 0; j < kSections; ++j) {
                const float s = s0 + (0.985f - s0) * float(j) / float(kSections - 1), c = chord(s), t = thick(s);
                for (int i = 0; i < kAround; ++i) {
                    const float f = 2.f * math::PI * float(i) / float(kAround);
                    P.push_back(at(s, 0.5f * c * std::cos(f), 0.5f * t * std::sin(f) * (0.85f + 0.15f * std::cos(f))));
                }
            }
            const auto end = std::uint32_t(P.size());
            P.push_back(at(1.f, 0.f, 0.f));
            stitch(base, kSections, kAround, start, end);
            outward(first);
        }
        return b;
    }

}// namespace

int main(int argc, char** argv) {

    std::string shotPath, filmDir, sceneName = "dam";
    float       shotT   = 1.5f;
    float       seconds = -1.f;// --seconds S (default 6, the glass scene's pour 8)
    int         fps     = 60;
    bool        fpsGiven = false;
    int         res     = 128;
    int         iters   = 60;
    bool        bench   = false;
    bool        points  = false;
    bool        probe   = false;
    bool        white   = true;
    float       exposure = -1.f;// --exposure E (default 0.8, the glass scene 0.7)
    bool        resGiven = false;
    float       tension  = -1.f;// --tension N/m: surface tension (default: the solver's, water's)
    float       stepDt   = -1.f;// --step S: the solver's step (default: the solver's)
    float       corr     = -1.f;// --corr C: the density correction (default: the solver's)
    bool        bare     = false;// --bare: the glass scene without its drawn glass (to see the particles)
    int         ptSamples = 0;   // --pt N: --shot / --film frames path traced at N samples a pixel
    std::string woodDir;         // --wood DIR: the glass scene's table, a Poly Haven rough_wood set (diff, nor_gl, arm)
    float       rpm = 600.f;     // --rpm R: the prop scene's propeller
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--film" && i + 1 < argc) filmDir = argv[++i];
        else if (a == "--t" && i + 1 < argc) shotT = float(std::atof(argv[++i]));
        else if (a == "--seconds" && i + 1 < argc) seconds = float(std::atof(argv[++i]));
        else if (a == "--fps" && i + 1 < argc) fps = std::atoi(argv[++i]), fpsGiven = true;
        else if (a == "--res" && i + 1 < argc) {
            res      = std::atoi(argv[++i]);
            resGiven = true;
        }
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--scene" && i + 1 < argc) sceneName = argv[++i];
        else if (a == "--exposure" && i + 1 < argc) exposure = float(std::atof(argv[++i]));
        else if (a == "--bench") bench = true;
        else if (a == "--points") points = true;
        else if (a == "--probe") probe = true;
        else if (a == "--no-white") white = false;
        else if (a == "--tension" && i + 1 < argc) tension = float(std::atof(argv[++i]));
        else if (a == "--step" && i + 1 < argc) stepDt = float(std::atof(argv[++i]));
        else if (a == "--corr" && i + 1 < argc) corr = float(std::atof(argv[++i]));
        else if (a == "--bare") bare = true;
        else if (a == "--pt" && i + 1 < argc) ptSamples = std::atoi(argv[++i]);
        else if (a == "--wood" && i + 1 < argc) woodDir = argv[++i];
        else if (a == "--rpm" && i + 1 < argc) rpm = float(std::atof(argv[++i]));
    }
    if (seconds < 0.f) seconds = sceneName == "glass" ? 8.f : 6.f;
    const capture::Args cap      = capture::parseArgs(argc, argv);
    const bool          headless = !shotPath.empty() || !filmDir.empty() || bench || probe;

    Canvas canvas("Vulkan Deferred - Liquid",
                  {{"size", std::pair<int, int>{1600, 900}}, {"vsync", false}, {"headless", headless}});
    VulkanRenderer renderer(canvas);
    renderer.toneMapping         = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = exposure >= 0.f ? exposure : sceneName == "glass" || sceneName == "prop" ? 0.7f : 0.8f;
    renderer.setAutoExposure(false);
    renderer.setDeferredStarfield(0.f);

    Scene scene;
    RGBELoader rgbe;
    const bool glassSet = sceneName == "glass" || sceneName == "prop";// the glass scene's room, sun and table
    if (auto env = glassSet ? studioRoom() : rgbe.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene.background  = env;
        scene.environment = env;
    }
    auto sun = DirectionalLight::create(Color(1.0f, 0.95f, 0.86f), glassSet ? 3.f : 2.2f);
    if (glassSet) sun->position.set(-1.4f, 2.2f, -3.f);
    else sun->position.set(2.5f, 4.f, 1.8f);
    scene.add(sun);

    // ── the ocean scene: a box of the FFT ocean round a rock ────────────────
    // The box is 6 m across and reaches 1.2 m under the still water; the ocean is not drawn over it (a hole 0.7 m
    // inside its edge, which the box's surface is cut at). The two meet at the sea's own height: over the last 0.7 m
    // inside the hole the box's drawn surface is drawn to the sea's (its water there stands up to ~10 cm off it), and
    // over the 0.7 m round the hole the ocean's mesh blends into that surface (handed to it every frame), so what is
    // left between them is under a vertex's spacing of the ocean's mesh. The band where the box's water is drawn to
    // the sea is under the ocean's margin.
    const bool oceanScene = sceneName == "ocean";
    const bool glassScene = sceneName == "glass";
    const bool propScene  = sceneName == "prop";
    // The glass's box: the glass and the carafe pouring into it as it swings, 31.5 x 32 x 13 cm over the table, 1.5 mm
    // cells at the default resolution (213 along its height).
    // The prop scene's: the tank's inside, 16 x 12 x 9 cm and 1.5 mm into each of its 4 mm panes and into the board
    // it stands on, 2 mm cells at the default resolution (80 along its length).
    constexpr float kPane = 0.004f, kPaneInto = 0.0015f;
    const Vector3   boxCenter = oceanScene   ? Vector3(0.f, 0.2f, 0.f)
                                : glassScene ? Vector3(0.0925f, 0.16f, 0.f)
                                : propScene  ? Vector3(0.f, 0.06f - kPaneInto, 0.f)
                                             : kTankCenter;
    const Vector3 boxHalf = oceanScene   ? Vector3(3.f, 1.4f, 3.f)
                            : glassScene ? Vector3(0.1575f, 0.16f, 0.065f)
                            : propScene  ? Vector3(0.08f, 0.06f, 0.045f)
                                         : kTankHalf;
    if (oceanScene && !resGiven) res = 96;
    if (glassScene && !resGiven) res = 213;
    if (propScene && !resGiven) res = 80;
    if (propScene && !fpsGiven) fps = 240;// the floating block's frames (Floater)
    std::shared_ptr<Ocean> ocean;
    const Vector3 rockAt(0.4f, 0.f, 0.2f);
    const float   rockR = 0.7f;
    if (oceanScene) {
        Ocean::Options opts;
        opts.windSpeed = 9.f;
        opts.fetch     = 20000.f;
        ocean          = Ocean::create(opts);
        auto& hole     = ocean->holes[0];
        hole.minX      = boxCenter.x - boxHalf.x + 0.7f;
        hole.maxX      = boxCenter.x + boxHalf.x - 0.7f;
        hole.minZ      = boxCenter.z - boxHalf.z + 0.7f;
        hole.maxZ      = boxCenter.z + boxHalf.z - 0.7f;
        hole.margin    = 0.7f;
        scene.add(ocean);
        auto rock = Mesh::create(CapsuleGeometry::create(rockR, 1.8f, 12, 32),
                                 MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.36f, 0.33f, 0.29f)).roughness(0.9f)));
        rock->position.set(rockAt.x, -0.6f, rockAt.z);
        scene.add(rock);
    }

    // ── the tank: a tiled floor, three opaque walls and the near side open ──
    // The near wall is the solver's like the others; it is left undrawn so the camera sees into the tank (a cut
    // away), and the water stands against it as against glass. The walls are drawn just outside the solver's box,
    // so the water's own faces against them never meet them.
    const float x0 = boxCenter.x - boxHalf.x, x1 = boxCenter.x + boxHalf.x;
    const float y0 = boxCenter.y - boxHalf.y, y1 = boxCenter.y + boxHalf.y;
    const float z0 = boxCenter.z - boxHalf.z, z1 = boxCenter.z + boxHalf.z;
    if (!oceanScene && !glassScene) {
        auto tiles = tileTexture();
        auto geo   = PlaneGeometry::create(x1 - x0, z1 - z0, 1, 1);
        auto& uva  = geo->getAttribute<float>("uv")->array();
        for (std::size_t i = 0; i + 1 < uva.size(); i += 2) {
            uva[i] *= (x1 - x0) / 0.4f;// four tiles of the texture's 4x4 per 0.4 m: 10 cm tiles
            uva[i + 1] *= (z1 - z0) / 0.4f;
        }
        auto floor = Mesh::create(geo, MeshStandardMaterial::create(MeshStandardMaterial::Params{}.map(tiles).roughness(0.35f).metalness(0.f)));
        floor->rotateX(-math::PI / 2.f);
        floor->position.set(kTankCenter.x, y0 - 0.0015f, kTankCenter.z);
        scene.add(floor);

        auto wallMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.80f, 0.83f, 0.85f)).roughness(0.55f).metalness(0.f));
        const float t = 0.05f, e = 0.0015f;
        const auto  wall = [&](float sx, float sy, float sz, float px, float py, float pz) {
            auto m = Mesh::create(BoxGeometry::create(sx, sy, sz), wallMat);
            m->position.set(px, py, pz);
            scene.add(m);
        };
        wall(x1 - x0 + 2 * t, y1 - y0 + t, t, kTankCenter.x, kTankCenter.y - 0.5f * t, z0 - e - 0.5f * t);// far
        if (sceneName != "waves") {// the wave tank's ends are open to its sea
            wall(t, y1 - y0 + t, z1 - z0, x0 - e - 0.5f * t, kTankCenter.y - 0.5f * t, kTankCenter.z);// left
            wall(t, y1 - y0 + t, z1 - z0, x1 + e + 0.5f * t, kTankCenter.y - 0.5f * t, kTankCenter.z);// right
        }
        auto ground = Mesh::create(PlaneGeometry::create(40.f, 40.f, 1, 1),
                                   MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.33f, 0.31f, 0.27f)).roughness(0.95f)));
        ground->rotateX(-math::PI / 2.f);
        ground->position.y = y0 - 0.05f;
        scene.add(ground);
    }

    // ── the glass scene: a tumbler on a table ──────────────────────────────
    // The tumbler's wall up its middle (radius, height), 3.6 mm thick: 6.8 cm across at the foot, 7.6 cm at the rim,
    // 10.5 cm tall; its base on the table (the box's floor). The water sees the same profile (GridLiquid::Vessel).
    const std::vector<Vector2> glassProfile{{0.f, 0.0018f}, {0.034f, 0.0018f}, {0.038f, 0.105f}};
    const float                glassWall = 0.0036f;
    // The carafe the water pours from (a vessel of the water's as well as drawn): clear glass, 21 cm tall, its wall
    // 3.6 mm (2.5 let the water through as it turned); while it pours it turns about its pouring lip (the rim on the side
    // it tips to), which stays 5 cm over the glass's rim and 3 cm right of its axis (the stream leaves the lip moving
    // left).
    // Its outline a smooth curve through these points (Catmull-Rom, 5 between each pair up the side): drawn through
    // the points alone, its shoulder and neck showed their corners against the light. The water sees the same curve.
    const std::vector<Vector2> carafeProfile = [] {
        const std::vector<Vector2> key{{0.f, 0.0013f}, {0.044f, 0.0013f}, {0.05f, 0.05f}, {0.047f, 0.1f},
                                       {0.03f, 0.15f}, {0.026f, 0.18f}, {0.031f, 0.205f}};
        std::vector<Vector2> out{key[0]};
        const std::size_t    n = key.size();
        for (std::size_t k = 1; k + 1 < n; ++k) {
            const Vector2& p0 = key[k == 1 ? 1 : k - 1];
            const Vector2& p1 = key[k];
            const Vector2& p2 = key[k + 1];
            const Vector2& p3 = key[std::min(k + 2, n - 1)];
            for (int s = 0; s < 6; ++s) {
                const float t = float(s) / 6.f, t2 = t * t, t3 = t2 * t;
                out.emplace_back(0.5f * (2.f * p1.x + (p2.x - p0.x) * t + (2.f * p0.x - 5.f * p1.x + 4.f * p2.x - p3.x) * t2 +
                                         (3.f * p1.x - p0.x - 3.f * p2.x + p3.x) * t3),
                                 0.5f * (2.f * p1.y + (p2.y - p0.y) * t + (2.f * p0.y - 5.f * p1.y + 4.f * p2.y - p3.y) * t2 +
                                         (3.f * p1.y - p0.y - 3.f * p2.y + p3.y) * t3));
            }
        }
        out.push_back(key[n - 1]);
        return out;
    }();
    const float                carafeWall = 0.0036f;
    const Vector3              carafeLip(-0.031f, 0.205f, 0.f);// in its own frame
    const Vector3              pourPoint(0.03f, 0.154f, 0.f);  // the lip in the world
    const Vector3              carafeRest(0.15f, 0.0005f, 0.f);// its foot as it stands on the table, right of the glass
    // Where it is over time (its foot, and its tip in degrees). It stands for half a second, is lifted and carried to
    // the glass in 1.3 s, tipping to 50 on the way (it leaves the table before it tips far), and turns about its lip
    // from there: tipped in half a second to 78 (the water at the lip), on slowly to 98 over two seconds while it pours
    // (it holds 0.33 L under its lip at 80 degrees, none past 100), then back to 50. Tipped faster, it gushed from its
    // whole mouth. From 5.2 s it goes back the way it came, and stands again at 6.5 s.
    struct Pose {
        Vector3 foot;
        double  tilt;
    };
    const auto carafePose = [=](double t) {
        const auto ease = [](double a) {
            a = std::clamp(a, 0.0, 1.0);
            return a * a * (3.0 - 2.0 * a);
        };
        const auto footAbout = [&](double tilt) {// its foot with the lip at pourPoint
            const float a = math::degToRad(float(tilt)), c = std::cos(a), sn = std::sin(a);
            return pourPoint - Vector3(carafeLip.x * c - carafeLip.y * sn, carafeLip.x * sn + carafeLip.y * c, 0.f);
        };
        // How far it is carried: 0 standing, 1 where the pour starts.
        const double carry = t < 3.0 ? (t - 0.5) / 1.3 : 1.0 - (t - 5.2) / 1.3;
        if (carry < 1.0) {
            const double  k = std::max(carry, 0.0);
            const Vector3 to = footAbout(50.0);
            return Pose{Vector3(carafeRest.x + (to.x - carafeRest.x) * float(ease(k)),
                                carafeRest.y + (to.y - carafeRest.y) * float(ease(1.5 * k)), 0.f),
                        50.0 * ease((k - 0.2) / 0.8)};
        }
        const double u    = t - 1.5;
        const double tilt = 50.0 + 28.0 * ease((u - 0.3) / 0.5) + 20.0 * std::clamp((u - 0.8) / 2.0, 0.0, 1.0) -
                            48.0 * ease((u - 2.9) / 0.7);
        return Pose{footAbout(tilt), tilt};
    };
    // The glass scene's table (the prop scene's too).
    const auto addTable = [&] {
        // The table: weathered boards 12 cm wide running across the view, 3 cm thick, a few millimetres apart, the
        // glass on the middle one. The wood's grain runs along each board, each board a different stretch of it.
        if (!woodDir.empty()) {
            TextureLoader tl;
            auto diff = tl.load(woodDir + "/rough_wood_diff_2k.jpg", ColorSpace::sRGB);
            auto nor  = tl.load(woodDir + "/rough_wood_nor_gl_2k.jpg", ColorSpace::NoColorSpace);
            auto arm  = tl.load(woodDir + "/rough_wood_arm_2k.jpg", ColorSpace::NoColorSpace);
            for (auto& t : {diff, nor, arm})
                if (t) t->wrapS = t->wrapT = TextureWrapping::Repeat;
            auto woodMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                                .map(diff)
                                                                .normalMap(nor)
                                                                .roughnessMap(arm)
                                                                .color(Color(0.62f, 0.47f, 0.36f))
                                                                .roughness(1.f)
                                                                .metalness(0.f));
            const float boardW = 0.122f, gap = 0.0025f, boardT = 0.03f, boardL = 1.6f, tile = 0.45f;
            for (int b = -3; b <= 3; ++b) {
                auto  geo = BoxGeometry::create(boardL, boardT, boardW - gap);
                auto& pos = geo->getAttribute<float>("position")->array();
                auto& uv  = geo->getAttribute<float>("uv")->array();
                const float off = 0.37f * float(b + 3);// a different stretch of the wood for each board
                for (std::size_t v = 0; 3 * v + 2 < pos.size(); ++v) {
                    uv[2 * v]     = (pos[3 * v + 2] + pos[3 * v + 1]) / tile + off;
                    uv[2 * v + 1] = pos[3 * v] / tile;
                }
                auto board = Mesh::create(geo, woodMat);
                // Their top a hair (25 um) under the glasses' feet: at the feet' own height it is the same plane
                // as each glass's bottom face, and the trace through the glass picks one or the other pixel by
                // pixel (an empty glass's floor drew as grain). A hair under, the glass's face is met first and
                // the ray out of it starts in the board, as both renderers have it with the glass standing on
                // the board: the dark under the water in the glass. 0.2 mm under, they see the wood there and the
                // poured water reads paler.
                board->position.set(0.f, -0.5f * boardT - 0.000025f, float(b) * boardW);
                scene.add(board);
            }
        } else {
            auto table = Mesh::create(PlaneGeometry::create(3.f, 3.f, 1, 1),
                                      MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.42f, 0.30f, 0.21f)).roughness(0.6f)));
            table->rotateX(-math::PI / 2.f);
            table->position.y = -0.0002f;
            scene.add(table);
        }
    };
    std::shared_ptr<Mesh>      carafe;// drawn, posed by the clock's tick with the vessel
    if (glassScene) {
        // A vessel's wall as drawn: the outline of `profile` (up the middle of the wall) at `wall` thick, out along
        // its outer side, round the rim, back down its inner side to the axis; turned round the axis by LatheGeometry.
        const auto shellOutline = [](const std::vector<Vector2>& profile, float wall) {
            const float h = 0.5f * wall;
            const auto  n = profile.size();
            const auto  rightOf = [&](std::size_t k) {// the outward normal of segment k -> k + 1
                Vector2 d = profile[k + 1] - profile[k];
                d.normalize();
                return Vector2(d.y, -d.x);
            };
            std::vector<Vector2> outer, inner;
            for (std::size_t k = 0; k < n; ++k) {
                // At a corner the two segments' normals meet in a mitre, as long as the wall is thick along each.
                Vector2 nrm = k == 0 ? rightOf(0) : (k + 1 == n ? rightOf(n - 2) : rightOf(k - 1) + rightOf(k));
                nrm.normalize();
                const float len = k == 0 || k + 1 == n ? h : h / std::max(nrm.dot(rightOf(k - 1)), 0.5f);
                outer.emplace_back(profile[k] + nrm * len);
                inner.emplace_back(profile[k] - nrm * len);
            }
            outer.front().x = 0.f;// on the axis
            inner.front().x = 0.f;
            std::vector<Vector2> outline(outer.begin(), outer.end());
            // Round the rim: a half circle from the outer side over the top to the inner side.
            const Vector2 rim = profile.back();
            Vector2       up  = profile[n - 1] - profile[n - 2];
            up.normalize();
            const Vector2 right(up.y, -up.x);
            for (int k = 1; k < 12; ++k) {
                const float a = math::PI * float(k) / 12.f;
                outline.emplace_back(rim + right * (h * std::cos(a)) + up * (h * std::sin(a)));
            }
            outline.insert(outline.end(), inner.rbegin(), inner.rend());
            return outline;
        };
        // Polished: a rough glass's refraction is sampled and denoised, and read frosted.
        auto glassMat = MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}
                                                             .color(Color(0xffffff))
                                                             .roughness(0.f)
                                                             .metalness(0.f)
                                                             .transmission(1.f)
                                                             .ior(1.5f)
                                                             .thickness(glassWall));
        auto glassGeo = LatheGeometry::create(LatheGeometry::Params(shellOutline(glassProfile, glassWall), 128));
        auto glass    = Mesh::create(glassGeo, glassMat);
        if (!bare) scene.add(glass);

        addTable();

        // A second glass behind, two thirds full and still, out of focus: its water a little into its wall, as the
        // poured water is (the path tracer and the deferred glass meet them as glass to water).
        {
            auto back = Mesh::create(glassGeo, glassMat);
            back->position.set(-0.12f, 0.f, -0.24f);
            scene.add(back);
            const auto innerAt = [&](float y) {// the wall's inner side at height y
                return 0.034f + 0.004f * (y - 0.0018f) / (0.105f - 0.0018f) - 0.5f * glassWall;
            };
            const float base = 0.0036f, level = 0.068f, into = 0.0004f;
            const std::vector<Vector2> still{{0.f, base - into}, {innerAt(base) + into, base - into},
                                             {innerAt(level) + into, level}, {0.f, level}};
            auto stillMat = MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}
                                                                 .color(Color(0xf4fbfc))
                                                                 .roughness(0.f)
                                                                 .metalness(0.f)
                                                                 .transmission(1.f)
                                                                 .ior(1.333f)
                                                                 .thickness(0.5f)
                                                                 .attenuationColor(Color(0x2a8c9e))
                                                                 .attenuationDistance(6.f));
            auto stillWater = Mesh::create(LatheGeometry::create(LatheGeometry::Params(still, 128)), stillMat);
            stillWater->position.copy(back->position);
            scene.add(stillWater);
        }

        // The carafe the water pours from: clear glass, 21 cm tall, tipped toward the glass with its lip over the
        // pour (the stream's source), and tipped back up once the pour ends (the clock's tick).
        {
            carafe = Mesh::create(LatheGeometry::create(LatheGeometry::Params(shellOutline(carafeProfile, carafeWall), 96)),
                                  glassMat);
            if (!bare) scene.add(carafe);
        }
    }

    // ── the prop scene: a propeller on a pod drive in a glass tank ─────────
    // The propeller 4.4 cm across, three bronze blades of a diameter's pitch, on the aft end of a pod 1.3 cm thick hung
    // from a strut down through the water's top, the top of its disc 1.2 cm under the water. The pod and the strut
    // stand still (capsules to the water as they are drawn); the propeller turns about the pod's axis (x), driving the
    // water toward -x, from rest at 0.3 s up to --rpm over 0.7 s. The tank is four panes of 4 mm glass standing on the
    // middle board, their edges green with the glass's iron, a dark trim round the foot; the solver's box reaches
    // 1.5 mm into the panes and the board, so the water's faces against them lie in the glass (a ray goes from glass
    // to water there, as through the tumbler's wall) and in the wood. With a gap of air between water and glass the
    // ends were mirrors, and a glass floor with air under it was one, white, seen this low.
    const float   propR = 0.022f, podR = 0.0065f, strutR = 0.004f;
    const Vector3 propAt(0.015f, 0.048f - kPaneInto, 0.f);// the disc's centre
    const Vector3 podAft(propAt.x + 0.4f * propR + 0.001f, propAt.y, 0.f), podFore(podAft.x + 0.04f, propAt.y, 0.f);
    const Vector3 strutLow(podAft.x + 0.024f, propAt.y, 0.f), strutHigh(strutLow.x, 0.3f, 0.f);
    const ParticleField::GridLiquid::Body propLocal = propeller(propR, 0.27f * propR, 3, 1.f, 1.5f * 2.f * boxHalf.x / float(res));
    const float                           propOmega = rpm * 2.f * math::PI / 60.f;
    const double                          kSpinFrom = 0.3, kSpinUp = 0.7;
    const auto                            propSpin  = [&](double t) {// rad/s, eased up from rest
        const double u = std::clamp((t - kSpinFrom) / kSpinUp, 0.0, 1.0);
        return float(double(propOmega) * u * u * (3.0 - 2.0 * u));
    };
    const auto propAngle = [&](double t) {// the turn so far: the spin-up's integral, then the full speed's
        const double u = std::clamp((t - kSpinFrom) / kSpinUp, 0.0, 1.0);
        return float(double(propOmega) * (kSpinUp * (u * u * u - 0.5 * u * u * u * u) + std::max(t - kSpinFrom - kSpinUp, 0.0)));
    };
    std::shared_ptr<Mesh> prop;// drawn, turned by the clock's tick with the body
    if (propScene) {
        addTable();
        auto paneMat = MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}
                                                            .color(Color(0xffffff))
                                                            .roughness(0.f)
                                                            .metalness(0.f)
                                                            .transmission(1.f)
                                                            .ior(1.5f)
                                                            .thickness(kPane)
                                                            .attenuationColor(Color(0xb8e8d8))
                                                            .attenuationDistance(0.25f));
        // The ends between the front and the back, 0.1 mm short of them: no two panes share a face.
        const float ix = boxHalf.x - kPaneInto, iz = boxHalf.z - kPaneInto, tall = 0.13f;
        const auto  pane = [&](float sx, float sy, float sz, float px, float py, float pz) {
            auto m = Mesh::create(BoxGeometry::create(sx, sy, sz), paneMat);
            m->position.set(boxCenter.x + px, py, boxCenter.z + pz);
            scene.add(m);
        };
        for (float sd : {-1.f, 1.f}) {
            pane(2.f * (ix + kPane), tall, kPane, 0.f, 0.5f * tall, sd * (iz + 0.5f * kPane));
            pane(kPane, tall, 2.f * iz - 0.0002f, sd * (ix + 0.5f * kPane), 0.5f * tall, 0.f);
        }
        auto trim = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.012f, 0.012f, 0.013f)).roughness(0.38f).metalness(0.f));
        const float ox = ix + kPane, oz = iz + kPane, tt = 0.003f, th = 0.012f;
        for (float sd : {-1.f, 1.f}) {
            auto a = Mesh::create(BoxGeometry::create(2.f * (ox + tt), th, tt), trim);
            a->position.set(boxCenter.x, 0.5f * th, boxCenter.z + sd * (oz + 0.5f * tt + 0.0002f));
            scene.add(a);
            auto b = Mesh::create(BoxGeometry::create(tt, th, 2.f * oz), trim);
            b->position.set(boxCenter.x + sd * (ox + 0.5f * tt + 0.0002f), 0.5f * th, boxCenter.z);
            scene.add(b);
        }

        auto paint = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.13f, 0.15f, 0.18f)).roughness(0.45f).metalness(0.f));
        auto pod   = Mesh::create(CapsuleGeometry::create(podR, podFore.x - podAft.x, 16, 48), paint);
        pod->rotation.z = -math::PI / 2.f;// its length (y) along x
        pod->position.copy((podAft + podFore) * 0.5f);
        scene.add(pod);
        auto strut = Mesh::create(CapsuleGeometry::create(strutR, strutHigh.y - strutLow.y, 16, 32), paint);
        strut->position.copy((strutLow + strutHigh) * 0.5f);
        scene.add(strut);

        // The propeller drawn with the body's own triangles.
        auto               geo = BufferGeometry::create();
        std::vector<float> pos;
        for (const auto& p : propLocal.positions) pos.insert(pos.end(), {p.x, p.y, p.z});
        geo->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        geo->setIndex(std::vector<unsigned int>(propLocal.indices.begin(), propLocal.indices.end()));
        geo->computeVertexNormals();
        prop = Mesh::create(geo, MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.80f, 0.56f, 0.30f)).roughness(0.3f).metalness(1.f)));
        prop->position.copy(propAt);
        scene.add(prop);
    }
    // A pine block, 3 x 1.5 x 3 cm, afloat 4.5 cm behind the propeller (0.9 cm of it under the water), where its jet
    // runs along the top: the water carries it off (Floater, posed every frame by the tick from the water's push).
    Floater               block(Vector3(0.015f, 0.0075f, 0.015f), 600.0);
    std::shared_ptr<Mesh> blockMesh;
    double                blockT = -1.0;// the time the block was last moved to
    VulkanRenderer::GridLiquidState blockState;
    if (propScene) {
        block.x.set(propAt.x - 0.045f, 0.08f - kPaneInto + block.half.y - 0.6f * 2.f * block.half.y, 0.f);
        blockMesh = Mesh::create(BoxGeometry::create(2.f * block.half.x, 2.f * block.half.y, 2.f * block.half.z),
                                 MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.78f, 0.6f, 0.42f)).roughness(0.7f).metalness(0.f)));
        blockMesh->position.copy(block.x);
        scene.add(blockMesh);
        if (fps < 120)
            std::fprintf(stderr, "note: the floating block wants frames of 1/240 s (--fps 240): at %d a second the water's "
                         "push, read a frame late, rocks it over\n", fps);
    }

    // ── the water ───────────────────────────────────────────────────────────
    auto  field = ParticleField::createGridLiquid(boxCenter, boxHalf, static_cast<std::uint32_t>(res),
                                                  glassSet ? 65'536u : 1'000'000u);
    auto& gl    = field->gridLiquid();
    gl.pressureIterations = static_cast<std::uint32_t>(iters);
    if (tension >= 0.f) gl.surfaceTension = tension;
    if (stepDt > 0.f) gl.stepDt = stepDt;
    if (corr >= 0.f) gl.densityCorrection = corr;
    // The whitewater (spray, foam, bubbles) is the field's own particles, drawn as its white sprites. In the glass the
    // bubbles the stream drives under are air in the water's mesh, under a millimetre across, and none is a sprite:
    // clean water's bubbles burst as they reach its top, and the stream throws up next to no spray. Made from slower
    // water than a tank's (the stream meets the water at 1.4 m/s).
    gl.whitewater.enabled          = white;
    field->billboardRepr().enabled = white && !glassSet;
    if (glassSet) {
        auto& ww            = gl.whitewater;
        ww.bubblesInSurface = true;
        ww.bubbleRadius     = 0.0006f;
        ww.speedMin         = 0.3f;
        ww.speedMax         = 1.5f;
    }
    using Fill = ParticleField::GridLiquid::Fill;
    double      ballT0 = 0.4;
    const float ballR = 0.11f, ballY0 = 0.95f;
    const bool  ballScene = sceneName == "ball";
    if (sceneName == "dam") {
        gl.fills.push_back(Fill{Vector3(x0, y0, z0), Vector3(x0 + 0.55f, y0 + 0.62f, z1), Vector3()});
        gl.fills.push_back(Fill{Vector3(x0 + 0.55f, y0, z0), Vector3(x1, y0 + 0.05f, z1), Vector3()});
    } else if (oceanScene) {
        // Nothing to fill: the box is the ocean's, open on every side and below, and fills itself from its surface.
        gl.colliders.resize(1);
        gl.colliders[0].a      = Vector3(rockAt.x, -1.5f, rockAt.z);
        gl.colliders[0].b      = Vector3(rockAt.x, 0.3f, rockAt.z);
        gl.colliders[0].radius = rockR;
    } else if (sceneName == "waves") {
        // Nothing to fill: the open ends make the tank a piece of a sea, which fills it below its surface.
    } else if (sceneName == "still") {
        gl.fills.push_back(Fill{Vector3(x0, y0, z0), Vector3(x1, y0 + 0.32f, z1), Vector3()});
    } else if (ballScene) {
        gl.fills.push_back(Fill{Vector3(x0, y0, z0), Vector3(x1, y0 + 0.32f, z1), Vector3()});
    } else if (sceneName == "jet") {
        gl.fills.push_back(Fill{Vector3(x0, y0, z0), Vector3(x1, y0 + 0.22f, z1), Vector3()});
        ParticleField::GridLiquid::Source s;
        s.position.set(x0 + 0.25f, y0 + 0.78f, 0.f);
        s.radius   = 0.035f;
        s.velocity.set(2.6f, -0.6f, 0.f);
        s.rate     = 0.009f;
        gl.sources.push_back(s);
    } else if (glassScene) {
        ParticleField::GridLiquid::Vessel v;
        v.position.set(0.f, 0.f, 0.f);
        v.profile   = glassProfile;
        v.thickness = glassWall;
        gl.vessels.push_back(v);
        // Eight rounds of smoothing, not two: at 1.5 mm cells the particles' bumps on still water are a fifth of a
        // millimetre high, and seen across the water at a low angle they read as ripples.
        gl.surfaceSmoothing = 8;
        // The carafe, the water's second vessel (posed every frame by the tick), a third of a litre in it at the start:
        // its inside under 5.4 cm as it stands on the table. The fill's box hugs that water (4.9 cm either side of its
        // axis): a fill takes 8 slots a cell of its box, and the cells outside the vessel keep theirs, dead.
        ParticleField::GridLiquid::Vessel c;
        c.position  = carafeRest;
        c.profile   = carafeProfile;
        c.thickness = carafeWall;
        gl.vessels.push_back(c);
        gl.fills.push_back(Fill{Vector3(carafeRest.x - 0.049f, 0.002f, -0.049f),
                                Vector3(carafeRest.x + 0.049f, 0.054f, 0.049f), Vector3(), 1});
    } else if (propScene) {
        // The water 8 cm deep, the pod and its strut, and the propeller (posed every frame by the tick).
        gl.fills.push_back(Fill{Vector3(x0, y0, z0), Vector3(x1, y0 + 0.08f, z1), Vector3()});
        gl.colliders.resize(2);
        gl.colliders[0].a      = podAft;
        gl.colliders[0].b      = podFore;
        gl.colliders[0].radius = podR;
        gl.colliders[1].a      = strutLow;
        gl.colliders[1].b      = strutHigh;
        gl.colliders[1].radius = strutR;
        gl.bodies.push_back(propLocal);
        gl.bodies.emplace_back();// the block (posed every frame by the tick)
        block.pose(gl.bodies.back());
        // An air stone 1 cm off the floor under the propeller's disc: its bubbles rise into the propeller and gather in
        // the water's vortices (Whitewater::Bubbler).
        gl.whitewater.bubbler.position.set(propAt.x + 0.004f, y0 + 0.01f, 0.f);
        gl.whitewater.bubbler.radius = 0.003f;
        gl.whitewater.bubbler.rate   = 1500.f;
        gl.surfaceSmoothing = 6;
    } else {
        std::fprintf(stderr, "unknown --scene %s (dam, ball, jet, still, waves, ocean, glass, prop)\n", sceneName.c_str());
        return 2;
    }
    if (ballScene) gl.colliders.resize(1);

    // The wave tank's sea: a regular wave train along +x over still water 0.35 m deep, linear theory's dispersion.
    const bool  waveScene = sceneName == "waves";
    const float waveLevel = y0 + 0.35f, waveAmp = 0.05f, waveK = 2.f * math::PI / 1.0f;
    const float waveOmega = std::sqrt(9.81f * waveK * std::tanh(waveK * 0.35f));
    const auto  waveHeight = [&](float x, double t) {
        return waveLevel + waveAmp * float(std::cos(double(waveK) * x - double(waveOmega) * t));
    };
    // The ocean scene's sea: its surface over the box, sampled from the FFT ocean every frame, and its dominant wave,
    // measured from the surface itself: its direction of travel the one along which the surface's rise best carries
    // its slope (-sum(dh/dt grad h)), its frequency the one whose orbit moves the water as fast as the surface rises
    // and falls (omega^2 = sum dh/dt^2 / sum (h - mean)^2: the rms orbital speed then is the rms vertical one, as in
    // deep water), deep water's k = omega^2 / g; starting from a fetch-limited sea's peak (JONSWAP) along the wind.
    std::vector<float> seaX, seaZ, seaPrev;
    // The peak of a fetch-limited sea (JONSWAP): f_p = 3.5 (g^2 / (U F))^(1/3) Hz, for the wind and fetch below.
    const float        seaOmega = 2.f * math::PI * 3.5f * std::cbrt(9.81f * 9.81f / (9.f * 20000.f));
    float              seaCx = std::cos(0.6f), seaCz = std::sin(0.6f);
    int                seaFrames = 0;
    double             seaLastT  = -1.0;
    if (oceanScene) {
        auto& oc      = gl.ocean;
        oc.openSides  = 31u;// the four sides, and the bottom, which breathes with the sea's long waves
        oc.band       = 10.f;
        oc.stillLevel = 0.f;
        oc.gx = oc.gz = 64;
        oc.height.assign(std::size_t(oc.gx) * oc.gz, 0.f);
        seaX.resize(oc.height.size());
        seaZ.resize(oc.height.size());

        for (std::uint32_t j = 0; j < oc.gz; ++j)
            for (std::uint32_t i = 0; i < oc.gx; ++i) {
                seaX[i + oc.gx * j] = x0 + (x1 - x0) * float(i) / float(oc.gx - 1);
                seaZ[i + oc.gx * j] = z0 + (z1 - z0) * float(j) / float(oc.gz - 1);
            }
        gl.maxParticles = 2'400'000;
    }
    if (waveScene) {
        auto& oc      = gl.ocean;
        oc.openSides  = 1u | 2u;
        oc.band       = 10.f;
        oc.stillLevel = waveLevel;
        oc.gx         = 129;
        oc.gz         = 2;
        oc.height.assign(std::size_t(oc.gx) * oc.gz, waveLevel);
        oc.dirX       = 1.f;
        oc.dirZ       = 0.f;
        oc.omega      = waveOmega;
        oc.wavenumber = waveK;
        gl.maxParticles = 2'000'000;
    }
    scene.add(field);

    auto ball = Mesh::create(SphereGeometry::create(ballR, 64, 40),
                             MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.82f, 0.16f, 0.08f)).roughness(0.3f).metalness(0.f)));
    if (ballScene) scene.add(ball);

    // The surface mesh, at a fixed capacity: each frame rewrites the live prefix and its draw range.
    constexpr std::size_t kCapVerts = 3'000'000;
    auto waterGeo = BufferGeometry::create();
    waterGeo->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(kCapVerts * 3, 0.f), 3));
    waterGeo->setAttribute("normal", FloatBufferAttribute::create(std::vector<float>(kCapVerts * 3, 0.f), 3));
    waterGeo->setDrawRange(0, 0);
    auto waterMat = MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}
                                                          .color(glassSet ? Color(0xf4fbfc) : Color(0xd4f0f4))
                                                          .roughness(glassSet ? 0.f : 0.03f)
                                                          .metalness(0.f)
                                                          .transmission(1.f)
                                                          .ior(1.333f)
                                                          .thickness(0.5f)
                                                          .attenuationColor(Color(0x2a8c9e))
                                                          .attenuationDistance(glassSet ? 6.f : 1.6f));
    // The tanks' surface is meshed on the device into a mesh of its own; the ocean's is read back and meshed here.
    const bool gpuSurface = !oceanScene && !points;
    auto       water      = gpuSurface ? field->createGridLiquidSurface(waterMat, 1'000'000)
                                       : Mesh::create(waterGeo, oceanScene ? ocean->material() : waterMat);
    water->frustumCulled = false;
    if (oceanScene) water->userData["threepp.oceanSurface"] = true;
    if (!points) scene.add(water);
    // What a frame draws is solved in it (the device surface) or in the frame before (the read-back one).
    const double drawLag = gpuSurface ? 0.0 : 1.0;

    // --points: the particles themselves, coloured by speed.
    constexpr std::size_t kCapPoints = 4'000'000;
    auto ptsGeo = BufferGeometry::create();
    ptsGeo->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(kCapPoints * 3, 0.f), 3));
    ptsGeo->setAttribute("color", FloatBufferAttribute::create(std::vector<float>(kCapPoints * 3, 0.f), 3));
    ptsGeo->setDrawRange(0, 0);
    auto ptsMat          = PointsMaterial::create();
    ptsMat->size         = 2.f;
    ptsMat->sizeAttenuation = false;
    ptsMat->vertexColors = true;
    auto pts             = Points::create(ptsGeo, ptsMat);
    pts->frustumCulled   = false;
    if (points) scene.add(pts);

    // ONE place the clock is read. The collider takes the ball at t (the solve this frame runs to t); the ball is
    // drawn at `shown`, the instant the surface on screen comes from.
    const auto tick = [&](double t, double shown) {
        if (ballScene) {
            const Track k = ballAt(t, ballT0, ballY0, ballR);
            auto&       c = gl.colliders[0];
            c.a = c.b  = k.position;
            c.radius   = ballR;
            c.velocity = k.velocity;
            ball->position.copy(ballAt(shown, ballT0, ballY0, ballR).position);
        }
        if (oceanScene) {
            auto& oc = gl.ocean;
            // The sea's long waves only (cascades 0 and 1): the ocean draws its fine cascade (under 9.3 m here) in the
            // shade, per pixel, on every surface marked as the sea's, this box's too; in the box's water as well it
            // would be counted twice, and where the box meets the ocean its edge would be finer than the ocean's.
            ocean->sampleHeights(seaX.data(), seaZ.data(), oc.height.data(), oc.height.size(), 0b011u);
            // The dominant wave, from how the surface moved since the last frame (smoothed over frames).
            const float dt = seaLastT >= 0.0 ? float(t - seaLastT) : 0.f;
            seaLastT       = t;
            if (seaPrev.size() == oc.height.size() && dt > 0.f) {
                const float dx = (x1 - x0) / float(oc.gx - 1), dz = (z1 - z0) / float(oc.gz - 1);
                double      mean = 0;
                for (float h : oc.height) mean += h;
                mean /= double(oc.height.size());
                double ax = 0, az = 0, hh = 0, tt = 0;
                for (std::uint32_t j = 1; j + 1 < oc.gz; ++j)
                    for (std::uint32_t i = 1; i + 1 < oc.gx; ++i) {
                        const std::size_t c  = i + std::size_t(oc.gx) * j;
                        const double      gx = (oc.height[c + 1] - oc.height[c - 1]) / (2.0 * dx);
                        const double      gz = (oc.height[c + oc.gx] - oc.height[c - oc.gx]) / (2.0 * dz);
                        const double      ht = (oc.height[c] - seaPrev[c]) / dt;
                        ax += ht * gx;
                        az += ht * gz;
                        tt += ht * ht;
                        hh += (oc.height[c] - mean) * (oc.height[c] - mean);
                    }
                const double al = std::sqrt(ax * ax + az * az);
                if (al > 1e-12) {
                    seaCx = 0.95f * seaCx + 0.05f * float(-ax / al);
                    seaCz = 0.95f * seaCz + 0.05f * float(-az / al);
                }
                // The surface's own rms frequency (sqrt(sum dh/dt^2 / sum h^2)) leans on the short waves; the water's
                // level over a box this size follows the long ones, near the spectrum's peak, so the orbit keeps the
                // peak's frequency (JONSWAP for this wind and fetch) and only the direction is measured.
                (void) tt;
                (void) hh;
            }
            seaPrev        = oc.height;
            const float dl = std::max(std::sqrt(seaCx * seaCx + seaCz * seaCz), 1e-6f);
            oc.dirX        = seaCx / dl;
            oc.dirZ        = seaCz / dl;
            oc.omega       = seaOmega;
            oc.wavenumber  = seaOmega * seaOmega / 9.81f;
            // The height mirror the samples come from fills over the first frames: the box starts again once it has.
            if (++seaFrames == 4) field->resetGridLiquid();
        }
        if (waveScene) {
            auto& oc = gl.ocean;
            for (std::uint32_t j = 0; j < oc.gz; ++j)
                for (std::uint32_t i = 0; i < oc.gx; ++i)
                    oc.height[i + std::size_t(oc.gx) * j] = waveHeight(x0 + (x1 - x0) * float(i) / float(oc.gx - 1), t);
        }
        if (glassScene) {
            // The carafe where it is now, drawn and as the water's vessel (the solver carries that there from the last
            // frame's pose, its wall pushing the water as it moves and tips).
            const Pose  pose = carafePose(t);
            const float tilt = math::degToRad(float(pose.tilt));
            auto&       v    = gl.vessels[1];
            v.position       = pose.foot;
            v.quaternion.setFromAxisAngle(Vector3(0.f, 0.f, 1.f), tilt);
            if (carafe) {
                carafe->rotation.z = tilt;
                carafe->position.copy(pose.foot);
            }
        }
        if (propScene) {
            // The propeller turned as far as it has by t, drawn and as the water's body, at the speed it turns then
            // (the solver carries it round its axis from the last frame's pose).
            const float ang = propAngle(t), c = std::cos(ang), s = std::sin(ang);
            auto&       b   = gl.bodies.front();
            for (std::size_t k = 0; k < propLocal.positions.size(); ++k) {
                const Vector3& q = propLocal.positions[k];
                b.positions[k]   = propAt + Vector3(q.x, c * q.y - s * q.z, s * q.y + c * q.z);
            }
            b.angularVelocity.set(propSpin(t), 0.f, 0.f);
            b.pivot = propAt;
            if (prop) prop->rotation.x = ang;
            // The block, moved from where the last frame left it by the water's push in that frame and its weight,
            // kept inside the tank, and posed for this one.
            if (t > blockT) {
                if (blockT >= 0.0 && renderer.readGridLiquid(*field, blockState) && blockState.bodyForce.size() >= 2) {
                    block.step(blockState.bodyForce[1], blockState.bodyTorque[1], gl.gravity, t - blockT);
                    // The panes' inner faces (the solver's box reaches kPaneInto into the glass).
                    block.walls(Vector3(x0 + kPaneInto, y0, z0 + kPaneInto), Vector3(x1 - kPaneInto, y1 + 0.05f, z1 - kPaneInto));
                }
                blockT = t;
                block.pose(gl.bodies[1]);
                blockMesh->position.copy(block.x);
                blockMesh->quaternion.copy(block.q);
            }
        }
        gl.time = t;
        renderer.setSimTime(t);
    };

    // After a frame's solve: the surface (or the particles) for the next frame to draw.
    VulkanRenderer::GridLiquidState state;
    constexpr float                 kEdgeBlend = 0.7f;// ocean: the box's surface meets the sea's over this, inside the hole
    std::vector<float>              edgeShift;
    std::vector<float>              tmpPos(kCapVerts * 3), tmpNrm(kCapVerts * 3);
    double                          meshMs = 0.0;
    const auto refresh = [&]() -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        if (gpuSurface) return true;// meshed on the device, nothing to read
        if (!renderer.readGridLiquid(*field, state, points)) return false;
        if (points) {
            auto&             p  = ptsGeo->getAttribute<float>("position")->array();
            auto&             c  = ptsGeo->getAttribute<float>("color")->array();
            const std::size_t n  = std::min<std::size_t>(state.particles, kCapPoints);
            std::size_t       live = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (state.positions[i * 4 + 3] < 0.f) continue;
                const float sp = std::sqrt(state.velocities[i * 3] * state.velocities[i * 3] +
                                           state.velocities[i * 3 + 1] * state.velocities[i * 3 + 1] +
                                           state.velocities[i * 3 + 2] * state.velocities[i * 3 + 2]);
                const float u  = std::clamp(sp / 3.f, 0.f, 1.f);
                for (int a = 0; a < 3; ++a) p[live * 3 + a] = state.positions[i * 4 + a];
                c[live * 3 + 0] = 0.1f + 0.9f * u;
                c[live * 3 + 1] = 0.35f + 0.5f * u;
                c[live * 3 + 2] = 1.f - 0.6f * u;
                ++live;
            }
            ptsGeo->getAttribute<float>("position")->needsUpdate();
            ptsGeo->getAttribute<float>("color")->needsUpdate();
            ptsGeo->setDrawRange(0, static_cast<int>(live));
        } else {
            auto& p = waterGeo->getAttribute<float>("position")->array();
            auto& q = waterGeo->getAttribute<float>("normal")->array();
            const auto& oc = gl.ocean;
            const auto  sea = [&](float x, float z) {
                // Bilinear over the sea's grid, which spans the box's x-z footprint.
                const float u = std::clamp((x - x0) / (x1 - x0), 0.f, 1.f) * float(oc.gx - 1);
                const float v = std::clamp((z - z0) / (z1 - z0), 0.f, 1.f) * float(oc.gz - 1);
                const auto  i = std::min(std::uint32_t(u), oc.gx - 2), j = std::min(std::uint32_t(v), oc.gz - 2);
                const float fu = u - float(i), fv = v - float(j);
                const auto  h  = [&](std::uint32_t a, std::uint32_t b) { return oc.height[a + std::size_t(oc.gx) * b]; };
                return (1 - fv) * ((1 - fu) * h(i, j) + fu * h(i + 1, j)) + fv * ((1 - fu) * h(i, j + 1) + fu * h(i + 1, j + 1));
            };
            float clipRect[4] = {0.f, 0.f, 0.f, 0.f};
            if (oceanScene) {
                // The ocean's hole meets the box's surface: the top of the water body in each column of cells, from
                // the bottom up (a drop in the air above it is not the surface), or the sea's where a column holds none.
                auto&     hole = ocean->holes[0];
                const int rx = state.resolution[0], ry = state.resolution[1], rz = state.resolution[2];
                hole.nx   = std::uint32_t(rx);
                hole.nz   = std::uint32_t(rz);
                hole.cell = state.cellSize;
                hole.x0   = state.boxMin.x + 0.5f * state.cellSize;
                hole.z0   = state.boxMin.z + 0.5f * state.cellSize;
                hole.heights.resize(std::size_t(rx) * rz);
                for (int k = 0; k < rz; ++k)
                    for (int i = 0; i < rx; ++i) {
                        const auto phi = [&](int y) { return state.surface[std::size_t(i) + std::size_t(rx) * (std::size_t(y) + std::size_t(ry) * k)]; };
                        float      h   = sea(hole.x0 + float(i) * hole.cell, hole.z0 + float(k) * hole.cell);
                        for (int y = 1; y < ry; ++y) {
                            const float b = phi(y - 1), a = phi(y);
                            if (b <= 0.f && a > 0.f) {
                                h = state.boxMin.y + (float(y) - 0.5f - b / (a - b)) * state.cellSize;
                                break;
                            }
                        }
                        hole.heights[std::size_t(i) + std::size_t(rx) * k] = h;
                    }
                // Over the last kEdgeBlend inside the hole the box's drawn surface is drawn to the sea's own height,
                // all the way at the hole's edge: there both meshes stand at the sea's level, whatever the box's water
                // does there (near the band it stands up to ~10 cm off the sea), and the ocean's margin outside has
                // nothing left to bridge. The shift is kept per column for the mesh's vertices (edgeShift).
                edgeShift.assign(std::size_t(rx) * rz, 0.f);
                for (int k = 0; k < rz; ++k)
                    for (int i = 0; i < rx; ++i) {
                        const float x   = hole.x0 + float(i) * hole.cell, z = hole.z0 + float(k) * hole.cell;
                        const float din = std::min(std::min(x - hole.minX, hole.maxX - x), std::min(z - hole.minZ, hole.maxZ - z));
                        const float s   = std::clamp(din / kEdgeBlend, 0.f, 1.f);
                        const float w   = 1.f - s * s * (3.f - 2.f * s);
                        const auto  c   = std::size_t(i) + std::size_t(rx) * k;
                        edgeShift[c]    = w * (sea(x, z) - hole.heights[c]);
                        hole.heights[c] += edgeShift[c];
                    }
                clipRect[0] = hole.minX;
                clipRect[1] = hole.minZ;
                clipRect[2] = hole.maxX;
                clipRect[3] = hole.maxZ;
            }
            const std::size_t n = meshSurface(state, gl.surfaceRadius * state.cellSize, p, q, kCapVerts,
                                              oceanScene ? clipRect : nullptr);
            if (oceanScene) {
                // Each vertex takes its column's shift (bilinear), and its normal the shift's slope: the surface
                // F(x, y - d(x, z), z) = 0 has the normal (n.x - n.y d_x, n.y, n.z - n.y d_z).
                const auto& hole  = ocean->holes[0];
                const auto  shift = [&](float x, float z) {
                    const float u = std::clamp((x - hole.x0) / hole.cell, 0.f, float(hole.nx - 1));
                    const float v = std::clamp((z - hole.z0) / hole.cell, 0.f, float(hole.nz - 1));
                    const auto  i = std::min(std::uint32_t(u), hole.nx - 2), j = std::min(std::uint32_t(v), hole.nz - 2);
                    const float fu = u - float(i), fv = v - float(j);
                    const auto  d  = [&](std::uint32_t a, std::uint32_t b) { return edgeShift[a + std::size_t(hole.nx) * b]; };
                    return (1 - fv) * ((1 - fu) * d(i, j) + fu * d(i + 1, j)) + fv * ((1 - fu) * d(i, j + 1) + fu * d(i + 1, j + 1));
                };
                const float e = hole.cell;
                for (std::size_t v = 0; v < n; ++v) {
                    const float x = p[v * 3], z = p[v * 3 + 2];
                    const float d = shift(x, z);
                    if (d == 0.f) continue;
                    const float dx = (shift(x + e, z) - shift(x - e, z)) / (2.f * e);
                    const float dz = (shift(x, z + e) - shift(x, z - e)) / (2.f * e);
                    p[v * 3 + 1] += d;
                    Vector3 nn(q[v * 3] - q[v * 3 + 1] * dx, q[v * 3 + 1], q[v * 3 + 2] - q[v * 3 + 1] * dz);
                    nn.normalize();
                    q[v * 3] = nn.x, q[v * 3 + 1] = nn.y, q[v * 3 + 2] = nn.z;
                }
            }
            waterGeo->getAttribute<float>("position")->needsUpdate();
            waterGeo->getAttribute<float>("normal")->needsUpdate();
            waterGeo->setDrawRange(0, static_cast<int>(n));
        }
        meshMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    };

    PerspectiveCamera camera(glassSet ? 30.f : 40.f, canvas.aspect(), glassSet ? 0.01f : 0.05f, oceanScene ? 4000.f : 200.f);
    camera.position.set(0.15f, 1.75f, 2.75f);
    if (oceanScene) camera.position.set(4.8f, 1.7f, 7.2f);
    if (glassScene) camera.position.set(-0.12f, 0.2f, 0.57f);
    if (propScene) camera.position.set(0.03f, 0.115f, 0.34f);
    if (cap.camPos) camera.position.copy(*cap.camPos);
    const Vector3 target = cap.camTarget.value_or(oceanScene   ? Vector3(0.2f, 0.f, 0.f)
                                                  : glassScene ? Vector3(0.062f, 0.12f, 0.f)
                                                  : propScene  ? Vector3(0.f, 0.06f, 0.f)
                                                               : Vector3(0.f, 0.3f, 0.f));
    camera.lookAt(target);
    if (glassScene) {
        // A photographer's depth of field: f/2.8 focused on the glass, the glass behind and the room soft.
        renderer.setCameraExposure(2.8f, 1.f / 100.f, 100.f);
        renderer.setFocusDistance(camera.position.distanceTo(Vector3(0.f, 0.07f, 0.f)));
        renderer.setDepthOfField(true);
    }
    if (propScene) {
        // Focused on the propeller at f/5.6: the tank sharp through, the room soft.
        renderer.setCameraExposure(5.6f, 1.f / 100.f, 100.f);
        renderer.setFocusDistance(camera.position.distanceTo(propAt));
        renderer.setDepthOfField(true);
    }
    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(s);
    });

    // The glass scene's camera through a film or a shot: from the three things at rest on the table, back for the pour
    // (the carafe reaches 26 cm), and in toward the filled glass as the carafe is put down. A cubic through these
    // views, still at both ends and wherever a coordinate turns back. --cam / --look hold it where they say, and the
    // window's camera is the mouse's.
    const bool movingCamera = glassScene && !cap.camPos && !cap.camTarget;
    const auto moveCamera   = [&](double t) {
        if (!movingCamera) return;
        struct View {
            double t;
            float  v[6];// the eye, and what it looks at
        };
        static constexpr View kViews[] = {{0.0, {-0.06f, 0.215f, 0.57f, 0.062f, 0.105f, 0.f}},
                                          {3.6, {-0.12f, 0.2f, 0.57f, 0.062f, 0.12f, 0.f}},
                                          {8.0, {-0.14f, 0.185f, 0.49f, 0.048f, 0.092f, 0.f}}};
        constexpr int         n        = 3;
        int                   k        = 0;
        while (k < n - 2 && t >= kViews[k + 1].t) ++k;
        const float d = float(kViews[k + 1].t - kViews[k].t);
        const float u = std::clamp(float(t - kViews[k].t) / d, 0.f, 1.f), u2 = u * u, u3 = u2 * u;
        float       out[6];
        for (int c = 0; c < 6; ++c) {
            const auto slope = [&](int i) {
                if (i == 0 || i == n - 1) return 0.f;
                const float a = kViews[i].v[c] - kViews[i - 1].v[c], b = kViews[i + 1].v[c] - kViews[i].v[c];
                return a * b <= 0.f ? 0.f : (a + b) / float(kViews[i + 1].t - kViews[i - 1].t);
            };
            out[c] = (2.f * u3 - 3.f * u2 + 1.f) * kViews[k].v[c] + (u3 - 2.f * u2 + u) * d * slope(k) +
                     (-2.f * u3 + 3.f * u2) * kViews[k + 1].v[c] + (u3 - u2) * d * slope(k + 1);
        }
        camera.position.set(out[0], out[1], out[2]);
        camera.lookAt(Vector3(out[3], out[4], out[5]));
        renderer.setFocusDistance(camera.position.distanceTo(Vector3(0.f, 0.07f, 0.f)));
    };

    const double kFrame = 1.0 / double(std::max(fps, 1));
    // The path trace (--pt): enough bounces for a ray through a glass and the water in it and out again (each face
    // a bounce), and fireflies clamped (the sun through the water onto the table).
    VulkanRenderer::PathTraceParams ptParams;
    ptParams.samplesPerFrame = 16;
    ptParams.maxBounces      = 16;
    ptParams.fireflyClamp    = 8.f;
    gl.maxStepsPerFrame = std::max<std::uint32_t>(8u, std::uint32_t(std::ceil(kFrame / gl.stepDt)) + 1u);

    if (probe) {
        double propRest = 0.0;// the water's push along x on the propeller before it turns
        // The solver's own numbers over the run: what it holds, how fast it moves, how much divergence the
        // projection leaves, where the water's top is.
        const int n = int(seconds * float(fps));
        for (int i = 0; i <= n; ++i) {
            tick(double(i) * kFrame, double(i) * kFrame);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
            if (i % 6 != 0) continue;
            if (!renderer.readGridLiquid(*field, state, true, true)) continue;
            if (glassScene) {
                // Where the water is: in the glass, in the carafe (each inside the outline its profile and its axis
                // close, the carafe's turned back by its tilt) or neither (in the stream, or spilled).
                const double  t    = double(i) * kFrame;
                const Pose    pose = carafePose(t);
                const float   tilt = math::degToRad(float(pose.tilt));
                const float   c = std::cos(tilt), sn = std::sin(tilt);
                const Vector3 foot   = pose.foot;
                const auto    inside = [](const std::vector<Vector2>& pr, float px, float py) {
                    const Vector2     top(0.f, pr.back().y);
                    const std::size_t m  = pr.size();
                    bool              in = false;
                    for (std::size_t k = 0; k <= m; ++k) {
                        const Vector2 a = k < m ? pr[k] : top;
                        const Vector2 b = k + 1 < m ? pr[k + 1] : (k + 1 == m ? top : pr[0]);
                        if ((a.y > py) != (b.y > py) && px < a.x + (b.x - a.x) * (py - a.y) / (b.y - a.y)) in = !in;
                    }
                    return in;
                };
                std::size_t inGlass = 0, inCarafe = 0, out = 0;
                double      glassSpeed = 0.0;
                for (std::uint32_t k = 0; k < state.particles; ++k) {
                    const float* p = &state.positions[k * 4];
                    if (p[3] < 0.f) continue;
                    const float qx = p[0] - foot.x, qy = p[1] - foot.y;
                    if (inside(glassProfile, std::hypot(p[0], p[2]), p[1])) {
                        ++inGlass;
                        const float* v = &state.velocities[k * 3];
                        glassSpeed += std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    } else if (inside(carafeProfile, std::hypot(c * qx + sn * qy, p[2]), -sn * qx + c * qy)) ++inCarafe;
                    else ++out;
                }
                // How level the glass's water is: its top's height (the drawn surface crossing zero, topmost under the
                // rim) in every column 2.5 cm or less from the axis, and their spread.
                double hs = 0.0, hss = 0.0;
                int    hn = 0;
                const int rx = state.resolution[0], ry = state.resolution[1], rz = state.resolution[2];
                for (int z = 0; z < rz; ++z)
                    for (int x = 0; x < rx; ++x) {
                        const float wx = state.boxMin.x + (x + 0.5f) * state.cellSize, wz = state.boxMin.z + (z + 0.5f) * state.cellSize;
                        if (std::hypot(wx, wz) > 0.025f) continue;
                        const int ytop = std::min(ry - 1, int((0.1f - state.boxMin.y) / state.cellSize));
                        for (int y = ytop; y > 0; --y) {
                            const float a = state.surface[x + rx * (y + ry * z)], b = state.surface[x + rx * (y - 1 + ry * z)];
                            if (a > 0.f && b <= 0.f) {
                                const double yy = state.boxMin.y + (y - 0.5 - b / (a - b)) * state.cellSize;
                                hs += yy;
                                hss += yy * yy;
                                ++hn;
                                break;
                            }
                        }
                    }
                const double hm = hn ? hs / hn : 0.0, hsd = hn ? std::sqrt(std::max(hss / hn - hm * hm, 0.0)) : 0.0;
                std::printf("[probe] t=%.3f carafe at %.1f degrees: particles in the glass %zu, in the carafe %zu, neither %zu; "
                            "the glass's water |v| %.4f m/s, its top %.4f m +- %.5f\n",
                            t, pose.tilt, inGlass, inCarafe, out, inGlass ? glassSpeed / double(inGlass) : 0.0, hm, hsd);
                continue;
            }
            if (propScene) {
                // The water the propeller drives, within its disc's radius of the axis: in the disc itself (a
                // centimetre either way, out from the hub) and 2 to 5 cm behind it, its mean speed along x (the jet's
                // way is -x) and its turn about the axis.
                double      sx[2] = {0.0, 0.0}, sw[2] = {0.0, 0.0};
                std::size_t sn[2] = {0, 0};
                for (std::uint32_t k = 0; k < state.particles; ++k) {
                    const float* p = &state.positions[k * 4];
                    if (p[3] < 0.f) continue;
                    const float dx = p[0] - propAt.x, dy = p[1] - propAt.y, dz = p[2] - propAt.z, r2 = dy * dy + dz * dz;
                    if (r2 > propR * propR) continue;
                    const int at = std::abs(dx) < 0.01f && r2 > 0.36f * propR * propR ? 0 : dx > -0.05f && dx < -0.02f ? 1 : -1;
                    if (at < 0) continue;
                    const float* v = &state.velocities[k * 3];
                    sx[at] += v[0];
                    if (r2 > 1e-6f) sw[at] += (dy * v[2] - dz * v[1]) / r2;
                    ++sn[at];
                }
                const double t  = double(i) * kFrame;
                const auto   mx = [&](int a) { return sn[a] ? sx[a] / double(sn[a]) : 0.0; };
                const auto   mw = [&](int a) { return sn[a] ? sw[a] / double(sn[a]) : 0.0; };
                std::printf("[probe] t=%.3f propeller at %.0f rpm: the water in its disc moves %+.3f m/s along x and turns at "
                            "%+.1f rad/s; 2-5 cm behind it %+.3f m/s and %+.1f rad/s\n",
                            t, double(propSpin(t)) * 60.0 / (2.0 * math::PI), mx(0), mw(0), mx(1), mw(1));
                // The water's push on it along +x past what it was before it turned (its hub's face against the pod
                // has no water on it, so even at rest the water's weight presses it onto the pod): its thrust; the
                // torque against its turn; and both as a propeller's coefficients (K_T = T / (rho n^2 D^4),
                // K_Q = Q / (rho n^2 D^5), n its turns a second).
                if (!state.bodyForce.empty()) {
                    if (propSpin(t) <= 0.f) propRest = state.bodyForce[0].x;
                    const double T = state.bodyForce[0].x - propRest, Q = -state.bodyTorque[0].x;
                    const double rev = double(propSpin(t)) / (2.0 * math::PI), D = 2.0 * double(propR);
                    const double q4  = 1000.0 * rev * rev * D * D * D * D;
                    std::printf("[probe] t=%.3f thrust %+.4f N (the push along x %+.4f N), torque against its turn %+.3e N m: "
                                "K_T %.3f, K_Q %.4f\n",
                                t, T, double(state.bodyForce[0].x), Q, q4 > 0.0 ? T / q4 : 0.0, q4 > 0.0 ? Q / (q4 * D) : 0.0);
                }
                // The block: where it is, how it moves, its tilt, and how near its corners come to the glass (the
                // panes' inner faces, kPaneInto inside the solver's box; negative: into the glass).
                float gap = 1.f;
                for (int k = 0; k < 8; ++k) {
                    const Vector3 c = block.x + Vector3(k & 1 ? block.half.x : -block.half.x, k & 2 ? block.half.y : -block.half.y,
                                                        k & 4 ? block.half.z : -block.half.z).applyQuaternion(block.q);
                    gap = std::min({gap, c.x - (x0 + kPaneInto), (x1 - kPaneInto) - c.x, c.z - (z0 + kPaneInto), (z1 - kPaneInto) - c.z});
                }
                std::printf("[probe] t=%.3f the block at (%+.4f, %.4f, %+.4f) m going (%+.3f, %+.3f, %+.3f) m/s, tilted %.1f deg, "
                            "%.2f mm from the glass\n",
                            t, double(block.x.x), double(block.x.y), double(block.x.z), double(block.v.x), double(block.v.y),
                            double(block.v.z), double(math::radToDeg(std::acos(std::clamp(Vector3(0.f, 1.f, 0.f).applyQuaternion(block.q).y, -1.f, 1.f)))),
                            double(gap) * 1000.0);
            }
            const int    rx = state.resolution[0], ry = state.resolution[1], rz = state.resolution[2];
            std::size_t  water = 0, live = 0;
            double       vmax = 0, vsum = 0, dmax = 0, dsum = 0, ytop = -1e9, ysum = 0;
            for (std::size_t c = 0; c < state.cells.size(); ++c) {
                if (state.cells[c] != 1u) continue;
                ++water;
                const double d = std::abs(state.divergence[c]);
                dmax = std::max(dmax, d);
                dsum += d;
            }
            for (std::uint32_t k = 0; k < state.particles; ++k) {
                if (state.positions[k * 4 + 3] < 0.f) continue;
                ++live;
                const double vx = state.velocities[k * 3], vy = state.velocities[k * 3 + 1], vz = state.velocities[k * 3 + 2];
                const double sp = std::sqrt(vx * vx + vy * vy + vz * vz);
                vmax = std::max(vmax, sp);
                vsum += sp;
                ytop = std::max(ytop, double(state.positions[k * 4 + 1]));
                ysum += state.positions[k * 4 + 1];
            }
            // The free surface's height along the tank's centre line (x), from the signed distance: where it crosses 0.
            double hmin = 1e9, hmax = -1e9;
            for (int x = 2; x < rx - 2; ++x) {
                const int z = rz / 2;
                for (int y = ry - 1; y > 0; --y) {
                    const float a = state.surface[x + rx * (y + ry * z)], b = state.surface[x + rx * (y - 1 + ry * z)];
                    if (a > 0.f && b <= 0.f) {
                        const double yy = state.boxMin.y + (y - 0.5 - b / (a - b)) * state.cellSize;
                        hmin = std::min(hmin, yy);
                        hmax = std::max(hmax, yy);
                        break;
                    }
                }
            }
            // The wave tank: the solved surface against the sea's own, along the centre line, inside the bands.
            double werr = 0.0;
            int    wn   = 0;
            if (waveScene) {
                const int z = rz / 2;
                for (int x = int(gl.ocean.band) + 2; x < rx - int(gl.ocean.band) - 2; ++x)
                    for (int y = ry - 1; y > 0; --y) {
                        const float a = state.surface[x + rx * (y + ry * z)], b = state.surface[x + rx * (y - 1 + ry * z)];
                        if (a > 0.f && b <= 0.f) {
                            const double yy = state.boxMin.y + (y - 0.5 - b / (a - b)) * state.cellSize;
                            werr += std::abs(yy - waveHeight(state.boxMin.x + (x + 0.5f) * state.cellSize, double(i) * kFrame));
                            ++wn;
                            break;
                        }
                    }
                if (wn > 0) std::printf("[probe] t=%.3f the wave's surface against the sea's: mean |error| %.4f m (amplitude %.3f)\n",
                                        double(i) * kFrame, werr / wn, double(waveAmp));
            }
            if (oceanScene) {
                // Every column of the box: where the surface crosses from water to air, against the sea's height
                // there (the grid the solver was given), in the band and inside it.
                const auto& oc = gl.ocean;
                double sb = 0, si = 0, ab = 0, ai = 0;
                int    nb = 0, ni = 0;
                for (int z = 0; z < rz; ++z)
                    for (int x = 0; x < rx; ++x) {
                        for (int y = ry - 1; y > 0; --y) {
                            const float a = state.surface[x + rx * (y + ry * z)], b = state.surface[x + rx * (y - 1 + ry * z)];
                            if (!(a > 0.f && b <= 0.f)) continue;
                            const double yy = state.boxMin.y + (y - 0.5 - b / (a - b)) * state.cellSize;
                            const float  wx = state.boxMin.x + (x + 0.5f) * state.cellSize, wz = state.boxMin.z + (z + 0.5f) * state.cellSize;
                            const float  u  = std::clamp((wx - x0) / (x1 - x0), 0.f, 1.f) * float(oc.gx - 1);
                            const float  v  = std::clamp((wz - z0) / (z1 - z0), 0.f, 1.f) * float(oc.gz - 1);
                            const auto   gi = std::min(std::uint32_t(u), oc.gx - 2), gj = std::min(std::uint32_t(v), oc.gz - 2);
                            const float  fu = u - float(gi), fv = v - float(gj);
                            const auto   h  = [&](std::uint32_t a2, std::uint32_t b2) { return oc.height[a2 + std::size_t(oc.gx) * b2]; };
                            const double sea = (1 - fv) * ((1 - fu) * h(gi, gj) + fu * h(gi + 1, gj)) + fv * ((1 - fu) * h(gi, gj + 1) + fu * h(gi + 1, gj + 1));
                            const int    edge = std::min(std::min(x, rx - 1 - x), std::min(z, rz - 1 - z));
                            const double d    = yy - sea;
                            if (edge < int(oc.band)) { sb += d; ab += std::abs(d); ++nb; }
                            else { si += d; ai += std::abs(d); ++ni; }
                            break;
                        }
                    }
                std::printf("[probe] t=%.3f box surface - sea: band mean %+.4f |%.4f| m, inside mean %+.4f |%.4f| m; wave omega %.2f rad/s dir (%.2f, %.2f)",
                            double(i) * kFrame, sb / std::max(nb, 1), ab / std::max(nb, 1), si / std::max(ni, 1),
                            ai / std::max(ni, 1), double(oc.omega), double(oc.dirX), double(oc.dirZ));
                std::putchar(10);
            }
            std::printf("[probe] t=%.3f water cells %zu, live %zu, |v| mean %.4f max %.3f m/s, |div| mean %.3f max %.2f 1/s, "
                        "y mean %.4f top %.4f, surface on the centre line %.4f..%.4f m\n",
                        double(i) * kFrame, water, live, vsum / std::max<std::size_t>(live, 1), vmax,
                        dsum / std::max<std::size_t>(water, 1), dmax, ysum / std::max<std::size_t>(live, 1), ytop, hmin, hmax);
        }
        return 0;
    }

    if (bench) {
        double ms = 0, gpu = 0;
        int    n  = 0;
        std::map<std::string, double> passMs;// the frame graph's passes, summed over the measured frames
        for (int i = 0; i < 180; ++i) {
            tick(double(i) * kFrame, std::max(double(i) - drawLag, 0.0) * kFrame);
            const auto t0 = std::chrono::steady_clock::now();
            canvas.animateOnce([&] { renderer.render(scene, camera); });
            if (i >= 60) {
                const auto t = renderer.lastFrameTimings();
                gpu += t.gpuTotalMs;
                for (const auto& p : t.passes) passMs[p.name] += p.gpuMs;
                ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ++n;
            }
        }
        renderer.readGridLiquid(*field, state, false);
        std::printf("[bench] %dx%dx%d cells, %u particles, %u sweeps, %u steps/frame: GPU frame %.2f ms, wall %.2f ms\n",
                    state.resolution[0], state.resolution[1], state.resolution[2], state.particles, gl.pressureIterations,
                    std::uint32_t(std::lround(kFrame / gl.stepDt)), gpu / n, ms / n);
        std::vector<std::pair<double, std::string>> top;
        for (const auto& [name, sum] : passMs) top.emplace_back(sum / n, name);
        std::sort(top.rbegin(), top.rend());
        for (std::size_t k = 0; k < std::min<std::size_t>(top.size(), 10); ++k)
            std::printf("[bench]   %-28s %6.2f ms\n", top[k].second.c_str(), top[k].first);
        return 0;
    }

    if (!filmDir.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(filmDir);
        const int n = int(seconds * float(fps));
        for (int i = 0; i <= n; ++i) {
            tick(double(i) * kFrame, std::max(double(i) - drawLag, 0.0) * kFrame);
            moveCamera(double(i) * kFrame);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
            if (i > 0) {
                char name[64];
                std::snprintf(name, sizeof(name), "f%05d.png", i - 1);
                if (ptSamples > 0) renderer.pathTraceToFile(scene, camera, fs::path(filmDir) / name, std::uint32_t(ptSamples), ptParams);
                else renderer.writeFramebuffer((fs::path(filmDir) / name).string());
            }
            refresh();
            if (i % 30 == 0) std::printf("[film] frame %d/%d, %u particles, surface %.1f ms\n", i, n, state.particles, meshMs);
        }
        std::printf("[film] %d frames -> %s\n", n, filmDir.c_str());
        return 0;
    }

    if (!shotPath.empty()) {
        // Run the water to shotT a frame at a time, then hold the clock (no more steps) so TAA settles on the
        // surface the last solve left.
        const int warm   = int(std::round(shotT / kFrame));
        const int settle = cap.frames.value_or(40);
        for (int i = 0; i <= warm + settle; ++i) {
            const int k = std::min(i, warm);
            tick(double(k) * kFrame, double(std::min(i, warm)) * kFrame);
            moveCamera(double(k) * kFrame);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
            if (i >= warm - 1) refresh();
        }
        if (ptSamples > 0) renderer.pathTraceToFile(scene, camera, shotPath, std::uint32_t(ptSamples), ptParams);
        else renderer.writeFramebuffer(shotPath);
        std::printf("[shot] %s (%s at t=%.2f s, %u particles, surface %.1f ms)\n", shotPath.c_str(), sceneName.c_str(),
                    double(shotT), state.particles, meshMs);
        return 0;
    }

    OrbitControls controls(camera, canvas);
    controls.target.copy(target);
    controls.update();
    Clock  clock;
    double simT = 0.0, lastT = 0.0;
    canvas.animate([&] {
        simT += std::min(clock.getDelta(), 0.05f);
        tick(simT, gpuSurface ? simT : lastT);
        lastT = simT;
        renderer.render(scene, camera);
        refresh();
    });
    return 0;
}
