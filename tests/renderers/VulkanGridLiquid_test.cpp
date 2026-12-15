// VulkanGridLiquid_test — what the grid liquid's bodies (ParticleField::GridLiquid::Body, shaders/liquid_body.comp) and
// its surface mesh (ParticleField::createGridLiquidSurface) must do. The bodies are measured on the solver's own state
// (VulkanRenderer::readGridLiquid) against the shapes' exact distances, the surface on the pixels it covers.
//
//   A  still torus   a torus tilted under still water, its mesh closed and wound counter-clockwise from outside: no
//                    particle lies inside its tube, the cells deep in the tube are the solid's, and the water fills
//                    the hole through it and the space round it (the inside counted down each column of voxels
//                    crosses the surface four times through a torus)
//   B  moving ball   a ball driven through the water at a cell a step: after every frame no particle lies inside
//                    it, and no particle is lost
//   C  drawn surface the water restarted with several times the surface: its first render covers what a later one
//                    does; restarted shallow again, nothing of the larger surface is left over it
//   D  turning paddle a flat blade turned 150 degrees a frame under still water (Body::angularVelocity): after every
//                    frame no particle lies inside it and none is lost, and the water round it turns its way
//   E  water's push  a ball held under still water, a box held half in it and two thin plates under it
//                    (GridLiquidState::bodyForce): each is pushed up by the weight of the water it puts aside
//                    (Archimedes), the ball and the box not sideways or round
//   F  floating board a pine board let go too high on still water, the water's to move (Body::mass), read at 30
//                    frames a second: it settles level with the share of it under the water its density gives
//   G  momentum      a plate rowed in a closed tank, under water and through the surface: the water gains what the
//                    solids' pushes (bodyForce, wallForce) and gravity give it, to a few percent of the plate's push
//   H  carried paddle  blades carried by a floating raft (Body::carrier) and rowed: it goes the way the stroke drives
//                    it, stays when the blades stay in the air, and the momentum of water, raft and walls balances
//   I  sorted twice  a dam of water run for a second, the solver moving its particles into their blocks' order on
//                    the way: run again, every slot holds the same particle bit for bit, and none is lost
//
// Every case prints its numbers before its verdict, so a failure says by how much. An argument runs only the cases
// it names: `VulkanGridLiquid_test B`.
//
// Plain exit-code program (not Catch2), like the other Vulkan tests here. Exits 42 (CTest "Skipped") when no Vulkan
// device is available.

#include "threepp/threepp.hpp"

#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::check;
    using vktest::kSkipCode;

    using State = VulkanRenderer::GridLiquidState;
    using Body  = ParticleField::GridLiquid::Body;

    struct Rig {
        Canvas&            canvas;
        VulkanRenderer&    renderer;
        Scene&             scene;
        PerspectiveCamera& camera;
        void               render() { canvas.animateOnce([&] { renderer.render(scene, camera); }); }
    };

    // A closed surface from a grid of (u, v) points, both directions wrapping (`poles` false: a torus) or u wrapping
    // between two poles (true: a ball), wound counter-clockwise seen from outside by the `outward` direction at each
    // triangle's centre.
    Body surface(int nu, int nv, bool poles, const std::function<Vector3(float, float)>& at,
                 const std::function<Vector3(const Vector3&)>& outward) {
        Body b;
        const auto id = [&](int i, int j) { return std::uint32_t(((i % nu) + nu) % nu + nu * j); };
        const int  rows = poles ? nv - 1 : nv;// the ball's rows lie between its poles
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < nu; ++i) {
                const float u = 2.f * math::PI * float(i) / float(nu);
                const float v = poles ? math::PI * float(j + 1) / float(nv) : 2.f * math::PI * float(j) / float(nv);
                b.positions.push_back(at(u, v));
            }
        const auto tri = [&](std::uint32_t a, std::uint32_t c, std::uint32_t d) {
            const Vector3 &pa = b.positions[a], &pc = b.positions[c], &pd = b.positions[d];
            const Vector3  n  = Vector3().subVectors(pc, pa).cross(Vector3().subVectors(pd, pa));
            const Vector3  m  = (pa + pc + pd) * (1.f / 3.f);
            if (n.dot(outward(m)) >= 0.f) b.indices.insert(b.indices.end(), {a, c, d});
            else b.indices.insert(b.indices.end(), {a, d, c});
        };
        for (int j = 0; j + 1 < rows || (!poles && j < rows); ++j)
            for (int i = 0; i < nu; ++i) {
                const std::uint32_t a = id(i, j), c = id(i + 1, j), d = id(i + 1, (j + 1) % rows), e = id(i, (j + 1) % rows);
                tri(a, c, d);
                tri(a, d, e);
            }
        if (poles) {
            const auto north = std::uint32_t(b.positions.size()), south = north + 1;
            b.positions.push_back(at(0.f, 0.f));
            b.positions.push_back(at(0.f, math::PI));
            for (int i = 0; i < nu; ++i) {
                tri(north, id(i, 0), id(i + 1, 0));
                tri(south, id(i, rows - 1), id(i + 1, rows - 1));
            }
        }
        return b;
    }

    // A box, its half-extents `half` about the origin: 8 corners, 12 triangles, wound counter-clockwise from outside.
    Body boxBody(const Vector3& half) {
        Body b;
        for (int k = 0; k < 8; ++k)
            b.positions.emplace_back(k & 1 ? half.x : -half.x, k & 2 ? half.y : -half.y, k & 4 ? half.z : -half.z);
        const int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
        for (const auto& f : faces) {
            const std::uint32_t q[4] = {std::uint32_t(f[0]), std::uint32_t(f[1]), std::uint32_t(f[2]), std::uint32_t(f[3])};
            for (const auto& t : {std::array<std::uint32_t, 3>{q[0], q[1], q[2]}, std::array<std::uint32_t, 3>{q[0], q[2], q[3]}}) {
                const Vector3 &pa = b.positions[t[0]], &pc = b.positions[t[1]], &pd = b.positions[t[2]];
                const Vector3  n  = Vector3().subVectors(pc, pa).cross(Vector3().subVectors(pd, pa));
                if (n.dot(pa + pc + pd) >= 0.f) b.indices.insert(b.indices.end(), {t[0], t[1], t[2]});
                else b.indices.insert(b.indices.end(), {t[0], t[2], t[1]});
            }
        }
        return b;
    }

    // A tank of still water (the box's bottom three quarters), `res` cells along its 0.2 m side.
    std::shared_ptr<ParticleField> tank(Rig& rig, std::uint32_t res, float stepDt) {
        auto  field = ParticleField::createGridLiquid(Vector3(0.f, 0.1f, 0.f), Vector3(0.1f, 0.1f, 0.1f), res, 1024u);
        auto& gl    = field->gridLiquid();
        gl.stepDt           = stepDt;
        gl.maxStepsPerFrame = 64;
        gl.maxParticles     = res * res * res * 8;
        gl.whitewater.enabled = false;
        gl.fills.push_back({Vector3(-0.1f, 0.f, -0.1f), Vector3(0.1f, 0.15f, 0.1f), Vector3()});
        rig.scene.add(field);
        return field;
    }

    struct Tally {
        std::size_t live = 0, inside = 0;// live particles, and those deeper than the tolerance inside the shape
        double      deepest = 0.0;       // m, the deepest of them
    };
    Tally tally(const State& s, const std::function<float(const Vector3&)>& sdf, float tolerance) {
        Tally t;
        for (std::uint32_t k = 0; k < s.particles; ++k) {
            if (s.positions[4 * k + 3] < 0.f) continue;
            ++t.live;
            const float d = sdf(Vector3(s.positions[4 * k], s.positions[4 * k + 1], s.positions[4 * k + 2]));
            if (d < -tolerance) {
                ++t.inside;
                t.deepest = std::max(t.deepest, double(-d));
            }
        }
        return t;
    }

    void caseStillTorus(Rig& rig) {
        std::printf("\nA  still torus\n");
        constexpr std::uint32_t kRes = 64;
        const float             h    = 0.2f / float(kRes);
        auto                    field = tank(rig, kRes, 1.f / 240.f);
        auto&                   gl    = field->gridLiquid();
        // Major radius 4 cm, tube 1.5 cm, centred 7 cm up and turned 30 degrees about x.
        const Vector3    centre(0.f, 0.07f, 0.f);
        const float      R = 0.04f, r = 0.015f, tilt = math::degToRad(30.f), ct = std::cos(tilt), st = std::sin(tilt);
        const auto       toWorld = [&](const Vector3& q) { return centre + Vector3(q.x, ct * q.y - st * q.z, st * q.y + ct * q.z); };
        const auto       toLocal = [&](const Vector3& w) {
            const Vector3 p = w - centre;
            return Vector3(p.x, ct * p.y + st * p.z, -st * p.y + ct * p.z);
        };
        const auto sdf = [&](const Vector3& w) {
            const Vector3 q = toLocal(w);
            return std::hypot(std::hypot(q.x, q.z) - R, q.y) - r;
        };
        gl.bodies.push_back(surface(
                96, 32, false,
                [&](float u, float v) {
                    return toWorld(Vector3((R + r * std::cos(v)) * std::cos(u), r * std::sin(v), (R + r * std::cos(v)) * std::sin(u)));
                },
                [&](const Vector3& m) {
                    const Vector3 q = toLocal(m);
                    const float   l = std::hypot(q.x, q.z);
                    return toWorld(q - Vector3(q.x / l * R, 0.f, q.z / l * R)) - centre;
                }));
        std::printf("  the torus: %zu vertices, %zu triangles; cells of %.2f mm\n", gl.bodies[0].positions.size(),
                    gl.bodies[0].indices.size() / 3, double(h) * 1000.0);

        gl.time = 0.0;
        rig.render();// starts the clock
        for (int f = 1; f <= 15; ++f) {
            gl.time = f / 30.0;
            rig.render();
        }
        State s;
        if (!rig.renderer.readGridLiquid(*field, s, true, true)) {
            check(false, "A: the solver's state could not be read");
            rig.scene.remove(*field);
            return;
        }
        const Tally t = tally(s, sdf, 0.25f * h);
        std::printf("  %zu live particles, %zu more than a quarter cell inside the tube (deepest %.2f mm)\n", t.live, t.inside,
                    t.deepest * 1000.0);
        check(t.live > 0 && t.inside == 0, "A: no particle lies inside the tube");

        // The cells: deep in the tube the solid's, clear of it and under the water the water's, the hole through it
        // too (its middle is R - r from the tube).
        std::size_t deep = 0, deepSolid = 0, clear = 0, clearWater = 0, hole = 0, holeWater = 0;
        const int   rx = s.resolution[0], ry = s.resolution[1], rz = s.resolution[2];
        for (int z = 0; z < rz; ++z)
            for (int y = 0; y < ry; ++y)
                for (int x = 0; x < rx; ++x) {
                    const Vector3 w = s.boxMin + Vector3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f) * s.cellSize;
                    const auto    kind = s.cells[x + rx * (y + ry * z)];
                    const float   d    = sdf(w);
                    if (d < -0.75f * h) {
                        ++deep;
                        deepSolid += kind == 2u;
                    } else if (d > 1.5f * h && w.y < 0.15f - 3.f * h && w.y > 2.f * h) {
                        ++clear;
                        clearWater += kind == 1u;
                        const Vector3 q = toLocal(w);
                        if (std::hypot(q.x, q.z) < R - r - 1.5f * h && std::abs(q.y) < r) ++hole, holeWater += kind == 1u;
                    }
                }
        std::printf("  cells deep in the tube: %zu, the solid's %zu; clear of it under the water: %zu, water %zu; in the "
                    "hole: %zu, water %zu\n", deep, deepSolid, clear, clearWater, hole, holeWater);
        check(deep > 0 && deepSolid == deep, "A: every cell deep in the tube is the solid's");
        check(hole > 0 && holeWater == hole, "A: the hole through the torus is water");
        check(clear > 0 && double(clearWater) >= 0.999 * double(clear), "A: the water round the torus is water (99.9 %)");
        rig.scene.remove(*field);
        rig.render();
    }

    void caseMovingBall(Rig& rig) {
        std::printf("\nB  moving ball\n");
        constexpr std::uint32_t kRes = 64;
        const float             h = 0.2f / float(kRes), stepDt = 1.f / 480.f;
        auto                    field = tank(rig, kRes, stepDt);
        auto&                   gl    = field->gridLiquid();
        // 2 cm across, driven along x at a cell a step (1.5 m/s), 7 cm up, from one side of the tank to the other.
        const float  rad = 0.02f, speed = h / stepDt;
        const auto   centreAt = [&](double t) { return Vector3(-0.06f + speed * float(std::max(t - 0.2, 0.0)), 0.07f, 0.01f); };
        const Body   unit     = surface(48, 24, true,
                                        [&](float u, float v) {
                                      return Vector3(std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u));
                                  },
                                        [](const Vector3& m) { return m; });
        const auto pose = [&](double t) {
            const Vector3 c = centreAt(t);
            auto&         b = gl.bodies.front();
            for (std::size_t k = 0; k < unit.positions.size(); ++k) b.positions[k] = c + unit.positions[k] * rad;
        };
        gl.bodies.push_back(unit);
        pose(0.0);
        gl.time = 0.0;
        rig.render();
        std::size_t first = 0, worst = 0;
        double      deepest = 0.0;
        bool        read    = true;
        // Still for 0.2 s, then across for 0.067 s: 10 cm, its far side still 4 cm from the wall.
        for (int f = 1; f <= 8; ++f) {
            const double t = f / 30.0;
            pose(t);
            gl.time = t;
            rig.render();
            State s;
            if (!rig.renderer.readGridLiquid(*field, s, true, false)) {
                read = false;
                break;
            }
            const Vector3 c     = centreAt(t);
            const Tally   tl    = tally(s, [&](const Vector3& w) { return w.distanceTo(c) - rad; }, 0.5f * h);
            if (f == 1) first = tl.live;
            worst   = std::max(worst, tl.inside);
            deepest = std::max(deepest, tl.deepest);
            std::printf("  t %.3f s, ball at x %+.3f: %zu live, %zu more than half a cell inside (deepest %.2f mm)\n", t, double(c.x),
                        tl.live, tl.inside, tl.deepest * 1000.0);
            if (tl.live != first) {
                check(false, "B: no particle is lost (" + std::to_string(tl.live) + " live, " + std::to_string(first) + " at first)");
                read = false;
                break;
            }
        }
        check(read, "B: the solver's state was read every frame and no particle was lost");
        check(worst == 0, "B: after every frame no particle lies inside the moving ball");
        rig.scene.remove(*field);
        rig.render();
    }

    void caseDrawnSurface(Rig& rig) {
        std::printf("\nC  drawn surface\n");
        auto  field = tank(rig, 64, 1.f / 240.f);
        auto& gl    = field->gridLiquid();
        // Unlit white water before black: a pixel is the water's or it is not.
        auto material   = MeshBasicMaterial::create();
        material->color = Color(1.f, 1.f, 1.f);
        auto water      = field->createGridLiquidSurface(material, 300'000);
        rig.scene.add(water);
        const auto background = rig.scene.background;
        const auto eye        = rig.camera.position;
        rig.scene.background  = Color(0.f, 0.f, 0.f);
        rig.camera.position.set(0.12f, 0.2f, 0.34f);
        rig.camera.lookAt(Vector3(0.f, 0.07f, 0.f));

        // A shallow pool, and a deeper one with twelve blocks of water hung over it: several times the surface.
        using Fill = ParticleField::GridLiquid::Fill;
        const std::vector<Fill> low{{Vector3(-0.1f, 0.f, -0.1f), Vector3(0.1f, 0.03f, 0.1f), Vector3()}};
        std::vector<Fill>       many{{Vector3(-0.1f, 0.f, -0.1f), Vector3(0.1f, 0.05f, 0.1f), Vector3()}};
        gl.fills = low;
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 2; ++y)
                for (int z = 0; z < 2; ++z) {
                    const Vector3 c(-0.06f + 0.06f * float(x), 0.095f + 0.055f * float(y), -0.045f + 0.09f * float(z));
                    many.push_back({c - Vector3(0.016f, 0.016f, 0.016f), c + Vector3(0.016f, 0.016f, 0.016f), Vector3()});
                }

        // The pixels the water covers after `held` renders on the same clock and then one more with no history.
        const auto capture = [&](int held) {
            for (int i = 0; i < held; ++i) rig.render();
            rig.renderer.resetTemporalHistory();
            rig.render();
            const auto        rgb = rig.renderer.readRGBPixels();
            std::vector<char> m(rgb.size() / 3);
            for (std::size_t p = 0; p < m.size(); ++p) m[p] = rgb[3 * p] > 128;
            return m;
        };
        const auto covered = [](const std::vector<char>& m) { return std::size_t(std::count(m.begin(), m.end(), char(1))); };
        const auto differ  = [](const std::vector<char>& a, const std::vector<char>& b) {
            std::size_t n = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
            for (std::size_t p = 0; p < std::min(a.size(), b.size()); ++p) n += a[p] != b[p];
            return n;
        };

        gl.time = 0.0;
        rig.render();
        for (int f = 1; f <= 6; ++f) {
            gl.time = f / 30.0;
            rig.render();
        }
        const auto before = capture(0);

        // The water restarted as the many blocks: the first render of it, and the same after three more.
        gl.fills = many;
        field->resetGridLiquid();
        gl.time           = 1.0;
        const auto first  = capture(0);
        const auto later  = capture(3);
        std::printf("  the shallow pool covers %zu pixels; the blocks %zu at their first render, %zu after three more, %zu "
                    "differ\n", covered(before), covered(first), covered(later), differ(first, later));
        check(covered(later) > covered(before) + covered(before) / 4, "C: the blocks of water are in view");
        check(differ(first, later) <= covered(later) / 100, "C: the first render of a surface grown at once is whole");

        // And back to the shallow pool: nothing of the larger surface is left over it.
        gl.fills = low;
        field->resetGridLiquid();
        gl.time          = 2.0;
        const auto again = capture(0);
        std::printf("  the shallow pool again covers %zu pixels, %zu differ from before\n", covered(again), differ(again, before));
        check(differ(again, before) <= covered(before) / 20, "C: a surface shrunk at once leaves nothing behind");

        rig.scene.background = background;
        rig.camera.position.copy(eye);
        rig.camera.lookAt(Vector3(0.f, 0.1f, 0.f));
        rig.scene.remove(*water);
        rig.scene.remove(*field);
        rig.render();
    }

    void caseTurningPaddle(Rig& rig) {
        std::printf("\nD  turning paddle\n");
        constexpr std::uint32_t kRes = 64;
        const float             h     = 0.2f / float(kRes);
        auto                    field = tank(rig, kRes, 1.f / 240.f);
        auto&                   gl    = field->gridLiquid();
        // A flat blade 8 cm long, 2.4 cm tall and 6 mm thick (two cells), 7 cm up, turned about the upright through its
        // middle at 12.5 turns a second from 0.1 s: 150 degrees a frame at 30 fps, its tips at 3.1 m/s. In straight
        // lines from frame to frame its tips would pass a quarter of its length from the axis midway, moving more
        // across their circle than round it: on the same steps the water in its reach then turned at 10 to 15 rad/s,
        // against 31 to 45 carried round its arcs.
        const Vector3 centre(0.f, 0.07f, 0.f), half(0.04f, 0.012f, 0.003f);
        const float   rate = 12.5f * 2.f * math::PI;
        const Body    unit = boxBody(half);
        const auto    angleAt = [&](double t) { return float(double(rate) * std::max(t - 0.1, 0.0)); };
        const auto    pose    = [&](double t) {
            const float a = angleAt(t), c = std::cos(a), s = std::sin(a);// about +y: x to -z
            auto&       b = gl.bodies.front();
            for (std::size_t k = 0; k < unit.positions.size(); ++k) {
                const Vector3& q = unit.positions[k];
                b.positions[k]   = centre + Vector3(c * q.x + s * q.z, q.y, -s * q.x + c * q.z);
            }
            b.angularVelocity.set(0.f, t > 0.1 ? rate : 0.f, 0.f);
            b.pivot = centre;
        };
        // The blade's own distance at the angle it stands at.
        const auto sdf = [&](const Vector3& w, float a) {
            const Vector3 p = w - centre;
            const float   c = std::cos(a), s = std::sin(a);
            const Vector3 q(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
            const Vector3 d(std::abs(q.x) - half.x, std::abs(q.y) - half.y, std::abs(q.z) - half.z);
            const Vector3 o(std::max(d.x, 0.f), std::max(d.y, 0.f), std::max(d.z, 0.f));
            return o.length() + std::min(std::max(d.x, std::max(d.y, d.z)), 0.f);
        };
        gl.bodies.push_back(unit);
        pose(0.0);
        gl.time = 0.0;
        rig.render();
        std::size_t first = 0, worst = 0;
        double      deepest = 0.0, turn = 0.0;
        bool        read    = true;
        // Still for 0.1 s, then turning for 0.3 s: three and three quarter turns.
        for (int f = 1; f <= 12; ++f) {
            const double t = f / 30.0;
            pose(t);
            gl.time = t;
            rig.render();
            State s;
            if (!rig.renderer.readGridLiquid(*field, s, true, false)) {
                read = false;
                break;
            }
            const float a  = angleAt(t);
            const Tally tl = tally(s, [&](const Vector3& w) { return sdf(w, a); }, 0.5f * h);
            if (f == 1) first = tl.live;
            worst   = std::max(worst, tl.inside);
            deepest = std::max(deepest, tl.deepest);
            // The water within the blade's reach, its mean turn about the axis (rad/s, +y the blade's way).
            double      sum = 0.0;
            std::size_t n   = 0;
            for (std::uint32_t k = 0; k < s.particles; ++k) {
                if (s.positions[4 * k + 3] < 0.f) continue;
                const float x = s.positions[4 * k] - centre.x, y = s.positions[4 * k + 1] - centre.y,
                            z = s.positions[4 * k + 2] - centre.z;
                const float r2 = x * x + z * z;
                if (r2 > half.x * half.x || r2 < 1e-6f || std::abs(y) > half.y) continue;
                sum += double(z * s.velocities[3 * k] - x * s.velocities[3 * k + 2]) / double(r2);
                ++n;
            }
            turn = n ? sum / double(n) : 0.0;
            std::printf("  t %.3f s, blade at %4.0f deg: %zu live, %zu more than half a cell inside (deepest %.2f mm); the "
                        "water in its reach turns at %.1f rad/s\n",
                        t, double(math::radToDeg(std::fmod(a, 2.f * math::PI))), tl.live, tl.inside, tl.deepest * 1000.0, turn);
            if (tl.live != first) {
                check(false, "D: no particle is lost (" + std::to_string(tl.live) + " live, " + std::to_string(first) + " at first)");
                read = false;
                break;
            }
        }
        check(read, "D: the solver's state was read every frame and no particle was lost");
        check(worst == 0, "D: after every frame no particle lies inside the turning blade");
        check(turn > 0.25 * double(rate), "D: the water in the blade's reach turns its way, at a quarter of its rate or more");
        rig.scene.remove(*field);
        rig.render();
    }

    void caseWaterPush(Rig& rig) {
        std::printf("\nE  water's push\n");
        constexpr std::uint32_t kRes = 64;
        auto                    field = tank(rig, kRes, 1.f / 240.f);
        auto&                   gl    = field->gridLiquid();
        // A ball 4 cm across held 7 cm up (its top 6 cm under the water), and a box 4 cm on a side held with its middle
        // at the water's top, 15 cm up; each body's pivot its middle.
        const Vector3 ballAt(-0.04f, 0.07f, 0.f), boxAt(0.05f, 0.15f, 0.f);
        const float   rad = 0.02f, side = 0.04f;
        Body          ball = surface(
                64, 32, true,
                [&](float u, float v) { return ballAt + Vector3(std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u)) * rad; },
                [&](const Vector3& m) { return m - ballAt; });
        ball.pivot = ballAt;
        Body box   = boxBody(Vector3(0.5f * side, 0.5f * side, 0.5f * side));
        for (auto& p : box.positions) p += boxAt;
        box.pivot = boxAt;
        gl.bodies.push_back(ball);
        gl.bodies.push_back(box);
        // Two thin plates held under water beside them, 3.2 and 2 cells thick, 4 x 5 cm.
        const float   thin[2]{0.01f, 0.00625f};
        const Vector3 thinAt[2]{{0.005f, 0.07f, 0.f}, {-0.012f, 0.07f, 0.055f}};
        for (int k = 0; k < 2; ++k) {
            Body plate = boxBody(Vector3(0.5f * thin[k], 0.02f, 0.025f));
            for (auto& q : plate.positions) q += thinAt[k];
            plate.pivot = thinAt[k];
            gl.bodies.push_back(plate);
        }
        // The ball's volume, from its own triangles.
        double vBall = 0.0;
        for (std::size_t k = 0; k + 2 < ball.indices.size(); k += 3) {
            const Vector3 &a = ball.positions[ball.indices[k]], &b = ball.positions[ball.indices[k + 1]], &c = ball.positions[ball.indices[k + 2]];
            vBall += double(a.dot(Vector3(b).cross(c))) / 6.0;
        }

        gl.time = 0.0;
        rig.render();
        for (int f = 1; f <= 20; ++f) {
            gl.time = f / 30.0;
            rig.render();
        }
        State s;
        if (!rig.renderer.readGridLiquid(*field, s) || s.bodyForce.size() != 4) {
            check(false, "E: the water's push on the bodies could be read");
            rig.scene.remove(*field);
            return;
        }
        // The water's top, clear of the box by a centimetre: where the surface crosses zero in each column.
        double level = 0.0;
        int    n     = 0;
        const int rx = s.resolution[0], ry = s.resolution[1], rz = s.resolution[2];
        for (int z = 2; z < rz - 2; ++z)
            for (int x = 2; x < rx - 2; ++x) {
                const float wx = s.boxMin.x + (float(x) + 0.5f) * s.cellSize, wz = s.boxMin.z + (float(z) + 0.5f) * s.cellSize;
                if (std::abs(wx - boxAt.x) < 0.5f * side + 0.01f && std::abs(wz - boxAt.z) < 0.5f * side + 0.01f) continue;
                for (int y = ry - 1; y > 0; --y) {
                    const float a = s.surface[x + rx * (y + ry * z)], b = s.surface[x + rx * (y - 1 + ry * z)];
                    if (a > 0.f && b <= 0.f) {
                        level += s.boxMin.y + (float(y) - 0.5f - b / (a - b)) * s.cellSize;
                        ++n;
                        break;
                    }
                }
            }
        level = n ? level / n : 0.0;
        const double rhoG = 1000.0 * 9.81;
        const double ballUp = rhoG * vBall, boxUp = rhoG * double(side) * double(side) * (level - double(boxAt.y - 0.5f * side));
        const Vector3 fb = s.bodyForce[0], fx = s.bodyForce[1], tb = s.bodyTorque[0], tx = s.bodyTorque[1];
        std::printf("  the ball: pushed (%+.4f, %+.4f, %+.4f) N, the weight of the water it puts aside %.4f N; torque %.2e N m\n",
                    double(fb.x), double(fb.y), double(fb.z), ballUp, double(tb.length()));
        std::printf("  the box: the water's top %.4f m; pushed (%+.4f, %+.4f, %+.4f) N, the weight of the water it puts "
                    "aside %.4f N; torque %.2e N m\n",
                    level, double(fx.x), double(fx.y), double(fx.z), boxUp, double(tx.length()));
        check(std::abs(fb.y - ballUp) < 0.03 * ballUp, "E: the ball is pushed up by the weight of the water it puts aside (3 %)");
        check(std::abs(fx.y - boxUp) < 0.05 * boxUp, "E: the box half in the water is pushed up by the water it puts aside (5 %)");
        check(std::hypot(fb.x, fb.z) < 0.03 * ballUp && std::hypot(fx.x, fx.z) < 0.03 * boxUp, "E: neither is pushed sideways");
        check(tb.length() < 0.02 * ballUp * rad && tx.length() < 0.02 * boxUp * side, "E: neither is turned");
        for (int k = 0; k < 2; ++k) {
            const double up = rhoG * double(thin[k]) * 0.04 * 0.05, got = double(s.bodyForce[2 + k].y);
            std::printf("  a plate %.1f cells thick: pushed up %.4f N, the weight of the water it puts aside %.4f N\n",
                        double(thin[k] / s.cellSize), got, up);
            check(std::abs(got - up) < 0.04 * up, "E: a thin plate is pushed up by the weight of the water it puts aside (4 %)");
        }
        rig.scene.remove(*field);
        rig.render();
    }

    void caseFloatingBoard(Rig& rig) {
        std::printf("\nF  floating board\n");
        constexpr std::uint32_t kRes = 64;
        auto                    field = tank(rig, kRes, 1.f / 240.f);
        auto&                   gl    = field->gridLiquid();
        // A pine board 6 x 2 x 6 cm, 600 kg/m^3: afloat, 1.2 cm of it under the water (15 cm deep). Let go level over
        // the middle with 0.4 cm under, the water's to move (Body::mass), read at 30 frames a second: moved by the
        // host a frame at a time by the push read a frame late, it rolled over at this rate.
        const Vector3 half(0.03f, 0.01f, 0.03f), start(0.f, 0.15f + 0.01f - 0.004f, 0.f);
        const double  vol = 8.0 * double(half.x * half.y * half.z), m = 600.0 * vol, draft = 0.6 * 2.0 * double(half.y);
        Body          board = boxBody(half);
        for (auto& p : board.positions) p += start;
        board.pivot   = start;
        board.mass    = float(m);
        board.inertia = Vector3(float(m / 3.0 * double(half.y * half.y + half.z * half.z)),
                                float(m / 3.0 * double(half.x * half.x + half.z * half.z)),
                                float(m / 3.0 * double(half.x * half.x + half.y * half.y)));
        gl.bodies.push_back(board);
        gl.time = 0.0;
        rig.render();
        constexpr int       kFrames = 90;
        double              lowest = 1.0;
        float               maxTilt = 0.f;
        std::vector<double> under;// how much of it is under the water, every frame
        bool                read = true;
        for (int f = 1; f <= kFrames; ++f) {
            gl.time = f / 30.0;
            rig.render();
            State s;
            if (!rig.renderer.readGridLiquid(*field, s) || s.bodyPosition.size() != 1) {
                read = false;
                break;
            }
            const Vector3 x = s.bodyPosition[0], v = s.bodyVelocity[0];
            const float   tilt = std::acos(std::clamp(Vector3(0.f, 1.f, 0.f).applyQuaternion(s.bodyQuaternion[0]).y, -1.f, 1.f));
            lowest  = std::min(lowest, double(x.y - half.y));
            maxTilt = std::max(maxTilt, tilt);
            // The water's top clear of the board by 2 cm, and how much of the board is under it.
            double    sum = 0.0;
            int       n   = 0;
            const int rx = s.resolution[0], ry = s.resolution[1], rz = s.resolution[2];
            for (int z = 2; z < rz - 2; ++z)
                for (int xx = 2; xx < rx - 2; ++xx) {
                    const float wx = s.boxMin.x + (float(xx) + 0.5f) * s.cellSize, wz = s.boxMin.z + (float(z) + 0.5f) * s.cellSize;
                    if (std::abs(wx - x.x) < half.x + 0.02f && std::abs(wz - x.z) < half.z + 0.02f) continue;
                    for (int y = ry - 1; y > 0; --y) {
                        const float sa = s.surface[xx + rx * (y + ry * z)], sb = s.surface[xx + rx * (y - 1 + ry * z)];
                        if (sa > 0.f && sb <= 0.f) {
                            sum += s.boxMin.y + (float(y) - 0.5f - sb / (sa - sb)) * s.cellSize;
                            ++n;
                            break;
                        }
                    }
                }
            under.push_back((n ? sum / n : 0.15) - double(x.y - half.y));
            if (f % 15 == 0)
                std::printf("  t %.2f s: under the water %.2f mm (afloat %.1f), going %+.1f mm/s, tilted %.1f deg\n", f / 30.0,
                            under.back() * 1000.0, draft * 1000.0, double(v.y) * 1000.0, double(math::radToDeg(tilt)));
        }
        // Over its first second and its last: how much of it was under the water, at the least and the most, and on
        // the mean over the last (a tank's walls send its waves back to it: it settles slowly, as a real one would).
        const auto span = [&](std::size_t from, std::size_t to, double& lo, double& hi, double& mean) {
            lo = 1.0, hi = -1.0, mean = 0.0;
            for (std::size_t k = from; k < to && k < under.size(); ++k) {
                lo = std::min(lo, under[k]);
                hi = std::max(hi, under[k]);
                mean += under[k];
            }
            mean /= double(std::max<std::size_t>(std::min(to, under.size()) - std::min(from, under.size()), 1));
        };
        double lo0, hi0, m0, lo1, hi1, m1;
        span(0, 30, lo0, hi0, m0);
        span(under.size() >= 30 ? under.size() - 30 : 0, under.size(), lo1, hi1, m1);
        std::printf("  the first second: %.2f to %.2f mm under; the last: %.2f to %.2f mm, %.2f on the mean (afloat %.1f); "
                    "tilted at most %.1f deg\n",
                    lo0 * 1000.0, hi0 * 1000.0, lo1 * 1000.0, hi1 * 1000.0, m1 * 1000.0, draft * 1000.0,
                    double(math::radToDeg(maxTilt)));
        check(read && under.size() == std::size_t(kFrames), "F: where the water has moved the board was read every frame");
        check(std::abs(m1 - draft) < 0.05 * draft, "F: it floats with the share of it under the water its density gives (5 %)");
        check(hi1 - lo1 < 0.5 * (hi0 - lo0), "F: its bob dies away (the last second's under half the first's)");
        check(maxTilt < math::degToRad(3.f), "F: it stays level (never tilted 3 degrees)");
        check(lowest > 0.15 - draft - 0.012, "F: it does not plunge (no more than 12 mm under where it floats)");
        rig.scene.remove(*field);
        rig.render();
    }

    // G: a closed tank's momentum against what gravity gave it and what its solids took from it (bodyForce and
    // wallForce), with a plate rowed to and fro in it: whatever is left over along the tank came from nowhere.
    void caseMomentum(Rig& rig) {
        std::printf("\nG  momentum balance\n");
        const double  kDt = 4.0 * double(1.f / 240.f);// a frame: four whole steps of the solver's
        constexpr int kSettle = 30, kFrames = 120;
        struct Run {
            const char* name;
            float       y;
            double      most;// the momentum left over, at most this share of the push along x
        };
        for (const Run& run : {Run{"under water", 0.07f, 0.015}, Run{"through the surface", 0.15f, 0.03}}) {
            auto  field = tank(rig, 40, 1.f / 240.f);// 5 mm cells
            auto& gl    = field->gridLiquid();
            gl.surfaceTension = 0.f;// the surface's own pull is on no solid
            // A plate 1 x 4 x 5 cm, from x = -4 cm to +4 cm and back every second after half a second's rest.
            const Vector3 half(0.005f, 0.02f, 0.025f), at(-0.04f, run.y, 0.f);
            Body          plate = boxBody(half);
            for (auto& p : plate.positions) p += at;
            plate.pivot = at;
            gl.bodies.push_back(plate);
            const double t0 = kSettle * kDt;
            gl.time         = 0.0;
            rig.render();
            Vector3 p0, taken;
            double  given = 0.0, worstX = 0.0, worstZ = 0.0;
            int     first = -1;
            bool    read  = true;
            for (int f = 1; f <= kSettle + kFrames; ++f) {
                const double t  = f * kDt + 1e-9;
                const float  dx = t > t0 ? 0.04f * float(1.0 - std::cos(2.0 * math::PI * (t - t0))) : 0.f;
                for (std::size_t k = 0; k < plate.positions.size(); ++k)
                    gl.bodies[0].positions[k] = plate.positions[k] + Vector3(dx, 0.f, 0.f);
                gl.bodies[0].pivot = at + Vector3(dx, 0.f, 0.f);
                gl.time            = t;
                rig.render();
                if (f < kSettle) continue;
                State s;
                if (!rig.renderer.readGridLiquid(*field, s, true, false) || s.bodyForce.size() != 1) {
                    read = false;
                    break;
                }
                const double m = 1000.0 * std::pow(double(s.cellSize), 3) / 8.0;// a particle's mass
                double       px = 0.0, pz = 0.0;
                for (std::size_t i = 0; i < s.particles; ++i) {
                    if (s.positions[4 * i + 3] < 0.f) continue;
                    px += s.velocities[3 * i];
                    pz += s.velocities[3 * i + 2];
                }
                const Vector3 p(float(px * m), 0.f, float(pz * m));
                if (first < 0) {
                    first = f;
                    p0    = p;
                    continue;
                }
                taken.addScaledVector(s.bodyForce[0] + s.wallForce, float(kDt));
                given += std::abs(double(s.bodyForce[0].x)) * kDt;
                worstX = std::max(worstX, std::abs(double(p.x - p0.x + taken.x)));
                worstZ = std::max(worstZ, std::abs(double(p.z - p0.z + taken.z)));
            }
            std::printf("  a plate rowed %s: %.4f N s of push along x; left over at worst x %.5f, z %.5f N s (%.1f %% and "
                        "%.1f %% of it)\n",
                        run.name, given, worstX, worstZ, 100.0 * worstX / std::max(given, 1e-9),
                        100.0 * worstZ / std::max(given, 1e-9));
            check(read && given > 0.05, std::string("G: a plate rowed ") + run.name + " pushes the water, read every frame");
            check(std::max(worstX, worstZ) < run.most * given,
                  std::string("G: rowed ") + run.name + ", the water's momentum and the solids' push balance");
            rig.scene.remove(*field);
            rig.render();
        }
    }

    // H: two paddle blades carried by a raft (Body::carrier), rowed back through the water and forward through the air:
    // the raft goes forward, backward when the stroke is reversed, nowhere when the blades stay in the air; it stays
    // upright; and its momentum is what the water pushed it and its blades.
    void caseCarriedPaddle(Rig& rig) {
        std::printf("\nH  carried paddle\n");
        const double  kDt = 4.0 * double(1.f / 240.f);// a frame: four whole steps of the solver's
        constexpr int kSettle = 18, kFrames = 96;
        constexpr int kForward = 0, kBackward = 1, kInAir = 2;
        double        moved[3]{}, lean[3]{}, off[3]{};
        bool          read = true;
        for (int run : {kForward, kBackward, kInAir}) {
            auto  field = tank(rig, 40, 1.f / 240.f);// 5 mm cells, the water 15 cm deep
            auto& gl    = field->gridLiquid();
            gl.surfaceTension = 0.f;
            // The raft, 8 x 2 x 5 cm, half under (500 kg/m^3), and a blade each side of it, 0.6 x 2 x 2 cm, given in
            // the raft's frame.
            const Vector3 half(0.04f, 0.01f, 0.025f), start(run == kBackward ? 0.04f : -0.04f, 0.15f, 0.f);
            Body          raft = boxBody(half);
            for (auto& p : raft.positions) p += start;
            raft.pivot = start;
            raft.mass  = 500.f * 8.f * half.x * half.y * half.z;
            raft.grip  = 0.f;
            Body blades;
            for (float side : {-0.045f, 0.045f}) {
                Body       one  = boxBody(Vector3(0.003f, 0.01f, 0.01f));
                const auto base = static_cast<std::uint32_t>(blades.positions.size());
                for (const auto& p : one.positions) blades.positions.push_back(p + Vector3(0.f, 0.f, side));
                for (const auto i : one.indices) blades.indices.push_back(base + i);
            }
            blades.carrier   = 0;
            blades.addedMass = 0.0126f;// 1000 pi/4 b^2 a for each
            blades.grip      = 0.f;
            // A stroke every 0.6 s: along the raft 1.2 cm either way, low in the water while it goes one way (the way
            // that drives the raft this run's way), high above it while it comes back.
            const auto pose = [&](double t) {
                const double w = 2.0 * math::PI / 0.6, u = std::max(t, 0.0);
                const float  x   = 0.012f * float(std::cos(w * u));
                const float  dip = std::tanh(4.f * float(std::sin(w * u))) * (run == kBackward ? -1.f : 1.f);
                return Vector3(x, run == kInAir ? 0.045f : 0.01f - 0.025f * dip, 0.f);
            };
            const std::vector<Vector3> rest  = blades.positions;
            const auto                 place = [&](double t) {
                const Vector3 at = pose(t);
                for (std::size_t k = 0; k < rest.size(); ++k) gl.bodies[1].positions[k] = rest[k] + at;
                gl.bodies[1].pivot = at;
            };
            gl.bodies.push_back(raft);
            gl.bodies.push_back(blades);
            const double t0 = kSettle * kDt;
            place(0.0);
            gl.time = 0.0;
            rig.render();
            double  x0 = 0.0, given = 0.0, taken = 0.0, vx0 = 0.0;
            int     first = -1;
            State   s;
            for (int f = 1; f <= kSettle + kFrames; ++f) {
                const double t = f * kDt + 1e-9;
                place(t - t0);
                gl.time = t;
                rig.render();
                if (f < kSettle) continue;
                if (!rig.renderer.readGridLiquid(*field, s) || s.bodyForce.size() != 2 || s.bodyPosition.size() != 2) {
                    read = false;
                    break;
                }
                const Vector3 up = Vector3(0.f, 1.f, 0.f).applyQuaternion(s.bodyQuaternion[0]);
                lean[run]        = std::max(lean[run], double(math::radToDeg(std::acos(std::clamp(up.y, -1.f, 1.f)))));
                if (first < 0) {
                    first = f;
                    x0    = s.bodyPosition[0].x;
                    vx0   = s.bodyVelocity[0].x;
                    continue;
                }
                const double push = double(s.bodyForce[0].x + s.bodyForce[1].x) * kDt;
                taken += push;
                given += std::abs(double(s.bodyForce[1].x)) * kDt;
                off[run] = std::max(off[run], std::abs(double(raft.mass) * (s.bodyVelocity[0].x - vx0) - taken));
                if ((f - kSettle) % 24 == 0)
                    std::printf("    %s t %.2f s: raft at x %+.4f going %+.4f m/s, leaning %.1f deg; blades' push x %+.4f N\n",
                                run == kForward ? "forward " : run == kBackward ? "backward" : "in air  ", t - t0,
                                double(s.bodyPosition[0].x), double(s.bodyVelocity[0].x), lean[run], double(s.bodyForce[1].x));
            }
            moved[run] = read ? double(s.bodyPosition[0].x) - x0 : 0.0;
            off[run] /= std::max(given, 1e-9);// of all the blades pushed
            rig.scene.remove(*field);
            rig.render();
        }
        std::printf("  the raft moved %+.1f mm stroking forward, %+.1f mm reversed, %+.1f mm with the blades in the air; "
                    "leaning at most %.1f, %.1f, %.1f deg; its momentum off its pushes by at most %.1f, %.1f %% of the "
                    "blades' push\n",
                    moved[kForward] * 1000.0, moved[kBackward] * 1000.0, moved[kInAir] * 1000.0, lean[0], lean[1], lean[2],
                    100.0 * off[kForward], 100.0 * off[kBackward]);
        check(read, "H: the raft was read every frame");
        check(moved[kForward] > 0.01, "H: stroking, the raft goes forward (more than 1 cm)");
        check(moved[kBackward] < -0.01, "H: the stroke reversed, it goes backward");
        check(std::abs(moved[kInAir]) < 0.1 * std::abs(moved[kForward]), "H: blades in the air, it stays (under a tenth of that)");
        check(std::max({lean[0], lean[1], lean[2]}) < 15.0, "H: it stays upright (never leaning 15 degrees)");
        check(std::max(off[kForward], off[kBackward]) < 0.1, "H: its momentum is what pushed it and its blades (10 %)");
    }

    // I: a dam of water run for a second, its particles moved between slots every few steps (the solver sorts them by
    // block): the order they are moved into owes nothing to the device's threads, so a second run leaves every slot the
    // same particle.
    void caseSortedTwice(Rig& rig) {
        std::printf("\nI  sorted twice\n");
        State       end[2];
        std::size_t start = 0;
        bool        read  = true;
        const auto  live  = [](const State& s) { return tally(s, [](const Vector3&) { return 1.f; }, 0.f).live; };
        for (int run = 0; run < 2 && read; ++run) {
            auto  field = tank(rig, 64, 1.f / 240.f);
            auto& gl    = field->gridLiquid();
            // The water banked against one end, so that it runs to the other and back.
            gl.fills.back() = {Vector3(-0.1f, 0.f, -0.1f), Vector3(-0.02f, 0.16f, 0.1f), Vector3()};
            for (int f = 0; f <= 60 && read; ++f) {
                gl.time = f / 60.0;
                rig.render();
                if (f == 0 && run == 0) {
                    State s;
                    read  = rig.renderer.readGridLiquid(*field, s, true, false);
                    start = read ? live(s) : 0;
                }
            }
            read = read && rig.renderer.readGridLiquid(*field, end[run], true, false);
            rig.scene.remove(*field);
            rig.render();
        }
        const auto alike = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        const std::size_t after = read ? live(end[0]) : 0;
        const bool        same  = read && alike(end[0].positions, end[1].positions) && alike(end[0].velocities, end[1].velocities);
        std::printf("  %zu particles live at the start, %zu after 1 s; the two runs' slots %s\n", start, after,
                    same ? "alike" : "differ");
        check(read && start > 0 && after == start, "I: no particle is lost");
        check(same, "I: run again, every slot holds the same particle");
    }

    // Read in the iteration that rendered it, a frame's state is that frame's: the same as read after the iteration.
    void caseReadInside(Rig& rig) {
        std::printf("\nJ  read inside the iteration\n");
        auto  field = tank(rig, 64, 1.f / 240.f);
        auto& gl    = field->gridLiquid();
        gl.fills.back() = {Vector3(-0.1f, 0.f, -0.1f), Vector3(-0.02f, 0.16f, 0.1f), Vector3()};
        bool read = true, same = true;
        // Past the solver's sort, every 24 steps (6 frames), which moves the particles to another buffer.
        for (int f = 0; f <= 14; ++f) {
            gl.time = f / 60.0;
            State in, after;
            rig.canvas.animateOnce([&] {
                rig.renderer.render(rig.scene, rig.camera);
                read = rig.renderer.readGridLiquid(*field, in, true, false) && read;
            });
            read = rig.renderer.readGridLiquid(*field, after, true, false) && read;
            if (in.positions != after.positions || in.surface != after.surface) {
                std::printf("  frame %d differs\n", f);
                same = false;
            }
        }
        check(read, "J: the state is read inside the iteration");
        check(same, "J: it is the state of the frame just rendered");
        rig.scene.remove(*field);
        rig.render();
    }

}// namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanGridLiquid_test", 96, 96);
    if (!gpu) return kSkipCode;
    VulkanRenderer& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.add(AmbientLight::create(0xffffff, 1.f));
    auto camera = PerspectiveCamera::create(60.f, 1.f, 0.01f, 10.f);
    camera->position.set(0.f, 0.1f, 0.6f);
    camera->lookAt(Vector3(0.f, 0.1f, 0.f));
    Rig rig{*gpu.canvas, renderer, scene, *camera};

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();
    const std::string   only = argc > 1 ? argv[1] : "";
    const auto          want = [&](char c) { return only.empty() || only.find(c) != std::string::npos; };
    if (want('A')) caseStillTorus(rig);
    if (want('B')) caseMovingBall(rig);
    if (want('C')) caseDrawnSurface(rig);
    if (want('D')) caseTurningPaddle(rig);
    if (want('E')) caseWaterPush(rig);
    if (want('F')) caseFloatingBoard(rig);
    if (want('G')) caseMomentum(rig);
    if (want('H')) caseCarriedPaddle(rig);
    if (want('I')) caseSortedTwice(rig);
    if (want('J')) caseReadInside(rig);

    std::printf("\n");
    if (vulkan::validationActive()) {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        check(errs == 0, "the solver provokes no validation errors (" + std::to_string(errs) + ")");
    } else {
        std::printf("[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): the zero-error check did not run\n");
    }
    std::printf("\n%s: %d check(s) failed\n", vktest::failures ? "FAILED" : "OK", vktest::failures);
    return vktest::failures ? 1 : 0;
}
