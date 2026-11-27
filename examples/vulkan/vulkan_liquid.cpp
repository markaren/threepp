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
//   glass water poured from a jug into a tumbler on a table (GridLiquid::Vessel), at 1.5 mm cells, where surface
//         tension (on by default, water's) is stronger than gravity at a cell's scale
//
// Whitewater (spray, foam, bubbles) is on; --no-white turns it off. Its sizes are the tanks': the glass has none.
//
// Headless:  vulkan_liquid --shot out.png [--t SECONDS] [--scene S] [--res N] [--cam x,y,z --look x,y,z]
//            vulkan_liquid --film DIR [--seconds S] [--fps F]    consecutive PNG frames
//            vulkan_liquid --bench                              the solver's cost
//            --points    draw the particles instead of the surface (coloured by speed)
//            --tension S surface tension, N/m (default water's 0.0728; 0 for none)
//            --step S    the solver's step, seconds (default 1/240)
//            --corr C    the density correction (default 0.3)
//            --bare      the glass scene without its drawn glass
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

}// namespace

int main(int argc, char** argv) {

    std::string shotPath, filmDir, sceneName = "dam";
    float       shotT   = 1.5f;
    float       seconds = 6.f;
    int         fps     = 60;
    int         res     = 128;
    int         iters   = 60;
    bool        bench   = false;
    bool        points  = false;
    bool        probe   = false;
    bool        white   = true;
    float       exposure = 0.8f;
    bool        resGiven = false;
    float       tension  = -1.f;// --tension N/m: surface tension (default: the solver's, water's)
    float       stepDt   = -1.f;// --step S: the solver's step (default: the solver's)
    float       corr     = -1.f;// --corr C: the density correction (default: the solver's)
    bool        bare     = false;// --bare: the glass scene without its drawn glass (to see the particles)
    int         ptSamples = 0;   // --pt N: --shot / --film frames path traced at N samples a pixel
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--film" && i + 1 < argc) filmDir = argv[++i];
        else if (a == "--t" && i + 1 < argc) shotT = float(std::atof(argv[++i]));
        else if (a == "--seconds" && i + 1 < argc) seconds = float(std::atof(argv[++i]));
        else if (a == "--fps" && i + 1 < argc) fps = std::atoi(argv[++i]);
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
    }
    const capture::Args cap      = capture::parseArgs(argc, argv);
    const bool          headless = !shotPath.empty() || !filmDir.empty() || bench || probe;

    Canvas canvas("Vulkan Deferred - Liquid",
                  {{"size", std::pair<int, int>{1600, 900}}, {"vsync", false}, {"headless", headless}});
    VulkanRenderer renderer(canvas);
    renderer.toneMapping         = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = exposure;
    renderer.setAutoExposure(false);
    renderer.setDeferredStarfield(0.f);

    Scene scene;
    RGBELoader rgbe;
    if (auto env = rgbe.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene.background  = env;
        scene.environment = env;
    }
    auto sun = DirectionalLight::create(Color(1.0f, 0.95f, 0.86f), 2.2f);
    sun->position.set(2.5f, 4.f, 1.8f);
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
    // The glass's box: 12 x 24 x 12 cm over the table, 1.5 mm cells at the default resolution (160 along its height).
    const Vector3 boxCenter = oceanScene ? Vector3(0.f, 0.2f, 0.f) : glassScene ? Vector3(0.f, 0.12f, 0.f) : kTankCenter;
    const Vector3 boxHalf   = oceanScene ? Vector3(3.f, 1.4f, 3.f) : glassScene ? Vector3(0.06f, 0.12f, 0.06f) : kTankHalf;
    if (oceanScene && !resGiven) res = 96;
    if (glassScene && !resGiven) res = 160;
    if (glassScene) white = false;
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
    constexpr double           kGlassPour = 2.3;// s the jug pours
    const float                glassWall = 0.0036f;
    if (glassScene) {
        // The drawn glass: the profile's outline (out along its outer side, round the rim, back down its inner side to
        // the axis), turned round the axis.
        const float          h = 0.5f * glassWall;
        const auto           n = glassProfile.size();
        const auto           rightOf = [&](std::size_t k) {// the outward normal of segment k -> k + 1
            Vector2 d = glassProfile[k + 1] - glassProfile[k];
            d.normalize();
            return Vector2(d.y, -d.x);
        };
        std::vector<Vector2> outer, inner;
        for (std::size_t k = 0; k < n; ++k) {
            // At a corner the two segments' normals meet in a mitre, as long as the wall is thick along each.
            Vector2 nrm = k == 0 ? rightOf(0) : (k + 1 == n ? rightOf(n - 2) : rightOf(k - 1) + rightOf(k));
            nrm.normalize();
            const float len = k == 0 || k + 1 == n ? h : h / std::max(nrm.dot(rightOf(k - 1)), 0.5f);
            outer.emplace_back(glassProfile[k] + nrm * len);
            inner.emplace_back(glassProfile[k] - nrm * len);
        }
        outer.front().x = 0.f;// on the axis
        inner.front().x = 0.f;
        std::vector<Vector2> outline(outer.begin(), outer.end());
        // Round the rim: a half circle from the outer side over the top to the inner side.
        const Vector2 rim = glassProfile.back();
        Vector2       up  = glassProfile[n - 1] - glassProfile[n - 2];
        up.normalize();
        const Vector2 right(up.y, -up.x);
        for (int k = 1; k < 12; ++k) {
            const float a = math::PI * float(k) / 12.f;
            outline.emplace_back(rim + right * (h * std::cos(a)) + up * (h * std::sin(a)));
        }
        outline.insert(outline.end(), inner.rbegin(), inner.rend());
        // Polished: a rough glass's refraction is sampled and denoised, and read frosted.
        auto glassMat = MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}
                                                             .color(Color(0xffffff))
                                                             .roughness(0.f)
                                                             .metalness(0.f)
                                                             .transmission(1.f)
                                                             .ior(1.5f)
                                                             .thickness(glassWall));
        auto glass = Mesh::create(LatheGeometry::create(LatheGeometry::Params(outline, 128)), glassMat);
        if (!bare) scene.add(glass);
        auto table = Mesh::create(PlaneGeometry::create(3.f, 3.f, 1, 1),
                                  MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.42f, 0.30f, 0.21f)).roughness(0.6f)));
        table->rotateX(-math::PI / 2.f);
        table->position.y = -0.0002f;
        scene.add(table);
    }

    // ── the water ───────────────────────────────────────────────────────────
    auto  field = ParticleField::createGridLiquid(boxCenter, boxHalf, static_cast<std::uint32_t>(res));
    auto& gl    = field->gridLiquid();
    gl.pressureIterations = static_cast<std::uint32_t>(iters);
    if (tension >= 0.f) gl.surfaceTension = tension;
    if (stepDt > 0.f) gl.stepDt = stepDt;
    if (corr >= 0.f) gl.densityCorrection = corr;
    // The whitewater (spray, foam, bubbles) is the field's own particles, drawn as its white sprites.
    gl.whitewater.enabled            = white;
    field->billboardRepr().enabled   = white;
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
        // A jug's pour from 5 cm over the rim, a little off the axis: 150 ml a second for 2.3 s, the glass nine
        // tenths full (a trickle, at a third of that, filled it in slow motion), then the water settles. The ball
        // passes that at its speed (pi r^2 v): a source made to pour more than it can pass packs its water.
        ParticleField::GridLiquid::Source s;
        s.position.set(0.012f, 0.155f, 0.f);
        s.radius   = 0.006f;
        s.velocity.set(0.f, -1.3f, 0.f);
        s.rate     = 1.47e-4f;
        gl.sources.push_back(s);
    } else {
        std::fprintf(stderr, "unknown --scene %s (dam, ball, jet, still, waves, ocean, glass)\n", sceneName.c_str());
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
                                                          .color(Color(0xd4f0f4))
                                                          .roughness(glassScene ? 0.f : 0.03f)
                                                          .metalness(0.f)
                                                          .transmission(1.f)
                                                          .ior(1.333f)
                                                          .thickness(0.5f)
                                                          .attenuationColor(Color(0x2a8c9e))
                                                          .attenuationDistance(glassScene ? 6.f : 1.6f));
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
        if (glassScene) gl.sources[0].rate = t < kGlassPour ? 1.47e-4f : 0.f;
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

    PerspectiveCamera camera(40.f, canvas.aspect(), glassScene ? 0.01f : 0.05f, oceanScene ? 4000.f : 200.f);
    camera.position.set(0.15f, 1.75f, 2.75f);
    if (oceanScene) camera.position.set(4.8f, 1.7f, 7.2f);
    if (glassScene) camera.position.set(0.f, 0.15f, 0.33f);
    if (cap.camPos) camera.position.copy(*cap.camPos);
    const Vector3 target = cap.camTarget.value_or(oceanScene   ? Vector3(0.2f, 0.f, 0.f)
                                                  : glassScene ? Vector3(0.f, 0.08f, 0.f)
                                                               : Vector3(0.f, 0.3f, 0.f));
    camera.lookAt(target);
    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(s);
    });

    const double kFrame = 1.0 / double(std::max(fps, 1));
    // The path trace (--pt): enough bounces for a ray through a glass and the water in it and out again (each face
    // a bounce), and fireflies clamped (the sun through the water onto the table).
    VulkanRenderer::PathTraceParams ptParams;
    ptParams.samplesPerFrame = 16;
    ptParams.maxBounces      = 16;
    ptParams.fireflyClamp    = 8.f;
    gl.maxStepsPerFrame = std::max<std::uint32_t>(8u, std::uint32_t(std::ceil(kFrame / gl.stepDt)) + 1u);

    if (probe) {
        // The solver's own numbers over the run: what it holds, how fast it moves, how much divergence the
        // projection leaves, where the water's top is.
        const int n = int(seconds * float(fps));
        for (int i = 0; i <= n; ++i) {
            tick(double(i) * kFrame, double(i) * kFrame);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
            if (i % 6 != 0) continue;
            if (!renderer.readGridLiquid(*field, state, true, true)) continue;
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
