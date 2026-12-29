// VulkanManyLamps_test: a room under more lamps than the emitter samples of one
// shaded point, against its path trace. The light table then weighs every lamp at
// the point (emPickBuild, emissive_lights.glsl).
//
//   [1] the area a lamp shows toward a direction, as the table holds it
//       (vulkan::emitterFacing): right for a flat card, right in the mean for a
//       closed box; and which lamps are balls (vulkan::emitterBall);
//   [2] seen through a clear pane, 40 lamps light the room as the path trace has
//       it, block by block. A pick by power alone shows the light of ten lamps
//       beside one: blocks at 3 times the trace, and at a third;
//   [3] the same with the table's largest count and one over it (the whole
//       list): no block far over the trace;
//   [4] the same room as the frame shows it, no pane: light counted from the lamps'
//       hidden sides made it a quarter too bright;
//   [5] one lamp over a floor, by the side its material draws and the way it faces:
//       lit as the path trace has it, and dark from behind;
//   [6] the lamps' light a black surface mirrors is the path trace's;
//   [7] a lamp that moves leaves the other lamps' records word for word those of
//       a walk from nothing (THREEPP_VULKAN_EMITTER_CHECK);
//   [8] 40 tubes that glow along the strip facing the floor, by a map: through the
//       pane and in the fast mode the floor is as bright as the trace has it. By
//       their area alone the light table sent a third of its light elsewhere;
//   [9] 65 lamps under DLSS Ray Reconstruction, which takes its light from points
//       drawn for the whole frame (emitter_points.comp): the room, a mirror and a black
//       floor against the path trace; and the highlights of windows on a road among
//       lamps ten times the power of each. Then 6 large lamps, one alone, a globe and
//       a knot, whose highlights come from such points too: on a black floor they have the
//       trace's shape. Skipped where there is none.
//
// THREEPP_TEST_IMAGES=<dir>: the pictures are also written there as PPMs.
// Exit 42 (SKIP) without a Vulkan device with ray query.

#include "threepp/threepp.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/EmitterTexture.hpp"
#include "threepp/textures/DataTexture.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::check;

    constexpr int kW = 320, kH = 176, kBlock = 16;

    constexpr float kLength = 24.f, kWidth = 12.f, kHeight = 6.f;

    std::shared_ptr<MeshStandardMaterial> matt(int hex) {
        auto m       = MeshStandardMaterial::create();
        m->color     = Color(hex);
        m->roughness = 0.9f;
        return m;
    }

    std::shared_ptr<Mesh> box(float sx, float sy, float sz, float x, float y, float z, const std::shared_ptr<Material>& m) {
        auto b = Mesh::create(BoxGeometry::create(sx, sy, sz), m);
        b->position.set(x, y, z);
        return b;
    }

    // A map for a tube lying along x: bright where it looks down, a twentieth of that elsewhere.
    std::shared_ptr<Texture> strip() {
        constexpr int kAround = 128;
        std::vector<unsigned char> px;
        for (int i = 0; i < kAround * 4; ++i) {
            const float from = ((static_cast<float>(i % kAround) + 0.5f) / kAround - 0.75f) / 0.1f;
            const auto  v    = static_cast<unsigned char>(std::lround(255.f * (0.05f + 0.95f * std::exp(-from * from))));
            px.insert(px.end(), {v, v, v, 255});
        }
        auto map        = DataTexture::create(px, kAround, 4);
        map->colorSpace = ColorSpace::Linear;
        map->needsUpdate();
        return map;
    }

    struct Room {
        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Mesh> floor;
        std::vector<std::shared_ptr<Mesh>> lamps;

        // cols x rows lamps under the ceiling, of the same power in all for every count.
        // With `black` > 0 every surface is black, of that roughness. `tubes`: strip()'s for lamps.
        Room(int cols, int rows, float black = 0.f, bool tubes = false) {
            scene->background = Color(0, 0, 0);
            const auto wall = matt(black > 0.f ? 0 : 0xa0a0a0), grey = matt(black > 0.f ? 0 : 0x909090);
            if (black > 0.f) wall->roughness = grey->roughness = black;
            floor = box(kLength, 0.2f, kWidth, 0, -0.1f, 0, grey);
            scene->add(floor);
            scene->add(box(kLength, 0.2f, kWidth, 0, kHeight + 0.1f, 0, wall));
            for (const float s : {-1.f, 1.f}) {
                scene->add(box(kLength, kHeight, 0.2f, 0, kHeight / 2, s * (kWidth / 2 + 0.1f), wall));
                scene->add(box(0.2f, kHeight, kWidth, s * (kLength / 2 + 0.1f), kHeight / 2, 0, wall));
            }
            for (int i = 0; i < 6; ++i) {
                const float s = 0.8f + 0.12f * static_cast<float>(i % 4);
                scene->add(box(s, s, s, -6.f + 2.6f * static_cast<float>(i), s / 2, i % 2 ? -1.5f : -3.6f, grey));
            }
            auto lit               = matt(0);
            lit->emissive          = Color(1.f, 1.f, 1.f);
            lit->emissiveIntensity = (black > 0.f ? 1920.f : 480.f) / static_cast<float>(cols * rows);
            const auto tube        = CylinderGeometry::create(0.1f, 0.1f, 1.2f, 32, 1, true);
            if (tubes) {
                lit->emissiveMap = strip();
                lit->emissiveIntensity *= 3.f;
            }
            for (int i = 0; i < cols; ++i) {
                for (int j = 0; j < rows; ++j) {
                    lamps.push_back(box(1.2f, 0.06f, 0.25f,
                                        (static_cast<float>(i) + 0.5f) / static_cast<float>(cols) * kLength - kLength / 2, kHeight - 0.4f,
                                        (static_cast<float>(j) + 0.5f) / static_cast<float>(rows) * kWidth - kWidth / 2, lit));
                    if (tubes) {
                        lamps.back()->setGeometry(tube);
                        lamps.back()->rotation.z = math::PI / 2;
                    }
                    scene->add(lamps.back());
                }
            }
        }
    };

    // A pane that takes 2 % of the light, across the whole view.
    std::shared_ptr<Mesh> pane(const Camera& camera) {
        auto m         = matt(0);
        m->roughness   = 1.f;
        m->transparent = true;
        m->opacity     = 0.02f;
        m->side        = Side::Double;
        auto p         = Mesh::create(PlaneGeometry::create(4.f, 3.f), m);
        Vector3 ahead(0, 0, -0.6f);
        ahead.applyQuaternion(camera.quaternion);
        p->position.copy(camera.position).add(ahead);
        p->quaternion.copy(camera.quaternion);
        return p;
    }

    void save(const std::vector<double>& lin, const std::string& name) {
        const char* dir = std::getenv("THREEPP_TEST_IMAGES");
        if (!dir || !*dir) return;
        std::vector<unsigned char> px(lin.size());
        std::transform(lin.begin(), lin.end(), px.begin(), [](double v) {
            return static_cast<unsigned char>(std::lround(255.0 * std::pow(std::clamp(v, 0.0, 1.0), 1.0 / 2.2)));
        });
        vktest::writePpm(std::filesystem::path(dir) / (name + ".ppm"), px, kW, kH);
    }

    std::vector<double> traced(VulkanRenderer& r, Scene& scene, Camera& camera, const std::string& name) {
        VulkanRenderer::PathTraceParams p;
        p.samplesPerFrame = 16;
        p.maxBounces      = 6;
        for (int i = 0; i < 2; ++i) r.render(scene, camera);
        std::vector<float> rgb;
        int w = 0, h = 0;
        if (!r.pathTrace(scene, camera, 320, rgb, w, h, p) || w != kW || h != kH) {
            check(false, "a trace of " + name);
            rgb.assign(std::size_t(kW) * kH * 3, 0.f);
        }
        std::vector<double> out(rgb.begin(), rgb.end());
        save(out, name + "_traced");
        return out;
    }

    std::vector<double> framed(VulkanRenderer& r, Scene& scene, Camera& camera, const std::string& name) {
        for (int i = 0; i < 40; ++i) r.render(scene, camera);
        const auto px = r.readRGBPixels();
        std::vector<double> out(std::size_t(kW) * kH * 3, 0.0);
        if (px.size() != out.size()) {
            check(false, "a frame of " + name);
            return out;
        }
        std::transform(px.begin(), px.end(), out.begin(), [](unsigned char b) { return vktest::srgbByteToLinear(b); });
        save(out, name + "_frame");
        return out;
    }

    // seen / trace of every block the trace has neither black nor near white, sorted.
    // With `floor` only the blocks in the middle of the room's floor.
    std::vector<double> ratios(const std::vector<double>& seen, const std::vector<double>& trace, bool floor = false) {
        std::vector<double> q;
        const int top = floor ? 120 : 0, bottom = floor ? 172 : kH, left = floor ? 60 : 0, right = floor ? 260 : kW;
        for (int by = top; by + kBlock <= bottom; by += kBlock) {
            for (int bx = left; bx + kBlock <= right; bx += kBlock) {
                double s = 0, t = 0;
                for (int y = by; y < by + kBlock; ++y) {
                    for (int x = bx * 3; x < (bx + kBlock) * 3; ++x) {
                        s += seen[std::size_t(y) * kW * 3 + x];
                        t += std::min(trace[std::size_t(y) * kW * 3 + x], 1.0);
                    }
                }
                const double mean = t / (3.0 * kBlock * kBlock);
                if (mean > 0.004 && mean < 0.8) q.push_back(s / t);
            }
        }
        std::sort(q.begin(), q.end());
        return q;
    }

    // The light on the floor under one lamp: the trace, the frame, and the frame through a pane.
    struct Floor {
        double trace = 0, frame = 0, seen = 0;
    };

    Floor underOne(VulkanRenderer& r, const std::shared_ptr<BufferGeometry>& geometry, Side side, bool turned, bool mirrored,
                   const std::string& name) {
        auto scene        = Scene::create();
        scene->background = Color(0, 0, 0);
        scene->add(box(12, 0.2f, 12, 0, -0.1f, 0, matt(0xbcbcbc)));
        auto lit               = matt(0);
        lit->emissive          = Color(1.f, 1.f, 1.f);
        lit->emissiveIntensity = 6.f;
        lit->side              = side;
        auto lamp              = Mesh::create(geometry, lit);
        lamp->position.y       = 1.6f;
        lamp->rotation.x       = turned ? -math::PI / 2 : math::PI / 2;// a plane's front: up, down
        if (mirrored) lamp->scale.x = -1.f;
        scene->add(lamp);
        auto camera = PerspectiveCamera::create(45, float(kW) / float(kH), 0.05f, 100.f);
        camera->position.set(0, 0.9f, 5.f);
        camera->lookAt(0, 0.2f, 0);
        camera->updateMatrixWorld();

        const auto floor = [](const std::vector<double>& px) {
            double sum = 0;
            for (int y = 110; y < 165; ++y) {
                for (int x = 90 * 3; x < 230 * 3; ++x) sum += px[std::size_t(y) * kW * 3 + x];
            }
            return sum / (55.0 * 140.0 * 3.0);
        };
        Floor f;
        f.trace = floor(traced(r, *scene, *camera, name));
        // The last case's light leaves the history first.
        for (int i = 0; i < 80; ++i) r.render(*scene, *camera);
        f.frame = floor(framed(r, *scene, *camera, name));
        scene->add(pane(*camera));
        for (int i = 0; i < 40; ++i) r.render(*scene, *camera);
        f.seen = floor(framed(r, *scene, *camera, name + "_pane"));
        return f;
    }

    double at(const std::vector<double>& sorted, double share) {
        return sorted[static_cast<std::size_t>(share * static_cast<double>(sorted.size() - 1) + 0.5)];
    }

    std::string text(const char* what, double v) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s %.2f", what, v);
        return buf;
    }

    // |M w| + 0.5 S.w for M as emitterFacing returns it.
    double shown(const float (&m)[6], const Vector3& halfS, const Vector3& w) {
        const Vector3 v(m[0] * w.x + m[3] * w.y + m[4] * w.z, m[3] * w.x + m[1] * w.y + m[5] * w.z,
                        m[4] * w.x + m[5] * w.y + m[2] * w.z);
        return v.length() + halfS.dot(w);
    }

    void facing() {
        std::printf("\n[1] the area a lamp shows\n");
        const Vector3 n = Vector3(0.3f, -0.8f, 0.5f).normalize();
        const float   area = 0.7f;
        const float   card[6] = {area * n.x * n.x, area * n.y * n.y, area * n.z * n.z, area * n.x * n.y, area * n.x * n.z, area * n.y * n.z};
        // A 1.2 x 0.06 x 0.25 box: the areas of its x, y and z faces.
        const float ax = 0.06f * 0.25f, ay = 1.2f * 0.25f, az = 1.2f * 0.06f;
        const float shell[6] = {2 * ax, 2 * ay, 2 * az, 0, 0, 0};
        float mCard[6], mBox[6];
        vulkan::emitterFacing(card, area, mCard);
        vulkan::emitterFacing(shell, 2 * (ax + ay + az), mBox);
        double cardOff = 0, boxShown = 0, boxTrue = 0, boxOff = 0;
        constexpr int kDirs = 400;
        for (int i = 0; i < kDirs; ++i) {
            const float z = 1.f - 2.f * (static_cast<float>(i) + 0.5f) / kDirs, r = std::sqrt(1.f - z * z), a = 2.39996323f * static_cast<float>(i);
            const Vector3 w(r * std::cos(a), z, r * std::sin(a));
            cardOff = std::max(cardOff, std::abs(shown(mCard, Vector3(n).multiplyScalar(0.5f * area), w) - area * std::max(n.dot(w), 0.f)));
            const double truth = ax * std::abs(w.x) + ay * std::abs(w.y) + az * std::abs(w.z);
            const double got   = shown(mBox, Vector3(), w);
            boxShown += got;
            boxTrue += truth;
            boxOff = std::max(boxOff, std::abs(got - truth) / ay);
        }
        check(cardOff < 0.01 * area, text("a flat card, off by at most (of its area)", cardOff / area));
        check(std::abs(boxShown / boxTrue - 1.0) < 0.03, text("a box, mean over the directions against the true one", boxShown / boxTrue));
        check(boxOff < 0.25, text("a box, off by at most (of its largest face)", boxOff));
    }

    // Whether the lamps' records take `g` for a ball: off the origin, its height times `tall`, shining from `sides`.
    bool ball(const std::shared_ptr<BufferGeometry>& g, float tall = 1.f, float sides = 1.f) {
        const auto& at    = g->getAttribute<float>("position")->array();
        const auto& index = g->getIndex()->array();
        std::vector<float>   records;
        vulkan::EmitterBlock block;
        Box3                 bounds;
        for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
            Vector3 c[3];
            for (std::size_t k = 0; k < 3; ++k) {
                const std::size_t i = index[t + k] * 3u;
                c[k].set(at[i] + 3.f, at[i + 1] * tall - 2.f, at[i + 2] + 5.f);
                bounds.expandByPoint(c[k]);
                records.insert(records.end(), {c[k].x, c[k].y, c[k].z, 0.f});
            }
            records.insert(records.end(), {1.f, 1.f, 1.f, sides});
            block.area += 0.5f * (c[1] - c[0]).cross(c[2] - c[0]).length();
        }
        for (int a = 0; a < 3; ++a) block.boxMin[a] = bounds.min()[a], block.boxMax[a] = bounds.max()[a];
        return vulkan::emitterBall(records, block);
    }

    void balls() {
        const auto globe = SphereGeometry::create(0.3f, 32, 20);
        check(ball(globe) && ball(globe, 1.f, 3.f) && ball(SphereGeometry::create(2.f, 8, 6)), "a globe is a ball, a coarse one too");
        check(!ball(globe, 1.f, 2.f), "a globe lit on its inside is none");
        check(!ball(globe, 1.1f) && !ball(SphereGeometry::create(0.3f, 32, 20, 0.f, math::TWO_PI, 0.f, math::PI / 2.f)), "nor is a flattened one, or half of one");
        check(!ball(BoxGeometry::create(1.f, 1.f, 1.f)) && !ball(CylinderGeometry::create(0.5f, 0.5f, 1.f, 32)) && !ball(TorusKnotGeometry::create(0.4f, 0.15f, 96, 16)),
              "nor a box, a cylinder or a knot");
    }

    // Dim windows across a black road from the eye, and far stronger street lamps behind it.
    std::shared_ptr<Scene> road() {
        auto scene        = Scene::create();
        scene->background = Color(0, 0, 0);
        auto tar          = matt(0);
        tar->roughness    = 0.42f;
        scene->add(box(80.f, 0.2f, 24.f, 0, -0.1f, 0, tar));
        auto window = matt(0), head = matt(0);
        window->emissive = head->emissive = Color(1.f, 1.f, 1.f);
        window->emissiveIntensity         = 4.f;
        head->emissiveIntensity           = 260.f;
        for (int i = -8; i <= 8; ++i) scene->add(box(1.4f, 1.3f, 0.06f, 3.f * static_cast<float>(i), 1.9f, 8.f, window));
        for (int i = 0; i < 52; ++i) scene->add(box(0.7f, 0.1f, 0.3f, 3.f * static_cast<float>(i / 2) - 37.5f, 6.f, i % 2 ? -9.f : -11.f, head));
        return scene;
    }

    // Lamps low over a black floor that shines a little, the first in the middle.
    std::shared_ptr<Scene> lampsOver(float roughness, int count, const std::shared_ptr<BufferGeometry>& lamp) {
        auto scene        = Scene::create();
        scene->background = Color(0, 0, 0);
        auto floor        = matt(0);
        floor->roughness  = roughness;
        scene->add(box(30.f, 0.2f, 30.f, 0, -0.1f, 0, floor));
        auto lit               = matt(0);
        lit->emissive          = Color(1.f, 1.f, 1.f);
        lit->emissiveIntensity = 10.f;
        for (int i = 0; i < count; ++i) {
            auto one = Mesh::create(lamp, lit);
            one->position.set(3.4f * static_cast<float>((i + 1) % 3 - 1), 2.4f, i < 3 ? 1.f : -2.f);
            scene->add(one);
        }
        return scene;
    }

}// namespace

int main() {
    std::printf("VulkanManyLamps_test\n");
    vktest::setEnv("THREEPP_VULKAN_EMITTER_CHECK", "1");
    facing();
    balls();

    auto vk = vktest::openHeadlessVulkan("VulkanManyLamps_test", kW, kH);
    if (!vk) return vktest::failures ? 1 : vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] no ray query\n");
        return vktest::failures ? 1 : vktest::kSkipCode;
    }
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping         = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    auto camera = PerspectiveCamera::create(60, float(kW) / float(kH), 0.05f, 100.f);
    camera->position.set(-9.5f, 1.9f, 5.2f);
    camera->lookAt(2.f, 1.f, -3.f);
    camera->updateMatrixWorld();

    std::printf("\n[2] 40 lamps through a clear pane\n");
    Room room(10, 4);
    std::vector<double> open;
    {
        const auto trace = traced(renderer, *room.scene, *camera, "lamps40");
        open = ratios(framed(renderer, *room.scene, *camera, "lamps40_open"), trace);
        const auto clear = pane(*camera);
        room.scene->add(clear);
        const auto q = ratios(framed(renderer, *room.scene, *camera, "lamps40"), trace);
        check(q.size() > 100, std::to_string(q.size()) + " blocks compared");
        if (q.empty()) return 1;
        check(at(q, 0.5) > 0.8 && at(q, 0.5) < 1.15, text("median against the trace", at(q, 0.5)));
        check(at(q, 0.05) > 0.6, text("5th percentile", at(q, 0.05)));
        check(at(q, 0.95) < 1.35, text("95th percentile", at(q, 0.95)));
        check(q.back() < 2.0, text("brightest block", q.back()));
    }

    std::printf("\n[3] at the table's end and past it\n");
    for (const auto& [cols, rows] : {std::pair{16, 4}, std::pair{13, 5}}) {
        Room more(cols, rows);
        const std::string name = "lamps" + std::to_string(cols * rows);
        const auto trace = traced(renderer, *more.scene, *camera, name);
        const auto clear = pane(*camera);
        more.scene->add(clear);
        const auto q = ratios(framed(renderer, *more.scene, *camera, name), trace);
        if (q.empty()) return 1;
        check(q.back() < 2.0, name + text(", brightest block", q.back()));
    }

    std::printf("\n[4] the 40 lamps with no pane\n");
    if (open.empty()) return 1;
    check(at(open, 0.5) > 0.9 && at(open, 0.5) < 1.08, text("median against the trace", at(open, 0.5)));
    check(at(open, 0.95) < 1.35, text("95th percentile", at(open, 0.95)));

    std::printf("\n[5] one lamp, by its sides\n");
    {
        const auto card = PlaneGeometry::create(0.8f, 0.8f);
        struct Case {
            const char*                     name;
            std::shared_ptr<BufferGeometry> geometry;
            Side                            side;
            bool                            turned, mirrored, lit;
        };
        const Case cases[] = {
                {"a front-sided card facing the floor", card, Side::Front, false, false, true},
                {"a front-sided card facing away", card, Side::Front, true, false, false},
                {"a mirrored front-sided card facing the floor", card, Side::Front, false, true, true},
                {"a back-sided card, its back to the floor", card, Side::Back, true, false, true},
                {"a double-sided card facing away", card, Side::Double, true, false, true},
                {"a double-sided thin box", BoxGeometry::create(0.8f, 0.8f, 0.006f), Side::Double, false, false, true},
                {"a front-sided ball", SphereGeometry::create(0.4f, 24, 16), Side::Front, false, false, true}};
        double first = 0;
        int    n     = 0;
        for (const Case& c : cases) {
            const Floor f = underOne(renderer, c.geometry, c.side, c.turned, c.mirrored, "side" + std::to_string(n++));
            if (first == 0) first = f.trace;
            if (c.lit) {
                check(f.trace > 0.5 * first, std::string(c.name) + text(": lights the trace's floor,", f.trace));
                check(f.frame > 0.8 * f.trace && f.frame < 1.1 * f.trace, text("  the frame against it", f.frame / f.trace));
                check(f.seen > 0.8 * f.trace && f.seen < 1.15 * f.trace, text("  through a pane", f.seen / f.trace));
            } else {
                check(std::max({f.trace, f.frame, f.seen}) < 0.03 * first,
                      std::string(c.name) + text(": none on the floor, of the first card's at most",
                                                 std::max({f.trace, f.frame, f.seen}) / first));
            }
        }
    }

    std::printf("\n[6] the lamps' light a black surface mirrors\n");
    for (const float roughness : {0.3f, 0.5f, 0.8f, 1.f}) {
        const Room dark(10, 4, roughness);
        const auto name  = "sheen" + std::to_string(std::lround(roughness * 100));
        const auto trace = traced(renderer, *dark.scene, *camera, name);
        // The last case's light leaves the history first.
        for (int i = 0; i < 160; ++i) renderer.render(*dark.scene, *camera);
        const auto frame = framed(renderer, *dark.scene, *camera, name);
        double     s = 0, t = 0;
        for (int y = 120; y < 172; ++y) {
            for (int x = 60 * 3; x < 260 * 3; ++x) {
                s += frame[std::size_t(y) * kW * 3 + x];
                t += trace[std::size_t(y) * kW * 3 + x];
            }
        }
        check(t > 0 && s > 0.85 * t && s < 1.12 * t, text("roughness", roughness) + text(": the floor against the trace", s / t));
    }

    std::printf("\n[7] one lamp moves\n");
    {
        const auto before = renderer.tlasStats().emitterCheckMismatches;
        for (int i = 0; i < 12; ++i) {
            room.lamps[7]->position.x += 0.05f;
            room.lamps[7]->rotation.y += 0.1f;
            renderer.render(*room.scene, *camera);
        }
        check(renderer.tlasStats().emitterCheckMismatches == before, "the other lamps' records are kept as they were");
    }

    std::printf("\n[8] 40 tubes that glow along one side\n");
    {
        const Room tubes(10, 4, 0.f, true);
        const auto trace = traced(renderer, *tubes.scene, *camera, "tubes");
        for (const bool fast : {true, false}) {
            renderer.setFastMode(fast);
            if (!fast) tubes.scene->add(pane(*camera));
            // The last case's light leaves the history first.
            for (int i = 0; i < 160; ++i) renderer.render(*tubes.scene, *camera);
            const auto   seen = framed(renderer, *tubes.scene, *camera, fast ? "tubes_fast" : "tubes");
            const auto   q = ratios(seen, trace, true), all = ratios(seen, trace);
            if (q.empty()) return 1;
            const char* const how = fast ? "in the fast mode" : "through a pane";
            check(at(q, 0.5) > 0.9 && at(q, 0.5) < 1.12, std::string("the floor ") + how + text(", median against the trace", at(q, 0.5)));
            check(at(all, 0.05) > 0.6 && at(all, 0.95) < 1.4, text("  the room, 5th percentile", at(all, 0.05)) + text(", 95th", at(all, 0.95)));
        }
    }

    std::printf("\n[9] 65 lamps under Ray Reconstruction\n");
    renderer.setRenderScale(1.f);
    renderer.setDlss(true);
    renderer.setDlssRayReconstruction(true);
    {
        const auto against = [&](Scene& scene, Camera& view, const std::string& name) {
            const auto trace = traced(renderer, scene, view, name);
            // The last case's light leaves the history first.
            for (int i = 0; i < 160; ++i) renderer.render(scene, view);
            return std::pair{framed(renderer, scene, view, name), trace};
        };
        Room more(13, 5);
        for (int i = 0; i < 4; ++i) renderer.render(*more.scene, *camera);
        if (!renderer.dlssRayReconstruction()) {
            std::printf("  [skip] no Ray Reconstruction\n");
        } else {
            const auto [frame, trace] = against(*more.scene, *camera, "lamps65_rr");
            const auto q = ratios(frame, trace);
            if (q.empty()) return 1;
            // Ray Reconstruction draws this room a sixth darker than the trace, and what the
            // metal mirrors of it a quarter, from each pixel's own samples of the list as well.
            check(at(q, 0.5) > 0.78 && at(q, 0.5) < 1.08, text("the room, median against the trace", at(q, 0.5)));
            check(at(q, 0.05) > 0.7 && at(q, 0.95) < 1.35, text("  5th percentile", at(q, 0.05)) + text(", 95th", at(q, 0.95)));
            for (const auto& [roughness, least] : {std::pair{0.05f, 0.68}, std::pair{0.35f, 0.82}}) {
                auto metal         = matt(0xd0d0d0);
                metal->roughness   = roughness;
                metal->metalness   = 1.f;
                more.floor->setMaterial(metal);
                const auto [f, t] = against(*more.scene, *camera, "mirror" + std::to_string(std::lround(roughness * 100)) + "_rr");
                const double s = at(ratios(f, t, true), 0.5);
                check(s > least && s < 1.12, text("a metal floor of roughness", roughness) + text(", median against the trace", s));
            }
            for (const float roughness : {0.3f, 0.8f}) {
                Room dark(13, 5, roughness);
                const auto [f, t] = against(*dark.scene, *camera, "sheen" + std::to_string(std::lround(roughness * 100)) + "_rr");
                const double s = at(ratios(f, t, true), 0.5);
                check(s > 0.8 && s < 1.12, text("a black floor of roughness", roughness) + text(", median against the trace", s));
            }
            const auto street = road();
            auto       eye    = PerspectiveCamera::create(50, float(kW) / float(kH), 0.05f, 100.f);
            eye->position.set(0, 1.6f, -4.f);
            eye->lookAt(0, 0.2f, 4.f);
            eye->updateMatrixWorld();
            const auto [seen, truth] = against(*street, *eye, "windows_rr");
            const auto w = ratios(seen, truth);
            if (w.empty()) return 1;
            // Too few points a frame lose the windows' light among the lamps' (kEmPointSets).
            check(at(w, 0.5) > 0.9 && at(w, 0.5) < 1.1, text("windows' highlights on a road, median against the trace", at(w, 0.5)));
            check(at(w, 0.05) > 0.85 && at(w, 0.95) < 1.15, text("  5th percentile", at(w, 0.05)) + text(", 95th", at(w, 0.95)));

            int n = 0;
            eye->position.set(0, 1.6f, 3.7f);
            eye->lookAt(0, 0, 1.8f);
            eye->updateMatrixWorld();
            const auto panel = BoxGeometry::create(2.4f, 0.06f, 1.8f);
            struct Case {
                const char*                     name;
                float                           roughness;
                int                             count;
                std::shared_ptr<BufferGeometry> lamp;
                double                          low;
            };
            // At 0.22 a tenth of the highlight is the mirror ray's, sharper than the trace's.
            for (const Case& c : {Case{"six large lamps", 0.3f, 6, panel, 0.95}, Case{"one large lamp", 0.3f, 1, panel, 0.95}, Case{"one large lamp", 0.22f, 1, panel, 0.8},
                                  Case{"a globe", 0.3f, 1, SphereGeometry::create(0.3f, 32, 20), 0.95}, Case{"a knot", 0.3f, 1, TorusKnotGeometry::create(0.4f, 0.15f, 96, 16), 0.95}}) {
                const auto [lit, exact] = against(*lampsOver(c.roughness, c.count, c.lamp), *eye, "over" + std::to_string(n++) + "_rr");
                const auto r = ratios(lit, exact, true);
                if (r.empty()) return 1;
                check(at(r, 0.05) > c.low && at(r, 0.95) < 1.05, c.name + text(", roughness", c.roughness) + text(": the highlight's 5th percentile against the trace", at(r, 0.05)) + text(", 95th", at(r, 0.95)));
            }
        }
    }

    (void) renderer.readRGBPixels();// nothing left in flight
    std::printf("\n%s\n", vktest::failures ? "FAILED" : "all passed");
    return vktest::failures ? 1 : 0;
}
