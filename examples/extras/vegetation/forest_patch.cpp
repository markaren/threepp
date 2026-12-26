// A few metres of the floor of an autumn wood, seen from knee height against a low sun, and the squirrel that lives there.
//
// Everything in it is made by the generators under extras, from seeds: no picture, scan or model is loaded. The fallen leaves,
// twigs and cones are vegetation::makeLitter's and come to rest on a LitterBed, one on another; the log is makeFallenLog's; the
// ferns, sorrel, moss and bilberry are WildPlants; the wood round it is TreeGenerator's, in bark drawn in code; the stones are
// terrain::makeRock's; the squirrel is a fauna::Squirrel; the light is threepp::Sky's.
//
//   forest_patch [--vulkan|--gl] [--shot out.png] [--frames N] [--size W H] [--pathtrace SAMPLES]
//                [--cam x y z] [--target x y z] [--fov degrees] [--timing] [--no-dof] [--no-squirrel]
//                [--at SECONDS]       begin that far into what the squirrel does
//                [--follow x y z]     the camera stays that far from the squirrel
//                [--film FOLDER]      --frames pictures, 30 a second

#include "renderer_factory.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/fauna/Squirrel.hpp"
#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/DeadWood.hpp"
#include "threepp/extras/vegetation/ForestLitter.hpp"
#include "threepp/extras/vegetation/LooseLitter.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    constexpr float kPi = 3.14159265f;
    constexpr float kPatch = 5.2f; // half of the square that is laid leaf by leaf (m)
    constexpr int kWarm = 40;      // frames before the first picture of a film
    constexpr float kWood = 78.f;  // how far the trees go

    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }
    float noiseAt(float x, float z, unsigned int seed, int octaves = 3) { return noise::fbm(x + 256.f, z + 256.f, 4096, seed, octaves); }

    // The ground without what lies on it.
    float groundAt(float x, float z) {
        const float away = std::hypot(x, z);
        float h = 0.34f * (noiseAt(0.42f * x, 0.42f * z, 11) - 0.5f) + 0.10f * (noiseAt(1.7f * x, 1.7f * z, 12) - 0.5f) + 0.022f * (noiseAt(8.f * x, 8.f * z, 13) - 0.5f);
        // It rises to the left and behind the log, and rolls farther off.
        h += 0.22f * ramp(0.5f, 4.5f, -x) + 0.16f * ramp(-1.f, -5.f, z);
        h += 3.2f * ramp(6.f, 45.f, away) * (noiseAt(0.045f * x, 0.045f * z, 14) - 0.42f);
        return h;
    }
    Vector3 groundNormal(float x, float z, float e = 0.05f) {
        return Vector3{groundAt(x - e, z) - groundAt(x + e, z), 2.f * e, groundAt(x, z - e) - groundAt(x, z + e)}.normalize();
    }

    // A square of ground with a cell of `cell` metres, less a square hole.
    std::shared_ptr<BufferGeometry> groundMesh(float half, float cell, float hole, float tile) {
        const int n = static_cast<int>(std::ceil(2.f * half / cell));
        const float step = 2.f * half / static_cast<float>(n);
        std::vector<float> position, normal, uv, color;
        std::vector<unsigned int> index;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                const float x = static_cast<float>(i) * step - half, z = static_cast<float>(j) * step - half;
                // Where the holes' rims overlap the fine ground, the coarse one lies under it.
                const float under = hole > 0.f && std::max(std::abs(x), std::abs(z)) < hole + 0.5f * cell ? 0.03f : 0.f;
                position.insert(position.end(), {x, groundAt(x, z) - under, z});
                const Vector3 up = groundNormal(x, z, std::max(0.5f * step, 0.02f));
                normal.insert(normal.end(), {up.x, up.y, up.z});
                uv.insert(uv.end(), {x / tile, z / tile});
                const float tone = 0.80f + 0.45f * noiseAt(0.31f * x, 0.31f * z, 21), warm = 0.10f * (noiseAt(0.13f * x, 0.13f * z, 22) - 0.5f);
                color.insert(color.end(), {tone * (1.f + warm), tone, tone * (1.f - warm)});
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const float x = (static_cast<float>(i) + 0.5f) * step - half, z = (static_cast<float>(j) + 0.5f) * step - half;
                if (std::max(std::abs(x), std::abs(z)) < hole - step) continue;
                const unsigned int a = static_cast<unsigned int>(j * (n + 1) + i), b = a + static_cast<unsigned int>(n + 1);
                index.insert(index.end(), {a, b, a + 1, a + 1, b, b + 1});
            }
        }
        auto g = BufferGeometry::create();
        g->setIndex(index);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("color", FloatBufferAttribute::create(color, 3));
        return g;
    }

    // Upright on the ground, turned any way, leaning a little with the slope.
    Matrix4 standing(float x, float y, float z, float yaw, float scale, float lean = 0.5f) {
        const Vector3 n = groundNormal(x, z);
        Quaternion tilt, turn;
        tilt.setFromUnitVectors({0.f, 1.f, 0.f}, Vector3{lean * n.x, 1.f, lean * n.z}.normalize());
        turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
        Matrix4 m;
        m.compose({x, y, z}, tilt.multiply(turn), {scale, scale, scale});
        return m;
    }

    // One kind of thing in `seeds` shapes, each at its levels.
    class Kinds: public Group {

    public:
        using Make = std::function<std::shared_ptr<BufferGeometry>(int seed, int level)>;

        // `under`: the places that lie beneath others. What lies there is never the finest shape, however near one is.
        Kinds(int seeds, const Make& make, const std::array<float, 3>& from, const std::shared_ptr<Material>& material, const std::vector<ScatterField::Place>& places, float farthest = 1e9f, const std::vector<bool>& under = {}) {
            std::vector<std::array<std::vector<ScatterField::Place>, 2>> of(static_cast<size_t>(seeds));
            for (size_t i = 0; i < places.size(); ++i) of[i % of.size()][!under.empty() && under[i] ? 1 : 0].push_back(places[i]);
            for (int s = 0; s < seeds; ++s) {
                const auto& [above, beneath] = of[static_cast<size_t>(s)];
                if (above.empty() && beneath.empty()) continue;
                std::vector<ScatterField::Level> levels;
                for (int l = 0; l < 4; ++l) levels.push_back({make(s, l), l == 0 ? 0.f : from[static_cast<size_t>(l - 1)]});
                const auto lay = [&](const std::vector<ScatterField::Place>& there, bool low) {
                    if (there.empty()) return;
                    fields_.emplace_back(std::make_shared<ScatterField>(levels, material, there, farthest), low);
                    add(fields_.back().first);
                };
                lay(above, false);
                levels.erase(levels.begin());
                levels.front().from = 0.f;
                lay(beneath, true);
            }
        }

        void update(const Vector3& camera, bool compact) {
            for (const auto& [f, under] : fields_) f->update(camera, compact);
        }

        // Its pieces can be moved from now on.
        void loosen(LooseLitter& loose, Litter kind) {
            for (const auto& [f, under] : fields_) loose.add(f, kind, !under);
        }

        [[nodiscard]] size_t triangles() const {
            size_t sum = 0;
            for (const auto& [f, under] : fields_) {
                for (size_t l = 0; l < f->meshes().size(); ++l) sum += f->drawn(l) * static_cast<size_t>(f->meshes()[l]->geometry()->getIndex()->count()) / 3;
            }
            return sum;
        }

    private:
        std::vector<std::pair<std::shared_ptr<ScatterField>, bool>> fields_;// and whether they lie beneath
    };

    // What the squirrel moves among the leaves: its hands and feet, its body, its head and its tail, each a ball that goes with it.
    class Stir {

    public:
        void operator()(const fauna::Squirrel& it, LooseLitter& loose) {
            using Rig = fauna::SquirrelRig;
            std::vector<std::pair<Vector3, float>> now;
            for (int f = 0; f < 4; ++f) now.emplace_back(it.sole(f) + Vector3{0.f, 0.006f, 0.f}, f < 2 ? 0.0095f : 0.011f);
            for (const auto j : {Rig::Pelvis, Rig::Back, Rig::Chest}) now.emplace_back(it.joint(j), 0.030f);
            now.emplace_back((it.joint(Rig::Chest) + it.joint(Rig::Neck)) * 0.5f, 0.031f);
            now.emplace_back(it.joint(Rig::Neck), 0.026f);
            now.emplace_back(it.joint(Rig::Head), 0.021f);
            now.emplace_back(it.joint(Rig::Head) * 1.8f - it.joint(Rig::Neck) * 0.8f, 0.014f);// its nose
            for (int k = 2; k < Rig::tail; k += 2) now.emplace_back(it.joint(static_cast<Rig::Joint>(Rig::Tail + k)), 0.022f);
            for (size_t i = 0; i < was_.size(); ++i) loose.push(was_[i].first, now[i].first, now[i].second);
            was_ = std::move(now);
        }

    private:
        std::vector<std::pair<Vector3, float>> was_;
    };

    // Now and then a gust goes through the wood, a front a few metres deep. It takes the loosest leaves along down here, and
    // some off the trees.
    class Gusts {

    public:
        // Of the air at a place, 0 between gusts and 1 in the midst of one.
        [[nodiscard]] float at(const Vector3& p) const {
            const float along = 0.8f * p.x + 0.6f * p.z, d = (since_ - 2.f - along / 3.2f) / 0.8f;
            return std::exp(-d * d);
        }
        [[nodiscard]] Vector3 air(const Vector3& p) const {
            const float much = at(p);
            if (much < 0.02f) return {};
            const float over = p.y - groundAt(p.x, p.z), patch = ramp(0.35f, 0.65f, noiseAt(1.1f * p.x + 9.f, 1.1f * p.z, 71, 2));
            // Among the leaves the ground holds it back.
            const float speed = much * std::lerp(1.50f, 2.4f, ramp(0.05f, 1.5f, over)) * std::lerp(0.72f, 1.f, patch);
            return {0.8f * speed, 0.f, 0.6f * speed};
        }
        void update(float dt, LooseLitter& loose, const std::function<bool(const Vector3&)>& unseen) {
            since_ += dt;
            if (since_ > next_) since_ = 0.f, next_ = dice_.nextFloat(13.f, 21.f), leaves_ = dice_.nextInt(13, 18);
            // They come off as it passes over the crowns, so as to fall through the light in the gap.
            if (leaves_ > 0 && since_ > 0.6f && dice_.nextFloat() < 7.f * dt) {
                --leaves_;
                const float x = dice_.nextFloat(-1.9f, 0.9f), z = dice_.nextFloat(-2.4f, 0.6f);
                loose.fall({x, groundAt(x, z) + dice_.nextFloat(2.2f, 3.8f), z}, unseen);
            }
        }

    private:
        math::Rng dice_{77u};
        float since_ = 100.f, next_ = 106.f;
        int leaves_ = 0;
    };

    // How far out a standing trunk goes, all round it and up to where the squirrel climbs. Its mesh is open at the foot, so a
    // distance to it does not tell the wood from the air.
    class TrunkFace {

    public:
        TrunkFace(const BufferGeometry& geometry, const Matrix4& at)
            : foot_(at.elements[12], at.elements[13] - kBelow, at.elements[14]), out_(static_cast<size_t>(kRound) * kUp, 0.f) {
            const auto& p = geometry.getAttribute<float>("position")->array();
            const auto* index = geometry.getIndex();
            const size_t corners = index ? index->count() : p.size() / 3;
            const auto corner = [&](size_t i) {
                const size_t v = index ? static_cast<size_t>(index->array()[i]) : i;
                return Vector3(p[3 * v], p[3 * v + 1], p[3 * v + 2]).applyMatrix4(at) - foot_;
            };
            const float top = kCell * kUp;
            for (size_t t = 0; t + 2 < corners; t += 3) {
                const Vector3 a = corner(t), ab = corner(t + 1) - a, ac = corner(t + 2) - a;
                if (a.y > top + 0.1f || std::hypot(a.x, a.z) > 1.6f) continue;
                const int n = 1 + static_cast<int>(std::max({ab.length(), ac.length(), (ac - ab).length()}) / (0.4f * kCell));
                for (int i = 0; i <= n; ++i) {
                    for (int j = 0; i + j <= n; ++j) {
                        const Vector3 q = a + ab * (static_cast<float>(i) / static_cast<float>(n)) + ac * (static_cast<float>(j) / static_cast<float>(n));
                        if (float* cell = find(q)) *cell = std::max(*cell, std::hypot(q.x, q.z));
                    }
                }
            }
        }
        [[nodiscard]] bool within(const Vector3& p) const {
            const Vector3 q = p - foot_;
            const float* cell = const_cast<TrunkFace*>(this)->find(q);
            return cell && std::hypot(q.x, q.z) < *cell;
        }
        // On the bark that high over its foot, so far round it from +z toward +x.
        [[nodiscard]] Vector3 at(float up, float round) const {
            const Vector3 way{std::sin(round), 0.f, std::cos(round)};
            const float* cell = const_cast<TrunkFace*>(this)->find(way + Vector3{0.f, up + kBelow, 0.f});
            return foot_ + Vector3{0.f, up + kBelow, 0.f} + way * ((cell ? *cell : 0.f) + 0.005f);
        }

    private:
        static constexpr int kRound = 540, kUp = 300;
        static constexpr float kCell = 0.01f, kBelow = 0.3f;
        Vector3 foot_;
        std::vector<float> out_;

        float* find(const Vector3& q) {
            const int up = static_cast<int>(std::floor(q.y / kCell)), round = static_cast<int>((std::atan2(q.z, q.x) / (2.f * math::PI) + 0.5f) * kRound) % kRound;
            return up < 0 || up >= kUp ? nullptr : &out_[static_cast<size_t>(up) * kRound + static_cast<size_t>(round)];
        }
    };

}// namespace

int main(int argc, char** argv) {

    std::string shot, film;
    bool withSquirrel = true;
    float startAt = 0.f;
    std::optional<Vector3> beside;
    std::optional<GraphicsAPI> api;
    int frames = 90, width = 1600, height = 900;
    [[maybe_unused]] int samples = 0;
    bool timing = false;
    [[maybe_unused]] bool dof = true;
    float fov = 47.f, sunElevation = 25.f, sunAzimuth = 24.f, exposure = 0.f;
    Vector3 cam{0.25f, 0.47f, 2.35f}, target{-0.20f, 0.24f, -1.15f};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (a == "--shot") shot = next();
        else if (a == "--frames") frames = static_cast<int>(number());
        else if (a == "--pathtrace") samples = static_cast<int>(number());
        else if (a == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (a == "--cam") cam.x = number(), cam.y = number(), cam.z = number();
        else if (a == "--target") target.x = number(), target.y = number(), target.z = number();
        else if (a == "--fov") fov = number();
        else if (a == "--sun") sunElevation = number(), sunAzimuth = number();
        else if (a == "--exposure") exposure = number();
        else if (a == "--timing") timing = true;
        else if (a == "--no-dof") dof = false;
        else if (a == "--no-squirrel") withSquirrel = false;
        else if (a == "--at") startAt = number();
        else if (a == "--follow") {
            const float x = number(), y = number();
            beside = Vector3{x, y, number()};
        } else if (a == "--film") film = next();
        else if (a == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (a == "--gl") api = GraphicsAPI::OpenGL;
    }
    const bool capturing = !shot.empty() || !film.empty() || timing;
    if (!film.empty()) std::filesystem::create_directories(film);
    const auto began = std::chrono::steady_clock::now();
    const auto said = [&](const std::string& what) {
        std::cout << what << ", " << std::chrono::duration<float>(std::chrono::steady_clock::now() - began).count() << " s" << std::endl;
    };

    Canvas canvas("Forest patch", {{"size", WindowSize{width, height}}, {"vsync", false}, {"headless", capturing}});
    auto renderer = createRenderer(canvas, api);
#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
#else
    void* vk = nullptr;
#endif
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;
    renderer->toneMapping = ToneMapping::AgX;
    renderer->toneMappingExposure = exposure > 0.f ? exposure : 0.85f;

    Scene scene;

    // ---- the light: a low sun ahead and to the right, and the sky it makes ----
    const float up = math::degToRad(sunElevation), round = math::degToRad(sunAzimuth);
    const Vector3 toSun{std::cos(up) * std::sin(round), std::sin(up), -std::cos(up) * std::cos(round)};
    auto sky = Sky::create();
    sky->scale.setScalar(4000.f);
    auto& air = sky->materialAs<ShaderMaterial>()->uniforms;
    air.at("turbidity").value<float>() = 6.f;
    air.at("rayleigh").value<float>() = 1.6f;
    air.at("mieCoefficient").value<float>() = 0.005f;
    air.at("mieDirectionalG").value<float>() = 0.8f;
    air.at("sunPosition").value<Vector3>().copy(toSun);
    scene.add(sky);
    auto sun = DirectionalLight::create(Color(1.f, 0.78f, 0.54f), 17.f);
    sun->position.copy(toSun * 60.f);
    sun->castShadow = true;
    {
        auto* box = sun->shadow->camera->as<OrthographicCamera>();
        box->left = box->bottom = -14.f;
        box->right = box->top = 14.f;
        box->nearPlane = 1.f;
        box->farPlane = 160.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
    }
    scene.add(sun);
    // The Vulkan renderer lights the shade with the sky itself; the GL renderer only draws it.
    if (!vk) scene.add(HemisphereLight::create(Color(0.80f, 0.86f, 1.f), Color(0.42f, 0.28f, 0.15f), 2.6f));
    scene.fog = FogExp2(Color(0.80f, 0.74f, 0.60f), 0.0065f);

    math::Rng dice(20261224u);

    // ---- the trees, each kind grown while the rest is laid out ----
    struct Species {
        int preset;
        unsigned int seed;
        float autumn;
    };
    const std::vector<Species> species{{2, 404u, 0.50f}, {2, 606u, 0.62f}, {1, 303u, 0.f}, {1, 505u, 0.f}, {0, 101u, 0.45f}, {5, 1u, 0.40f}, {5, 3u, 0.55f}};
    std::vector<std::future<std::vector<TreeLevel>>> grown;
    for (const Species& s : species) {
        grown.push_back(std::async(std::launch::async, [s] {
            TreeParams p;
            applyPreset(s.preset, p);
            p.seed = s.seed;
            applyAutumn(s.preset, p, s.autumn);
            if (s.preset == 0) p.barkColor = {0.46f, 0.41f, 0.34f};// weathered
            TreeLodOptions close;
            if (s.preset != 5) close.closeBark = 7.f;
            return buildTreeLevels(p, makeTreeSkin(p, 1024), close);
        }));
    }
    std::vector<std::vector<Matrix4>> at(species.size());
    std::vector<Vector3> taken;// x, z and how much room it keeps
    const auto put = [&](size_t kind, float x, float z, float size, float room) {
        for (const Vector3& t : taken) {
            if (std::hypot(t.x - x, t.y - z) < 0.5f * (t.z + room)) return false;
        }
        taken.emplace_back(x, z, room);
        Matrix4 m = standing(x, groundAt(x, z) - 0.02f, z, dice.nextFloat(0.f, 6.28f), size, 0.f);
        followSlope(m, (groundAt(x + 0.5f, z) - groundAt(x - 0.5f, z)), (groundAt(x, z + 0.5f) - groundAt(x, z - 0.5f)));
        at[kind].push_back(m);
        return true;
    };
    // Those that frame the picture: an old oak, birches in the gap behind it, a spruce by the light.
    put(4, -2.5f, -3.5f, 1.05f, 3.2f);
    put(0, 0.45f, -5.1f, 1.25f, 3.f);
    put(1, -1.9f, -8.3f, 1.35f, 3.f);
    put(2, 4.6f, -2.2f, 1.45f, 3.f);
    std::vector<std::vector<TreeLevel>> levelsOf(species.size());
    const auto levels = [&](size_t kind) -> const std::vector<TreeLevel>& {
        if (levelsOf[kind].empty()) levelsOf[kind] = grown[kind].get();
        return levelsOf[kind];
    };

    // ---- what is too large to be moved: log, stones and the feet of the trees ----
    SurfaceSet solids, trunk;// what the squirrel climbs: the log, and the old oak
    LitterBed bed({-kPatch - 0.3f, -kPatch - 0.3f}, {kPatch + 0.3f, kPatch + 0.3f}, groundAt, 0.01f);
    {
        LogParams p;
        p.seed = 5;
        p.length = 4.4f;
        p.radius = 0.17f;
        p.moss = 0.62f;
        p.stubs = 6;
        const auto log = makeFallenLog(p);
        const float x = 0.35f, z = -1.35f, yaw = 0.33f;
        const Vector3 a{x - 1.6f * std::cos(yaw), 0.f, z + 1.6f * std::sin(yaw)}, b{x + 1.6f * std::cos(yaw), 0.f, z - 1.6f * std::sin(yaw)};
        const float ya = groundAt(a.x, a.z), yb = groundAt(b.x, b.z);
        Quaternion turn, pitch;
        turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
        pitch.setFromAxisAngle({0.f, 0.f, 1.f}, std::atan2(yb - ya, 3.2f));
        auto lying = Group::create();
        // Down until it touches along most of its length: it has lain there for years.
        float gap = 0.f;
        for (float t = -1.9f; t <= 1.9f; t += 0.1f) gap = std::max(gap, 0.5f * (ya + yb) + t * (yb - ya) / 3.2f - groundAt(x + t * std::cos(yaw), z - t * std::sin(yaw)));
        lying->position.set(x, 0.5f * (ya + yb) - 0.8f * gap - 0.02f, z);
        lying->quaternion.copy(turn.multiply(pitch));
        lying->updateMatrixWorld(true);
        for (const auto& [g, m] : {std::pair{log.levels[0], log.material}, std::pair{log.splinters, log.splinterMaterial}}) {
            auto mesh = Mesh::create(g, m);
            mesh->castShadow = mesh->receiveShadow = true;
            lying->add(mesh);
        }
        bed.settle(*log.levels[1], *lying->matrixWorld);
        solids.addGeometry(*log.levels[1], *lying->matrixWorld);
        scene.add(lying);
    }
    struct Stone {
        float x, z, size, yaw;
        std::uint64_t seed;
    };
    for (const Stone& s : {Stone{-1.75f, -0.55f, 0.85f, 0.7f, 4}, Stone{-1.12f, 0.12f, 0.30f, 2.1f, 9}, Stone{2.1f, -0.15f, 0.55f, 4.f, 12}, Stone{2.35f, -3.1f, 0.95f, 1.3f, 21}}) {
        terrain::RockParams p;
        p.seed = s.seed;
        p.size = s.size;
        p.dress(terrain::RockLook::Mossy);
        const auto rock = terrain::makeRock(p);
        auto mesh = Mesh::create(rock.levels[s.size > 0.5f ? 1 : 0], rock.material);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->position.set(s.x, groundAt(s.x, s.z) - 0.03f, s.z);
        mesh->rotation.y = s.yaw;
        mesh->updateMatrixWorld(true);
        bed.settle(*rock.levels[1], *mesh->matrixWorld);
        scene.add(mesh);
    }
    for (size_t kind = 0; kind < at.size(); ++kind) {
        for (const Matrix4& m : at[kind]) {
            if (std::max(std::abs(m.elements[12]), std::abs(m.elements[14])) < kPatch + 1.f) bed.settle(*levels(kind)[1].trunk, m, 0.8f);
        }
    }
    if (withSquirrel) trunk.addGeometry(*levels(4)[1].trunk, at[4].front());
    said("log, stones and the trees by them");

    // ---- where the moss, the sorrel and the leaves are ----
    const auto raised = [&](float x, float z) { return bed.height(x, z) - bed.depth(x, z) - groundAt(x, z); };// by a log or a stone
    const auto mossy = [&](float x, float z) { return ramp(0.55f, 0.66f, noiseAt(0.75f * x, 0.75f * z, 31) + 0.05f * noiseAt(4.f * x, 4.f * z, 32) - 0.22f * ramp(1.5f, 0.5f, std::hypot(0.7f * x, z - 1.1f))); };
    const auto sorrelly = [&](float x, float z) { return ramp(0.55f, 0.65f, noiseAt(0.62f * x + 40.f, 0.62f * z, 33)); };

    std::vector<std::shared_ptr<Kinds>> kinds;
    const auto grow = [&](WildPlant plant, int seeds, const std::vector<ScatterField::Place>& places, float farthest = 1e9f) {
        const auto material = makeWildPlantMaterial(plant);
        auto from = wildPlantDistances(plant);
        from[0] = std::max(from[0], 4.f);// this is looked at from close by
        auto k = std::make_shared<Kinds>(seeds, [plant](int s, int l) { return makeWildPlant(plant, s, l); }, from, material, places, farthest);
        scene.add(k);
        kinds.push_back(k);
    };
    const auto anywhere = [&](float half) { return std::pair{dice.nextFloat(-half, half), dice.nextFloat(-half, half)}; };

    // Moss: on what has lain longest, the log and the stones, and in cushions run together on the ground.
    {
        std::vector<ScatterField::Place> places;
        for (int i = 0; i < 26000; ++i) {
            const auto [x, z] = anywhere(kPatch);
            const float over = raised(x, z), chance = dice.nextFloat(), scale = dice.nextFloat(0.70f, 1.15f), yaw = dice.nextFloat(0.f, 6.28f), tone = dice.nextFloat(0.80f, 1.25f);
            const Vector3 n = bed.normal(x, z);
            const bool on = over > 0.05f;
            const float share = on ? 0.95f * ramp(0.60f, 0.90f, n.y) * ramp(0.36f, 0.52f, noiseAt(1.9f * x, 1.9f * z, 35)) : 0.55f * mossy(x, z);
            if (chance > share) continue;
            // Not on an edge, where half of it would stand out into the air. Over the round back of the log it bends.
            bool lies = true;
            for (int k = 0; k < 6 && lies; ++k) {
                const float a = 1.0472f * static_cast<float>(k), dx = 0.085f * std::cos(a), dz = 0.085f * std::sin(a);
                lies = bed.height(x + dx, z + dz) > bed.height(x, z) - (n.x * dx + n.z * dz) / std::max(n.y, 0.3f) - 0.10f;
            }
            if (!lies) continue;
            Quaternion tilt, turn;
            tilt.setFromUnitVectors({0.f, 1.f, 0.f}, n);
            turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
            auto& p = places.emplace_back();
            // Lower on the log and the stones than on the ground.
            const float s = (on ? 0.95f : 1.25f) * scale, tall = on ? 0.85f : 1.15f;
            p.at.compose({x, bed.height(x, z) - 0.006f, z}, tilt.multiply(turn), {s, tall * s, s});
            p.color = Color(tone, tone, tone);
        }
        std::cout << "moss " << places.size() << std::endl;
        grow(WildPlant::FeatherMoss, 8, places);
    }

    // ---- the litter, the oldest first ----
    struct Fallen {
        Litter kind;
        int count, seeds;
        float youngest, oldest, loft;
    };
    struct Lying {
        ScatterField::Place place;
        bool under;// of the layer that came down first
    };
    std::map<Litter, std::vector<Lying>> lying;
    std::map<Litter, int> shapes;
    const auto fall = [&](const Fallen& f) {
        shapes[f.kind] = f.seeds;
        const bool leaves = isLeaf(f.kind);
        for (int i = 0; i < f.count; ++i) {
            const auto [x, z] = anywhere(kPatch);
            LitterBed::Piece p;
            p.x = x, p.z = z;
            p.yaw = dice.nextFloat(0.f, 6.28f), p.scale = dice.nextFloat(0.72f, 1.2f);
            p.size = litterSize(f.kind), p.loft = f.loft;
            const float chance = dice.nextFloat(), age = dice.nextFloat(f.youngest, f.oldest), hue = dice.nextFloat(), stands = dice.nextFloat(), how = dice.nextFloat(0.25f, 1.05f);
            // Those that came down last lie loose, and one in three stands against its neighbours: the sun shines through it.
            if (leaves && f.oldest < 0.7f && stands < 0.34f) p.prop = stands < 0.17f ? how : -how;
            // Leaves drift into the hollows; moss and sorrel shed most of them.
            float share = leaves ? 0.35f + 0.9f * noiseAt(0.9f * x, 0.9f * z, 41) : 0.8f;
            if (leaves) share *= 1.f - 0.80f * mossy(x, z);
            if (raised(x, z) > 0.05f) share *= 0.30f;
            if (chance > share) continue;
            if (const auto at = bed.drop(p)) lying[f.kind].push_back({{*at, litterColor(f.kind, age, hue)}, (leaves || f.kind == Litter::Crumbs) && f.oldest >= 1.f});
        }
    };
    fall({Litter::Crumbs, 21000, 6, 0.f, 1.f, 0.0015f});
    fall({Litter::Needles, 9000, 6, 0.f, 1.f, 0.0008f});
    fall({Litter::OakLeaf, 17000, 16, 0.62f, 1.f, 0.0042f});
    fall({Litter::BirchLeaf, 15000, 16, 0.60f, 1.f, 0.0026f});
    fall({Litter::HazelLeaf, 5000, 8, 0.60f, 1.f, 0.0036f});
    fall({Litter::BarkFlake, 1500, 5, 0.f, 1.f, 0.004f});
    fall({Litter::Twig, 1100, 10, 0.f, 1.f, 0.004f});
    fall({Litter::OakLeaf, 9000, 16, 0.20f, 0.66f, 0.0060f});
    fall({Litter::BirchLeaf, 14000, 16, 0.f, 0.55f, 0.0036f});
    fall({Litter::HazelLeaf, 3000, 8, 0.05f, 0.5f, 0.0055f});
    fall({Litter::AspenLeaf, 2600, 8, 0.f, 0.5f, 0.0040f});
    fall({Litter::Cone, 70, 4, 0.f, 0.8f, 0.018f});
    fall({Litter::Twig, 260, 10, 0.f, 1.f, 0.004f});
    size_t pieces = 0;
    LooseLitter loose(bed, 3u);
    for (auto& [kind, all] : lying) {
        pieces += all.size();
        // Any of its shapes anywhere: the old and the new ones share them.
        dice.shuffle(all.begin(), all.end());
        std::vector<ScatterField::Place> places;
        std::vector<bool> under;
        for (const auto& one : all) places.push_back(one.place), under.push_back(one.under);
        auto k = std::make_shared<Kinds>(shapes[kind], [kind = kind](int s, int l) { return makeLitter(kind, s, l); }, litterDistances(kind), makeLitterMaterial(kind), places, 1e9f, under);
        k->loosen(loose, kind);
        scene.add(k);
        kinds.push_back(k);
    }
    said("litter, " + std::to_string(pieces) + " pieces");

    // ---- the ground under it, and on beyond it ----
    const auto carpet = makeLitterGround({{Litter::OakLeaf, 1.f, 0.35f, 1.f}, {Litter::BirchLeaf, 0.75f, 0.05f, 1.f}, {Litter::HazelLeaf, 0.3f, 0.2f, 1.f}, {Litter::AspenLeaf, 0.12f, 0.f, 0.6f}, {Litter::Needles, 0.25f}}, 7u, 3.f, 3072, 3.2f);
    auto soil = MeshStandardMaterial::create();
    soil->map = carpet.color;
    soil->normalMap = carpet.normal;
    soil->vertexColors = true;
    soil->roughness = 0.88f;
    for (const auto& g : {groundMesh(kPatch + 0.4f, 0.03f, 0.f, carpet.size), groundMesh(24.f, 0.16f, kPatch, carpet.size), groundMesh(110.f, 1.2f, 23.f, carpet.size)}) {
        auto mesh = Mesh::create(g, soil);
        mesh->receiveShadow = true;
        mesh->castShadow = true;
        scene.add(mesh);
    }
    said("ground");

    // ---- what grows ----
    {
        // Wood sorrel in carpets, in the half shade.
        std::vector<ScatterField::Place> sorrel, bilberry, grass, moss;
        for (int i = 0; i < 9000; ++i) {
            const auto [x, z] = anywhere(kPatch + 3.f);
            const float chance = dice.nextFloat(), scale = dice.nextFloat(0.7f, 1.15f), yaw = dice.nextFloat(0.f, 6.28f), tone = dice.nextFloat(0.85f, 1.2f);
            const bool inside = std::max(std::abs(x), std::abs(z)) < kPatch;
            if (chance > 0.42f * sorrelly(x, z) || (inside && raised(x, z) > 0.04f)) continue;
            sorrel.push_back({standing(x, groundAt(x, z) + (inside ? 0.4f * bed.depth(x, z) : 0.f), z, yaw, scale, 0.9f), Color(tone, tone, 0.9f * tone)});
        }
        grow(WildPlant::WoodSorrel, 6, sorrel);
        for (int i = 0; i < 5200; ++i) {
            const auto [x, z] = anywhere(26.f);
            const float chance = dice.nextFloat(), pick = dice.nextFloat(), scale = dice.nextFloat(0.7f, 1.1f), yaw = dice.nextFloat(0.f, 6.28f), away = std::hypot(x, z - 2.f);
            if (away < 3.4f || (std::max(std::abs(x), std::abs(z)) < kPatch && raised(x, z) > 0.04f)) continue;
            const float patch = noiseAt(0.24f * x, 0.24f * z, 51);
            if (pick < 0.7f && chance < ramp(0.50f, 0.62f, patch)) bilberry.push_back({standing(x, groundAt(x, z), z, yaw, scale)});
            else if (pick >= 0.7f && chance < 0.6f * ramp(0.52f, 0.40f, patch)) grass.push_back({standing(x, groundAt(x, z), z, yaw, 0.8f * scale), Color(1.25f, 1.05f, 0.75f)});
        }
        grow(WildPlant::Bilberry, 4, bilberry);
        grow(WildPlant::HairGrass, 3, grass);

        // Ferns: those by the log and the stones each in its place, more where it is damp behind them.
        std::vector<ScatterField::Place> fern;
        const auto plant = [&](float x, float z, float scale) { fern.push_back({standing(x, groundAt(x, z) - 0.01f, z, dice.nextFloat(0.f, 6.28f), scale, 0.4f), Color(1.f, 1.f, 1.f)}); };
        plant(-0.95f, -0.72f, 0.80f);
        plant(1.55f, -0.75f, 0.92f);
        plant(-2.55f, -1.45f, 1.05f);
        plant(2.75f, -1.9f, 1.0f);
        plant(-0.25f, -2.35f, 0.95f);
        plant(-1.55f, 0.85f, 0.55f);
        for (int i = 0; i < 900; ++i) {
            const auto [x, z] = anywhere(26.f);
            const float chance = dice.nextFloat(), scale = dice.nextFloat(0.75f, 1.2f);
            if (std::hypot(x, z - 1.f) < 3.6f || chance > ramp(0.50f, 0.64f, noiseAt(0.21f * x + 70.f, 0.21f * z, 52))) continue;
            plant(x, z, scale);
        }
        std::cout << "sorrel " << sorrel.size() << ", bilberry " << bilberry.size() << ", grass " << grass.size() << ", ferns " << fern.size() << std::endl;
        grow(WildPlant::WoodFern, 5, fern);
    }
    said("plants");

    // ---- the wood ----
    std::vector<std::shared_ptr<Group>> nearby;
    {
        // The rest: spruce in groups on the shady side, birch where a gap lets the light in, hazel round the gap. The sun comes
        // in by a lane where old trees have fallen.
        const Vector2 way{std::sin(round), -std::cos(round)};
        for (int i = 0; i < 9000; ++i) {
            const auto [x, z] = anywhere(kWood);
            const float away = std::hypot(x, z), chance = dice.nextFloat(), pick = dice.nextFloat(), grow_ = dice.nextFloat(0.85f, 1.2f);
            if (away > kWood || std::hypot(x, z - 1.5f) < 5.5f) continue;
            const float along = x * way.x + z * way.y, across = std::abs(x * way.y - z * way.x);
            const float lane = along > 0.f ? 5.6f + 0.05f * along : 0.f;
            if (across < lane && along < 46.f) continue;
            const float edge = std::min(ramp(16.f, 5.f, away) + (along > 0.f ? ramp(lane + 5.f, lane, across) : 0.f), 1.f);
            const float dark = noiseAt(0.06f * x, 0.06f * z, 61);
            if (chance > 0.25f + 0.75f * ramp(0.3f, 0.6f, noiseAt(0.09f * x, 0.09f * z, 62))) continue;
            if (pick < 0.16f * edge) put(5 + static_cast<size_t>(i % 2), x, z, 0.9f * grow_, 2.6f);
            else if (pick < 0.16f + 0.62f * std::clamp(edge + 0.9f - 1.2f * ramp(0.42f, 0.56f, dark), 0.f, 1.f)) put(static_cast<size_t>(i % 2), x, z, 1.35f * grow_, 3.6f);
            else if (pick > 0.96f) put(4, x, z, 1.25f * grow_, 9.f);
            else if (dark > 0.44f || pick > 0.8f) put(2 + static_cast<size_t>(i % 2), x, z, (edge > 0.6f ? 0.45f : 1.5f) * grow_, 3.6f);
        }
        for (size_t s = 0; s < species.size(); ++s) {
            // Those one can walk up to change level each by itself, the rest in groups.
            std::vector<Matrix4> near, far;
            for (const Matrix4& m : at[s]) (std::hypot(m.elements[12], m.elements[14]) < 12.f ? near : far).push_back(m);
            if (!near.empty()) {
                nearby.push_back(makeStand(levels(s), near, 0.5f));
                scene.add(nearby.back());
            }
            if (!far.empty()) scene.add(makeStand(levels(s), far, 9.f));
        }
        said("wood, " + std::to_string(taken.size()) + " trees");
    }

    // ---- who lives here: it eats and forages in front of the log, runs along it and climbs the old oak ----
    std::shared_ptr<fauna::Squirrel> squirrel;
    std::function<void()> itsDay;
    if (withSquirrel) {
        const Vector3 oakFoot{at[4].front().elements[12], at[4].front().elements[13], at[4].front().elements[14]};
        const auto floor = [&, oakFoot](float x, float z) {
            const float ground = groundAt(x, z), top = std::max(std::abs(x), std::abs(z)) < kPatch ? bed.height(x, z) : ground;
            // Seen from above the foot of the oak is a hill; the trunk itself is what it climbs there.
            return top - ground > 0.12f && std::hypot(x - oakFoot.x, z - oakFoot.z) < 1.3f ? ground : top;
        };
        const TrunkFace bark(*levels(4)[1].trunk, at[4].front());
        const auto solid = [&, floor, bark](const Vector3& p) {
            const float over = p.y - floor(p.x, p.z), e = 0.02f;
            const float sx = (floor(p.x + e, p.z) - floor(p.x - e, p.z)) / (2.f * e), sz = (floor(p.x, p.z + e) - floor(p.x, p.z - e)) / (2.f * e);
            return std::min({over / std::sqrt(1.f + std::min(sx * sx + sz * sz, 8.f)), solids.distance(p, 0.4f), bark.within(p) ? -trunk.distance(p, 0.4f) : trunk.distance(p, 0.4f)});
        };
        fauna::SquirrelParams p;
        p.seed = 2;
        squirrel = std::make_shared<fauna::Squirrel>(p, solid);
        scene.add(squirrel);
        const auto on = [floor](float x, float z) { return Vector3{x, floor(x, z) + 0.01f, z}; };
        const auto onLog = [floor, on](float x) {// the crown of it there
            float best = -1.f, crown = -1.f;
            for (float z = -1.9f; z < -0.6f; z += 0.02f) {
                const float low = std::min({floor(x, z - 0.05f), floor(x, z), floor(x, z + 0.05f)}) - groundAt(x, z);
                if (low > best) best = low, crown = z;
            }
            return on(x, crown);
        };
        squirrel->place(on(0.42f, 1.02f), {-1.f, 0.f, 0.30f});
        itsDay = [s = squirrel.get(), on, onLog, bark] {
            using Act = fauna::Squirrel::Act;
            s->act(Act::Eat, 9.f).act(Act::Rise, 2.5f).go({on(0.62f, 0.70f), on(0.34f, 0.76f)}, 0.20f).act(Act::Dig, 4.5f).go({on(0.05f, 0.45f)}).act(Act::Forage, 3.f).go({on(-0.10f, -0.35f)}).act(Act::Stand, 1.5f);
            s->go({on(-0.16f, -0.62f)}).go({onLog(-0.20f)}, 0.55f).go({onLog(0.20f), onLog(0.60f)}, 0.22f).act(Act::Sit, 4.f);
            s->go({onLog(0.20f), onLog(-0.30f)}, 0.22f).go({on(-0.62f, -1.45f)}, 0.60f).go({on(-1.55f, -2.35f)});
            s->go({bark.at(0.20f, 0.70f), bark.at(0.60f, 0.70f), bark.at(1.40f, 0.60f)}, 0.18f).act(Act::Cling, 3.f).go({bark.at(0.70f, 0.70f), bark.at(0.25f, 0.70f)}, 0.18f).go({on(-1.55f, -2.35f)}, 0.22f).go({on(-1.45f, -2.2f), on(-0.72f, -1.32f)});
            s->go({onLog(-0.55f)}, 0.55f).go({on(-0.42f, -0.42f)}, 0.60f).act(Act::Dig, 4.f).go({on(0.42f, 1.02f), on(0.30f, 1.06f)});
        };
        itsDay();
        for (float t = 0.f; t < startAt; t += 1.f / 60.f) {
            squirrel->update(1.f / 60.f);
            if (!squirrel->busy()) itsDay();
        }
        said("squirrel");
    }

    // ---- the camera ----
    PerspectiveCamera camera(fov, canvas.aspect(), 0.03f, 6000.f);
    camera.position.copy(cam);
    camera.position.y += groundAt(cam.x, cam.z);
    OrbitControls controls{camera, canvas};
    controls.target.copy(target);
    controls.target.y += groundAt(target.x, target.z);
    controls.minDistance = 0.4f;
    controls.maxDistance = 6.f;
    controls.update();

#ifdef THREEPP_WITH_VULKAN
    if (vk) {
        if (!shot.empty() || !film.empty()) vk->setRenderScale(1.f);
        vk->setSunAngularRadius(0.35f);
        vk->setFogAnisotropy(0.72f);
        vk->setBloomIntensity(0.10f);
        vk->setBloomThreshold(1.1f);
        vk->setDepthOfField(dof);
        vk->setCameraExposure(4.f, 1.f / 125.f, 100.f);// f/4: only its blur counts here
        vk->setFocusDistance(camera.position.distanceTo(controls.target));
        vk->setColorGrade({{0.f, 0.f, 0.f}, {1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}, 1.18f, 1.08f});
    }
#endif

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    Stir stir;
    Gusts gusts;
    loose.air([&](const Vector3& p) { return gusts.air(p); });
    Frustum view;// of the last frame

    Clock clock;
    float time = 0.f;
    [[maybe_unused]] float focus = 0.f;
    int frame = 0;
    std::vector<float> took;// with --timing: every frame of a walk round the log, looking about (ms)
    auto last = std::chrono::steady_clock::now();
    canvas.animate([&] {
        const float dt = !film.empty() && frame > kWarm ? 1.f / 30.f : (capturing ? 1.f / 60.f : clock.getDelta());
        time += dt;
        controls.update();
        if (timing) {
            const auto now = std::chrono::steady_clock::now();
            if (frame > 60) took.push_back(std::chrono::duration<float, std::milli>(now - last).count());
            last = now;
            const float t = static_cast<float>(frame) / static_cast<float>(frames), a = 2.f * math::PI * t;
            camera.position.set(3.0f * std::sin(a), 0.f, -1.2f + 3.2f * std::cos(a));
            camera.position.y = groundAt(camera.position.x, camera.position.z) + 0.75f + 0.25f * std::sin(3.f * a);
            const float look = a + math::PI + 0.9f * std::sin(5.f * a);
            camera.lookAt(camera.position + Vector3{std::sin(look), -0.15f, std::cos(look)});
        }
        if (squirrel) {
            // Every level of it is made ready in the first frame too.
            squirrel->levels().autoUpdate = frame > 0;
            for (const auto& level : squirrel->levels().children) level->visible = frame == 0 || level->visible;
            squirrel->update(dt);
            if (!squirrel->busy()) itsDay();
            const Vector3 it = squirrel->joint(fauna::SquirrelRig::Chest);
            if (beside) {
                const float ease = frame == 0 ? 1.f : 1.f - std::exp(-3.5f * dt);
                controls.target.lerp(it, ease);
                camera.position.copy(controls.target + *beside);
                camera.position.y = std::max(camera.position.y, groundAt(camera.position.x, camera.position.z) + 0.10f);
                camera.lookAt(controls.target);
            }
#ifdef THREEPP_WITH_VULKAN
            // The lens is on its head as long as that is near and in view, or else on what the camera is turned about.
            if (vk && !timing) {
                Vector3 sight;
                camera.getWorldDirection(sight);
                const Vector3 toHead = squirrel->joint(fauna::SquirrelRig::Head) - camera.position;
                const float away = toHead.length(), aim = away < 5.f && toHead.dot(sight) > 0.86f * away ? away : camera.position.distanceTo(controls.target);
                focus += (aim - focus) * (frame == 0 ? 1.f : std::min(1.f, 4.f * dt));
                vk->setFocusDistance(focus);
            }
#endif
        }
        gusts.update(dt, loose, [&](const Vector3& p) { return !view.containsPoint(p); });
        if (squirrel) stir(*squirrel, loose);
        loose.update(dt);
        scene.wind = {Vector2(0.8f, 0.6f), 0.35f, time};
        for (const auto& k : kinds) k->update(camera.position, !vk);
        // Every level of the near trees is in the first frame, so that none is made ready as one walks up to it.
        const auto showAll = [&](bool all) {
            for (const auto& stand : nearby) {
                stand->traverseType<LOD>([&](LOD& tree) {
                    tree.autoUpdate = !all;
                    for (const auto& level : tree.children) level->visible = true;
                });
            }
        };
        if (frame == 0) showAll(true);
        renderer->render(scene, camera);
        if (frame == 0) showAll(false);
        view.setFromProjectionMatrix(Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
        ++frame;
        if (frame == 1) {
            size_t triangles = 0;
            for (const auto& k : kinds) triangles += k->triangles();
            said("first frame, " + std::to_string(triangles / 1000) + " thousand triangles on the floor");
        }
        if (!film.empty()) {
            if (frame > kWarm) {
                const auto n = std::to_string(frame - kWarm - 1);
                renderer->writeFramebuffer(std::filesystem::path(film) / (std::string(4 - std::min<size_t>(4, n.size()), '0') + n + ".png"));
            }
            if (frame < kWarm + frames) return;
            std::exit(0);
        }
        if (!capturing || frame < frames) return;
        if (!took.empty()) {
            std::sort(took.begin(), took.end());
            const auto at = [&](float share) { return took[static_cast<size_t>(share * static_cast<float>(took.size() - 1))]; };
            std::cout << "frame gbuffer-to-screen, median " << at(0.5f) << ", one in twenty over " << at(0.95f) << ", longest " << at(1.f) << " ms" << std::endl;
        }
#ifdef THREEPP_WITH_VULKAN
        if (vk && timing) {
            const auto t = vk->lastFrameTimings();
            std::cout << "gbuffer " << t.rasterGbufMs << ", instances " << t.instanceExpandMs << ", tlas " << t.tlasRefitMs << ", shade " << t.pathTraceMs << ", rtao " << t.rtaoMs << ", gi " << t.giGatherMs << ", denoise " << t.denoiseMs
                      << ", taa " << t.taaMs << ", dof " << t.dofMs << ", fog " << t.froxelMs + t.fogMarchMs << " ms" << std::endl;
        }
#endif
        if (!shot.empty()) {
            const std::filesystem::path out{shot};
            renderer->writeFramebuffer(out);
            said("wrote " + out.string());
#ifdef THREEPP_WITH_VULKAN
            if (vk && samples > 0) {
                std::filesystem::path traced = out;
                traced.replace_extension(".pt.png");
                vk->pathTraceToFile(scene, camera, traced, static_cast<uint32_t>(samples), {.maxBounces = 32, .fireflyClamp = 12.f});
                said("path traced " + traced.string());
            }
#endif
        }
        // The last frame has to be back before the program ends: a driver that is still drawing for it has to be reset.
        (void) renderer->readRGBPixels();
        std::exit(0);
    });
}
