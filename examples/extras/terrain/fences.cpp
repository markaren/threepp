// Generated fences, each style with the gates that belong to it, and a panel for their parameters.
//
//   fences [--vulkan | --gl] [--view styles | plot | <style>] [--seed N] [--top N] [--height f] [--weathering f]
//          [--paint RRGGBB | --bare] [--width f] [--double] [--flip] [--open f] [--inwards] [--no-grass]
//          [--eye x,y,z] [--at x,y,z]
//
// `--view styles` shows all of them, in three rows, and `--view plot` a garden with a single and a double gate
// of their own widths, whose fence is of pickets until another style is chosen in the panel.
// `picket`, `board`, `ranch`, `roundpole`, `iron` and `chain` show one that goes round a corner, away from the
// road or, with `--inwards`, towards it. `--top` is how pales and bars end: 0 pointed, 1 round, 2 flat. The
// android is 1.78 m tall.

#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/terrain/Fence.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using threepp::terrain::Fence;

namespace {

    const std::vector<std::string> styleNames{"picket", "board", "ranch", "roundpole", "iron", "chain"};

    // A gravel path of this half width through a gate, along `way` and as far as `reach` on either side.
    struct Walk {
        Vector2 at, way;
        float half, reach;

        // A place on the ground as (along the path's line, across from its middle), and how far along the gate is.
        [[nodiscard]] Vector2 local(float x, float z) const { return {x * way.x + z * way.y, (x - at.x) * way.y - (z - at.y) * way.x}; }
        [[nodiscard]] float gate() const { return at.x * way.x + at.y * way.y; }
    };

    std::vector<Walk> pathsThrough(const Fence& fence, float reach) {

        std::vector<Walk> out;
        const auto& p = fence.params();
        for (const auto& g : p.gates) {
            const auto &a = p.path[static_cast<std::size_t>(g.side)], &b = p.path[(static_cast<std::size_t>(g.side) + 1) % p.path.size()];
            const float length = a.distanceTo(b);
            const Vector2 along((b.x - a.x) / length, (b.y - a.y) / length);
            const float x = fence.position.x, z = fence.position.z;
            out.push_back({{x + a.x + along.x * g.at, z + a.y + along.y * g.at}, {-along.y, along.x}, 0.5f * g.width - 0.06f, reach});
        }
        return out;
    }

    // How far a path's edge at `along` is from its middle, on one side of it: the same for paths on one line.
    float edgeOf(const Walk& walk, float along, float side) {

        static const math::ImprovedNoise noise;
        const float line = walk.at.x * walk.way.y - walk.at.y * walk.way.x;
        return walk.half + 0.05f * noise.noise(along * 2.1f, 3.f * side, line) + 0.02f * noise.noise(along * 9.f, 3.f * side, line);
    }

    bool onPath(const std::vector<Walk>& paths, float x, float z) {

        return std::any_of(paths.begin(), paths.end(), [&](const Walk& walk) {
            const auto v = walk.local(x, z);
            return std::abs(v.x - walk.gate()) < walk.reach && std::abs(v.y) < edgeOf(walk, v.x, v.y < 0.f ? -1.f : 1.f);
        });
    }

    std::shared_ptr<Texture> tiled(const std::string& file, bool colour, float repeat) {

        static TextureLoader loader;
        auto t = loader.load(std::string(DATA_FOLDER) + "/textures/" + file, colour ? ColorSpace::sRGB : ColorSpace::NoColorSpace)->clone();
        t->wrapS = t->wrapT = TextureWrapping::MirroredRepeat;
        t->repeat.set(repeat, repeat);
        t->anisotropy = 8;
        t->needsUpdate();
        return t;
    }

    std::shared_ptr<Mesh> makeLawn() {

        constexpr float size = 60.f;
        auto m = MeshStandardMaterial::create();
        m->color.setRGB(0.36f, 0.52f, 0.26f);
        m->map = tiled("pbr/forrest_ground_01/forrest_ground_01_diff_1k.jpg", true, size / 1.8f);
        m->normalMap = tiled("pbr/forrest_ground_01/forrest_ground_01_nor_gl_1k.jpg", false, size / 1.8f);
        m->roughness = 1.f;
        auto g = PlaneGeometry::create(size, size);
        g->rotateX(-math::PI / 2);
        auto lawn = Mesh::create(g, m);
        lawn->receiveShadow = true;
        return lawn;
    }

    std::shared_ptr<Mesh> makePath(const Walk& walk) {

        const int n = static_cast<int>(std::ceil(2.f * walk.reach / 0.08f));
        std::vector<float> position, normal, uv;
        std::vector<unsigned int> index;
        for (int i = 0; i <= n; ++i) {
            const float past = walk.reach * (2.f * static_cast<float>(i) / static_cast<float>(n) - 1.f), along = walk.gate() + past;
            for (const float side : {-1.f, 1.f}) {
                const float across = side * edgeOf(walk, along, side);
                position.insert(position.end(), {walk.at.x + past * walk.way.x + across * walk.way.y, 0.004f, walk.at.y + past * walk.way.y - across * walk.way.x});
                normal.insert(normal.end(), {0.f, 1.f, 0.f});
                uv.insert(uv.end(), {along, across});
            }
            const auto k = static_cast<unsigned int>(2 * i);
            if (i < n) index.insert(index.end(), {k, k + 2, k + 1, k + 1, k + 2, k + 3});
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setIndex(index);
        auto m = MeshStandardMaterial::create();
        m->color.setRGB(0.62f, 0.62f, 0.64f);
        m->map = tiled("sand.jpg", true, 0.6f);
        m->roughness = 1.f;
        auto path = Mesh::create(g, m);
        path->receiveShadow = true;
        return path;
    }

    // Tufts of grass everywhere but on the paths, one to each cell of a grid and moved about in it.
    std::shared_ptr<Group> makeGrass(const std::vector<Walk>& paths, const Vector2& half) {

        using vegetation::WildPlant;
        auto grass = Group::create();
        math::Rng rng(7);
        constexpr float cell = 0.17f;
        std::vector<Matrix4> places[3];
        for (float z0 = -half.y; z0 < half.y; z0 += cell) {
            for (float x0 = -half.x; x0 < half.x; x0 += cell) {
                const float x = x0 + cell * rng.nextFloat(), z = z0 + cell * rng.nextFloat(), s = rng.nextFloat(0.3f, 0.5f), turn = rng.nextFloat(0.f, math::TWO_PI);
                const auto k = static_cast<std::size_t>(rng.nextInt(0, 2));
                if (onPath(paths, x, z)) continue;
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, turn);
                places[k].emplace_back().compose({x, 0.f, z}, q, {s, s, s});
            }
        }
        const auto material = vegetation::makeWildPlantMaterial(WildPlant::Grass);
        for (int k = 0; k < 3; ++k) {
            auto tufts = InstancedMesh::create(vegetation::makeWildPlant(WildPlant::Grass, 11 + k, 1), material, places[k].size());
            for (std::size_t i = 0; i < places[k].size(); ++i) tufts->setMatrixAt(i, places[k][i]);
            tufts->receiveShadow = true;
            grass->add(tufts);
        }
        return grass;
    }

    std::optional<Vector3> point(const char* text) {

        Vector3 v;
        if (std::sscanf(text, "%f,%f,%f", &v.x, &v.y, &v.z) == 3) return v;
        return std::nullopt;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "picket";
    std::optional<Vector3> eye, at;
    int seed = 0, top = 0;
    float height = 0.f, weathering = -1.f, width = 1.f, open = 0.f;// height and weathering: the style's own
    bool twoLeaves = false, flipped = false, bare = false, grass = true, inwards = false;
    std::optional<Color> paint;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool more = i + 1 < argc;
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--double") twoLeaves = true;
        else if (arg == "--flip") flipped = true;
        else if (arg == "--bare") bare = true;
        else if (arg == "--no-grass") grass = false;
        else if (arg == "--inwards") inwards = true;
        else if (arg == "--view" && more) view = argv[++i];
        else if (arg == "--seed" && more) seed = std::atoi(argv[++i]);
        else if (arg == "--top" && more) top = std::clamp(std::atoi(argv[++i]), 0, 2);
        else if (arg == "--height" && more) height = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--weathering" && more) weathering = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--width" && more) width = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--open" && more) open = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--paint" && more) paint = Color(static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 16)));
        else if (arg == "--eye" && more) eye = point(argv[++i]);
        else if (arg == "--at" && more) at = point(argv[++i]);
    }
    const auto named = std::find(styleNames.begin(), styleNames.end(), view);
    const bool all = view == "styles", plot = view == "plot";
    int style = named == styleNames.end() ? 0 : static_cast<int>(named - styleNames.begin());

    Canvas canvas("Fences", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

    Scene scene;
    RGBELoader hdrLoader;
    if (auto sky = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
        scene.environment = sky;
        scene.background = sky;
    }

    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 2.6f);
    sun->position.set(-7.f, 9.f, 8.f);
    sun->castShadow = true;
    {
        auto* cam = sun->shadow->camera->as<OrthographicCamera>();
        const float reach = all ? 8.f : plot ? 9.f : 6.f;
        cam->left = cam->bottom = -reach;
        cam->right = cam->top = reach;
        cam->nearPlane = 1.f;
        cam->farPlane = 40.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.00003f;
        sun->shadow->normalBias = 0.002f;
    }
    scene.add(sun);

    // A style as it usually is, but for what the command line says.
    const auto params = [&](int s) {
        auto p = Fence::Params::of(static_cast<Fence::Style>(s));
        if (height > 0.f) p.height = height;
        if (weathering >= 0.f) p.weathering = weathering;
        if (paint) p.color = *paint;
        if (bare || paint) p.painted = !bare;
        return p;
    };
    auto chosen = params(style);// of the only one, where there are not all of them

    std::vector<std::shared_ptr<Fence>> fences;
    std::shared_ptr<Object3D> garden;
    const auto build = [&] {
        for (const auto& f : fences) scene.remove(*f);
        if (garden) scene.remove(*garden);
        fences.clear();
        double made = 0.0;
        const auto put = [&](Fence::Params p, float x, float z) {
            p.seed = static_cast<std::uint64_t>(seed);
            p.top = static_cast<Fence::Top>(top);
            const auto start = std::chrono::steady_clock::now();
            auto fence = Fence::create(p);
            made += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            fence->position.set(x, 0.f, z);
            scene.add(fence);
            fences.push_back(fence);
        };
        if (all) {
            for (int i = 0; i < 6; ++i) {
                auto p = params(i);
                p.path = {{-2.4f, 0.f}, {2.4f, 0.f}};
                p.gates = {{0, 2.4f, width, twoLeaves, open, flipped}};
                // the high ones behind
                constexpr float x[] = {-2.7f, -2.7f, 2.7f, -2.7f, 2.7f, 2.7f}, z[] = {3.f, -3.f, 3.f, 0.f, 0.f, -3.f};
                put(p, x[i], z[i]);
            }
        } else if (plot) {
            auto p = chosen;
            const auto round = Fence::Params::plot(p.style, 9.f, 7.f);
            p.path = round.path;
            p.closed = true;
            p.gates = {{0, 2.6f, 1.f, false, open, flipped}, {1, 3.5f, 3.f, true, open}};
            put(p, 0.f, 0.f);
        } else {
            auto p = chosen;
            p.path = {{-3.2f, 0.f}, {3.1f, 0.f}, {3.1f, inwards ? 2.7f : -2.7f}};
            p.gates = {{0, 3.2f, width, twoLeaves, open, flipped}};
            put(p, 0.f, 0.f);
        }
        std::vector<Walk> paths;
        for (const auto& f : fences) {
            for (const auto& each : pathsThrough(*f, all ? 1.5f : plot ? 3.f : 6.f)) paths.push_back(each);
        }
        garden = Group::create();
        garden->add(makeLawn());
        for (const auto& each : paths) garden->add(makePath(each));
        if (grass) garden->add(makeGrass(paths, all ? Vector2(6.5f, 6.f) : plot ? Vector2(7.f, 6.f) : Vector2(5.f, 4.5f)));
        scene.add(garden);

        std::size_t triangles = 0;
        for (const auto& f : fences) {
            f->traverseType<Mesh>([&](Mesh& m) {
                const auto* many = dynamic_cast<const InstancedMesh*>(&m);
                triangles += m.geometry()->getIndex()->count() / 3 * (many ? many->count() : 1);
            });
        }
        std::cout << fences.size() << (fences.size() == 1 ? " fence in " : " fences in ") << made << " ms, " << triangles << " triangles" << std::endl;
    };
    build();

    auto person = HumanoidModel::create();
    person->position.set(all ? 0.f : plot ? 0.4f : 1.9f, 0.f, all ? 3.2f : plot ? 4.4f : 0.75f);
    person->rotation.y = -0.5f;
    scene.add(person);

    PerspectiveCamera camera(45.f, canvas.aspect(), 0.02f, 200.f);
    OrbitControls controls{camera, canvas};
    if (all) {
        camera.position.set(-1.8f, 3.7f, 10.2f);
        controls.target.set(-0.1f, 0.35f, 0.2f);
    } else if (plot) {
        camera.position.set(-5.2f, 3.8f, 8.8f);
        controls.target.set(-0.1f, 0.f, 0.3f);
    } else {
        camera.position.set(-1.4f, 1.6f, 5.2f);
        controls.target.set(0.f, 0.65f, -0.2f);
    }
    if (eye) camera.position.copy(*eye);
    if (at) controls.target.copy(*at);
    controls.update();

    bool editing = false, changed = false;
    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Fences");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        panel.onChange([&] { changed = true; });
        if (!all) {
            panel.select("Style", style, styleNames).onChange([&](int) { chosen = params(style); });
            panel.slider("Height (m)", chosen.height, 0.6f, 3.f);
            panel.slider("Spacing (m)", chosen.postSpacing, 0.6f, 4.f);
            panel.slider("Weathering", chosen.weathering, 0.f, 1.f);
            panel.checkbox("Painted", chosen.painted);
            panel.color("Colour", chosen.color);
        }
        panel.select("Top", top, {"pointed", "round", "flat"});
        panel.slider("Seed", seed, 0, 100);
        if (!plot) {
            panel.slider("Gate width (m)", width, 0.7f, 3.f);
            panel.checkbox("Two leaves", twoLeaves);
        }
        panel.checkbox("Flipped", flipped);
        panel.slider("Gates open", open, 0.f, 1.f);
        panel.checkbox("Grass", grass);
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    float shown = open;
    canvas.animate([&] {
        if (open != shown) {// for which nothing has to be built again
            for (const auto& f : fences) {
                for (std::size_t i = 0; i < f->params().gates.size(); ++i) f->swing(i, open);
            }
            shown = open;
            changed = false;
        }
        if (changed && !editing) {
            build();
            changed = false;
        }
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
