// Drone Race: a lap of nine gates through a clearing, flown with the keys.
//
// Built here, when it is opened, and not stored as JSON like the other examples:
// the ground, the trees and the grass are megabytes of vertices and a page of code.
// Once it is open it is a document like any other, and Save writes all of it.
//
// The scripts are files of their own, in drone_race/, compiled in by CMake
// (DroneRaceScripts.hpp) and put into the scene as inline source.

#include "ExampleSceneData.hpp"

#include "DroneRaceScripts.hpp"

#include "threepp/extras/editor/PhysicsConfig.hpp"
#include "threepp/extras/editor/ScriptConfig.hpp"
#include "threepp/extras/editor/SoundConfig.hpp"
#include "threepp/extras/editor/TerrainConfig.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/extras/core/Shape.hpp"
#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/extras/vegetation/GrassTiles.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/geometries/ExtrudeGeometry.hpp"
#include "threepp/geometries/ExtrudeTextGeometry.hpp"
#include "threepp/geometries/RoundedBoxGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <future>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    constexpr int kOrange = 0xff5a0a;

    float smooth(float from, float to, float v) {

        const float t = std::clamp((v - from) / (to - from), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    float mix(float a, float b, float t) { return a + (b - a) * t; }

    // Around 0, about -1 to 1.
    float noise(float x, float z, float layer = 0.f) {

        static const math::ImprovedNoise perlin;
        return perlin.noise(x, 17.3f * layer + 0.5f, z);
    }

    // Does `work` for 0, 1, ... `parts`, side by side where there are threads.
    template<class Work>
    void atOnce(int parts, const Work& work) {

#ifdef __EMSCRIPTEN__
        for (int i = 0; i < parts; ++i) work(i);
#else
        std::vector<std::future<void>> running;
        for (int i = 0; i < parts; ++i) running.push_back(std::async(std::launch::async, [&work, i] { work(i); }));
        for (auto& one : running) one.get();
#endif
    }

    // ---------------------------------------------------------------- the course

    struct GateSpot {
        float x, z;
        float lift = 0.f;// its opening above the ground (m)
    };

    // The start first, the way of flying round it counter-clockwise.
    constexpr std::array<GateSpot, 9> kGates{{{55.f, 22.f},
                                              {60.f, -30.f},
                                              {37.f, -78.f},
                                              {-11.f, -90.f, 2.6f},
                                              {-54.f, -57.f},
                                              {-36.f, -10.f},
                                              {-62.f, 33.f},
                                              {-36.f, 77.f},
                                              {18.f, 82.f}}};

    // The line through the gates, as points about a metre apart.
    class Course {

    public:
        Course() {

            std::vector<Vector3> points;
            for (const auto& gate : kGates) points.emplace_back(gate.x, 0.f, gate.z);
            CatmullRomCurve3 curve(points, true);
            line_ = curve.getSpacedPoints(560);
            line_.pop_back();// the first again
        }

        [[nodiscard]] const std::vector<Vector3>& line() const { return line_; }

        // Which of the points is nearest to a place.
        [[nodiscard]] std::size_t nearest(float x, float z) const {

            std::size_t at = 0;
            float best = 1e9f;
            for (std::size_t i = 0; i < line_.size(); ++i) {
                const float d = (line_[i].x - x) * (line_[i].x - x) + (line_[i].z - z) * (line_[i].z - z);
                if (d < best) best = d, at = i;
            }
            return at;
        }

        // How far a place is from the line.
        [[nodiscard]] float distance(float x, float z) const {

            const auto& p = line_[nearest(x, z)];
            return std::hypot(p.x - x, p.z - z);
        }

        // The way through a gate, as an angle about up: 0 looks along -Z.
        [[nodiscard]] float heading(const GateSpot& gate) const {

            const auto at = nearest(gate.x, gate.z);
            const auto& from = line_[(at + line_.size() - 2) % line_.size()];
            const auto& to = line_[(at + 2) % line_.size()];
            return std::atan2(from.x - to.x, from.z - to.z);
        }

    private:
        std::vector<Vector3> line_;
    };

    // ---------------------------------------------------------------- the ground

    constexpr float kWorld = 360.f;// m along each side
    constexpr int kCells = 180;

    // Easy ground in the clearing, hills round it.
    float groundHeight(float x, float z) {

        const float r = std::hypot(x, z * 0.95f);
        const float rolling = 2.3f * noise(x * 0.016f, z * 0.016f) + 0.7f * noise(x * 0.045f, z * 0.045f, 1.f);
        const float hills = 17.f + 13.f * noise(x * 0.014f, z * 0.014f, 2.f) + 3.f * noise(x * 0.05f, z * 0.05f, 3.f);
        return rolling + smooth(108.f, 185.f, r) * hills;
    }

    std::shared_ptr<DataTexture> picture(std::vector<unsigned char> pixels, unsigned int width, unsigned int height) {

        auto texture = DataTexture::create(std::move(pixels), width, height);
        texture->colorSpace = ColorSpace::sRGB;
        texture->magFilter = Filter::Linear;
        texture->minFilter = Filter::LinearMipmapLinear;
        texture->generateMipmaps = true;
        texture->anisotropy = 8;
        texture->needsUpdate();
        return texture;
    }

    // Meadow, darker where it is damp, and mown along the course.
    std::shared_ptr<DataTexture> paintGround(const Course& course) {

        constexpr int kSide = 2048;
        std::vector<unsigned char> pixels(static_cast<std::size_t>(kSide) * kSide * 4, 255);

        // The course's distance on a coarse grid, read between: every pixel
        // against every point of the line would take seconds.
        constexpr int kCoarse = 180;
        std::vector<float> far(static_cast<std::size_t>(kCoarse + 1) * (kCoarse + 1));
        for (int j = 0; j <= kCoarse; ++j) {
            for (int i = 0; i <= kCoarse; ++i) {
                const float x = (static_cast<float>(i) / kCoarse - 0.5f) * kWorld, z = (static_cast<float>(j) / kCoarse - 0.5f) * kWorld;
                far[static_cast<std::size_t>(j) * (kCoarse + 1) + i] = course.distance(x, z);
            }
        }
        const auto distance = [&](float u, float v) {
            const float x = u * kCoarse, y = v * kCoarse;
            const int i = std::min(static_cast<int>(x), kCoarse - 1), j = std::min(static_cast<int>(y), kCoarse - 1);
            const auto at = [&](int a, int b) { return far[static_cast<std::size_t>(b) * (kCoarse + 1) + a]; };
            return mix(mix(at(i, j), at(i + 1, j), x - i), mix(at(i, j + 1), at(i + 1, j + 1), x - i), y - j);
        };

        const auto paintRows = [&](int first, int last) {
            math::Rng rng(static_cast<std::uint64_t>(first) + 5);
            for (int j = first; j < last; ++j) {
                for (int i = 0; i < kSide; ++i) {
                    // The picture's first row lies along the +Z edge.
                    const float u = (i + 0.5f) / kSide, v = 1.f - (j + 0.5f) / kSide;
                    const float x = (u - 0.5f) * kWorld, z = (v - 0.5f) * kWorld;
                    const float broad = 0.5f + 0.5f * noise(x * 0.03f, z * 0.03f, 4.f);
                    const float fine = 0.5f + 0.5f * noise(x * 0.35f, z * 0.35f, 5.f);
                    const float grain = rng.nextFloat(-1.f, 1.f);
                    Vector3 c(mix(0.27f, 0.40f, broad), mix(0.38f, 0.46f, broad), mix(0.15f, 0.19f, broad));
                    c.multiplyScalar(0.86f + 0.22f * fine + 0.07f * grain);

                    // The way round, cut short and paler, with the mower's edge.
                    const float d = distance(u, v) + 0.35f * noise(x * 0.5f, z * 0.5f, 6.f);
                    const float cut = 1.f - smooth(3.1f, 3.9f, d);
                    Vector3 mown(0.47f, 0.57f, 0.25f);
                    mown.multiplyScalar(0.95f + 0.10f * fine + 0.05f * grain);
                    // In strips across it, one way and the other: what the speed is seen by.
                    if (cut > 0.f) mown.multiplyScalar(course.nearest(x, z) / 5 % 2 ? 1.05f : 0.90f);
                    c.lerp(mown, 0.85f * cut);

                    auto* p = &pixels[(static_cast<std::size_t>(j) * kSide + i) * 4];
                    p[0] = static_cast<unsigned char>(std::clamp(c.x, 0.f, 1.f) * 255.f);
                    p[1] = static_cast<unsigned char>(std::clamp(c.y, 0.f, 1.f) * 255.f);
                    p[2] = static_cast<unsigned char>(std::clamp(c.z, 0.f, 1.f) * 255.f);
                }
            }
        };
        atOnce(8, [&](int part) { paintRows(kSide * part / 8, kSide * (part + 1) / 8); });
        return picture(std::move(pixels), kSide, kSide);
    }

    void solid(Object3D& object, PhysicsConfig::Shape shape, PhysicsConfig::Body body = PhysicsConfig::Body::Static, float mass = 1.f) {

        PhysicsConfig config;
        config.enabled = true;
        config.body = body;
        config.shape = shape;
        config.mass = mass;
        config.friction = 0.4f;
        config.restitution = 0.3f;
        config.write(object);
    }

    std::shared_ptr<Mesh> buildGround(const Course& course) {

        // A terrain of the editor's: its brushes and its inspector section work
        // on this one too.
        auto config = TerrainConfig::makeDefault();
        config.params.seed = 11;
        config.params.worldSize = kWorld;
        config.params.resolution = kCells;
        auto geometry = config.bake().geometry;
        const auto* position = geometry->getAttribute<float>("position");
        std::vector<float> heights(static_cast<std::size_t>(position->count()));
        for (std::size_t i = 0; i < heights.size(); ++i) {
            heights[i] = groundHeight(position->getX(i), position->getZ(i));
        }
        TerrainConfig::setHeights(*geometry, heights);
        geometry->computeVertexNormals();
        geometry->computeBoundingBox();
        geometry->computeBoundingSphere();

        auto material = MeshStandardMaterial::create();
        material->map = paintGround(course);
        material->map->flipY = false;
        material->roughness = 0.96f;
        auto ground = Mesh::create(geometry, material);
        ground->name = "Ground";
        ground->receiveShadow = true;
        config.write(*ground);
        solid(*ground, PhysicsConfig::Shape::TriMesh);
        return ground;
    }

    // ---------------------------------------------------------------- what grows

    struct TreeKind {
        vegetation::TreeLevel near, far;
    };

    // One mesh of wood and one of leaves, light enough to stand by the hundred, and
    // a lighter pair for those that are only seen from afar.
    TreeKind growKind(int preset, unsigned int seed, const std::array<float, 3>& leaf) {

        vegetation::TreeParams params;
        params.seed = seed;
        vegetation::applyPreset(preset, params);
        if (preset != 0) params.surfaceRoots = 0;// too thin to show: the trees stand 15 cm down in the ground
        // Brighter than leaves are: they let the sun through as well, which is as
        // much light again and does not happen here.
        params.leafColor = leaf;
        for (float& c : params.barkColor) c = std::min(1.f, 1.28f * c);
        const auto skin = vegetation::makeTreeSkin(params);

        vegetation::TreeGenerator generator(seed);
        generator.buildSkeleton(params);

        const bool needles = params.leafStyle == vegetation::LeafStyle::Needle, blades = params.leafStyle == vegetation::LeafStyle::Leaf;
        auto bark = MeshStandardMaterial::create();
        bark->map = skin.bark;
        bark->normalMap = skin.barkNormal;
        bark->roughness = 0.92f;
        bark->vertexColors = true;
        auto leaves = MeshStandardMaterial::create();
        leaves->map = skin.leaf;
        leaves->alphaTest = skin.alphaTest * 0.8f;
        leaves->roughness = 0.85f;
        leaves->side = Side::Double;
        leaves->vertexColors = true;

        const auto near = needles ? vegetation::TreeDetail{0.016f, 0.16f, 0.4f, 0.4f} : blades ? vegetation::TreeDetail{0.010f, 0.12f, 0.4f, 0.3f} : vegetation::TreeDetail{0.010f, 0.28f, 0.55f, 0.25f};
        const auto far = needles ? vegetation::TreeDetail{0.028f, 0.07f, 0.3f, 0.7f} : blades ? vegetation::TreeDetail{0.025f, 0.035f, 0.3f, 0.5f} : vegetation::TreeDetail{0.025f, 0.10f, 0.35f, 0.4f};
        const auto level = [&](const vegetation::TreeDetail& detail) {
            vegetation::TreeLevel out;
            out.trunk = generator.makeTrunkGeometry(params, detail);
            out.foliage = generator.makeLeafGeometry(params, detail);
            out.trunkMaterial = bark;
            out.foliageMaterial = leaves;
            return out;
        };
        return {level(near), level(far)};
    }

    struct Tree {
        Vector3 position;
        float scale;
        int kind;
        bool near;
    };

    std::vector<Tree> plantTrees(const Course& course) {

        constexpr int kOak = 0, kBirch = 2, kSpruce = 4;// of the kinds below, the first of each
        std::vector<Tree> trees;
        math::Rng rng(41);
        const auto room = [&](float x, float z, float apart) {
            return std::none_of(trees.begin(), trees.end(), [&](const Tree& t) {
                return std::hypot(t.position.x - x, t.position.z - z) < apart;
            });
        };
        const auto plant = [&](float x, float z, int kind, float scale, bool near) {
            trees.push_back({{x, groundHeight(x, z) - 0.15f, z}, scale, kind, near});
        };

        // In the clearing, in loose groups and off the line by a wingspan or three.
        constexpr std::size_t kInside = 64;
        for (int tries = 0; tries < 6000 && trees.size() < kInside; ++tries) {
            const float x = rng.nextFloat(-92.f, 92.f), z = rng.nextFloat(-108.f, 108.f);
            const float d = course.distance(x, z);
            // An oak's crown is wide, and the view follows three metres up.
            const bool birch = noise(x * 0.02f, z * 0.02f, 8.f) > 0.f || d < 10.f;
            if (d < (birch ? 6.8f : 10.f) || noise(x * 0.04f, z * 0.04f, 7.f) < -0.08f || !room(x, z, 7.5f)) continue;
            if (std::hypot(x - kGates[0].x - 8.f, z - kGates[0].z - 16.f) < 30.f) continue;// the start is in the sun
            plant(x, z, (birch ? kBirch : kOak) + (rng.nextFloat() < 0.5f ? 0 : 1), rng.nextFloat(0.75f, 1.1f), true);
        }
        // The wood round it: birch and oak at the edge, spruce behind them.
        for (int tries = 0; tries < 12000 && trees.size() < kInside + 300; ++tries) {
            const float x = rng.nextFloat(-172.f, 172.f), z = rng.nextFloat(-172.f, 172.f);
            const float r = std::hypot(x, z * 0.95f), d = course.distance(x, z);
            if (r < 98.f || d < 22.f || !room(x, z, r < 118.f ? 7.f : 6.f)) continue;
            if (r < 118.f && rng.nextFloat() < 0.35f) continue;
            const bool spruce = rng.nextFloat() < smooth(100.f, 130.f, r) * 0.85f;
            const int kind = spruce ? kSpruce : (rng.nextFloat() < 0.6f ? kBirch : kOak) + (rng.nextFloat() < 0.5f ? 0 : 1);
            plant(x, z, kind, rng.nextFloat(0.85f, 1.35f), d < 40.f);
        }
        return trees;
    }

    void buildTrees(Scene& scene, const std::vector<Tree>& trees) {

        struct Recipe {
            int preset;
            unsigned int seed;
            std::array<float, 3> leaf;
        };
        const std::array<Recipe, 5> recipes{{{0, 21, {0.50f, 0.64f, 0.23f}},
                                             {0, 58, {0.54f, 0.67f, 0.22f}},
                                             {2, 33, {0.66f, 0.80f, 0.29f}},
                                             {2, 74, {0.72f, 0.83f, 0.31f}},
                                             {1, 12, {0.22f, 0.36f, 0.19f}}}};
        std::array<TreeKind, recipes.size()> kinds;
        atOnce(static_cast<int>(recipes.size()), [&](int i) { kinds[i] = growKind(recipes[i].preset, recipes[i].seed, recipes[i].leaf); });

        auto wood = Group::create();
        wood->name = "Trees";
        // By quarter of the field, so that what is behind the view is left out.
        math::Rng rng(3);
        std::vector<float> turns;
        for (std::size_t i = 0; i < trees.size(); ++i) turns.push_back(rng.nextFloat(0.f, math::TWO_PI));
        for (std::size_t kind = 0; kind < kinds.size(); ++kind) {
            for (const bool near : {true, false}) {
                for (int quarter = 0; quarter < 9; ++quarter) {
                    std::vector<Matrix4> places;
                    for (std::size_t i = 0; i < trees.size(); ++i) {
                        const auto& tree = trees[i];
                        const auto third = [](float v) { return v < -60.f ? 0 : v < 60.f ? 1 : 2; };
                        if (tree.kind != static_cast<int>(kind) || tree.near != near ||
                            third(tree.position.x) * 3 + third(tree.position.z) != quarter) continue;
                        Quaternion turn;
                        turn.setFromAxisAngle({0, 1, 0}, turns[i]);
                        Matrix4 m;
                        m.compose(tree.position, turn, Vector3(tree.scale, tree.scale, tree.scale));
                        places.push_back(m);
                    }
                    if (places.empty()) continue;
                    const auto& level = near ? kinds[kind].near : kinds[kind].far;
                    const auto add = [&](const char* part, const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material) {
                        auto mesh = InstancedMesh::create(geometry, material, places.size());
                        for (std::size_t i = 0; i < places.size(); ++i) mesh->setMatrixAt(i, places[i]);
                        mesh->instanceMatrix()->needsUpdate();
                        mesh->name = std::string(part) + " " + std::to_string(kind + 1) + (near ? "" : " far");
                        mesh->castShadow = true;
                        mesh->receiveShadow = material != level.foliageMaterial;
                        wood->add(mesh);
                    };
                    add("Wood", level.trunk, level.trunkMaterial);
                    add("Leaves", level.foliage, level.foliageMaterial);
                }
            }
        }
        scene.add(wood);

        // What can be hit: the trunks, as high as anybody flies between them, and
        // the end of the world.
        auto trunks = Group::create();
        trunks->name = "Trunks";
        const auto shape = CylinderGeometry::create(0.32f, 0.38f, 7.f, 8);
        const auto unseen = MeshBasicMaterial::create();
        for (const auto& tree : trees) {
            if (!tree.near) continue;
            auto trunk = Mesh::create(shape, unseen);
            trunk->name = "Trunk";
            trunk->visible = false;
            trunk->position.copy(tree.position);
            trunk->position.y += 3.4f;
            solid(*trunk, PhysicsConfig::Shape::Convex);
            trunks->add(trunk);
        }
        scene.add(trunks);
        auto edge = Group::create();
        edge->name = "Edge";
        for (int i = 0; i < 4; ++i) {
            const float s = i % 2 ? 1.f : -1.f, at = 0.5f * kWorld - 4.f;
            auto wall = Mesh::create(BoxGeometry::create(i < 2 ? 4.f : kWorld, 160.f, i < 2 ? kWorld : 4.f), unseen);
            wall->name = "Wall";
            wall->visible = false;
            wall->position.set(i < 2 ? s * at : 0.f, 60.f, i < 2 ? 0.f : s * at);
            solid(*wall, PhysicsConfig::Shape::Box);
            edge->add(wall);
        }
        scene.add(edge);
    }

    void buildGrass(Scene& scene, const Course& course) {

        // A tuft, and many of them along both sides of the way.
        math::Rng rng(19);
        std::vector<vegetation::GrassBlade> blades;
        for (int i = 0; i < 16; ++i) {
            vegetation::GrassBlade blade;
            const float a = rng.nextFloat(0.f, math::TWO_PI), r = 0.26f * std::sqrt(rng.nextFloat());
            blade.position.set(r * std::cos(a), -0.02f, r * std::sin(a));
            blade.scale.set(rng.nextFloat(0.7f, 1.2f), rng.nextFloat(0.13f, 0.30f), 1.f);
            blade.yaw.setFromEuler(Euler(rng.nextFloat(-0.5f, 0.5f), rng.nextFloat(0.f, math::TWO_PI), rng.nextFloat(-0.5f, 0.5f)));
            blades.push_back(blade);
        }
        vegetation::GrassBladeStyle style;
        style.segments = 2;
        style.halfWidthBase = 0.013f;
        style.bottomColor = {0.055f, 0.11f, 0.02f};
        style.topColor = {0.24f, 0.33f, 0.07f};
        const auto tuft = vegetation::buildGrassGeometry(blades, style);
        // Lit as the ground it stands on is, from either side: both faces are there,
        // and all normals are up.
        {
            auto* normal = tuft->getAttribute<float>("normal");
            for (int i = 0; i < static_cast<int>(normal->count()); ++i) normal->setXYZ(i, 0.f, 1.f, 0.f);
            auto faces = tuft->getIndex()->array();
            const auto count = faces.size();
            for (std::size_t i = 0; i < count; i += 3) faces.insert(faces.end(), {faces[i], faces[i + 2], faces[i + 1]});
            tuft->setIndex(faces);
        }
        auto material = MeshStandardMaterial::create();
        material->vertexColors = true;
        material->roughness = 0.95f;

        constexpr int kPatches = 18;
        const auto& line = course.line();
        auto grass = Group::create();
        grass->name = "Grass";
        for (int patch = 0; patch < kPatches; ++patch) {
            std::vector<Matrix4> places;
            const std::size_t from = line.size() * patch / kPatches, to = line.size() * (patch + 1) / kPatches;
            for (std::size_t i = from; i < to; ++i) {
                for (int n = 0; n < 64; ++n) {
                    const float a = rng.nextFloat(0.f, math::TWO_PI), r = rng.nextFloat(2.5f, 17.f);
                    const float x = line[i].x + r * std::cos(a), z = line[i].z + r * std::sin(a);
                    const float d = course.distance(x, z);
                    // Thin at the mown edge, thick behind it, thin again far out.
                    const float share = smooth(3.4f, 5.f, d) * (1.f - smooth(11.f, 17.f, d));
                    if (rng.nextFloat() > share || noise(x * 0.12f, z * 0.12f, 9.f) < -0.35f) continue;
                    Quaternion turn;
                    turn.setFromAxisAngle({0, 1, 0}, rng.nextFloat(0.f, math::TWO_PI));
                    const float size = rng.nextFloat(0.8f, 1.6f);
                    Matrix4 m;
                    m.compose({x, groundHeight(x, z), z}, turn, {size, size * rng.nextFloat(0.8f, 1.2f), size});
                    places.push_back(m);
                }
            }
            if (places.empty()) continue;
            auto mesh = InstancedMesh::create(tuft, material, places.size());
            for (std::size_t i = 0; i < places.size(); ++i) mesh->setMatrixAt(i, places[i]);
            mesh->instanceMatrix()->needsUpdate();
            mesh->name = "Tufts " + std::to_string(patch + 1);
            mesh->receiveShadow = true;
            grass->add(mesh);
        }
        scene.add(grass);
    }

    // ---------------------------------------------------------------- things that are made

    std::shared_ptr<MeshStandardMaterial> painted(int color, float roughness = 0.7f, float metalness = 0.f) {

        auto material = MeshStandardMaterial::create();
        material->color = Color(color);
        material->roughness = roughness;
        material->metalness = metalness;
        return material;
    }

    std::shared_ptr<Mesh> part(Object3D& parent, const std::string& name, const std::shared_ptr<BufferGeometry>& geometry,
                               const std::shared_ptr<Material>& material, const Vector3& at = {}, const Euler& turned = Euler()) {

        auto mesh = Mesh::create(geometry, material);
        mesh->name = name;
        mesh->position.copy(at);
        mesh->rotation.copy(turned);
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        parent.add(mesh);
        return mesh;
    }

    std::shared_ptr<BufferGeometry> letters(const std::string& text, float size, float depth) {

        static const Font font = FontLoader().defaultFont();
        auto geometry = ExtrudeTextGeometry::create(text, ExtrudeTextGeometry::Options(font, size, depth));
        geometry->center();
        return geometry;
    }

    void write(Object3D& object, const char* source, std::initializer_list<std::pair<const char*, std::string>> fields = {}) {

        ScriptConfig config;
        config.source = source;
        for (const auto& [name, value] : fields) config.setField(name, value);
        config.write(object);
    }

    // An outline, pushed out along Z and centred there.
    std::shared_ptr<BufferGeometry> cutOut(const std::vector<Vector2>& outline, float thickness, float bevel) {

        ExtrudeGeometry::Options options;
        options.depth = thickness - 2.f * bevel;
        options.bevelEnabled = bevel > 0.f;
        options.bevelThickness = options.bevelSize = bevel;
        options.bevelOffset = -bevel;
        options.bevelSegments = 2;
        options.curveSegments = 8;
        auto geometry = ExtrudeGeometry::create(std::vector{Shape(outline)}, options);
        geometry->translate(0.f, 0.f, -0.5f * options.depth);
        return geometry;
    }

    // The look of a five inch racing quad at twice its size, to be seen from behind
    // at a distance: carbon arms, a shell over the electronics, the pack on top.
    // With a `ghost` material everything is of that, and what is small is left out.
    void buildQuad(Object3D& quad, const std::shared_ptr<Material>& ghost = nullptr) {

        const auto use = [&](const std::shared_ptr<Material>& material) { return ghost ? ghost : material; };
        const auto carbon = use(painted(0x1b1d21, 0.42f, 0.25f)), shell = use(painted(0xf3f3ef, 0.32f));
        const auto accent = use(painted(kOrange, 0.38f)), dark = use(painted(0x101114, 0.6f));
        const auto metal = use(painted(0xb9bec6, 0.28f, 0.85f));

        constexpr float kReach = 0.215f;// a motor from the middle, along each axis
        for (int i = 0; i < 2; ++i) {
            part(quad, "Arm", BoxGeometry::create(0.63f, 0.016f, 0.05f), carbon, {}, Euler(0.f, (i ? -1.f : 1.f) * math::PI / 4.f, 0.f));
        }
        part(quad, "Plate", BoxGeometry::create(0.12f, 0.012f, 0.34f), carbon, {0.f, 0.012f, 0.f});

        // The shell, cut from its side view: low at the nose, highest over the pack.
        const auto side = cutOut({{-0.20f, 0.00f}, {0.16f, 0.00f}, {0.205f, 0.03f}, {0.17f, 0.075f}, {0.06f, 0.105f}, {-0.12f, 0.10f}, {-0.205f, 0.055f}}, 0.125f, 0.016f);
        part(quad, "Shell", side, shell, {0.f, 0.02f, 0.f}, Euler(0.f, math::PI / 2.f, 0.f));
        const auto flash = cutOut({{-0.165f, 0.045f}, {0.10f, 0.045f}, {0.06f, 0.075f}, {-0.14f, 0.075f}}, 0.131f, 0.002f);
        part(quad, "Flash", flash, accent, {0.f, 0.02f, 0.f}, Euler(0.f, math::PI / 2.f, 0.f));
        part(quad, "Pack", RoundedBoxGeometry::create(0.082f, 0.05f, 0.17f, 2, 0.008f), dark, {0.f, 0.145f, 0.03f});
        part(quad, "Strap", BoxGeometry::create(0.088f, 0.056f, 0.028f), accent, {0.f, 0.145f, 0.03f});

        // The camera looks up, so that it looks ahead when the quad leans into it.
        auto eye = Group::create();
        eye->name = "Camera";
        eye->position.set(0.f, 0.075f, -0.19f);
        eye->rotation.x = 0.6f;
        quad.add(eye);
        part(*eye, "Body", BoxGeometry::create(0.05f, 0.05f, 0.045f), dark);
        part(*eye, "Lens", CylinderGeometry::create(0.019f, 0.022f, 0.03f, 16), metal, {0.f, 0.f, -0.034f}, Euler(math::PI / 2.f, 0.f, 0.f));

        // A blade, seen from above: narrow at the hub, widest half way, swept.
        const auto blade = cutOut({{0.012f, -0.008f}, {0.05f, -0.018f}, {0.10f, -0.016f}, {0.148f, -0.002f}, {0.15f, 0.006f}, {0.11f, 0.016f}, {0.05f, 0.016f}, {0.012f, 0.008f}}, 0.004f, 0.f);
        auto prop = painted(kOrange, 0.45f);
        prop->transparent = true;
        prop->opacity = 0.8f;
        auto blur = painted(0xffd9c2, 0.9f);
        blur->transparent = true;
        blur->opacity = 0.20f;
        blur->depthWrite = false;
        for (int i = 0; i < 4; ++i) {
            const Vector3 at((i & 1) ? kReach : -kReach, 0.f, (i & 2) ? kReach : -kReach);
            part(quad, "Motor Base", CylinderGeometry::create(0.034f, 0.036f, 0.02f, 18), dark, {at.x, 0.018f, at.z});
            part(quad, "Bell", CylinderGeometry::create(0.033f, 0.035f, 0.032f, 18), metal, {at.x, 0.046f, at.z});
            auto rotor = Group::create();
            rotor->name = "Prop " + std::to_string(i + 1);
            rotor->position.set(at.x, 0.07f, at.z);
            quad.add(rotor);
            part(*rotor, "Hub", CylinderGeometry::create(0.010f, 0.014f, 0.022f, 12), metal);
            for (int b = 0; b < 3 && !ghost; ++b) {
                auto arm = Group::create();
                arm->rotation.y = static_cast<float>(b) * math::TWO_PI / 3.f;
                rotor->add(arm);
                part(*arm, "Blade", blade, prop, {}, Euler(-math::PI / 2.f + 0.22f, 0.f, 0.f));
            }
            auto disc = part(*rotor, "Blur", CylinderGeometry::create(0.15f, 0.15f, 0.003f, 32), use(blur));
            disc->receiveShadow = false;
        }
        if (ghost) return;

        // Behind: the light the others see, and the aerials.
        auto lit = painted(0x200300, 0.5f);
        lit->emissive = Color(0xff2a08);
        lit->emissiveIntensity = 3.f;
        part(quad, "Tail Light", BoxGeometry::create(0.10f, 0.022f, 0.008f), lit, {0.f, 0.055f, 0.206f});
        for (const float lean : {-0.6f, 0.6f}) {
            auto aerial = Group::create();
            aerial->name = "Aerial";
            aerial->position.set(lean * 0.06f, 0.09f, 0.185f);
            aerial->rotation.set(0.5f, 0.f, -lean);
            quad.add(aerial);
            part(*aerial, "Rod", CylinderGeometry::create(0.004f, 0.004f, 0.13f, 8), dark, {0.f, 0.065f, 0.f});
            part(*aerial, "Cap", CylinderGeometry::create(0.011f, 0.011f, 0.022f, 12), accent, {0.f, 0.135f, 0.f});
        }
    }

    // A race gate: padded beams round an opening four metres square, its number
    // over it and a flag on each side. Raised ones stand on legs.
    void buildGate(Scene& scene, const Course& course, std::size_t index) {

        constexpr float kOpen = 4.f, kPad = 0.34f;
        const auto& spot = kGates[index];
        const float heading = course.heading(spot);
        const auto name = "Gate " + std::to_string(index + 1);
        const bool start = index == 0;
        const float floor = groundHeight(spot.x, spot.z);

        auto gate = Group::create();
        gate->name = name;
        gate->position.set(spot.x, floor, spot.z);
        gate->rotation.y = heading;
        scene.add(gate);

        // One mesh and one material of its own, which the race lights.
        auto pads = painted(0x2b62c4, 0.75f);
        const auto white = painted(0xf4f4f0, 0.7f), pole = painted(0x33383f, 0.5f, 0.4f);
        const float half = 0.5f * (kOpen + kPad), base = spot.lift;
        auto frame = part(*gate, name + " Pads", RoundedBoxGeometry::create(kOpen + 2.f * kPad, kPad, kPad, 3, 0.09f), pads, {0.f, base + kOpen + 0.5f * kPad, 0.f});
        solid(*frame, PhysicsConfig::Shape::Box);
        for (const float s : {-1.f, 1.f}) {
            // In thirds, the middle one white: what is read as a frame from afar.
            for (int third = 0; third < 3; ++third) {
                const float h = kOpen / 3.f;
                part(*gate, "Side", RoundedBoxGeometry::create(kPad, h, kPad, 3, 0.07f), third == 1 ? white : pads, {s * half, base + (static_cast<float>(third) + 0.5f) * h, 0.f});
            }
            auto post = part(*gate, "Post", BoxGeometry::create(0.3f, kOpen + base + 1.f, 0.3f), white, {s * half, 0.5f * (kOpen + base - 1.f), 0.f});
            post->visible = false;
            solid(*post, PhysicsConfig::Shape::Box);
        }
        if (base > 0.f) {
            auto sill = part(*gate, "Sill", RoundedBoxGeometry::create(kOpen + 2.f * kPad, kPad, kPad, 3, 0.09f), pads, {0.f, base - 0.5f * kPad, 0.f});
            solid(*sill, PhysicsConfig::Shape::Box);
            for (const float s : {-1.f, 1.f}) {
                part(*gate, "Leg", CylinderGeometry::create(0.08f, 0.08f, base + 1.f, 12), pole, {s * half, 0.5f * (base - 1.f) - 0.2f, 0.f});
            }
        }

        const auto board = painted(start ? 0x15181d : 0xf4f4f0, 0.6f);
        const float top = base + kOpen + kPad;
        part(*gate, "Board", RoundedBoxGeometry::create(start ? 4.4f : 1.3f, 0.95f, 0.16f, 2, 0.05f), board, {0.f, top + 0.5f, 0.f});
        part(*gate, "Number", letters(start ? "START" : std::to_string(index + 1), 0.62f, 0.05f), painted(start ? 0xf4f4f0 : 0x15181d, 0.6f), {0.f, top + 0.5f, 0.1f});

        // A feather flag on each side: a bent pole and the cloth inside the bend.
        std::vector<Vector2> cloth{{0.f, 0.9f}, {0.62f, 1.15f}, {0.72f, 2.6f}, {0.66f, 3.6f}, {0.42f, 4.25f}, {0.12f, 4.4f}, {0.f, 4.2f}};
        auto fabric = painted(start ? kOrange : 0xf2f2ec, 0.85f);
        fabric->side = Side::Double;
        for (const float s : {-1.f, 1.f}) {
            const float out = half + 1.35f;
            auto flag = Group::create();
            flag->name = "Flag";
            const float x = spot.x + s * out * std::cos(heading), z = spot.z - s * out * std::sin(heading);
            flag->position.set(s * out, groundHeight(x, z) - floor, 0.f);
            flag->rotation.y = s > 0.f ? 0.25f : math::PI - 0.25f;
            gate->add(flag);
            part(*flag, "Pole", CylinderGeometry::create(0.025f, 0.035f, 4.5f, 8), pole, {0.f, 2.1f, 0.f});
            part(*flag, "Cloth", cutOut(cloth, 0.02f, 0.f), fabric);
        }

        // Who comes through: a volume as wide as the opening and thicker than the
        // drone gets in one step.
        auto volume = part(*gate, name + " Volume", BoxGeometry::create(kOpen, kOpen, 1.2f), white, {0.f, base + 0.5f * kOpen, 0.f});
        volume->visible = false;
        PhysicsConfig trigger;
        trigger.enabled = true;
        trigger.body = PhysicsConfig::Body::Static;
        trigger.shape = PhysicsConfig::Shape::Box;
        trigger.trigger = true;
        trigger.write(*volume);
        write(*volume, drone_race::gateScript(), {{"index", std::to_string(index)}, {"heading", std::to_string(heading)}});
    }

    // ---------------------------------------------------------------- sounds, made here too

    std::string wav(const std::vector<float>& samples, unsigned int rate) {

        std::string bytes;
        const auto number = [&](std::uint32_t v, int size) {
            for (int i = 0; i < size; ++i) bytes += static_cast<char>((v >> (8 * i)) & 0xff);
        };
        const auto size = static_cast<std::uint32_t>(samples.size() * 2);
        bytes += "RIFF";
        number(36 + size, 4);
        bytes += "WAVEfmt ";
        number(16, 4);
        number(1, 2);
        number(1, 2);
        number(rate, 4);
        number(rate * 2, 4);
        number(2, 2);
        number(16, 2);
        bytes += "data";
        number(size, 4);
        for (const float s : samples) number(static_cast<std::uint16_t>(static_cast<std::int16_t>(std::lround(std::clamp(s, -1.f, 1.f) * 32767.f))), 2);

        constexpr const char* kDigits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out = "data:audio/wav;base64,";
        for (std::size_t i = 0; i < bytes.size(); i += 3) {
            std::uint32_t v = 0;
            for (std::size_t k = 0; k < 3; ++k) v = v << 8 | (i + k < bytes.size() ? static_cast<unsigned char>(bytes[i + k]) : 0u);
            for (std::size_t k = 0; k < 4; ++k) out += i + k <= bytes.size() ? kDigits[v >> (18 - 6 * k) & 63] : '=';
        }
        return out;
    }

    void loudest(std::vector<float>& samples, float level) {

        float most = 1e-6f;
        for (const float s : samples) most = std::max(most, std::abs(s));
        for (float& s : samples) s *= level / most;
    }

    // Four motors not quite in step. Every partial fits a whole number of times
    // into the loop, so it has no seam.
    std::vector<float> motorSound(unsigned int rate) {

        constexpr float kSeconds = 0.8f;
        std::vector<float> out(static_cast<std::size_t>(kSeconds * static_cast<float>(rate)));
        math::Rng rng(2);
        for (const int turns : {148, 151, 153, 157}) {// in a loop: near 190 Hz
            for (int harmonic = 1; harmonic <= 14; ++harmonic) {
                // The blades' own note and its octaves over the motor's whine.
                const float level = (harmonic % 3 == 0 ? 1.f : 0.45f) / std::pow(static_cast<float>(harmonic), 0.95f);
                const float phase = rng.nextFloat(0.f, math::TWO_PI);
                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] += level * std::sin(math::TWO_PI * static_cast<float>(turns * harmonic) * static_cast<float>(i) / static_cast<float>(out.size()) + phase);
                }
            }
        }
        loudest(out, 0.8f);
        return out;
    }

    std::vector<float> chimeSound(unsigned int rate) {

        std::vector<float> out(static_cast<std::size_t>(0.55f * static_cast<float>(rate)));
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(rate);
            for (const auto& [ratio, level, fade] : {std::array{1.f, 1.f, 7.f}, std::array{2.f, 0.5f, 10.f}, std::array{3.01f, 0.22f, 16.f}}) {
                out[i] += level * std::exp(-fade * t) * std::sin(math::TWO_PI * 587.f * ratio * t);
            }
            out[i] *= smooth(0.f, 0.004f, t) * (1.f - smooth(0.45f, 0.55f, t));
        }
        loudest(out, 0.7f);
        return out;
    }

    std::vector<float> thumpSound(unsigned int rate) {

        std::vector<float> out(static_cast<std::size_t>(0.3f * static_cast<float>(rate)));
        math::Rng rng(8);
        float low = 0.f;
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(rate);
            low += (rng.nextFloat(-1.f, 1.f) - low) * 0.25f;
            out[i] = low * std::exp(-28.f * t) + 0.8f * std::sin(math::TWO_PI * (70.f + 60.f * std::exp(-30.f * t)) * t) * std::exp(-16.f * t);
        }
        loudest(out, 0.85f);
        return out;
    }

    void addSound(Object3D& parent, const char* name, const std::vector<float>& samples, unsigned int rate, bool loops) {

        auto node = Object3D::create();
        node->name = name;
        SoundConfig config;
        config.positional = false;
        config.autoplay = config.loop = loops;
        config.volume = loops ? 0.2f : 1.f;
        config.write(*node);
        SoundConfig::setFile(*node, wav(samples, rate));
        parent.add(node);
    }

    // ---------------------------------------------------------------- the sky

    // Blue overhead, pale at the horizon, and fair weather clouds, as a picture of
    // all directions. In light and not in display values, which is what Vulkan
    // takes for a sky.
    std::shared_ptr<Texture> paintSky(const Color& horizon) {

        constexpr int kWidth = 1024, kHeight = 512;
        std::vector<float> pixels(static_cast<std::size_t>(kWidth) * kHeight * 4, 1.f);
        const Vector3 low(horizon.r, horizon.g, horizon.b), high(0.035f, 0.155f, 0.52f);
        atOnce(8, [&](int part) {
            for (int j = kHeight * part / 8; j < kHeight * (part + 1) / 8; ++j) {
                // The picture's first row is at the bottom.
                const float up = std::sin((static_cast<float>(j) + 0.5f) / kHeight * math::PI - math::PI / 2.f);
                for (int i = 0; i < kWidth; ++i) {
                    Vector3 c = low;
                    c.lerp(high, std::pow(std::max(up, 0.f), 0.5f));
                    if (up > 0.02f) {
                        // On a layer overhead, so they close up toward the horizon.
                        const float a = (static_cast<float>(i) + 0.5f) / kWidth * math::TWO_PI, r = std::sqrt(1.f - up * up) / (up + 0.12f);
                        const float x = r * std::cos(a), z = r * std::sin(a);
                        float cloud = 0.f, level = 0.55f, scale = 0.9f;
                        for (int octave = 0; octave < 5; ++octave, level *= 0.5f, scale *= 2.1f) cloud += level * noise(x * scale, z * scale, 20.f + static_cast<float>(octave));
                        const float cover = smooth(0.10f, 0.42f, cloud) * smooth(0.02f, 0.16f, up);
                        const float lit = 0.80f + 0.20f * smooth(0.45f, 0.1f, cloud);
                        c.lerp({lit, lit, lit}, 0.85f * cover);
                    }
                    auto* p = &pixels[(static_cast<std::size_t>(j) * kWidth + i) * 4];
                    p[0] = c.x, p[1] = c.y, p[2] = c.z;
                }
            }
        });
        auto sky = DataTexture::create(std::move(pixels), kWidth, kHeight);
        sky->type = Type::Float;
        sky->colorSpace = ColorSpace::Linear;
        sky->mapping = Mapping::EquirectangularReflection;
        sky->wrapS = TextureWrapping::Repeat;
        sky->magFilter = sky->minFilter = Filter::Linear;
        sky->needsUpdate();
        return sky;
    }

}// namespace


std::shared_ptr<Scene> threepp::editor::examples::detail::droneRace() {

    const Course course;

    auto scene = Scene::create();
    scene->name = "Scene";
    const Color horizon(0.57f, 0.73f, 0.87f);
    scene->background = paintSky(horizon);
    scene->fog = Fog(horizon, 110.f, 520.f);

    // The afternoon sun, over the whole course.
    auto sun = DirectionalLight::create(0xffedd0, 2.8f);
    sun->name = "Sun";
    sun->position.set(70.f, 120.f, 60.f);
    sun->castShadow = true;
    if (auto* camera = dynamic_cast<OrthographicCamera*>(sun->shadow->camera.get())) {
        camera->left = camera->bottom = -112.f;
        camera->right = camera->top = 112.f;
        camera->nearPlane = 10.f;
        camera->farPlane = 320.f;
        camera->updateProjectionMatrix();
    }
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0006f;
    scene->add(sun);
    auto sky = HemisphereLight::create(0xcfe0f7, 0x8c956a, 2.1f);
    sky->name = "Sky";
    scene->add(sky);

    scene->add(buildGround(course));
    const auto trees = plantTrees(course);
    buildTrees(*scene, trees);
    buildGrass(*scene, course);
    for (std::size_t i = 0; i < kGates.size(); ++i) buildGate(*scene, course, i);

    // The drone, some way before the start. Its collider is a box, and what is seen
    // are the parts.
    const auto& line = course.line();
    const auto& stand = line[line.size() - 24];
    const float heading = std::atan2(stand.x - line[0].x, stand.z - line[0].z);
    const float height = groundHeight(stand.x, stand.z) + 1.5f;

    auto drone = Mesh::create(BoxGeometry::create(0.62f, 0.16f, 0.62f), painted(0x202020));
    drone->name = "Drone";
    drone->material()->visible = false;
    drone->position.set(stand.x, height, stand.z);
    drone->rotation.y = heading;
    solid(*drone, PhysicsConfig::Shape::Box, PhysicsConfig::Body::Dynamic, 0.8f);
    write(*drone, drone_race::droneScript());
    buildQuad(*drone);
    addSound(*drone, "Motor", motorSound(22050), 22050, true);
    addSound(*drone, "Thump", thumpSound(22050), 22050, false);
    scene->add(drone);

    // The best lap, flown again.
    auto trace = MeshBasicMaterial::create();
    trace->color = Color(0x66e0ff);
    trace->transparent = true;
    trace->opacity = 0.38f;
    trace->depthWrite = false;
    auto ghost = Group::create();
    ghost->name = "Ghost";
    ghost->visible = false;
    buildQuad(*ghost, trace);
    ghost->traverse([](Object3D& o) { o.castShadow = o.receiveShadow = false; });
    scene->add(ghost);

    auto race = Group::create();
    race->name = "Race";
    write(*race, drone_race::raceScript(), {{"gates", std::to_string(kGates.size())}});
    addSound(*race, "Chime", chimeSound(22050), 22050, false);
    scene->add(race);

    // What the view follows: the drone's script moves it along a little ahead.
    const Vector3 ahead(-std::sin(heading), 0.f, -std::cos(heading));
    auto chase = Group::create();
    chase->name = "Chase Point";
    chase->position.set(stand.x + 0.8f * ahead.x, height + 0.25f, stand.z + 0.8f * ahead.z);
    chase->rotation.y = heading;
    scene->add(chase);

    const Vector3 eye(stand.x - 4.1f * ahead.x, height + 1.55f, stand.z - 4.1f * ahead.z);
    const auto number = [](float v) { return std::to_string(v); };
    scene->userData["editorView"] = number(eye.x) + "," + number(eye.y) + "," + number(eye.z) + "@" +
                                    number(chase->position.x) + "," + number(chase->position.y) + "," + number(chase->position.z);
    scene->userData["editorFollow"] = std::string("Chase Point");
    return scene;
}
