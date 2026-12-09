// Procedural mountain landscapes.
//
// threepp::terrain::TerrainGenerator shapes a heightfield, rivers and rock carve it
// (erode) and bakeSurfaceMaps dresses it: rock beds, scree, turf, forest floor, gravel
// and snow. The demo adds what a heightfield has not got: water, conifers where
// forestDensity says trees stand, haze and a sky. Four landscape types, re-shaped live;
// the look is made for the deferred VulkanRenderer.
//
// Shape edits show the raw field at once; Generate runs the erosion (a few seconds).
// Presets come eroded.
//
//   --shot <name.png> [--preset 0..3] [--seed S] [--frames N] [--topdown]
//          [--cam px py pz tx ty tz]     headless capture into aaa_caps/

#include "capture_util.hpp"
#include "renderer_factory.hpp"

#include "threepp/extras/imgui/RendererSettings.hpp"
#include "threepp/extras/terrain/MountainBackdrop.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.f;
    constexpr float kNoWater = std::numeric_limits<float>::quiet_NaN();

    // The sky's own sun, and the turn that puts it on the right of the preset views.
    constexpr float kSunElevation = 47.9f * kDeg2Rad;
    constexpr float kSunAzimuth = 34.2f * kDeg2Rad;
    constexpr float kLandTurn = -46.f * kDeg2Rad;

    // Full path for a named config slot under the repo's terrain_configs/. The
    // save/load + JSON themselves live in the generator
    // (threepp::terrain::saveConfig / loadConfig).
    std::filesystem::path configDirectory() {
        return std::filesystem::path(PROJECT_FOLDER) / "terrain_configs";
    }

    // Minimal, dependency-free ImGui file selector (owned — no native-dialog
    // lib). Browses directories and *.json files under a start folder; used for
    // both Save (editable filename) and Load (pick/double-click a file). Call
    // draw() every frame inside the ImGui frame; it returns true once when the
    // user confirms, with `result` holding the full path.
    struct FileDialog {
        bool active = false;     // popup is open
        bool justOpened = false; // fire ImGui::OpenPopup once
        bool saveMode = false;
        std::filesystem::path dir;
        char filename[80] = "";
        std::string result;

        void open(const std::filesystem::path& startDir, bool save, const char* initialName = "") {
            std::error_code ec;
            dir = std::filesystem::exists(startDir, ec) ? startDir : std::filesystem::current_path(ec);
            saveMode = save;
            std::snprintf(filename, sizeof(filename), "%s", initialName ? initialName : "");
            active = true;
            justOpened = true;
        }

        bool draw(const char* title) {
            if (justOpened) {
                ImGui::OpenPopup(title);
                justOpened = false;
            }
            bool chosen = false;
            ImGui::SetNextWindowSize({480, 360}, ImGuiCond_Appearing);
            if (ImGui::BeginPopupModal(title, &active)) {
                ImGui::TextDisabled("%s", dir.string().c_str());
                ImGui::Separator();

                ImGui::BeginChild("##list", ImVec2(0, -ImGui::GetFrameHeightWithSpacing() * 2.1f), true);
                std::error_code ec;
                if (dir.has_parent_path() && dir != dir.root_path()) {
                    if (ImGui::Selectable("../")) dir = dir.parent_path();
                }
                std::vector<std::filesystem::path> dirs, files;
                if (std::filesystem::is_directory(dir, ec)) {
                    for (const auto& e : std::filesystem::directory_iterator(
                                 dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
                        if (e.is_directory(ec)) dirs.push_back(e.path());
                        else if (e.path().extension() == ".json") files.push_back(e.path());
                    }
                }
                std::ranges::sort(dirs);
                std::ranges::sort(files);
                for (const auto& d : dirs) {
                    if (ImGui::Selectable(("[D] " + d.filename().string()).c_str())) dir = d;
                }
                for (const auto& f : files) {
                    const std::string stem = f.stem().string();
                    if (ImGui::Selectable(f.filename().string().c_str(), stem == filename))
                        std::snprintf(filename, sizeof(filename), "%s", stem.c_str());
                    if (!saveMode && ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
                        result = f.string();
                        chosen = true;
                        ImGui::CloseCurrentPopup();
                    }
                }
                ImGui::EndChild();

                ImGui::SetNextItemWidth(-260);
                ImGui::InputText("##fname", filename, sizeof(filename),
                                 saveMode ? 0 : ImGuiInputTextFlags_ReadOnly);
                ImGui::SameLine();
                ImGui::TextDisabled(".json");

                ImGui::BeginDisabled(filename[0] == '\0');
                if (ImGui::Button(saveMode ? "Save" : "Load", ImVec2(110, 0))) {
                    result = (dir / (std::string(filename) + ".json")).string();
                    chosen = true;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndDisabled();
                ImGui::SameLine();
                if (ImGui::Button("Cancel", ImVec2(110, 0))) ImGui::CloseCurrentPopup();

                ImGui::EndPopup();
            }
            if (chosen) active = false;
            return chosen;
        }
    };

    // Where each landscape type is looked at from, in shares of the world size
    // (x, z) and of the amplitude (height above the water, or above zero).
    struct View {
        float eyeX, eyeZ, eyeUp;
        float atX, atZ, atUp;
        float fov;
    };

    constexpr std::array<View, 4> kViews{{
            {0.0375f, 0.317f, 0.06f, -0.029f, -0.125f, 0.35f, 29.f},// Alpine: across the valley lake
            {0.06f, 0.47f, 0.42f, -0.03f, -0.05f, 0.28f, 34.f},     // Rolling Hills
            {0.10f, 0.46f, 0.95f, -0.04f, -0.05f, 0.40f, 34.f},     // Desert Mesa
            {0.08f, 0.47f, 0.10f, 0.00f, 0.00f, 0.40f, 34.f},       // Volcanic: the cone from the sea
    }};

    // The water a landscape type stands in, from its own heights; NaN = dry.
    float waterFor(int view, const TerrainGenerator& gen, const TerrainParams& p) {
        const auto& field = gen.getField();
        const int n = gen.dim();
        if (view == 2 || n < 4) return kNoWater;
        if (view == 3) return 0.015f * p.amplitude;

        // Alpine: most of the valley floor in front of the ranges; hills: the lowest quarter.
        const float x0 = view == 0 ? 0.36f : 0.f, x1 = view == 0 ? 0.66f : 1.f;
        const float z0 = view == 0 ? 0.66f : 0.f, z1 = view == 0 ? 0.86f : 1.f;
        const float share = view == 0 ? 0.90f : 0.08f;
        std::vector<float> heights;
        for (int z = static_cast<int>(z0 * (n - 1)); z <= static_cast<int>(z1 * (n - 1)); z += 2)
            for (int x = static_cast<int>(x0 * (n - 1)); x <= static_cast<int>(x1 * (n - 1)); x += 2)
                heights.push_back(field[static_cast<size_t>(z) * n + x]);
        if (heights.empty()) return kNoWater;
        const auto at = heights.begin() + static_cast<std::ptrdiff_t>(share * static_cast<float>(heights.size() - 1));
        std::nth_element(heights.begin(), at, heights.end());
        return *at * p.amplitude;
    }

    // Conifers (and, on the hills, rounded broadleaves) where forestDensity has them,
    // merged into a few meshes of one colour each. Plain material colours, not vertex
    // colours: Vulkan's ray hits do not read those, and the lake would show white trees.
    std::shared_ptr<Group> plantTrees(const TerrainGenerator& gen, const TerrainParams& p, int view,
                                      float water, float broadleaves) {
        auto group = Group::create();
        if (p.forestLine <= 0.f) return group;
        const auto density = gen.forestDensity(p);
        const auto& field = gen.getField();
        const int n = gen.dim();
        const float L = p.worldSize, half = L * 0.5f;

        const auto sample = [&](const std::vector<float>& f, float x, float z) {
            const float fx = std::clamp((x + half) / L * (n - 1), 0.f, static_cast<float>(n - 1));
            const float fz = std::clamp((z + half) / L * (n - 1), 0.f, static_cast<float>(n - 1));
            const int ix = std::min(static_cast<int>(fx), n - 2), iz = std::min(static_cast<int>(fz), n - 2);
            const float tx = fx - ix, tz = fz - iz;
            const float* d = f.data() + static_cast<size_t>(iz) * n + ix;
            return (d[0] * (1 - tx) + d[1] * tx) * (1 - tz) + (d[n] * (1 - tx) + d[n + 1] * tx) * tz;
        };

        // unit shapes: height 0..1, radius 1
        struct Shape {
            std::vector<Vector3> position, normal;
            std::vector<unsigned int> index;
        };
        const auto conifer = [] {
            Shape s;
            for (const auto& [base, radius, top] : {std::array{0.06f, 1.f, 0.72f}, std::array{0.42f, 0.70f, 1.f}}) {
                const auto o = static_cast<unsigned int>(s.position.size());
                for (int k = 0; k < 6; ++k) {
                    const float a = static_cast<float>(k) / 6.f * math::TWO_PI;
                    s.position.emplace_back(std::cos(a) * radius, base, std::sin(a) * radius);
                    s.normal.push_back(Vector3(std::cos(a) * 0.9f, 0.45f, std::sin(a) * 0.9f).normalize());
                }
                s.position.emplace_back(0.f, top, 0.f);
                s.normal.emplace_back(0.f, 1.f, 0.f);
                for (unsigned int k = 0; k < 6; ++k) s.index.insert(s.index.end(), {o + k, o + 6, o + (k + 1) % 6});
            }
            return s;
        }();
        const auto broadleaf = [] {
            Shape s;
            constexpr int sides = 8;
            // a rounded crown: three rings, an apex and a foot
            for (const auto& [height, radius] : {std::array{0.30f, 1.35f}, std::array{0.55f, 1.85f}, std::array{0.80f, 1.35f}}) {
                for (int k = 0; k < sides; ++k) {
                    const float a = (static_cast<float>(k) + height * 2.f) / sides * math::TWO_PI;
                    s.position.emplace_back(std::cos(a) * radius, height, std::sin(a) * radius);
                    s.normal.push_back(Vector3(std::cos(a), (height - 0.55f) * 3.f, std::sin(a)).normalize());
                }
            }
            const auto apex = static_cast<unsigned int>(s.position.size());
            s.position.emplace_back(0.f, 0.96f, 0.f);
            s.normal.emplace_back(0.f, 1.f, 0.f);
            s.position.emplace_back(0.f, 0.10f, 0.f);
            s.normal.emplace_back(0.f, -1.f, 0.f);
            for (unsigned int k = 0; k < sides; ++k) {
                const unsigned int next = (k + 1) % sides;
                for (unsigned int ring = 0; ring < 2; ++ring) {
                    const unsigned int low = ring * sides, high = low + sides;
                    s.index.insert(s.index.end(), {low + k, high + k, low + next, low + next, high + k, high + next});
                }
                s.index.insert(s.index.end(), {2 * sides + k, apex, 2 * sides + next});
                s.index.insert(s.index.end(), {next, apex + 1, k});
            }
            return s;
        }();

        constexpr int shades = 5;
        const std::array<Color, shades> dark{Color(0.008f, 0.019f, 0.011f), Color(0.012f, 0.026f, 0.014f),
                                             Color(0.018f, 0.032f, 0.015f), Color(0.026f, 0.037f, 0.013f),
                                             Color(0.011f, 0.024f, 0.019f)};
        const std::array<Color, shades> light{Color(0.030f, 0.055f, 0.016f), Color(0.044f, 0.068f, 0.018f),
                                              Color(0.060f, 0.075f, 0.020f), Color(0.036f, 0.062f, 0.022f),
                                              Color(0.075f, 0.070f, 0.018f)};
        struct Pile {
            std::vector<float> position, normal;
            std::vector<unsigned int> index;
        };
        std::array<Pile, shades * 2> piles;

        const View& v = kViews[view];
        const float ex = v.eyeX * L, ez = v.eyeZ * L;
        float ax = v.atX * L - ex, az = v.atZ * L - ez;
        const float al = std::max(std::hypot(ax, az), 1.f);
        ax /= al;
        az /= al;

        std::mt19937 rng(p.seed ^ 0x5eedu);
        std::uniform_real_distribution<float> unit(0.f, 1.f);
        constexpr float spacing = 13.f, reach = 10000.f;
        for (float gz = -half + spacing; gz < half - spacing; gz += spacing) {
            for (float gx = -half + spacing; gx < half - spacing; gx += spacing) {
                // trees stand in what the preset view and its neighbourhood can see
                const float dx = gx - ex, dz = gz - ez;
                const float distance = std::hypot(dx, dz);
                if (distance > reach || distance < 40.f || dx * ax + dz * az < 0.34f * distance) continue;
                const float x = gx + (unit(rng) - 0.5f) * 0.9f * spacing;
                const float z = gz + (unit(rng) - 0.5f) * 0.9f * spacing;
                const float thin = std::clamp((reach - distance) / 2000.f, 0.f, 1.f);
                if (unit(rng) >= sample(density, x, z) * thin) continue;
                const float ground = sample(field, x, z) * p.amplitude - TerrainGenerator::baseSink(x, z, p);
                if (!std::isnan(water) && ground < water + 0.8f) continue;

                const bool round = unit(rng) < broadleaves;
                const Shape& shape = round ? broadleaf : conifer;
                Pile& pile = piles[(round ? shades : 0) + static_cast<int>(unit(rng) * (shades - 0.001f))];
                const float height = round ? 7.f + 8.f * unit(rng) : 9.f + 12.f * std::pow(unit(rng), 1.6f);
                const float radius = height * (0.17f + 0.07f * unit(rng));
                const float spin = unit(rng) * 1.05f, cs = std::cos(spin), sn = std::sin(spin);
                const auto first = static_cast<unsigned int>(pile.position.size() / 3);
                for (size_t k = 0; k < shape.position.size(); ++k) {
                    const Vector3& q = shape.position[k];
                    const Vector3& m = shape.normal[k];
                    pile.position.insert(pile.position.end(), {x + (q.x * cs - q.z * sn) * radius, ground - 0.6f + q.y * height,
                                                               z + (q.x * sn + q.z * cs) * radius});
                    pile.normal.insert(pile.normal.end(), {m.x * cs - m.z * sn, m.y, m.x * sn + m.z * cs});
                }
                for (const unsigned int k : shape.index) pile.index.push_back(first + k);
            }
        }

        for (int i = 0; i < shades * 2; ++i) {
            Pile& pile = piles[i];
            if (pile.index.empty()) continue;
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(std::move(pile.position), 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(std::move(pile.normal), 3));
            geometry->setIndex(std::move(pile.index));
            auto material = MeshStandardMaterial::create();
            material->color = i < shades ? dark[i] : light[i - shades];
            material->roughness = 0.95f;
            material->metalness = 0.f;
            group->add(Mesh::create(geometry, material));
        }
        return group;
    }

    // Flat country from the tile's edge to the horizon, in the ground colour at that edge,
    // so hills and mesas do not end in mid-air.
    float surround(Mesh& ring, MeshStandardMaterial& material, const TerrainGenerator& gen, const TerrainParams& p,
                   const std::vector<unsigned char>& albedo, int size, float water) {
        const int n = gen.dim();
        const auto& field = gen.getField();
        std::vector<float> border;
        for (int i = 0; i < n; ++i) {
            for (const size_t at : {static_cast<size_t>(i), static_cast<size_t>(n - 1) * n + i,
                                    static_cast<size_t>(i) * n, static_cast<size_t>(i) * n + n - 1})
                border.push_back(field[at]);
        }
        std::sort(border.begin(), border.end());
        float level = border[border.size() / 4] * p.amplitude;
        if (!std::isnan(water)) level = std::max(level, water + 1.f);

        double sum[3] = {};
        long long count = 0;
        const auto add = [&](int x, int y) {
            const size_t k = (static_cast<size_t>(y) * size + x) * 4;
            for (int c = 0; c < 3; ++c) sum[c] += std::pow(albedo[k + c] / 255.0, 2.2);
            ++count;
        };
        for (int i = 0; i < size; i += 3) {
            add(i, 1);
            add(i, size - 2);
            add(1, i);
            add(size - 2, i);
        }
        material.color.setRGB(static_cast<float>(sum[0] / count), static_cast<float>(sum[1] / count),
                              static_cast<float>(sum[2] / count));

        const float in = p.worldSize * 0.5f, out = 90000.f;
        const std::vector<float> positions{-in, level, -in, in, level, -in, in, level, in, -in, level, in,
                                           -out, level, -out, out, level, -out, out, level, out, -out, level, out};
        std::vector<float> normals;
        for (int i = 0; i < 8; ++i) normals.insert(normals.end(), {0.f, 1.f, 0.f});
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
        geometry->setIndex(std::vector<unsigned int>{4, 1, 5, 4, 0, 1, 5, 2, 6, 5, 1, 2,
                                                     6, 3, 7, 6, 2, 3, 7, 0, 4, 7, 3, 0});
        ring.setGeometry(geometry);
        return level;
    }

    std::shared_ptr<Texture> mapTexture(std::vector<unsigned char> pixels, int size, ColorSpace space) {
        auto texture = DataTexture::create(ImageData{std::move(pixels)}, static_cast<unsigned int>(size),
                                           static_cast<unsigned int>(size));
        texture->colorSpace = space;
        texture->magFilter = Filter::Linear;
        texture->minFilter = Filter::LinearMipmapLinear;
        texture->generateMipmaps = true;
        texture->anisotropy = 8;
        texture->needsUpdate();
        return texture;
    }

}// namespace

int main(int argc, char** argv) {

    int preset = 0;// 0 Alpine, 1 Rolling Hills, 2 Desert Mesa, 3 Volcanic
    unsigned int seed = 1337;
    std::string shotPath;
    int shotFrames = 80;
    bool topDown = false;
    bool camSet = false;
    float camV[6] = {};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--frames" && i + 1 < argc) shotFrames = std::atoi(argv[++i]);
        else if (a == "--preset" && i + 1 < argc) preset = std::clamp(std::atoi(argv[++i]), 0, 3);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<unsigned int>(std::atoi(argv[++i]));
        else if (a == "--topdown") topDown = true;
        else if (a == "--cam" && i + 6 < argc) {
            for (int k = 0; k < 6; ++k) camV[k] = static_cast<float>(std::atof(argv[++i]));
            camSet = true;
        }
    }

    // A capture opens no window: it would take the keyboard from whoever is typing.
    Canvas canvas("Vulkan Deferred - Mountains",
                  {{"vsync", false}, {"headless", !shotPath.empty()}, {"size", WindowSize{1920, 1080}}});
    auto renderer = shotPath.empty() ? createRenderer(canvas)
                                     : createRenderer(canvas, GraphicsAPI::Vulkan);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 0.95f;

    Scene scene;
    RGBELoader rgbe;
    if (auto env = rgbe.load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
        scene.background = env;
        scene.environment = env;// image-based lighting
    } else {
        scene.background = Color(0.55f, 0.70f, 0.92f);
        std::cerr << "[mountains] HDRI not found - falling back to flat sky background\n";
    }

    auto sun = DirectionalLight::create(Color(1.0f, 0.94f, 0.86f), 3.4f);
    sun->position.set(std::cos(kSunElevation) * std::cos(kSunAzimuth), std::sin(kSunElevation),
                      std::cos(kSunElevation) * std::sin(kSunAzimuth));
    scene.add(sun);

    // Everything that stands on the ground turns together.
    auto land = Group::create();
    land->rotation.y = kLandTurn;
    scene.add(land);

    TerrainParams params;
    params.seed = seed;
    params.resolution = 1024;
    applyPreset(preset, params);
    int textureSize = 4096;
    bool showTrees = true;
    float haze = 1.f;

    TerrainGenerator gen(params.seed);

    auto terrainMat = MeshStandardMaterial::create();
    terrainMat->roughness = 0.9f;
    terrainMat->metalness = 0.f;
    auto terrain = Mesh::create(BufferGeometry::create(), terrainMat);
    land->add(terrain);

    auto ringMat = MeshStandardMaterial::create();
    ringMat->roughness = 0.95f;
    ringMat->metalness = 0.f;
    auto ring = Mesh::create(BufferGeometry::create(), ringMat);
    land->add(ring);

    auto waterMat = MeshStandardMaterial::create();
    waterMat->color = Color(0x0b1a1f);
    waterMat->roughness = 0.04f;
    waterMat->metalness = 0.f;
    auto water = Mesh::create(PlaneGeometry::create(160000.f, 160000.f), waterMat);
    water->rotation.x = -math::PI / 2.f;
    scene.add(water);

    std::shared_ptr<Group> trees;
    std::shared_ptr<MountainBackdrop> backdrop;// wooded ridges beyond the hills
    float ringLevel = 0.f;
    float waterLevel = kNoWater;
    int viewIndex = preset;

    const auto plant = [&] {
        if (trees) land->remove(*trees);
        trees = plantTrees(gen, params, viewIndex, waterLevel, viewIndex == 1 ? 0.6f : 0.f);
        trees->visible = showTrees;
        land->add(trees);
    };

    const auto dress = [&] {
        auto maps = gen.bakeSurfaceMaps(params, textureSize, true, waterLevel);
        ring->visible = viewIndex == 1 || viewIndex == 2;
        if (ring->visible) ringLevel = surround(*ring, *ringMat, gen, params, maps.albedo, maps.size, waterLevel);
        if (backdrop) {
            scene.remove(*backdrop);
            backdrop.reset();
        }
        if (viewIndex == 1) {
            MountainBackdropOptions o;
            o.shading = MountainBackdropOptions::Shading::Textured;
            o.seed = params.seed;
            o.innerRadius = params.worldSize * 0.78f;
            o.fullRadius = params.worldSize * 1.6f;
            o.outerRadius = params.worldSize * 6.f;
            o.segments = 1024;
            o.texelsPerSegment = 2;
            o.height = params.amplitude * 0.8f;
            o.crestHeight = 0.f;
            o.featureScale = 3000.f;
            o.snowSlope = 0.5f;// its "snow" is the woods, its rock the open ground
            o.snowColor = Color(0.030f, 0.055f, 0.022f);
            o.rockColor = ringMat->color;
            o.rockBandColor = ringMat->color;
            o.ground = [level = ringLevel](float, float) { return level; };
            backdrop = MountainBackdrop::create(o);
            scene.add(backdrop);
        }
        terrainMat->map = mapTexture(std::move(maps.albedo), maps.size, ColorSpace::sRGB);
        terrainMat->normalMap = mapTexture(std::move(maps.normal), maps.size, ColorSpace::NoColorSpace);
        terrainMat->needsUpdate();
    };

    const auto rebuild = [&](bool erode) {
        Clock watch;
        watch.getDelta();// starts it
        if (params.seed != gen.seed()) gen.reseed(params.seed);
        gen.buildField(params);
        if (erode) gen.erode(params);
        terrain->setGeometry(gen.makeGeometry(params));
        waterLevel = waterFor(viewIndex, gen, params);
        water->visible = !std::isnan(waterLevel);
        if (water->visible) water->position.y = waterLevel;
        // lakes in the hills end with the tile; the valley lake and the sea run on
        const float reach = viewIndex == 1 ? params.worldSize / 160000.f : 1.f;
        water->scale.set(reach, reach, 1.f);
        water->rotation.z = viewIndex == 1 ? kLandTurn : 0.f;
        dress();
        plant();
        scene.fog = FogExp2(Color(0.52f, 0.64f, 0.82f), 2.6e-5f * haze * std::sqrt(24000.f / params.worldSize));
        std::cout << "[mountains] built in " << watch.getElapsedTime() << " s" << std::endl;
    };
    rebuild(params.erosion != ErosionType::None);

    PerspectiveCamera camera(kViews[preset].fov, canvas.aspect(), 4.f, 120000.f);
    OrbitControls controls{camera, canvas};

    const auto frameView = [&] {
        const View& v = kViews[viewIndex];
        const float L = params.worldSize, A = params.amplitude;
        const float base = std::isnan(waterLevel) ? 0.f : waterLevel;
        const float c = std::cos(kLandTurn), s = std::sin(kLandTurn);
        const auto turned = [&](float x, float y, float z) { return Vector3(x * c + z * s, y, -x * s + z * c); };
        camera.position.copy(turned(v.eyeX * L, base + v.eyeUp * A, v.eyeZ * L));
        controls.target.copy(turned(v.atX * L, v.atUp * A, v.atZ * L));
        if (topDown) {
            camera.position.set(0.f, L * 1.45f, 1.f);
            controls.target.set(0.f, 0.f, 0.f);
        }
        camera.fov = v.fov;
        camera.updateProjectionMatrix();
        controls.update();
    };
    frameView();
    if (camSet) {
        camera.position.set(camV[0], camV[1], camV[2]);
        controls.target.set(camV[3], camV[4], camV[5]);
        controls.update();
    }

    // ---- Configurator state ----
    FileDialog fileDlg;
    bool regenRequested = false;
    bool regenErode = false;// also run the (slow) erosion pass
    bool redressRequested = false;
    bool reframe = false;
    float fps = 0.f, fpsAccum = 0.f;
    int fpsFrames = 0;

    // Shape edits preview the raw field; Generate erodes it.
    const auto reshaped = [&](bool changed) { regenRequested |= changed; };
    const auto full = [&] { regenRequested = regenErode = true; };

    RendererSettingsUi ui(canvas, *renderer, [&] {
        ImGui::Text("fps: %.0f", fps);
        ImGui::Separator();

        if (ImGui::Combo("Preset", &preset, "Alpine\0Rolling Hills\0Desert Mesa\0Volcanic\0")) {
            applyPreset(preset, params);
            viewIndex = preset;
            reframe = true;
            full();
        }
        {
            int s = static_cast<int>(params.seed);
            if (ImGui::InputInt("Seed", &s, 1, 100, ImGuiInputTextFlags_EnterReturnsTrue)) {
                params.seed = static_cast<unsigned int>(std::max(s, 0));
                full();
            }
            ImGui::SameLine();
            if (ImGui::Button("Randomize")) {
                params.seed = std::random_device{}() % 100000u;
                full();
            }
        }

        ImGui::SeparatorText("Config");
        if (ImGui::Button("Save...##cfg")) fileDlg.open(configDirectory(), true, "my_terrain");
        ImGui::SameLine();
        if (ImGui::Button("Load...##cfg")) fileDlg.open(configDirectory(), false);

        ImGui::SeparatorText("Detail");
        {
            int res = params.resolution >= 2048 ? 2 : params.resolution >= 1024 ? 1
                                                                                : 0;
            if (ImGui::Combo("Mesh", &res, "512\0" "1024\0" "2048\0")) {
                params.resolution = 512 << res;
                full();
            }
            int tex = textureSize >= 4096 ? 1 : 0;
            if (ImGui::Combo("Texture", &tex, "2048\0" "4096\0")) {
                textureSize = 2048 << tex;
                redressRequested = true;
            }
        }

        ImGui::SeparatorText("Shape");
        {
            int noise = static_cast<int>(params.noiseType);
            if (ImGui::Combo("Type", &noise, "fBm\0Ridged\0Hybrid\0Ranges\0Mesas\0")) {
                params.noiseType = static_cast<NoiseType>(noise);
                regenRequested = true;
            }
        }
        reshaped(ImGui::SliderFloat("World size (m)", &params.worldSize, 500.f, 40000.f, "%.0f", ImGuiSliderFlags_Logarithmic));
        reshaped(ImGui::SliderFloat("Amplitude (m)", &params.amplitude, 10.f, 4000.f, "%.0f", ImGuiSliderFlags_Logarithmic));
        reshaped(ImGui::SliderFloat("Feature scale (m)", &params.featureScale, 100.f, 8000.f, "%.0f", ImGuiSliderFlags_Logarithmic));
        reshaped(ImGui::SliderInt("Octaves", &params.octaves, 1, 10));
        reshaped(ImGui::SliderFloat("Domain warp", &params.warp, 0.f, 1.f, "%.2f"));
        reshaped(ImGui::SliderFloat("Height exponent", &params.heightExponent, 0.3f, 3.0f, "%.2f"));
        reshaped(ImGui::SliderInt("Terraces", &params.terraces, 0, 16));

        ImGui::SeparatorText("Erosion");
        {
            int erosion = static_cast<int>(params.erosion);
            if (ImGui::Combo("Erosion type", &erosion, "None\0Rivers\0Rock\0Both\0"))
                params.erosion = static_cast<ErosionType>(erosion);
        }
        ImGui::SliderFloat("River strength", &params.riverStrength, 0.f, 3.f, "%.2f");
        ImGui::SliderInt("Age", &params.erosionAge, 0, 400);
        ImGui::SliderFloat("Carve", &params.carve, 0.f, 1.f, "%.2f");
        ImGui::SliderFloat("Talus angle", &params.talusAngle, 15.f, 55.f, "%.0f");
        ImGui::SliderFloat("Cliff angle", &params.cliffAngle, 25.f, 85.f, "%.0f");
        ImGui::SliderFloat("Cliffs", &params.cliffAmount, 0.f, 1.f, "%.2f");
        ImGui::SliderFloat("Soil creep", &params.soilCreep, 0.f, 1.f, "%.2f");
        ImGui::SliderFloat("Valley fill", &params.valleyFill, 0.f, 1.f, "%.2f");
        if (ImGui::Button("Generate (erode)")) full();

        ImGui::SeparatorText("Surface");
        redressRequested |= ImGui::SliderFloat("Snow line", &params.snowLine, 0.f, 2.f, "%.2f");
        redressRequested |= ImGui::SliderFloat("Forest line", &params.forestLine, 0.f, 1.2f, "%.2f");
        redressRequested |= ImGui::SliderFloat("Forest cover", &params.forestCover, 0.f, 1.f, "%.2f");
        redressRequested |= ImGui::SliderFloat("Turf line", &params.turfLine, 0.f, 2.f, "%.2f");
        redressRequested |= ImGui::ColorEdit3("Rock", params.rockColor.data());
        redressRequested |= ImGui::ColorEdit3("Rock bands", params.rockBandColor.data());
        redressRequested |= ImGui::ColorEdit3("Turf", params.grassColor.data());
        redressRequested |= ImGui::ColorEdit3("Scree", params.screeColor.data());
        redressRequested |= ImGui::ColorEdit3("Snow", params.snowColor.data());
        if (ImGui::Checkbox("Trees", &showTrees) && trees) trees->visible = showTrees;
        if (ImGui::SliderFloat("Haze", &haze, 0.f, 3.f, "%.2f"))
            scene.fog = FogExp2(Color(0.52f, 0.64f, 0.82f), 2.6e-5f * haze * std::sqrt(24000.f / params.worldSize));

        if (fileDlg.draw("Terrain config")) {
            if (fileDlg.saveMode) {
                if (saveConfig(fileDlg.result, params))
                    std::cout << "[config] saved " << fileDlg.result << std::endl;
                else
                    std::cerr << "[config] save failed: " << fileDlg.result << std::endl;
            } else if (loadConfig(fileDlg.result, params)) {
                full();
                std::cout << "[config] loaded " << fileDlg.result << std::endl;
            } else {
                std::cerr << "[config] load failed: " << fileDlg.result << std::endl;
            }
        }
    }, "Mountain Configurator");

    canvas.onWindowResize([&](const WindowSize& ns) {
        renderer->setSize(ns);
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
    });

    Clock clock;
    canvas.animate([&] {
        const float dt = clock.getDelta();
        fpsAccum += dt;
        ++fpsFrames;
        if (fpsAccum >= 0.5f) {
            fps = fpsFrames / fpsAccum;
            fpsAccum = 0.f;
            fpsFrames = 0;
        }

        // Rebuild once the user lets go of the control.
        const bool uiBusy = shotPath.empty() && ImGui::IsAnyItemActive();
        if (regenRequested && !uiBusy) {
            rebuild(regenErode);
            if (reframe) frameView();
            regenRequested = regenErode = redressRequested = reframe = false;
        } else if (redressRequested && !uiBusy) {
            dress();
            plant();
            redressRequested = false;
        }

        renderer->render(scene, camera);

        if (!shotPath.empty()) {
            static int shotFrame = 0;
            if (++shotFrame >= shotFrames) capture::finishShot(*renderer, shotPath);
        } else {
            ui.render();
        }
    });

    return 0;
}
