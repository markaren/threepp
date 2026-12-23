// A sluice dam on a forest stream. A brook fills a mill pond held by a log crib dam; open the sluice gate and the
// pond pushes a jet out under it, a surge runs down the boulder rapid, over the rock ledge and into the lake below,
// and the pond drains. Shut it and the pond rises until it spills over the dam's top.
//
// The water is a River: simulated on the same 15 cm grid the ground is drawn on, solved on the GPU, its ripples and foam
// running with it. The scene gives it the ground, the dam and the stones, a brook at one end, a lake at the other and the
// gate; everything the water then does, it finds out for itself.
//
//   left mouse     orbit        right mouse: pan        wheel: closer / further
//   G              open / shut the gate
//   Up / Down      the gate 10 cm up / down
//   Space          pause        R: start over
//
// Headless (dev):
//   SluiceDam --shot out.png [--time T] [--open T] [--view dam|overview|falls|pond|rapid] [--size WxH]
//   (--open raises the gate fully at that time; the shot is taken at --time seconds of water)

#include "threepp/threepp.hpp"

#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/ui/ui.hpp"

#include "Course.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <tuple>
#include <map>
#include <random>
#include <string>

using namespace threepp;
using namespace sluice;

namespace {

    // a colour given in sRGB, as a linear Color
    Color srgb(int r, int g, int b) {
        const auto lin = [](int c) { return std::pow(static_cast<float>(c) / 255.f, 2.2f); };
        return {lin(r), lin(g), lin(b)};
    }

    template<class T>
    std::shared_ptr<T> shadowed(std::shared_ptr<T> object) {
        object->castShadow = true;
        object->receiveShadow = true;
        return object;
    }

    // ---- the ground --------------------------------------------------------------------------------------------------
    // the tile's terrain on the water's grid (vertices at the cells' centres), coloured by what it is: moss and
    // grass, dark earth on the steep banks, stones in the stream's bed, mud under the pond and the lake
    std::shared_ptr<Mesh> makeTerrain(const Course& course, const std::vector<float>& ground) {
        const int count = columns * rows;
        std::vector<float> positions(count * 3), normals(count * 3), colors(count * 3);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> jitter(-1, 1);
        for (int j = 0; j < rows; ++j) {
            for (int i = 0; i < columns; ++i) {
                const int c = j * columns + i;
                const float x = tileX0 + (static_cast<float>(i) + 0.5f) * cellSize;
                const float z = tileZ0 + (static_cast<float>(j) + 0.5f) * cellSize;
                positions[3 * c] = x;
                positions[3 * c + 1] = ground[c];
                positions[3 * c + 2] = z;
                const int il = std::max(i - 1, 0), ir = std::min(i + 1, columns - 1);
                const int jb = std::max(j - 1, 0), jt = std::min(j + 1, rows - 1);
                const float gx = (ground[j * columns + ir] - ground[j * columns + il]) / (static_cast<float>(ir - il) * cellSize);
                const float gz = (ground[jt * columns + i] - ground[jb * columns + i]) / (static_cast<float>(jt - jb) * cellSize);
                Vector3 n(-gx, 1, -gz);
                n.normalize();
                normals[3 * c] = n.x;
                normals[3 * c + 1] = n.y;
                normals[3 * c + 2] = n.z;

                // the colour: a mottle of moss and grass, earth where it is steep, wet stones and mud in the water
                const float mottle = 0.5f + 0.25f * std::sin(0.9f * x + 0.4f) * std::sin(0.7f * z) + 0.15f * std::sin(2.3f * x - 1.9f * z) + 0.1f * jitter(rng);
                Color col = srgb(70, 84, 38).lerp(srgb(104, 112, 52), std::clamp(mottle, 0.f, 1.f));
                const float steep = smoothstep(0.85f, 0.6f, n.y);
                col.lerp(srgb(74, 60, 44), 0.75f * steep);
                if (course.wet(x, z, -0.15f)) {
                    const float deep = smoothstep(-0.3f, -1.5f, std::min(Course::pondSd(x, z), Course::lakeSd(x, z)));
                    Color bed = srgb(72, 66, 58).lerp(srgb(48, 41, 33), deep);
                    bed.multiplyScalar(0.85f + 0.3f * mottle);
                    col = bed;
                } else if (course.wet(x, z, 0.5f)) {
                    col.lerp(srgb(52, 58, 30), 0.6f);// the damp margin
                }
                colors[3 * c] = col.r;
                colors[3 * c + 1] = col.g;
                colors[3 * c + 2] = col.b;
            }
        }
        std::vector<unsigned int> index;
        index.reserve((columns - 1) * (rows - 1) * 6);
        for (int j = 0; j + 1 < rows; ++j) {
            for (int i = 0; i + 1 < columns; ++i) {
                const unsigned a = j * columns + i, b = a + 1, c = a + columns, d = c + 1;
                index.insert(index.end(), {a, c, b, b, c, d});
            }
        }
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
        geometry->setAttribute("color", FloatBufferAttribute::create(colors, 3));
        geometry->setIndex(index);
        auto material = MeshStandardMaterial::create();
        material->vertexColors = true;
        material->roughness = 0.95f;
        return shadowed(Mesh::create(geometry, material));
    }

    // the tile's cut sides: soil from the terrain's edge down to a base
    std::shared_ptr<Mesh> makeSkirt(const std::vector<float>& ground) {
        std::vector<float> positions;
        std::vector<unsigned int> index;
        const auto side = [&](int n, const std::function<std::pair<float, float>(int)>& xz, const std::function<int(int)>& cell, bool flip) {
            const unsigned start = positions.size() / 3;
            for (int k = 0; k < n; ++k) {
                const auto [x, z] = xz(k);
                positions.insert(positions.end(), {x, ground[cell(k)], z, x, -4.5f, z});
            }
            for (int k = 0; k + 1 < n; ++k) {
                const unsigned a = start + 2 * k, b = a + 1, c = a + 2, d = a + 3;
                if (flip) index.insert(index.end(), {a, c, b, b, c, d});
                else index.insert(index.end(), {a, b, c, b, d, c});
            }
        };
        const auto cx = [](int i) { return tileX0 + (static_cast<float>(i) + 0.5f) * cellSize; };
        const auto cz = [](int j) { return tileZ0 + (static_cast<float>(j) + 0.5f) * cellSize; };
        side(columns, [&](int i) { return std::pair{cx(i), cz(0)}; }, [](int i) { return i; }, true);
        side(columns, [&](int i) { return std::pair{cx(i), cz(rows - 1)}; }, [](int i) { return (rows - 1) * columns + i; }, false);
        side(rows, [&](int j) { return std::pair{cx(0), cz(j)}; }, [](int j) { return j * columns; }, false);
        side(rows, [&](int j) { return std::pair{cx(columns - 1), cz(j)}; }, [](int j) { return j * columns + columns - 1; }, true);
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        geometry->setIndex(index);
        geometry->computeVertexNormals();
        auto material = MeshStandardMaterial::create();
        material->color = srgb(86, 66, 48);
        material->roughness = 1;
        material->side = Side::Double;
        return Mesh::create(geometry, material);
    }

    // ---- stones ------------------------------------------------------------------------------------------------------
    std::shared_ptr<BufferGeometry> stoneGeometry(unsigned seed) {
        auto geometry = IcosahedronGeometry::create(1, 2);
        auto& p = geometry->getAttribute<float>("position")->array();
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0, 6.283f);
        const float a1 = u(rng), a2 = u(rng), a3 = u(rng);
        for (size_t k = 0; k < p.size(); k += 3) {
            Vector3 v(p[k], p[k + 1], p[k + 2]);
            v.normalize();
            const float bump = 1 + 0.12f * std::sin(3 * v.x + a1) * std::sin(2 * v.z + a2) + 0.06f * std::sin(7 * v.y + 4 * v.x + a3);
            v.multiplyScalar(bump);
            if (v.y < -0.3f) v.y = -0.3f + 0.3f * (v.y + 0.3f);// a flatter underside
            p[k] = v.x;
            p[k + 1] = v.y;
            p[k + 2] = v.z;
        }
        geometry->computeVertexNormals();
        return geometry;
    }

    // ---- the dam -----------------------------------------------------------------------------------------------------
    // a log crib between the banks, its sluice with a plank gate on a rack and the windlass's hand wheel, a catwalk
    // with a rail and the apron the jet runs down. Its frame: the sill's top centre at the origin, +z downstream
    struct Dam {
        std::shared_ptr<Group> root = Group::create();
        std::shared_ptr<Group> gate = Group::create();
        std::shared_ptr<Group> wheel = Group::create();

        Dam() {
            std::mt19937 rng(11);
            std::uniform_real_distribution<float> u(0, 1);
            auto wood = [&](int r, int g, int b) {
                auto m = MeshStandardMaterial::create();
                m->color = srgb(r, g, b);
                m->roughness = 0.9f;
                return m;
            };
            std::vector<std::shared_ptr<MeshStandardMaterial>> dry{wood(132, 126, 115), wood(121, 116, 106), wood(140, 132, 118)};
            std::vector<std::shared_ptr<MeshStandardMaterial>> wet{wood(82, 76, 68), wood(74, 69, 62), wood(88, 80, 70)};
            auto plank = wood(118, 108, 94);
            auto iron = MeshStandardMaterial::create();
            iron->color = srgb(58, 52, 48);
            iron->metalness = 0.5f;
            iron->roughness = 0.6f;

            const float top = crest - sill;// the crest in this frame
            const auto log = [&](float x0, float x1, float y, float z, bool isWet) {
                const float r = 0.11f + 0.02f * u(rng);
                auto geometry = CylinderGeometry::create(r, r * (0.92f + 0.08f * u(rng)), x1 - x0, 10);
                geometry->rotateZ(math::PI / 2);
                auto mesh = shadowed(Mesh::create(geometry, (isWet ? wet : dry)[rng() % 3]));
                mesh->position.set(0.5f * (x0 + x1), y, z);
                root->add(mesh);
            };
            // the faces: courses of logs, split by the sluice above its sill
            const float r = 0.12f;
            for (const auto& [z, bottom, isUpstream] : {std::tuple{cribHalf - r, -0.55f, false}, std::tuple{-cribHalf + r, -0.15f, true}}) {
                for (float y = bottom + r; y <= top - r + 0.02f; y += 2 * r) {
                    const bool isWet = isUpstream || y < 0.35f;
                    if (y + r > 0) {
                        log(-cribWidth, -0.45f, y, z, isWet);
                        log(0.45f, cribWidth, y, z, isWet);
                    } else {
                        log(-cribWidth, cribWidth, y, z, isWet);
                    }
                }
            }
            // the ties across the crib, their ends showing past both faces
            for (float x : {-2.8f, -1.4f, 1.4f, 2.8f}) {
                for (float y = 0.0f; y <= top - 0.1f; y += 0.48f) {
                    auto geometry = CylinderGeometry::create(0.1f, 0.1f, 2 * cribHalf + 0.22f, 8);
                    geometry->rotateX(math::PI / 2);
                    auto mesh = shadowed(Mesh::create(geometry, dry[rng() % 3]));
                    mesh->position.set(x, y + 0.12f, 0);
                    root->add(mesh);
                }
            }
            const auto box = [&](float sx, float sy, float sz, float x, float y, float z, const std::shared_ptr<Material>& m, Object3D& parent) {
                auto mesh = shadowed(Mesh::create(BoxGeometry::create(sx, sy, sz), m));
                mesh->position.set(x, y, z);
                parent.add(mesh);
                return mesh;
            };
            // the sill, the sluice's cheeks, the posts and the crossbeam over the gate
            box(1.04f, 0.2f, 2 * cribHalf, 0, -0.1f, 0, wet[0], *root);
            box(0.06f, top + 0.1f, 2 * cribHalf, -0.45f, top / 2, 0, wet[1], *root);
            box(0.06f, top + 0.1f, 2 * cribHalf, 0.45f, top / 2, 0, wet[1], *root);
            box(0.2f, 2.7f, 0.2f, -0.57f, 1.05f, gatePlane, dry[0], *root);
            box(0.2f, 2.7f, 0.2f, 0.57f, 1.05f, gatePlane, dry[0], *root);
            box(1.5f, 0.2f, 0.3f, 0, 2.5f, gatePlane, dry[1], *root);
            // the gate: planks, battens and the rack's stem; it slides up its posts
            gate->position.set(0, 0, gatePlane);
            root->add(gate);
            for (int k = 0; k < 4; ++k) box(0.94f, 0.32f, 0.06f, 0, 0.165f + 0.325f * static_cast<float>(k), 0, plank, *gate);
            box(0.08f, 1.2f, 0.05f, -0.28f, 0.65f, 0.05f, plank, *gate);
            box(0.08f, 1.2f, 0.05f, 0.28f, 0.65f, 0.05f, plank, *gate);
            box(0.08f, 1.7f, 0.08f, 0, 1.3f + 0.85f, 0, iron, *gate);
            // the windlass: an axle on the crossbeam, the hand wheel beside the posts
            auto axle = CylinderGeometry::create(0.035f, 0.035f, 1.1f, 10);
            axle->rotateZ(math::PI / 2);
            auto axleMesh = shadowed(Mesh::create(axle, iron));
            axleMesh->position.set(0.5f, 2.72f, gatePlane);
            root->add(axleMesh);
            wheel->position.set(1.0f, 2.72f, gatePlane);
            root->add(wheel);
            auto rim = TorusGeometry::create(0.42f, 0.035f, 8, 36);
            rim->rotateY(math::PI / 2);
            wheel->add(shadowed(Mesh::create(rim, dry[2])));
            for (int k = 0; k < 6; ++k) {
                auto spoke = shadowed(Mesh::create(BoxGeometry::create(0.04f, 0.84f, 0.04f), dry[2]));
                spoke->rotation.x = static_cast<float>(k) * math::PI / 6;
                wheel->add(spoke);
            }
            auto hub = CylinderGeometry::create(0.07f, 0.07f, 0.12f, 12);
            hub->rotateZ(math::PI / 2);
            wheel->add(shadowed(Mesh::create(hub, iron)));
            // the catwalk over the crib and its rail on the downstream side
            for (int k = 0; k < 3; ++k) box(2 * cribWidth + 0.3f, 0.05f, 0.17f, 0, top + 0.03f, -0.04f + 0.19f * static_cast<float>(k), plank, *root);
            for (float x : {-3.4f, -1.7f, 0.0f, 1.7f, 3.4f}) {
                auto post = shadowed(Mesh::create(CylinderGeometry::create(0.04f, 0.045f, 0.95f, 8), dry[1]));
                post->position.set(x, top + 0.5f, 0.42f);
                root->add(post);
            }
            auto railGeometry = CylinderGeometry::create(0.035f, 0.035f, 2 * cribWidth, 8);
            railGeometry->rotateZ(math::PI / 2);
            auto rail = shadowed(Mesh::create(railGeometry, dry[1]));
            rail->position.set(0, top + 0.97f, 0.42f);
            root->add(rail);
            // the apron below the gate: planks sloping 15 cm down from the sill, with low sides
            const float length = 0.95f, drop = 0.15f;
            auto apron = box(0.9f, 0.05f, length, 0, -0.025f - drop / 2, cribHalf + length / 2, wet[2], *root);
            apron->rotation.x = std::atan2(drop, length);
            box(0.05f, 0.25f, length, -0.47f, 0.02f - drop / 2, cribHalf + length / 2, wet[1], *root);
            box(0.05f, 0.25f, length, 0.47f, 0.02f - drop / 2, cribHalf + length / 2, wet[1], *root);
        }

        // the gate raised by `opening` m and the wheel turned to match (its pinion is 7 cm in radius)
        void pose(float opening) const {
            gate->position.y = opening;
            wheel->rotation.x = opening / 0.07f;
        }
    };

    // ---- the trees ---------------------------------------------------------------------------------------------------
    // simple pines round the course: a trunk and two cones each, instanced
    void plantTrees(Scene& scene, const Course& course, const std::vector<float>& ground) {
        std::mt19937 rng(17);
        std::uniform_real_distribution<float> u(0, 1);
        struct Tree {
            float x, z, y, height;
        };
        std::vector<Tree> trees;
        for (int tries = 0; trees.size() < 48 && tries < 6000; ++tries) {
            const float x = tileX0 + 0.6f + (tileX1 - tileX0 - 1.2f) * u(rng);
            const float z = tileZ0 + 0.6f + (tileZ1 - tileZ0 - 1.2f) * u(rng);
            if (course.clear(x, z, 0.6f)) continue;
            bool apart = true;
            for (const auto& t : trees) apart &= std::hypot(x - t.x, z - t.z) > 2.6f;
            if (!apart) continue;
            const int i = std::clamp(static_cast<int>((x - tileX0) / cellSize), 0, columns - 1);
            const int j = std::clamp(static_cast<int>((z - tileZ0) / cellSize), 0, rows - 1);
            trees.push_back({x, z, ground[j * columns + i] - 0.05f, 4.5f + 4.f * u(rng)});
        }
        auto trunkGeometry = CylinderGeometry::create(0.09f, 0.16f, 1, 7);
        trunkGeometry->translate(0, 0.5f, 0);
        auto coneGeometry = ConeGeometry::create(1, 1, 9);
        coneGeometry->translate(0, 0.5f, 0);
        auto bark = MeshStandardMaterial::create();
        bark->color = srgb(96, 70, 50);
        bark->roughness = 0.95f;
        auto needles = MeshStandardMaterial::create();
        needles->roughness = 0.9f;
        auto trunks = shadowed(InstancedMesh::create(trunkGeometry, bark, trees.size()));
        auto lower = shadowed(InstancedMesh::create(coneGeometry, needles, trees.size()));
        auto upper = shadowed(InstancedMesh::create(coneGeometry, needles, trees.size()));
        Matrix4 m;
        for (size_t k = 0; k < trees.size(); ++k) {
            const auto& t = trees[k];
            const float h = t.height, w = 0.32f * h * (0.85f + 0.3f * u(rng));
            m.makeScale(1, 0.55f * h, 1).setPosition(t.x, t.y, t.z);
            trunks->setMatrixAt(k, m);
            m.makeScale(w, 0.55f * h, w).setPosition(t.x, t.y + 0.3f * h, t.z);
            lower->setMatrixAt(k, m);
            m.makeScale(0.68f * w, 0.42f * h, 0.68f * w).setPosition(t.x, t.y + 0.6f * h, t.z);
            upper->setMatrixAt(k, m);
            const Color green = srgb(46, 74, 40).lerp(srgb(70, 94, 50), u(rng));
            lower->setColorAt(k, green);
            upper->setColorAt(k, Color(green).multiplyScalar(1.08f));
            trunks->setColorAt(k, Color(1, 1, 1).multiplyScalar(0.8f + 0.4f * u(rng)));
        }
        scene.add(trunks);
        scene.add(lower);
        scene.add(upper);
    }

    // What the water reflects where nothing stands behind it: the sky over a line of dark trees
    std::shared_ptr<Texture> makeSky(const Color& horizon, const Color& zenith) {
        constexpr int      width = 16, height = 64;
        std::vector<float> pixels;
        for (int j = 0; j < height; ++j) {
            const float up = std::sin((static_cast<float>(j) + 0.5f - height / 2) / height * math::PI);
            Color       c  = Color(0.03f, 0.045f, 0.028f).lerp(horizon, smoothstep(0.1f, 0.3f, up));
            c.lerp(zenith, smoothstep(0.3f, 0.95f, up));
            for (int i = 0; i < width; ++i) pixels.insert(pixels.end(), {c.r, c.g, c.b, 1.f});
        }
        auto texture        = DataTexture::create(ImageData{std::move(pixels)}, width, height);
        texture->type       = Type::Float;
        texture->mapping    = Mapping::EquirectangularReflection;
        texture->magFilter  = Filter::Linear;
        texture->minFilter  = Filter::Linear;
        texture->needsUpdate();
        return texture;
    }

    struct View {
        Vector3 eye, target;
    };

    const std::map<std::string, View> views{
            {"overview", {{15.f, 24.f, 20.f}, {0.f, -0.5f, -2.f}}},
            {"dam", {{3.4f, 2.6f, -3.0f}, {0.f, 0.7f, -8.f}}},
            {"pond", {{-2.6f, 3.0f, -21.5f}, {0.f, 1.2f, -8.5f}}},
            {"rapid", {{-3.4f, 2.4f, 4.5f}, {0.2f, -0.2f, -4.f}}},
            {"falls", {{-2.2f, -0.6f, 13.5f}, {0.2f, -1.3f, 9.f}}},
    };

}// namespace

int main(int argc, char** argv) {

    std::string shotPath, viewName = "overview";
    float shotTime = 4, openTime = -1;
    int width = 1280, height = 720;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--time" && i + 1 < argc) shotTime = std::stof(argv[++i]);
        else if (a == "--open" && i + 1 < argc) openTime = std::stof(argv[++i]);
        else if (a == "--view" && i + 1 < argc) viewName = argv[++i];
        else if (a == "--size" && i + 1 < argc) std::sscanf(argv[++i], "%dx%d", &width, &height);
    }
    const bool headless = !shotPath.empty();
    if (!views.count(viewName)) viewName = "overview";

    Canvas canvas(Canvas::Parameters()
                          .title("Sluice dam")
                          .size(width, height)
                          .antialiasing(4)
                          .headless(headless));
    GLRenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = 0.9f;
    renderer.shadowMap().enabled = true;
    renderer.shadowMap().type = ShadowMap::PFC;

    const Color skyHorizon(0.72f, 0.78f, 0.84f), skyZenith(0.32f, 0.46f, 0.66f);
    Scene scene;
    scene.background = skyHorizon;
    scene.fog = Fog(skyHorizon, 40, 110);

    const Vector3 sunDirection = Vector3(-0.45f, 0.75f, 0.48f).normalize();
    auto sun = DirectionalLight::create(0xfff1e0, 2.6f);
    sun->position.copy(sunDirection).multiplyScalar(40);
    sun->castShadow = true;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    auto shadowCamera = sun->shadow->camera->as<OrthographicCamera>();
    shadowCamera->left = shadowCamera->bottom = -30;
    shadowCamera->right = shadowCamera->top = 30;
    shadowCamera->nearPlane = 1;
    shadowCamera->farPlane = 90;
    shadowCamera->updateProjectionMatrix();
    scene.add(sun);
    scene.add(HemisphereLight::create(Color(0.78f, 0.85f, 0.95f), Color(0.25f, 0.22f, 0.16f), 1.1f));

    // ---- the ground, the stones, the dam, the trees -----------------------------------------------------------------
    Course course;
    const int count = columns * rows;
    std::vector<float> ground(count);
    for (int j = 0; j < rows; ++j) {
        for (int i = 0; i < columns; ++i) {
            ground[j * columns + i] = course.height(tileX0 + (static_cast<float>(i) + 0.5f) * cellSize, tileZ0 + (static_cast<float>(j) + 0.5f) * cellSize);
        }
    }
    scene.add(makeTerrain(course, ground));
    scene.add(makeSkirt(ground));

    auto stoneMaterial = MeshStandardMaterial::create();
    stoneMaterial->color = srgb(96, 94, 86);
    stoneMaterial->roughness = 0.88f;
    std::vector<std::shared_ptr<BufferGeometry>> stones;
    for (unsigned k = 0; k < 4; ++k) stones.push_back(stoneGeometry(100 + k));
    auto rocks = Group::create();
    for (size_t k = 0; k < course.rocks().size(); ++k) {
        const auto& rock = course.rocks()[k];
        auto mesh = shadowed(Mesh::create(stones[k % stones.size()], stoneMaterial));
        mesh->position.set(rock.x, rock.y, rock.z);
        mesh->scale.set(rock.radius, rock.radius * rock.squash, rock.radius);
        mesh->rotation.y = rock.yaw;
        rocks->add(mesh);
    }
    scene.add(rocks);

    Dam dam;
    dam.root->position.set(damX, sill, damZ);
    scene.add(dam.root);

    plantTrees(scene, course, ground);

    // ---- the water ---------------------------------------------------------------------------------------------------
    River::Site site;
    site.x0 = tileX0, site.z0 = tileZ0;
    site.width = tileX1 - tileX0, site.length = tileZ1 - tileZ0;
    site.cellSize = cellSize;
    site.ground = [&](float x, float z) { return course.height(x, z); };
    // the ground, raised by the crib (to its crest), the sill and the apron
    site.bed = [&](float x, float z) {
        const float lx = std::abs(x - damX), lz = z - damZ;
        if (std::abs(lz) <= cribHalf && lx <= cribWidth) return lx < gateHalf ? sill : crest;
        const float h = course.height(x, z);
        return lz > cribHalf && lz <= cribHalf + 0.95f && lx < 0.45f ? std::max(h, sill - 0.15f * (lz - cribHalf) / 0.95f) : h;
    };
    site.obstacles = {rocks.get()};
    // the pond full to just under its crest, the lake full; a few seconds of flow then set the stream going
    site.level = [&](float x, float z) {
        if (Course::lakeSd(x, z) < 0) return lakeLevel;
        return Course::pondSd(x, z) < 0 && z < damZ ? crest - 0.05f : -1e9f;
    };
    site.reach = [&](float x, float z) { return course.wet(x, z, 1.05f); };
    const float spring = Course::brookX(tileZ0 + 0.6f), drainX = lakeX - 5.0f, drainZ = lakeZ + 0.6f;
    site.inflows = {{spring - 0.32f, tileZ0 + 0.3f, spring + 0.32f, tileZ0 + 0.8f, inflow}};
    site.outflows = {{drainX - 0.8f, drainZ - 0.8f, drainX + 0.8f, drainZ + 0.8f, lakeLevel}};
    site.gates = {{damX - gateHalf, damZ + gatePlane, damX + gateHalf, damZ + gatePlane, gateStart}};

    auto waterMaterial = River::streamMaterial(srgb(150, 120, 74), 1.1f);
    waterMaterial->envMap = makeSky(skyHorizon, skyZenith);
    auto river = River::create(site, waterMaterial);
    scene.add(river);

    float gate = gateStart, gateTarget = gateStart;
    const auto start = [&] {
        gate = gateTarget = gateStart;
        river->reset();
        river->setGate(0, gate);
        river->settle(60);
    };
    start();

    // ---- the camera, the panel, the keys -----------------------------------------------------------------------------
    PerspectiveCamera camera(45, canvas.aspect(), 0.1f, 300);
    camera.position.copy(views.at(viewName).eye);
    OrbitControls controls{camera, canvas};
    controls.target.copy(views.at(viewName).target);
    controls.update();

    float simTime = 0;
    bool paused = false;
    const auto pondLevel = [&] { return river->at(damX, damZ - 2.0f).level; };

    std::unique_ptr<ui::Document> ui;
    ui::Button* pauseButton = nullptr;
    if (!headless) {
        const auto printed = [](const char* format, auto... values) {
            char text[96];
            std::snprintf(text, sizeof text, format, values...);
            return std::string(text);
        };
        ui = std::make_unique<ui::Document>(canvas);
        auto& panel = ui->add<ui::Panel>("Sluice dam");
        panel.setStyle("left: 10px; top: 10px; width: 300px");
        panel.slider("gate (m)", gateTarget, 0, gateMax, 0.01f);
        auto& buttons = panel.body().add<ui::Element>();
        buttons.setStyle("display: flex; flex-wrap: wrap; gap: 8px");
        buttons.add<ui::Button>("Open", [&] { gateTarget = gateMax; });
        buttons.add<ui::Button>("Shut", [&] { gateTarget = 0; });
        pauseButton = &buttons.add<ui::Button>("Pause", [&] { paused = !paused; });
        buttons.add<ui::Button>("Start over", [&] { start(); });
        panel.body().add<ui::Label>([&, printed] { return printed("gate at %.2f m, %.2f m3/s under it", gate, river->gateFlow(0)); });
        panel.body().add<ui::Label>([&, printed] { return printed("pond %+.2f m on the dam's top", pondLevel() - crest); });
        panel.body().add<ui::Label>([&, printed] { return printed("water %.0f m3", river->volume()); });
        panel.label("G: open / shut, Up / Down: 10 cm");
    }
    canvas.onKeyPressed([&](KeyEvent evt) {
        switch (evt.key) {
            case Key::G: gateTarget = gateTarget > 0.5f * gateMax ? 0.f : gateMax; break;
            case Key::UP: gateTarget = std::min(gateMax, gateTarget + 0.1f); break;
            case Key::DOWN: gateTarget = std::max(0.f, gateTarget - 0.1f); break;
            case Key::SPACE: paused = !paused; break;
            case Key::R: start(); break;
            default: break;
        }
    });
    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(size);
    });

    Clock clock;
    canvas.animate([&] {
        const float dt = headless ? 1.f / 60 : std::min(clock.getDelta(), 0.05f);
        if (openTime >= 0 && simTime >= openTime) {
            gateTarget = gateMax;
            openTime = -1;
        }
        if (!paused) {
            const float step = winch * dt;
            gate += std::clamp(gateTarget - gate, -step, step);
            river->setGate(0, std::max(gate, gateLeak));
            river->step(dt);
            simTime += dt;
        }
        dam.pose(gate);

        renderer.render(scene, camera);
        if (ui) {
            pauseButton->setText(paused ? "Run" : "Pause");
            ui->render(renderer);
        }

        if (headless && simTime >= shotTime) {
            renderer.writeFramebuffer(shotPath);
            std::cout << "wrote " << shotPath << "\n"
                      << "gate " << gate << " m, " << river->gateFlow(0) << " m3/s under it; pond " << pondLevel() - crest
                      << " m on the crest; water " << river->volume() << " m3" << std::endl;
            std::exit(0);
        }
    });
}
