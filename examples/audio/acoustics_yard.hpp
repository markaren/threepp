// The place the acoustics demo plays in: a concrete yard at night, with a wall, a stage curtain, a
// boombox, and a band's PA in a garage with a glass roof. All of it is made here; no model files.
//
// What sound and the walking android meet are plain boxes, the same for both (Yard::Box). What is seen
// is built around those.

#ifndef THREEPP_EXAMPLES_ACOUSTICS_YARD_HPP
#define THREEPP_EXAMPLES_ACOUSTICS_YARD_HPP

#include "sound_floor.hpp"

#include "threepp/audio/Acoustics.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/geometries/LatheGeometry.hpp"
#include "threepp/geometries/RoundedBoxGeometry.hpp"
#include "threepp/geometries/TorusGeometry.hpp"
#include "threepp/geometries/TubeGeometry.hpp"
#include "threepp/threepp.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

class Yard {

public:
    struct Box {
        std::string name;
        threepp::Vector3 size, at;
        float angle = 0.f;// about y
        threepp::AcousticSurface surface;
    };

    // A lit ring and the cone inside it, pushed out by the bass.
    struct Cone {
        std::shared_ptr<threepp::Object3D> node;
        std::shared_ptr<threepp::MeshStandardMaterial> ring;
        float rest = 0.f, travel = 0.f;
    };

    struct Speaker {
        std::string name;
        threepp::Color color;
        std::shared_ptr<threepp::Group> body;
        std::vector<Cone> cones;
        std::shared_ptr<threepp::SpotLight> lamp;// its glow on what is around it
        float lampIntensity = 0.f;

        void pump(float loudness) const {
            for (const auto& cone : cones) {
                cone.node->position.z = cone.rest + cone.travel * loudness;
                cone.ring->emissiveIntensity = 0.35f + 2.6f * loudness;
            }
            lamp->intensity = lampIntensity * (0.6f + 0.7f * loudness);
        }
    };

    // The slab the yard is on.
    static constexpr float minX = -16.5f, minZ = -8.f, width = 28.f, depth = 22.f;

    std::shared_ptr<threepp::Group> scene = threepp::Group::create();
    std::shared_ptr<threepp::Mesh> floor;
    Speaker boombox, garage;

    static std::vector<Box> boxes() {

        constexpr threepp::AcousticSurface concrete{0.f, 0.05f};
        constexpr float gx = -10.f, gz = 4.f;// the garage's middle; it is open towards +x
        return {
                {"wall", {6.f, 3.f, 0.4f}, {0.f, 1.5f, 3.f}, 0.f, {0.f, 0.1f}},
                {"curtain", {6.f, 3.f, 0.4f}, {5.f, 1.5f, 3.f}, threepp::math::degToRad(35), {0.6f, 0.6f}},
                {"back", {0.3f, 4.f, 8.3f}, {gx - 4.f, 2.f, gz}, 0.f, concrete},
                {"side", {8.3f, 4.f, 0.3f}, {gx, 2.f, gz - 4.f}, 0.f, concrete},
                {"side", {8.3f, 4.f, 0.3f}, {gx, 2.f, gz + 4.f}, 0.f, concrete},
                {"front", {0.3f, 4.f, 2.6f}, {gx + 4.f, 2.f, gz - 2.7f}, 0.f, concrete},
                {"roof", {8.3f, 0.3f, 8.3f}, {gx, 4.f, gz}, 0.f, concrete}};
    }

    static std::shared_ptr<threepp::Mesh> makeBox(const Box& box) {

        auto mesh = threepp::Mesh::create(threepp::BoxGeometry::create(box.size.x, box.size.y, box.size.z),
                                          threepp::MeshBasicMaterial::create());
        mesh->name = box.name;
        mesh->position.copy(box.at);
        mesh->rotation.y = box.angle;
        mesh->updateMatrixWorld();
        return mesh;
    }

    explicit Yard(const SoundFloor& waves) {

        makeFloor(waves);
        const auto shell = concrete();
        for (const auto& box : boxes()) {
            if (box.name == "curtain") {
                makeCurtain(box);
            } else if (box.name == "roof") {
                makeRoof(box);
            } else {
                scene->add(shown(slab(box, shell)));
            }
            if (box.name != "roof") washUp(box);
        }
        finishWash();
        makeBoombox();
        makePa();
        makeLights();
    }

    // After SoundFloor::paint(): the walls take on the light at their feet.
    void update(const SoundFloor& waves) {

        size_t vertex = 0;
        for (const auto& foot : wash_.feet) {
            const auto light = waves.light(foot.x, foot.y);
            for (int r = 0; r <= washRows; ++r) {
                const float t = static_cast<float>(r) / washRows;
                const float fade = 0.9f * std::exp(-3.2f * t) * (1.f - t);
                wash_.colors->setXYZ(vertex++, fade * light.r, fade * light.g, fade * light.b);
            }
        }
        wash_.colors->needsUpdate();
    }

private:
    static std::shared_ptr<threepp::MeshStandardMaterial> paint(const threepp::Color& color, float roughness, float metalness = 0.f) {

        auto m = threepp::MeshStandardMaterial::create();
        m->color = color;
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    template<class T>
    static std::shared_ptr<T> shown(std::shared_ptr<T> object) {

        object->castShadow = true;
        object->receiveShadow = true;
        return object;
    }

    static std::shared_ptr<threepp::Mesh> part(threepp::Object3D& parent, const std::shared_ptr<threepp::BufferGeometry>& geometry,
                                               const std::shared_ptr<threepp::Material>& material, const threepp::Vector3& at) {

        auto mesh = shown(threepp::Mesh::create(geometry, material));
        mesh->position.copy(at);
        parent.add(mesh);
        return mesh;
    }

    // Concrete as it comes out of its formwork: boards 3 m wide and 1.5 m high, with a tie hole near each corner.
    static std::shared_ptr<threepp::MeshStandardMaterial> concrete() {

        using namespace threepp;
        constexpr int size = 768;// over 3 m
        const auto height = [](float u, float v) {
            const float x = 3.f * u, y = std::fmod(3.f * v, 1.5f);
            float h = 0.05f * noise::fbm(u * 12.f, v * 12.f, 12, 5, 4);
            const float seam = std::min({x, 3.f - x, y, 1.5f - y});
            h -= 0.16f * std::exp(-seam * seam / (0.006f * 0.006f));
            for (const float hx : {0.45f, 2.55f}) {
                for (const float hy : {0.3f, 1.2f}) h -= 0.5f * (1.f - math::smoothstep(0.016f, 0.026f, std::hypot(x - hx, y - hy)));
            }
            const float pore = noise::valueNoise(u * 150.f, v * 150.f, 150, 8);
            return h - 0.12f * math::smoothstep(0.86f, 0.97f, pore);
        };

        auto colour = DataTexture::create(4, size, size), normal = DataTexture::create(4, size, size);
        auto& c = colour->image().data<unsigned char>();
        for (int j = 0; j < size; ++j) {
            for (int i = 0; i < size; ++i) {
                const float u = (static_cast<float>(i) + 0.5f) / size, v = (static_cast<float>(j) + 0.5f) / size;
                const float cloud = noise::fbm(u * 5.f, v * 5.f, 5, 11, 5), streak = noise::fbm(u * 24.f, v * 2.f, 24, 17, 3);
                const float board = 0.05f * (noise::hash2(0, static_cast<int>(2.f * v), 3) - 0.5f);
                const float tone = 0.44f + 0.24f * (cloud - 0.5f) + 0.12f * (streak - 0.5f) + board + 0.35f * std::min(0.f, height(u, v));
                const size_t p = 4 * (static_cast<size_t>(j) * size + i);
                c[p] = noise::toByte(tone);
                c[p + 1] = noise::toByte(tone * 0.985f);
                c[p + 2] = noise::toByte(tone * 0.95f);
                c[p + 3] = 255;
            }
        }
        texgen::writeNormalFromHeight(normal, size, 2.2f, height, true);
        texgen::finishTexture(colour, true, true, 8);
        texgen::finishTexture(normal, false, true, 8);

        auto m = paint(0xffffff, 0.88f);
        m->map = colour;
        m->normalMap = normal;
        return m;
    }

    // A box with its texture in metres, so that the boards are as large on every wall. It goes on into the
    // ground, or light would creep in under it.
    static std::shared_ptr<threepp::Mesh> slab(const Box& box, const std::shared_ptr<threepp::Material>& material) {

        using namespace threepp;
        constexpr float below = 0.25f;
        auto geometry = BoxGeometry::create(box.size.x, box.size.y + below, box.size.z);
        geometry->translate(0.f, -0.5f * below, 0.f);
        auto* position = geometry->getAttribute<float>("position");
        auto* normal = geometry->getAttribute<float>("normal");
        auto* uv = geometry->getAttribute<float>("uv");
        for (int i = 0; i < static_cast<int>(position->count()); ++i) {
            const Vector3 p(position->getX(i), position->getY(i), position->getZ(i));
            const bool x = std::abs(normal->getX(i)) > 0.5f, y = std::abs(normal->getY(i)) > 0.5f;
            uv->setXY(i, (x ? p.z : p.x) / 3.f + 0.5f, (y ? p.z : p.y + 0.5f * box.size.y) / 3.f);
        }
        auto mesh = Mesh::create(geometry, material);
        mesh->position.copy(box.at);
        mesh->rotation.y = box.angle;
        return mesh;
    }

    // One cast slab, sawn into fields, worn, with rain still standing in its low places.
    void makeFloor(const SoundFloor& waves) {

        using namespace threepp;
        constexpr int w = 1400, h = 1100;
        auto colour = DataTexture::create(4, w, h), rough = DataTexture::create(4, w, h);
        auto& c = colour->image().data<unsigned char>();
        auto& r = rough->image().data<unsigned char>();
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const float x = width * (static_cast<float>(i) + 0.5f) / w, z = depth * (static_cast<float>(j) + 0.5f) / h;
                const float low = noise::fbm(x * 0.22f, z * 0.22f, 64, 21, 4), stain = noise::fbm(x * 0.9f, z * 0.9f, 64, 33, 5);
                const float grain = noise::valueNoise(x * 22.f, z * 22.f, 1024, 9);
                const float wet = math::smoothstep(0.53f, 0.63f, low);
                const float jx = std::abs(std::remainder(x, 4.f)), jz = std::abs(std::remainder(z, 4.4f));
                const float joint = std::exp(-std::pow(std::min(jx, jz) / 0.018f, 2.f));
                float tone = 0.33f + 0.2f * (stain - 0.5f) + 0.05f * (grain - 0.5f);
                tone *= (1.f - 0.42f * wet) * (1.f - 0.6f * joint);
                const size_t p = 4 * (static_cast<size_t>(j) * w + i);
                c[p] = noise::toByte(tone);
                c[p + 1] = noise::toByte(tone);
                c[p + 2] = noise::toByte(tone * 1.02f);
                r[p + 1] = noise::toByte(math::lerp(0.62f + 0.3f * (stain - 0.5f), 0.5f, wet));
                r[p] = r[p + 2] = 0;
                c[p + 3] = r[p + 3] = 255;
            }
        }
        texgen::finishTexture(colour, true, false, 8);
        texgen::finishTexture(rough, false, false, 8);

        auto material = paint(0xffffff, 1.f);
        material->map = colour;
        material->roughnessMap = rough;
        material->emissive = Color(0xffffff);
        material->emissiveMap = waves.texture();
        material->emissiveIntensity = 1.6f;

        floor = Mesh::create(PlaneGeometry::create(width, depth), material);
        floor->rotation.x = -math::PI / 2;
        floor->position.set(minX + 0.5f * width, 0.f, minZ + 0.5f * depth);
        floor->receiveShadow = true;
        scene->add(floor);

        // its edge, and the dark ground it lies on
        part(*scene, BoxGeometry::create(width, 0.3f, depth), paint(0x3c3e42, 0.9f), {floor->position.x, -0.155f, floor->position.z});
        auto ground = Mesh::create(PlaneGeometry::create(240, 240), paint(0x0c0e12, 0.95f));
        ground->rotation.x = -math::PI / 2;
        ground->position.y = -0.3f;
        scene->add(ground);
    }

    // Where the waves climb the foot of a wall: strips that glow as the floor in front of them does, fading
    // upwards. The colours are the vertices' own, since VulkanRenderer adds up only what has no texture.
    void washUp(const Box& box) {

        using namespace threepp;
        const Vector3 up(0.f, 1.f, 0.f);
        for (int side = 0; side < 4; ++side) {
            const float turn = 0.5f * math::PI * static_cast<float>(side);
            const bool along = side % 2 == 0;
            const float half = 0.5f * (along ? box.size.x : box.size.z), out = 0.5f * (along ? box.size.z : box.size.x);
            const Vector3 normal = Vector3(0.f, 0.f, 1.f).applyAxisAngle(up, box.angle + turn);
            const Vector3 right = Vector3(1.f, 0.f, 0.f).applyAxisAngle(up, box.angle + turn);
            const int columns = std::max(1, static_cast<int>(half / 0.05f));
            for (int c = 0; c <= columns; ++c) {
                const float s = half * (2.f * static_cast<float>(c) / static_cast<float>(columns) - 1.f);
                const Vector3 foot = Vector3(box.at.x, 0.f, box.at.z) + right * s;
                const Vector3 at = foot + normal * (out + 0.02f), before = foot + normal * (out + 0.1f);
                const auto first = static_cast<unsigned int>(wash_.places.size() / 3);
                for (int r = 0; r <= washRows; ++r) {
                    wash_.places.insert(wash_.places.end(), {at.x, washHeight * static_cast<float>(r) / washRows, at.z});
                }
                wash_.feet.emplace_back(before.x, before.z);
                if (c == columns) continue;
                for (unsigned int r = 0; r < washRows; ++r) {
                    const unsigned int a = first + r, b = a + washRows + 1;
                    wash_.faces.insert(wash_.faces.end(), {a, b, b + 1, a, b + 1, a + 1});
                }
            }
        }
    }

    void finishWash() {

        using namespace threepp;
        auto geometry = BufferGeometry::create();
        wash_.colors = FloatBufferAttribute::create(std::vector<float>(wash_.places.size()), 3);
        wash_.colors->setUsage(DrawUsage::Dynamic);
        geometry->setAttribute("position", FloatBufferAttribute::create(wash_.places, 3));
        geometry->setAttribute("color", wash_.colors);
        geometry->setIndex(wash_.faces);
        geometry->computeVertexNormals();
        auto glow = MeshBasicMaterial::create();
        glow->vertexColors = true;
        glow->transparent = true;
        glow->blending = Blending::Additive;
        glow->depthWrite = false;
        scene->add(Mesh::create(geometry, glow));
    }

    // Heavy red velvet on a steel rail.
    void makeCurtain(const Box& box) {

        using namespace threepp;
        auto stand = Group::create();
        stand->position.set(box.at.x, 0.f, box.at.z);
        stand->rotation.y = box.angle;
        scene->add(stand);

        const float half = 0.5f * box.size.x, top = box.size.y - 0.12f, foot = 0.04f;
        auto cloth = PlaneGeometry::create(2.f * half - 0.16f, top - foot, 420, 20);
        auto* position = cloth->getAttribute<float>("position");
        for (int i = 0; i < static_cast<int>(position->count()); ++i) {
            const float x = position->getX(i), down = 0.5f - position->getY(i) / (top - foot);// 0 at the rail
            const float drift = 1.3f * noise::fbm(x * 0.8f + 10.f, down * 0.7f, 64, 41, 2);
            const float fold = std::sin(17.f * x + 4.f * drift) + 0.35f * std::sin(41.f * x + 9.f * drift);
            const float deep = 0.045f + 0.045f * down;
            position->setZ(i, deep * fold + 0.05f * down * (drift - 0.65f));
        }
        cloth->computeVertexNormals();
        auto velvet = paint(0x8c1220, 0.82f);
        velvet->side = Side::Double;
        part(*stand, cloth, velvet, {0.f, 0.5f * (top + foot), 0.f});

        const auto steel = paint(0x24272b, 0.4f, 0.8f);
        auto rail = part(*stand, CylinderGeometry::create(0.03f, 0.03f, 2.f * half + 0.2f, 16), steel, {0.f, top + 0.03f, 0.f});
        rail->rotation.z = math::PI / 2;
        for (const float x : {-half - 0.02f, half + 0.02f}) {
            part(*stand, CylinderGeometry::create(0.03f, 0.03f, top + 0.06f, 16), steel, {x, 0.5f * (top + 0.06f), 0.f});
            part(*stand, BoxGeometry::create(0.5f, 0.02f, 0.8f), steel, {x, 0.01f, 0.f});
        }
    }

    // Glass in a steel frame: to the sound a roof like any other, and the waves in the garage can be seen.
    void makeRoof(const Box& box) {

        using namespace threepp;
        const auto steel = paint(0x24272b, 0.45f, 0.7f);
        const float half = 0.5f * box.size.x, y = box.at.y + 0.1f;
        for (const float side : {-half + 0.06f, half - 0.06f}) {
            part(*scene, BoxGeometry::create(0.07f, 0.12f, 2.f * half), steel, {box.at.x + side, y, box.at.z});
            part(*scene, BoxGeometry::create(2.f * half, 0.12f, 0.07f), steel, {box.at.x, y, box.at.z + side});
        }
        auto glass = MeshBasicMaterial::create();// unlit, or VulkanRenderer hides what glows behind it
        glass->color = Color(0x9fc4d4);
        glass->transparent = true;
        glass->opacity = 0.012f;
        glass->depthWrite = false;
        auto pane = Mesh::create(BoxGeometry::create(2.f * half, 0.012f, 2.f * half), glass);
        pane->position.set(box.at.x, y + 0.07f, box.at.z);
        scene->add(pane);
    }

    // A driver in a panel that faces +z: basket, rubber surround, cone and dust cap, and a lit ring.
    static Cone driver(threepp::Object3D& cabinet, const threepp::Vector3& at, float radius, const threepp::Color& color) {

        using namespace threepp;
        const auto rubber = paint(0x0b0b0c, 0.55f), paper = paint(0x1d1e21, 0.8f), cap = paint(0x2b2d31, 0.35f, 0.3f);

        auto ring = paint(0x050505, 0.4f);
        ring->emissive = color;
        part(cabinet, TorusGeometry::create(radius * 1.09f, radius * 0.035f, 10, 56), ring, at);
        part(cabinet, TorusGeometry::create(radius * 0.93f, radius * 0.085f, 12, 56), rubber, at);

        auto moving = Group::create();
        moving->position.copy(at);
        cabinet.add(moving);
        // from the middle of the dish out to the surround
        const std::vector<Vector2> profile{{0.001f, -0.34f * radius}, {0.3f * radius, -0.32f * radius}, {0.6f * radius, -0.17f * radius}, {0.88f * radius, 0.f}};
        paper->side = Side::Double;
        auto dish = part(*moving, LatheGeometry::create(profile, 48), paper, {0.f, 0.f, 0.f});
        dish->rotation.x = math::PI / 2;
        auto dome = part(*moving, SphereGeometry::create(0.3f * radius, 28, 16), cap, {0.f, 0.f, -0.3f * radius});
        dome->scale.z = 0.55f;
        return {moving, ring, at.z, 0.16f * radius};
    }

    void makeBoombox() {

        using namespace threepp;
        boombox.name = "Boombox";
        boombox.color = Color(0xff7a0c);
        boombox.body = Group::create();
        auto& body = *boombox.body;
        body.position.set(0.f, 0.86f, 6.f);
        body.rotation.y = math::degToRad(28);
        scene->add(boombox.body);

        const auto shell = paint(0xa9adb0, 0.28f, 0.85f), black = paint(0x101113, 0.5f), dark = paint(0x1a1c20, 0.15f);
        part(body, RoundedBoxGeometry::create(0.78f, 0.4f, 0.2f, 4, 0.03f), shell, {0.f, 0.f, 0.f});
        part(body, RoundedBoxGeometry::create(0.73f, 0.35f, 0.02f, 3, 0.01f), black, {0.f, 0.f, 0.1f});
        for (const float x : {-0.225f, 0.225f}) boombox.cones.push_back(driver(body, {x, -0.03f, 0.115f}, 0.115f, boombox.color));
        // tape deck, dial and knobs
        part(body, RoundedBoxGeometry::create(0.17f, 0.12f, 0.016f, 3, 0.006f), dark, {0.f, -0.06f, 0.112f});
        for (const float x : {-0.035f, 0.035f}) {
            auto reel = part(body, CylinderGeometry::create(0.019f, 0.019f, 0.008f, 20), shell, {x, -0.06f, 0.122f});
            reel->rotation.x = math::PI / 2;
        }
        auto dial = paint(0x120a04, 0.3f);
        dial->emissive = boombox.color;
        dial->emissiveIntensity = 0.9f;
        part(body, BoxGeometry::create(0.2f, 0.028f, 0.008f), dial, {0.f, 0.045f, 0.112f});
        for (const float x : {-0.09f, -0.045f, 0.f, 0.045f, 0.09f}) {
            part(body, BoxGeometry::create(0.032f, 0.02f, 0.05f), black, {x, 0.205f, 0.02f});
        }
        for (const float x : {-0.31f, 0.31f}) {
            auto knob = part(body, CylinderGeometry::create(0.02f, 0.022f, 0.025f, 24), shell, {x, 0.135f, 0.118f});
            knob->rotation.x = math::PI / 2;
        }
        // handle and aerial
        const auto curve = std::make_shared<CatmullRomCurve3>(std::vector<Vector3>{
                {-0.33f, 0.17f, -0.02f}, {-0.33f, 0.29f, -0.02f}, {-0.28f, 0.325f, -0.02f}, {0.28f, 0.325f, -0.02f}, {0.33f, 0.29f, -0.02f}, {0.33f, 0.17f, -0.02f}});
        part(body, TubeGeometry::create(curve, 60, 0.012f, 12), black, {0.f, 0.f, 0.f});
        auto aerial = part(body, CylinderGeometry::create(0.002f, 0.004f, 0.75f, 8), shell, {0.45f, 0.5f, -0.07f});
        aerial->rotation.z = -0.42f;

        // what it stands on
        auto crate = part(*scene, RoundedBoxGeometry::create(1.05f, 0.66f, 0.7f, 2, 0.015f), paint(0x15171a, 0.6f), {0.f, 0.33f, 6.f});
        crate->rotation.y = body.rotation.y;
        const auto trim = paint(0x9a9ea2, 0.35f, 0.9f);
        for (const float x : {-0.525f, 0.525f}) {
            for (const float z : {-0.35f, 0.35f}) part(*crate, BoxGeometry::create(0.035f, 0.665f, 0.035f), trim, {x, 0.f, z});
        }
        for (const float y : {-0.325f, 0.325f}) {
            for (const float z : {-0.35f, 0.35f}) part(*crate, BoxGeometry::create(1.06f, 0.025f, 0.03f), trim, {0.f, y, z});
            for (const float x : {-0.525f, 0.525f}) part(*crate, BoxGeometry::create(0.03f, 0.025f, 0.7f), trim, {x, y, 0.f});
        }
    }

    // Two cabinets on top of each other against the back wall of the garage, facing the door.
    void makePa() {

        using namespace threepp;
        garage.name = "Garage";
        garage.color = Color(0x0f8cff);
        garage.body = Group::create();
        auto& body = *garage.body;
        body.position.set(-13.2f, 1.1f, 4.f);
        body.rotation.y = math::PI / 2;
        scene->add(garage.body);

        const auto black = paint(0x131417, 0.62f), steel = paint(0x8d9195, 0.35f, 0.9f), horn = paint(0x08090a, 0.4f);
        for (const float x : {-0.62f, 0.62f}) {
            part(body, RoundedBoxGeometry::create(1.14f, 1.1f, 0.8f, 3, 0.02f), black, {x, -0.55f, 0.f});
            part(body, RoundedBoxGeometry::create(1.0f, 1.0f, 0.7f, 3, 0.02f), black, {x, 0.51f, 0.f});
            garage.cones.push_back(driver(body, {x, -0.56f, 0.41f}, 0.42f, garage.color));
            garage.cones.push_back(driver(body, {x, 0.3f, 0.36f}, 0.24f, garage.color));
            part(body, RoundedBoxGeometry::create(0.7f, 0.24f, 0.02f, 3, 0.01f), horn, {x, 0.78f, 0.35f});
            for (int fin = -3; fin <= 3; ++fin) {
                part(body, BoxGeometry::create(0.012f, 0.22f, 0.03f), steel, {x + 0.095f * static_cast<float>(fin), 0.78f, 0.355f});
            }
        }
    }

    void makeLights() {

        using namespace threepp;
        scene->add(HemisphereLight::create(0x7d95c4, 0x2b2e36, 0.4f));

        auto moon = DirectionalLight::create(0xa9c0ff, 0.8f);
        moon->position.set(12.f, 18.f, -14.f);
        moon->castShadow = true;
        moon->shadow->mapSize.set(2048, 2048);
        auto* seen = moon->shadow->camera->as<OrthographicCamera>();
        seen->left = seen->bottom = -18.f;
        seen->right = seen->top = 18.f;
        seen->farPlane = 60.f;
        seen->updateProjectionMatrix();
        moon->shadow->bias = -0.0006f;
        scene->add(moon);

        const auto spot = [&](Speaker& speaker, const Vector3& from, const Vector3& to, const Color& color, float intensity, float reach, float angle) {
            auto light = SpotLight::create(color, intensity, reach, angle, 0.9f, 2.f);
            light->position.copy(from);
            auto aim = Object3D::create();
            aim->position.copy(to);
            scene->add(aim);
            light->setTarget(*aim);
            light->castShadow = true;
            light->shadow->mapSize.set(2048, 2048);
            light->shadow->bias = -0.0003f;
            light->radius = 0.08f;
            scene->add(light);
            speaker.lamp = light;
            speaker.lampIntensity = intensity;
        };
        spot(boombox, {0.4f, 3.9f, 4.7f}, {0.1f, 0.f, 6.3f}, Color(0xffb469), 95.f, 16.f, 0.95f);
        spot(garage, {-10.6f, 3.8f, 4.f}, {-10.8f, 0.f, 4.f}, Color(0x63b7ff), 70.f, 16.f, 0.92f);

        // the lamp over the boombox, on the wall behind it
        const auto steel = paint(0x24272b, 0.45f, 0.7f);
        part(*scene, CylinderGeometry::create(0.03f, 0.03f, 1.6f, 16), steel, {0.4f, 3.3f, 3.24f});
        auto arm = part(*scene, CylinderGeometry::create(0.02f, 0.02f, 1.5f, 12), steel, {0.4f, 4.09f, 3.97f});
        arm->rotation.x = math::PI / 2;
        auto shade = part(*scene, ConeGeometry::create(0.2f, 0.18f, 32, 1, true), steel, {0.4f, 4.0f, 4.7f});
        shade->material()->side = Side::Double;
        auto glow = paint(0x000000, 1.f);
        glow->emissive = Color(0xffc98a);
        glow->emissiveIntensity = 3.f;
        auto bulb = Mesh::create(SphereGeometry::create(0.05f, 16, 12), glow);
        bulb->position.set(0.4f, 3.95f, 4.7f);
        scene->add(bulb);
    }

    static constexpr int washRows = 8;
    static constexpr float washHeight = 1.5f;

    struct {
        std::vector<float> places;
        std::vector<unsigned int> faces;
        std::vector<threepp::Vector2> feet;// x and z on the floor before each column
        std::shared_ptr<threepp::FloatBufferAttribute> colors;
    } wash_;
};

#endif//THREEPP_EXAMPLES_ACOUSTICS_YARD_HPP
