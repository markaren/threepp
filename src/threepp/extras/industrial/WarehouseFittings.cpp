#include "WarehouseFittings.hpp"

#include "HallFloor.hpp"
#include "Steelwork.hpp"

#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/geometries/ShapeGeometry.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <tuple>
#include <utility>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    using Opening = FactoryHall::Opening;
    using Wall = FactoryHall::Side;

    const Color kYellow(0xe8b400), kBlack(0x16181a), kRubber(0x1b1c1d);

    // Out from a wall: the origin on the floor in the wall's outer face, under the opening's middle, z away from
    // the hall and x along the wall.
    Matrix4 outward(const WarehousePlan& plan, Wall side, float at) {

        const float X = plan.halfX() + FactoryHall::wallThickness, Z = plan.halfZ() + FactoryHall::wallThickness;
        Matrix4 m;
        switch (side) {
            case Wall::Front: m.makeBasis({1, 0, 0}, {0, 1, 0}, {0, 0, 1}).setPosition(at, 0, Z); break;
            case Wall::Back: m.makeBasis({-1, 0, 0}, {0, 1, 0}, {0, 0, -1}).setPosition(at, 0, -Z); break;
            case Wall::Right: m.makeBasis({0, 0, -1}, {0, 1, 0}, {1, 0, 0}).setPosition(X, 0, at); break;
            case Wall::Left: m.makeBasis({0, 0, 1}, {0, 1, 0}, {-1, 0, 0}).setPosition(-X, 0, at); break;
        }
        return m;
    }

    // Every mesh of `what` at each of the places.
    void repeat(Object3D& to, const Object3D& what, const std::vector<Matrix4>& where) {

        if (where.empty()) return;
        for (auto* child : what.children) {
            const auto* mesh = child->as<Mesh>();
            if (!mesh) continue;
            auto many = InstancedMesh::create(mesh->geometry(), mesh->material(), where.size());
            many->name = mesh->name;
            for (std::size_t i = 0; i < where.size(); ++i) many->setMatrixAt(i, where[i]);
            many->instanceMatrix()->needsUpdate();
            many->computeBoundingSphere();
            many->castShadow = mesh->castShadow;
            many->receiveShadow = mesh->receiveShadow;
            to.add(many);
        }
    }

    // Boxes given in a frame that is only turned about y.
    void repeat(std::vector<ColliderBox>& to, const std::vector<ColliderBox>& what, const std::vector<Matrix4>& where) {

        for (const auto& m : where) {
            Quaternion turn;
            turn.setFromRotationMatrix(m);
            for (auto box : what) {
                box.center.applyMatrix4(m);
                box.rotation.premultiply(turn);
                to.push_back(box);
            }
        }
    }

    // Letters `high` metres tall in a builder's frame, in the plane z = `lift` and facing +z, their middle at (x, y).
    void letters(SolidBuilder& b, const std::string& text, float x, float y, float high, float lift = 0.f) {

        static const Font font = FontLoader().defaultFont();
        const auto geometry = ShapeGeometry::create(font.generateShapes(text, 1.f), 6);
        const auto& position = *geometry->getAttribute<float>("position");
        geometry->computeBoundingBox();
        const auto &low = geometry->boundingBox->min(), &top = geometry->boundingBox->max();
        const float k = high / (top.y - low.y);
        std::vector<unsigned int> made;
        for (unsigned int i = 0; i < position.count(); ++i) {
            const float u = (position.getX(i) - 0.5f * (low.x + top.x)) * k, v = (position.getY(i) - 0.5f * (low.y + top.y)) * k;
            made.push_back(b.vertex({x + u, y + v, lift}, {0, 0, 1}, u, v));
        }
        const auto& index = *geometry->getIndex();
        for (unsigned int i = 0; i + 2 < index.count(); i += 3) {
            b.triangle(made[index.getX(i)], made[index.getX(i + 1)], made[index.getX(i + 2)]);
        }
    }

    // Steel plate with raised lozenges, one way and the other in turn, 60 mm to a repeat.
    std::shared_ptr<MeshStandardMaterial> tearPlate(const Color& colour, float roughness) {

        constexpr int n = 128;
        constexpr float tile = 0.06f;
        std::vector<float> height(n * n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const float x = (static_cast<float>(i) + 0.5f) / n * 2.f, y = (static_cast<float>(j) + 0.5f) / n * 2.f;
                float up = 0.f;
                for (int b = -1; b <= 2; ++b) {
                    for (int a = -1; a <= 2; ++a) {
                        const float dx = x - static_cast<float>(a) - 0.5f, dy = y - static_cast<float>(b) - 0.5f;
                        const float s = (a + b) % 2 ? 0.7071f : -0.7071f;
                        const float along = 0.7071f * dx + s * dy, across = -s * dx + 0.7071f * dy;
                        const float r = std::pow(std::abs(along) / 0.46f, 2.2f) + std::pow(std::abs(across) / 0.12f, 2.f);
                        up = std::max(up, 1.f - std::clamp((r - 0.55f) / 0.45f, 0.f, 1.f));
                    }
                }
                height[static_cast<std::size_t>(j * n + i)] = up;
            }
        }
        std::vector<unsigned char> px(n * n * 4, 255);
        const auto at = [&](int i, int j) { return height[static_cast<std::size_t>((j + n) % n * n + (i + n) % n)] * 0.0016f; };
        const float step = 2.f * tile / n;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                Vector3 v(-(at(i + 1, j) - at(i - 1, j)) / step, -(at(i, j + 1) - at(i, j - 1)) / step, 1.f);
                v.normalize();
                auto* p = &px[static_cast<std::size_t>(j * n + i) * 4];
                p[0] = noise::toByte(0.5f * v.x + 0.5f);
                p[1] = noise::toByte(0.5f * v.y + 0.5f);
                p[2] = noise::toByte(0.5f * v.z + 0.5f);
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, n, n);
        texgen::finishTexture(t, false, true, 8);
        t->colorSpace = ColorSpace::Linear;
        auto m = finish("tear plate", colour, roughness, 0.25f);
        m->normalMap = t;
        return m;
    }

    constexpr float kPlateTile = 1.f / 0.06f;

    // ------------------------------------------------------------------- rails

    constexpr float kRailHigh = 1.1f, kRailTube = 0.021f, kRailMiddle = 0.0145f;

    // A railing along points on a floor, stairs or a slope: posts, a rail for the hands and one half way up, and a
    // board at the foot of the level parts. The front of a path, where the board is, is to the left of its way.
    void railing(SolidBuilder& b, std::vector<ColliderBox>& solid, const std::vector<Vector3>& path, bool boards) {

        const auto raised = [&](float by) {
            auto out = path;
            for (auto& p : out) p.y += by;
            return out;
        };
        const auto top = raised(kRailHigh - kRailTube);
        b.tube(rounded(top, 0.09f), {kRailTube}, 16);
        b.tube(rounded(raised(0.52f * kRailHigh), 0.05f), {kRailMiddle}, 12);
        const auto post = [&](const Vector3& at) {
            b.tube({at, at + Vector3(0, kRailHigh - kRailTube, 0)}, {kRailTube}, 14);
            b.box({at.x, at.y + 0.005f, at.z}, {0.09f, 0.01f, 0.09f}, 0.002f);
            solid.push_back({at + Vector3(0, 0.5f * kRailHigh, 0), {2 * kRailTube, kRailHigh, 2 * kRailTube}});
        };
        for (std::size_t i = 0; i + 1 < path.size(); ++i) {
            const Vector3 way = path[i + 1] - path[i];
            const float level = std::hypot(way.x, way.z), length = way.length();
            const int pieces = std::max(1, static_cast<int>(std::ceil(level / 1.25f - 1e-3f)));
            // One stands a little off a corner, where the rail has begun to bend.
            for (int k = 0; k <= pieces; ++k) {
                if (k == pieces && i + 2 < path.size()) continue;
                const float off = k == 0 && i > 0 ? 0.1f / level : k == 0 ? kRailTube / level : k == pieces ? 1.f - kRailTube / level : 0.f;
                post(path[i] + way * (k == 0 || k == pieces ? off : static_cast<float>(k) / static_cast<float>(pieces)));
            }
            Vector3 x = way / length, side = Vector3(-way.z, 0, way.x) / level, up;
            up.crossVectors(side, x);
            if (up.y < 0.f) {
                side.multiplyScalar(-1.f);
                up.multiplyScalar(-1.f);
            }
            Matrix4 turn;
            turn.makeBasis(x, up, side);
            Quaternion q;
            q.setFromRotationMatrix(turn);
            for (const auto& [y, r] : {std::pair{kRailHigh - kRailTube, kRailTube}, std::pair{0.52f * kRailHigh, kRailMiddle}}) {
                solid.push_back({path[i] + way * 0.5f + Vector3(0, y, 0), {length, 2 * r, 2 * r}, q});
            }
            if (!boards || std::abs(way.y) > 1e-3f) continue;
            const Matrix4 was = b.frame;
            Matrix4 m = turn;
            m.setPosition(path[i] + way * 0.5f);
            b.frame.multiply(m);
            b.box({0, 0.06f, 0}, {length, 0.1f, 0.005f}, 0.001f);
            b.frame = was;
            solid.push_back({path[i] + way * 0.5f + Vector3(0, 0.06f, 0), {length, 0.1f, 0.01f}, q});
        }
    }

    // ------------------------------------------------------------------- docks

    constexpr float kShelterWide = 3.5f, kShelterDeep = 0.6f, kShelterPast = 0.3f;// over the gate

    struct DockParts {
        SolidBuilder deck, steel, zinc, rubber, fabric, yellow, red, green, plate, print;
    };

    // In the frame of outward(): z away from the hall.
    void buildDock(DockParts& p, std::vector<ColliderBox>& solid, const WarehousePlan& plan, const Warehouse::Dock& dock) {

        const float ground = -plan.params.dockHeight, half = 0.5f * kLevellerWidth;
        constexpr float skin = 0.008f, front = -0.03f, back = 0.02f - kLevellerLength;

        // The leveller: its deck flush with the floor, beams under it, plates down its sides that keep feet out, and
        // the lip that hangs down before it.
        p.deck.uvScale.set(kPlateTile, kPlateTile);
        p.deck.box({0, -0.5f * skin, 0.5f * (front + back)}, {kLevellerWidth, skin, front - back}, 0.001f, 2);
        p.deck.box({0, -0.225f, front + 0.02f}, {kLevellerWidth - 0.1f, 0.4f, 0.016f}, 0.004f);
        for (const float x : {-1.f, 1.f}) p.deck.box({x * (half - 0.35f), -0.44f, front + 0.032f}, {0.1f, 0.05f, 0.03f}, 0.006f);
        for (float x = -0.9f; x < 1.f; x += 0.36f) p.steel.box({x, -0.09f, 0.5f * (front + back)}, {0.06f, 0.16f, front - back - 0.12f}, 0.004f, 2);
        p.steel.box({0, -0.075f, front - 0.012f}, {kLevellerWidth - 0.02f, 0.13f, 0.016f}, 0.002f);
        p.steel.tube({{-half + 0.06f, -0.024f, front + 0.012f}, {half - 0.06f, -0.024f, front + 0.012f}}, {0.014f}, 12);
        for (const float x : {-1.f, 1.f}) {
            constexpr int bands = 9;
            const float length = front - back - 0.06f;
            for (int k = 0; k < bands; ++k) {
                p.yellow.colour = k % 2 ? kBlack : kYellow;
                p.yellow.box({x * (half - 0.006f), -0.15f, back + 0.03f + (static_cast<float>(k) + 0.5f) * length / bands}, {0.004f, 0.27f, length / bands});
            }
        }
        // Angles along the pit's edge, flush with the floor.
        for (const float x : {-1.f, 1.f}) p.zinc.box({x * (half + kPitGap - 0.003f), -0.05f, 0.5f * back}, {0.006f, 0.1f, -back + 0.012f}, 0.001f, 2);
        p.zinc.box({0, -0.05f, back - kPitGap + 0.003f}, {kLevellerWidth, 0.1f, 0.006f}, 0.001f);
        solid.push_back({{0, -0.1f, 0.5f * (front + back)}, {kLevellerWidth, 0.2f, front - back}});

        // Buffers beside the lip, each on its plate.
        for (const float x : {-1.f, 1.f}) {
            const float at = x * 1.3f;
            p.zinc.box({at, -0.32f, 0.026f}, {0.28f, 0.56f, 0.012f}, 0.002f);
            for (int k = 0; k < 7; ++k) p.rubber.box({at + (static_cast<float>(k) - 3.f) * 0.034f, -0.32f, 0.092f}, {0.031f, 0.5f, 0.12f}, 0.006f, 1);
            for (const float y : {-0.1f, 0.1f}) p.zinc.tube({{at - 0.135f, -0.32f + y, 0.09f}, {at + 0.135f, -0.32f + y, 0.09f}}, {0.009f}, 10);
            for (const float y : {-0.57f, -0.07f}) {
                for (const float dx : {-0.1f, 0.1f}) hexBolt(p.zinc, {at + dx, y, 0.032f}, 0.014f);
            }
            solid.push_back({{at, -0.32f, 0.086f}, {0.24f, 0.5f, 0.132f}});
        }

        // The shelter: a frame that gives way, dark fabric over it and flaps towards the vehicle.
        const float side = 0.5f * kShelterWide, low = -0.06f, high = dock.height + kShelterPast, deep = kShelterDeep, flap = 0.62f, drop = 0.95f;
        constexpr float bar = 0.05f;
        for (const float x : {-1.f, 1.f}) {
            for (const float z : {0.5f * bar + 0.012f, deep - 0.5f * bar}) p.zinc.box({x * (side - 0.5f * bar), 0.5f * (low + high), z}, {bar, high - low, bar}, 0.004f, 1);
            for (const float y : {low + 0.2f, 0.5f * (low + high), high - 0.2f}) {
                p.zinc.bar(rectSection(0.03f, 0.03f, 0.004f), {x * (side - 0.5f * bar), y, bar}, {x * (side - 0.5f * bar), y + 0.12f, deep - bar}, {1, 0, 0});
            }
            p.fabric.box({x * (side + 0.003f), 0.5f * (low + high), 0.5f * deep + 0.01f}, {0.006f, high - low, deep - 0.02f}, 0.f, 1);
            // The flap leans in towards the gate a little.
            p.fabric.patch({x * side, low, deep + 0.004f}, {-x * flap, 0, -0.03f}, {0, high - low, 0}, {0, 0, 1});
            p.fabric.patch({x * side, low, deep - 0.002f}, {-x * flap, 0, -0.03f}, {0, high - low, 0}, {0, 0, -1});
            // Marks to steer by.
            p.yellow.colour = kYellow;
            p.yellow.patch({x * (side - flap + 0.1f), low + 0.05f, deep - 0.0175f}, {-x * 0.07f, 0, -0.0034f}, {0, high - low - drop - 0.1f, 0}, {0, 0, 1});
            solid.push_back({{x * (side - 0.5f * bar), 0.5f * (low + high), 0.5f * deep}, {bar, high - low, deep}});
        }
        for (const float z : {0.5f * bar + 0.012f, deep - 0.5f * bar}) p.zinc.box({0, high - 0.5f * bar, z}, {kShelterWide - 2 * bar, bar, bar}, 0.004f);
        p.fabric.box({0, high + 0.003f, 0.5f * deep + 0.01f}, {kShelterWide + 0.012f, 0.006f, deep - 0.02f});
        for (int k = 0; k < 3; ++k) {// the upper flap, slit twice
            const float wide = kShelterWide / 3.f, x = -side + wide * static_cast<float>(k);
            p.fabric.patch({x + 0.004f, high, deep + 0.012f}, {wide - 0.008f, 0, 0}, {0, -drop, -0.02f + 0.006f * static_cast<float>(k % 2)}, {0, 0, 1});
            p.fabric.patch({x + 0.004f, high, deep + 0.006f}, {wide - 0.008f, 0, 0}, {0, -drop, -0.02f + 0.006f * static_cast<float>(k % 2)}, {0, 0, -1});
        }
        solid.push_back({{0, high - 0.5f * bar, 0.5f * deep}, {kShelterWide, bar, deep}});

        // Tubes on the ground that lead the wheels in, 1.35 m from the middle and wider at their ends.
        p.yellow.colour = kYellow;
        if (plan.params.yard > 4.f) {
            for (const float x : {-1.f, 1.f}) {
                constexpr float r = 0.084f, up = 0.26f, in = 1.35f + r, out = 1.72f;
                const float top = ground + up, foot = ground + 0.01f;
                p.yellow.tube(rounded({{x * in, foot, 0.75f}, {x * in, top, 0.75f}, {x * in, top, 2.7f}, {x * out, top, 3.55f}, {x * out, foot, 3.55f}}, 0.2f, 8), {r}, 20);
                for (const auto& [px, pz] : {std::pair{in, 0.75f}, std::pair{out, 3.55f}}) {
                    p.yellow.box({x * px, ground + 0.008f, pz}, {0.3f, 0.016f, 0.3f}, 0.003f);
                    for (const float dx : {-0.115f, 0.115f}) {
                        for (const float dz : {-0.115f, 0.115f}) anchor(p.zinc, {x * px + dx, ground + 0.016f, pz + dz}, 0.018f);
                    }
                }
                solid.push_back({{x * in, ground + 0.5f * (up + r), 1.7f}, {2 * r, up + r, 2.f}});
                ColliderBox flared{{x * 0.5f * (in + out), ground + 0.5f * (up + r), 3.12f}, {2 * r, up + r, 0.95f}};
                flared.rotation.setFromAxisAngle({0, 1, 0}, x * std::atan2(out - in, 0.85f));
                solid.push_back(flared);
            }
        }

        // The light that tells the driver to wait or to go: its red one shines.
        const float lx = -side - 0.42f, ly = 1.35f;
        p.steel.box({lx, ly, 0.05f}, {0.2f, 0.42f, 0.1f}, 0.012f);
        for (const float s : {1.f, -1.f}) {
            auto& lens = s > 0.f ? p.red : p.green;
            const Matrix4 was = lens.frame, hood = p.steel.frame;
            Matrix4 m, turn;
            m.makeTranslation(lx, ly + 0.095f * s, 0.1f);
            m.multiply(turn.makeRotationX(0.5f * math::PI));
            lens.frame.multiply(m);
            lens.prism({0, 0, 0}, 0.062f, 0.012f, 24, true);
            lens.frame = was;
            p.steel.frame.multiply(m);
            constexpr int steps = 14;
            for (int k = 0; k < steps; ++k) {// the hood over it
                const float a = math::PI * (0.92f * static_cast<float>(k) + 0.5f) / steps + 0.14f, r = 0.074f;
                Matrix4 seg, spin;
                seg.makeTranslation(r * std::cos(a), 0.05f, -r * std::sin(a));
                const Matrix4 before = p.steel.frame;
                p.steel.frame.multiply(seg.multiply(spin.makeRotationY(a)));
                p.steel.box({0, 0, 0}, {0.003f, 0.1f, 0.0162f});
                p.steel.frame = before;
            }
            p.steel.frame = hood;
        }
    }

    // Its number outside, over the shelter, and inside beside the gate, with the box that works the leveller.
    void buildDockNumber(DockParts& p, const Warehouse::Dock& dock, const Matrix4& frame) {

        const std::string number = std::to_string(dock.number);
        for (auto* b : {&p.plate, &p.print, &p.steel, &p.red, &p.green}) b->frame = frame;
        const float over = dock.height + kShelterPast + 0.42f;
        p.plate.box({0, over, 0.012f}, {0.62f, 0.62f, 0.02f}, 0.004f);
        letters(p.print, number, 0, over, 0.4f, 0.0232f);

        Matrix4 in, turn;
        in.makeTranslation(0, 0, -FactoryHall::wallThickness - 0.15f);
        in.multiply(turn.makeRotationY(math::PI));
        for (auto* b : {&p.plate, &p.print, &p.steel, &p.red, &p.green}) b->frame.multiply(in);
        const float x = 0.5f * dock.width + 0.62f;
        p.plate.box({x, 2.55f, 0.012f}, {0.5f, 0.5f, 0.02f}, 0.004f);
        letters(p.print, number, x, 2.55f, 0.33f, 0.0232f);
        p.steel.box({x, 1.35f, 0.055f}, {0.24f, 0.34f, 0.11f}, 0.008f);
        for (auto* b : {&p.red, &p.green}) {
            Matrix4 m, lie;
            m.makeTranslation(x, b == &p.red ? 1.27f : 1.38f, 0.11f);
            b->frame.multiply(m.multiply(lie.makeRotationX(0.5f * math::PI)));
            b->prism({0, 0, 0}, b == &p.red ? 0.026f : 0.018f, 0.014f, 20, true);
        }
    }

    std::shared_ptr<MeshStandardMaterial> lens(const char* name, const Color& colour, float shine) {

        auto m = finish(name, colour, 0.25f);
        m->emissive = colour;
        m->emissiveIntensity = shine;
        return m;
    }

}// namespace

void build::addDocks(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid) {

    if (plan.docks.empty()) return;
    const auto steel = finish("dock steel", Color(0x3a4045), 0.5f, 0.2f), zinc = galvanised();
    const auto yellow = finish("signal paint", Color(1.f, 1.f, 1.f), 0.45f);
    const auto red = lens("red light", Color(0.9f, 0.03f, 0.02f), 6.f), green = lens("green light", Color(0.02f, 0.35f, 0.12f), 0.1f);

    DockParts one;
    std::vector<ColliderBox> boxes;
    buildDock(one, boxes, plan, plan.docks.front());
    const auto prototype = Group::create();
    addSolid(*prototype, "leveller decks", one.deck, tearPlate(Color(0x5b6166), 0.42f));
    addSolid(*prototype, "dock steel", one.steel, steel);
    addSolid(*prototype, "dock zinc", one.zinc, zinc);
    addSolid(*prototype, "buffers", one.rubber, finish("rubber", kRubber, 0.85f));
    addSolid(*prototype, "shelters", one.fabric, finish("shelter fabric", Color(0x1d1f22), 0.7f));
    addSolid(*prototype, "dock paint", one.yellow, yellow);
    addSolid(*prototype, "red lights", one.red, red);
    addSolid(*prototype, "green lights", one.green, green);
    std::vector<Matrix4> where;
    for (const auto& d : plan.docks) where.push_back(outward(plan, Wall::Back, d.x));
    repeat(to, *prototype, where);
    repeat(solid, boxes, where);

    DockParts numbers;
    for (std::size_t i = 0; i < plan.docks.size(); ++i) buildDockNumber(numbers, plan.docks[i], where[i]);
    addSolid(to, "dock number plates", numbers.plate, finish("sign", plan.params.uprightColor, 0.4f));
    addSolid(to, "dock numbers", numbers.print, finish("sign's print", Color(0xf2f3f0), 0.45f));
    addSolid(to, "dock controls", numbers.steel, steel);
    addSolid(to, "stop buttons", numbers.red, finish("stop button", Color(0xb81a12), 0.35f));
    addSolid(to, "dock buttons", numbers.green, finish("button", Color(0x1f7a45), 0.35f));
}

void build::addYard(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid) {

    if (plan.params.yard <= 0.f || plan.docks.empty()) return;
    const float near = -plan.halfZ() - FactoryHall::wallThickness, far = near - plan.params.yard, half = plan.halfX() + FactoryHall::wallThickness + 1.5f;
    FloorLayout yard;
    yard.area = {-half, half, far, near};
    yard.seed = plan.params.seed + 17;
    const int along = std::max(1, static_cast<int>(std::lround(2.f * half / 6.f))), out = std::max(1, static_cast<int>(std::lround(plan.params.yard / 6.f)));
    for (int i = 1; i < along; ++i) yard.cutsX.push_back(-half + 2.f * half * static_cast<float>(i) / static_cast<float>(along));
    for (int i = 1; i < out; ++i) yard.cutsZ.push_back(far + (near - far) * static_cast<float>(i) / static_cast<float>(out));
    // Lines for the driver's mirrors, where the wheels go.
    const float reach = std::min(16.f, plan.params.yard - 1.f);
    if (reach > 5.f) {
        for (const auto& d : plan.docks) {
            for (const float s : {-1.f, 1.f}) yard.paint.push_back({d.x + s * 1.5f - 0.06f, d.x + s * 1.5f + 0.06f, near - reach, near - 4.f});
        }
    }
    const auto floor = makeHallFloor(yard);
    const auto concrete = makeConcrete(kYellow, plan.params.seed + 17);
    // Out in the weather: darker, and rougher.
    concrete.slab->color = concrete.paint->color = Color(0.72f, 0.72f, 0.71f);
    concrete.slab->roughness = concrete.paint->roughness = 1.7f;// times the texture's 0.5 or so
    auto paved = Group::create();
    paved->name = "yard";
    paved->position.y = -plan.params.dockHeight;
    for (const auto& [geometry, material, name] : {std::tuple{floor.concrete, concrete.slab, "paving"}, std::tuple{floor.paint, concrete.paint, "reversing lines"}}) {
        if (!geometry) continue;
        auto mesh = Mesh::create(geometry, material);
        mesh->name = name;
        mesh->receiveShadow = true;
        paved->add(mesh);
    }
    to.add(paved);
    solid.push_back({{0, -plan.params.dockHeight - 0.15f, 0.5f * (near + far)}, {2.f * half, 0.3f, near - far}});
}

void build::addStairs(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid) {

    const float drop = plan.params.dockHeight;
    const int risers = std::max(1, static_cast<int>(std::ceil(drop / kRiser - 1e-3f)));
    const float rise = drop / static_cast<float>(risers), run = kTread * static_cast<float>(risers - 1);
    const auto zinc = galvanised(), plate = tearPlate(Color(0xaeb3b6), 0.45f), edge = finish("signal paint", Color(1.f, 1.f, 1.f), 0.45f);

    for (const float way : {-1.f, 1.f}) {// along the frame's x
        std::vector<Matrix4> where;
        for (const auto& s : plan.stairs) {
            const auto frame = outward(plan, s.door.side, s.door.at);
            const float along = s.door.side == Wall::Front || s.door.side == Wall::Back ? frame.elements[0] : frame.elements[2];
            if (along * s.way * way > 0.f) where.push_back(frame);
        }
        if (where.empty()) continue;

        SolidBuilder steel, deck, nose;
        std::vector<ColliderBox> boxes;
        steel.uvScale.set(4.f, 4.f);
        deck.uvScale.set(kPlateTile, kPlateTile);
        nose.colour = kYellow;
        const float half = 0.5f * kLandingWide, top = -0.02f, inner = 0.06f, outer = kLandingDeep, middle = 0.5f * (inner + outer), wide = outer - inner;
        // The landing: a plate on channels, on four legs.
        deck.box({0, top - 0.004f, middle}, {kLandingWide, 0.008f, wide}, 0.001f);
        for (const float z : {inner + 0.02f, outer - 0.02f}) steel.box({0, top - 0.088f, z}, {kLandingWide, 0.16f, 0.04f}, 0.004f);
        for (const float x : {-half + 0.02f, 0.f, half - 0.02f}) steel.box({x, top - 0.088f, middle}, {0.04f, 0.16f, wide - 0.08f}, 0.004f, 2);
        for (const float x : {-half + 0.05f, half - 0.05f}) {
            for (const float z : {inner + 0.05f, outer - 0.05f}) {
                steel.box({x, 0.5f * (top - 0.168f - drop), z}, {0.07f, drop + top - 0.168f, 0.07f}, 0.006f, 1);
                steel.box({x, -drop + 0.006f, z}, {0.16f, 0.012f, 0.16f}, 0.002f);
                boxes.push_back({{x, 0.5f * (top - 0.168f - drop), z}, {0.07f, drop + top - 0.168f, 0.07f}});
            }
        }
        boxes.push_back({{0, top - 0.088f, middle}, {kLandingWide, 0.176f, wide}});
        // Down from its end.
        const float from = way * half;
        for (int k = 1; k < risers; ++k) {
            const float y = top - rise * static_cast<float>(k), x = from + way * kTread * (static_cast<float>(k) - 0.5f);
            deck.box({x, y - 0.004f, middle}, {kTread + 0.02f, 0.008f, wide - 0.09f}, 0.001f);
            deck.box({x + way * 0.5f * kTread, y - 0.024f, middle}, {0.008f, 0.04f, wide - 0.09f}, 0.001f, 2);
            nose.box({x + way * (0.5f * kTread - 0.022f), y + 0.001f, middle}, {0.05f, 0.003f, wide - 0.09f}, 0.001f, 2);
            boxes.push_back({{x, y - 0.024f, middle}, {kTread + 0.02f, 0.048f, wide - 0.09f}});
        }
        nose.box({from - way * 0.027f, top + 0.001f, middle}, {0.05f, 0.003f, wide}, 0.001f, 2);
        const float foot = from + way * (run + 0.12f);
        for (const float z : {inner + 0.025f, outer - 0.025f}) {
            steel.bar(rectSection(0.2f, 0.012f, 0.002f), {from, top - 0.09f, z}, {foot, top - 0.09f - (foot - from) * way * rise / kTread, z}, {0, 1, 0});
        }
        // Along the edge of the landing and down both sides of the stairs, ending over the ground.
        const float low = top - rise * static_cast<float>(risers - 1);
        const Vector3 end(from + way * (run + 0.02f), low, outer - 0.03f);
        std::vector<Vector3> outside{{-way * (half - 0.03f), top, inner + 0.03f}, {-way * (half - 0.03f), top, outer - 0.03f}, {from, top, outer - 0.03f}, end};
        railing(steel, boxes, outside, true);
        railing(steel, boxes, {{from + way * 0.02f, top, inner + 0.03f}, {end.x, end.y, inner + 0.03f}}, false);

        const auto prototype = Group::create();
        addSolid(*prototype, "stairs", steel, zinc);
        addSolid(*prototype, "treads", deck, plate);
        addSolid(*prototype, "treads' edges", nose, edge);
        repeat(to, *prototype, where);
        repeat(solid, boxes, where);
    }
}

void build::addRamp(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid) {

    if (!plan.driveIn) return;
    const auto frame = outward(plan, plan.driveIn->side, plan.driveIn->at);
    const float drop = plan.params.dockHeight, half = 0.5f * plan.driveIn->width + kRampPast, slope = drop / kRampSlope;
    const float in = 0.022f, level = kRampTop, end = level + slope, kerb = 0.14f, high = 0.15f;

    SolidBuilder concrete, kerbs, steel;
    std::vector<ColliderBox> boxes;
    for (auto* b : {&concrete, &kerbs}) b->uvScale.set(0.5f, 0.5f);
    steel.uvScale.set(4.f, 4.f);
    // Down to the ground in pieces a metre long, for the concrete's shade.
    std::vector<float> zs{in, level};
    const int pieces = std::max(1, static_cast<int>(std::ceil(slope)));
    for (int i = 1; i <= pieces; ++i) zs.push_back(level + slope * static_cast<float>(i) / static_cast<float>(pieces));
    const auto y = [&](float z) { return z <= level ? -0.002f : -0.002f - (z - level) * kRampSlope; };
    const Vector3 flat(0, 1, 0), tilted = Vector3(0, 1, kRampSlope).normalize();
    for (std::size_t i = 0; i + 1 < zs.size(); ++i) {
        const float a = zs[i], b = zs[i + 1];
        const auto& n = i == 0 ? flat : tilted;
        concrete.quad(concrete.vertex({-half, y(a), a}, n, -half, a), concrete.vertex({half, y(a), a}, n, half, a),
                      concrete.vertex({half, y(b), b}, n, half, b), concrete.vertex({-half, y(b), b}, n, -half, b));
        for (const float x : {-1.f, 1.f}) {
            const Vector3 out(x, 0, 0);
            const float px = x * (half + kerb), low = -drop - 0.3f;
            const auto put = [&](float yy, float z) { return kerbs.vertex({px, yy, z}, out, z, yy); };
            kerbs.quad(put(low, a), put(low, b), put(y(b) + high, b), put(y(a) + high, a));
            const auto top = [&](float dx, float z) { return kerbs.vertex({x * (half + dx), y(z) + high, z}, n, z, dx); };
            kerbs.quad(top(0, a), top(0, b), top(kerb, b), top(kerb, a));
            const auto inside = [&](float yy, float z) { return kerbs.vertex({x * half, yy, z}, {-x, 0, 0}, z, yy); };
            kerbs.quad(inside(y(a), a), inside(y(b), b), inside(y(b) + high, b), inside(y(a) + high, a));
            if (i + 2 == zs.size()) {
                const auto face = [&](float dx, float yy) { return kerbs.vertex({x * (half + dx), yy, b}, {0, 0, 1}, dx, yy); };
                kerbs.quad(face(0, low), face(kerb, low), face(kerb, y(b) + high), face(0, y(b) + high));
            }
        }
    }
    const float lean = std::atan(kRampSlope), length = slope / std::cos(lean);
    boxes.push_back({{0, 0.5f * (-0.002f - drop - 0.3f), 0.5f * (in + level)}, {2 * (half + kerb), drop + 0.298f, level - in}});
    ColliderBox sloped{{}, {2 * (half + kerb), 0.3f, length}};
    sloped.rotation.setFromAxisAngle({1, 0, 0}, lean);
    sloped.center = Vector3(0, -0.5f * drop, 0.5f * (level + end)) - tilted * 0.15f;
    boxes.push_back(sloped);
    for (const float x : {-1.f, 1.f}) {
        boxes.push_back({{x * (half + 0.5f * kerb), 0.5f * high, 0.5f * (in + level)}, {kerb, high, level - in}});
        ColliderBox side{{x * (half + 0.5f * kerb), -0.5f * drop + 0.5f * high, 0.5f * (level + end)}, {kerb, high, length}};
        side.rotation = sloped.rotation;
        boxes.push_back(side);
        const float at = x * (half + 0.5f * kerb);
        std::vector<Vector3> path{{at, high - 0.002f, 0.12f}, {at, high - 0.002f, level}, {at, y(end - 0.3f) + high, end - 0.3f}};
        railing(steel, boxes, path, false);
    }

    const auto prototype = Group::create();
    const auto cast = makeConcrete(kYellow, plan.params.seed + 23).cast;
    cast->color = Color(0.78f, 0.78f, 0.77f);
    addSolid(*prototype, "ramp", concrete, cast);
    addSolid(*prototype, "ramp's kerbs", kerbs, cast);
    addSolid(*prototype, "ramp's railings", steel, galvanised());
    repeat(to, *prototype, {frame});
    repeat(solid, boxes, {frame});
}

void build::addBarriers(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid) {

    // Those of the same length are the same thing.
    struct Kind {
        GuardRail::Params params;
        std::vector<Matrix4> where;
    };
    std::map<std::pair<int, int>, Kind> kinds;
    for (const auto& p : plan.barriers) {
        const Vector2 way = p.path.back() - p.path.front();
        const float length = way.length();
        if (p.path.size() != 2 || !p.openings.empty()) {
            to.add(GuardRail::create(p));
            const auto boxes = GuardRail::colliders(p);
            solid.insert(solid.end(), boxes.begin(), boxes.end());
            continue;
        }
        auto& kind = kinds[{static_cast<int>(std::lround(length * 1000.f)), static_cast<int>(std::lround(p.height * 1000.f))}];
        kind.params = p;
        kind.params.path = {{0.f, 0.f}, {length, 0.f}};
        Matrix4 m;
        // The front is to the right of the way: with x along it, +z.
        m.makeBasis({way.x / length, 0, way.y / length}, {0, 1, 0}, {-way.y / length, 0, way.x / length});
        m.setPosition(p.path.front().x, 0, p.path.front().y);
        kind.where.push_back(m);
    }
    for (const auto& [size, kind] : kinds) {
        repeat(to, *GuardRail::create(kind.params), kind.where);
        repeat(solid, GuardRail::colliders(kind.params), kind.where);
    }
}

void build::addAisleSigns(Object3D& to, const WarehousePlan& plan) {

    // On the racks' ends at both ends of every row, each with its aisle's number and an arrow to it.
    SolidBuilder plate, print;
    constexpr float wide = 0.86f, high = 0.62f;
    const float up = std::min(3.1f, static_cast<float>(plan.racks.levels) * plan.racks.levelHeight + plan.racks.headroom - 0.5f * high - 0.05f);
    for (std::size_t r = 0; r < plan.rows.size(); ++r) {
        const auto& run = plan.racks.runs[r];
        const auto& row = plan.rows[r];
        const float half = 0.5f * (static_cast<float>(run.bays) * (plan.racks.bayWidth + 0.1f) + 0.1f);
        for (const float end : {-1.f, 1.f}) {
            Matrix4 m;
            m.makeBasis({end, 0, 0}, {0, 1, 0}, {0, 0, end}).setPosition(run.x, up, run.z + end * (half + 0.004f));
            plate.frame = print.frame = m;
            plate.box({0, 0, 0.011f}, {wide, high, 0.018f}, 0.004f);
            // As seen by one who comes to it, the aisle is to the right of racks on its -x side at the front end.
            const float to = -row.side * end, z = 0.0212f;
            const std::string number = (row.aisle < 9 ? "0" : "") + std::to_string(row.aisle + 1);
            letters(print, number, -to * 0.11f, 0.f, 0.36f, z);
            const float tip = to * 0.37f, tail = to * 0.245f;
            print.triangle(print.vertex({tip, 0, z}, {0, 0, 1}, 0, 0), print.vertex({tail, 0.11f, z}, {0, 0, 1}, 0, 0), print.vertex({tail, -0.11f, z}, {0, 0, 1}, 0, 0));
        }
    }
    addSolid(to, "aisle signs", plate, finish("sign", plan.params.uprightColor, 0.4f));
    addSolid(to, "aisle numbers", print, finish("sign's print", Color(0xf2f3f0), 0.45f));
}
