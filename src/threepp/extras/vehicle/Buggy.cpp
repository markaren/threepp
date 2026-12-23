#include "threepp/extras/vehicle/Buggy.hpp"

#include "BuggyLayout.hpp"
#include "BuggyParts.hpp"
#include "BuggyShade.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

using namespace threepp;
using namespace threepp::vehicle;
using build::Part;
using build::Slot;

namespace {

    using Shape = std::map<Slot, std::shared_ptr<BufferGeometry>>;

    constexpr int kCoils = 5;// lengths of a spring to choose from, so that its wire stays round

    // How long a coil-over gets and how short.
    struct Stroke {
        float shortest = 1e9f, longest = 0.f;

        [[nodiscard]] float body() const { return shortest - 0.146f; }
        [[nodiscard]] float rod() const { return shortest - 0.062f; }
        [[nodiscard]] float coil(float length) const { return length - layout::springFoot - layout::springHead; }
        [[nodiscard]] float coilAt(int i) const {
            const float a = coil(shortest), b = coil(longest);
            return a * std::pow(b / a, (static_cast<float>(i) + 0.5f) / kCoils);
        }
    };

    Stroke strokeOf(bool rear) {

        Stroke out;
        for (int i = 0; i <= 24; ++i) {
            const float lift = -Buggy::droop + (Buggy::bump + Buggy::droop) * static_cast<float>(i) / 24.f;
            const float l = rear ? (layout::rear.shockTop - layout::rearAt(lift).shockFoot).length() : (layout::front.shockTop - layout::frontAt(lift, 0.f).shockFoot).length();
            out.shortest = std::min(out.shortest, l);
            out.longest = std::max(out.longest, l);
        }
        return out;
    }

    const Stroke& stroke(bool rear) {
        static const Stroke of[2]{strokeOf(false), strokeOf(true)};
        return of[rear];
    }

    float length(const std::array<Vector3, 2>& link) { return (link[1] - link[0]).length(); }

    // From the end of the steering's rack to the eye of the tie rod.
    float bellowsLength(const Vector3& inner) { return inner.x - 0.0165f - layout::rackEnd.x; }

    // What a wheel's corner is made of, for the left and the right side.
    struct CornerShapes {
        std::map<std::string, std::array<Shape, 2>> parts;
    };

    // The geometry of every buggy; they differ in their colours.
    struct Shapes {

        CornerShapes front, rear;
        Shape steeringWheel, throttle, brake, needle;

        Shapes() {

            using namespace parts;
            const auto keep = [](CornerShapes& to, const std::string& name, const Part& part, const Vector3& origin = {}) {
                to.parts[name] = {part.build(origin), part.mirrored().build({-origin.x, origin.y, origin.z})};
            };
            const auto wheel_ = wheel(), disc = brakeDisc();
            for (auto* c : {&front, &rear}) {
                const bool back = c == &rear;
                keep(*c, "wheel", wheel_);
                keep(*c, "disc", disc);
                const auto& s = stroke(back);
                keep(*c, "shockBody", shockBody(s.body()));
                keep(*c, "shockRod", shockRod(s.rod()));
                for (int i = 0; i < kCoils; ++i) keep(*c, "coil" + std::to_string(i), coil(s.coilAt(i)));
            }
            using layout::front;
            using layout::rear;
            keep(this->front, "knuckle", knuckle());
            keep(this->front, "lowerArm", lowerArm(), front.lowerHinge[0]);
            keep(this->front, "upperArm", upperArm(), front.upperHinge[0]);
            keep(this->front, "tieRod", rod(length(front.tieRod), 0.0110f));
            keep(this->front, "shaft", driveShaft(length(front.shaft)));
            keep(this->front, "bellows", bellows(bellowsLength(front.tieRod[0])));
            keep(this->rear, "arm", trailingArm(), rear.pivot);
            keep(this->rear, "carrier", carrier());
            keep(this->rear, "upperRod", rod(length(rear.upperRod), 0.0145f));
            keep(this->rear, "lowerRod", rod(length(rear.lowerRod), 0.0145f));
            keep(this->rear, "shaft", driveShaft(length(rear.shaft)));

            steeringWheel = parts::steeringWheel().build();
            needle = parts::needle().build();
            throttle = pedal(0.058f).build();
            brake = pedal(0.078f).build();
        }
    };

    std::mutex shared;

    std::shared_ptr<const Shapes> shapes() {

        static std::weak_ptr<const Shapes> made;
        const std::lock_guard lock(shared);
        auto s = made.lock();
        if (!s) made = s = std::make_shared<const Shapes>();
        return s;
    }

    std::shared_ptr<const Shape> bodyShape(const Buggy::Params& p) {

        static std::map<int, std::weak_ptr<const Shape>> made;
        const std::lock_guard lock(shared);
        auto& slot = made[(p.roof ? 1 : 0) + (p.spareWheel ? 2 : 0) + (p.flag ? 4 : 0)];
        auto s = slot.lock();
        if (!s) slot = s = std::make_shared<const Shape>(parts::body(p).build());
        return s;
    }

    // ------------------------------------------------------------------ surfaces

    // Two maps to a surface, laid on in metres: a normal map of a height, and roughness from the same.
    std::shared_ptr<DataTexture> normals(int size, const std::function<float(float, float)>& height, float strength) {

        std::vector<unsigned char> px(static_cast<std::size_t>(size) * size * 4);
        const float e = 1.f / static_cast<float>(size);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) * e, v = (static_cast<float>(y) + 0.5f) * e;
                const Vector3 n = build::unit(Vector3((height(u - e, v) - height(u + e, v)) * strength, (height(u, v - e) - height(u, v + e)) * strength, 1.f));
                auto* p = &px[(static_cast<std::size_t>(y) * size + x) * 4];
                p[0] = noise::toByte(0.5f + 0.5f * n.x);
                p[1] = noise::toByte(0.5f + 0.5f * n.y);
                p[2] = noise::toByte(0.5f + 0.5f * n.z);
                p[3] = 255;
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(size), static_cast<unsigned int>(size));
        texgen::finishTexture(t, false, true, 8);
        return t;
    }

    float wrapped(float v) { return v - std::floor(v); }

    // Fine lumps: moulded plastic, powder coat, rubber.
    std::shared_ptr<DataTexture> grain(float metres) {

        math::Rng rng(11);
        const auto a = texgen::noiseLattice(rng, 64), b = texgen::noiseLattice(rng, 27);
        auto t = normals(256, [&](float u, float v) { return texgen::sampleLattice(a, 64, wrapped(u), wrapped(v)) + 0.7f * texgen::sampleLattice(b, 27, wrapped(u), wrapped(v)); }, 1.1f);
        t->repeat.set(1.f / metres, 1.f / metres);
        return t;
    }

    // Cloth, two over two.
    std::shared_ptr<DataTexture> weave(float metres) {

        auto t = normals(256, [](float u, float v) {
            const float a = u * 32.f, b = v * 32.f;
            const bool over = ((static_cast<int>(std::floor(a)) + static_cast<int>(std::floor(b))) & 3) < 2;
            const float x = wrapped(a) - 0.5f, y = wrapped(b) - 0.5f;
            return over ? 0.8f - 2.2f * x * x : 0.8f - 2.2f * y * y - 0.2f; }, 2.2f);
        t->repeat.set(1.f / metres, 1.f / metres);
        return t;
    }

}// namespace

struct Buggy::Impl {

    using Materials = std::map<Slot, std::shared_ptr<MeshStandardMaterial>>;

    struct Node {
        std::shared_ptr<Group> group;

        // With its y from a to b.
        void between(const Vector3& a, const Vector3& b, const Vector3& front, float side) const {
            Quaternion q;
            q.setFromRotationMatrix(build::along({}, b - a, front));
            place(a, q, side);
        }
        void place(const Vector3& p, const Quaternion& q, float side) const {
            // the right side is the left one's mirror image, and so is how it moves
            group->position.set(side * p.x, p.y, p.z);
            group->quaternion.set(q.x, side * q.y, side * q.z, q.w);
        }
    };

    struct Corner {
        Node wheel, disc, shockBody, shockRod, shaft;
        std::array<Node, kCoils> coil;
        Node knuckle, lowerArm, upperArm, tieRod, bellows;// in front
        Node arm, carrier, upperRod, lowerRod;            // at the rear
        int shown = -1;
    };

    std::shared_ptr<const Shapes> shapes_ = shapes();
    std::shared_ptr<const Shape> body_;
    Materials materials;
    std::array<Corner, 4> corners;
    Node steeringWheel, throttle, brake;
    std::array<Node, 2> needles;
    std::array<std::shared_ptr<SpotLight>, 3> beams;
    std::array<Vector3, 4> hubs;
    float wheelAngle = 0.f;
    BuggyShade shade;
    Subscription removed;

    static std::shared_ptr<MeshStandardMaterial> finish(const char* name, const Color& colour, float roughness, float metalness = 0.f) {
        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->color = colour;
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    void makeMaterials(const Params& p) {

        const auto coarse = grain(0.12f), cloth = weave(0.10f);
        const auto rough = [](const std::shared_ptr<MeshStandardMaterial>& m, const std::shared_ptr<Texture>& t, float s) {
            m->normalMap = t;
            m->normalScale.set(s, s);
            return m;
        };
        const auto painted = [](const char* name, const Color& colour) {
            auto m = MeshPhysicalMaterial::create();
            m->name = name;
            m->color = colour;
            m->roughness = 0.42f;
            m->metalness = 0.f;
            m->clearcoat = 1.f;
            m->clearcoatRoughness = 0.06f;
            return m;
        };
        auto& m = materials;
        m[Slot::Paint] = painted("buggy_paint", p.paint);
        m[Slot::Trim] = painted("buggy_stripe", Color(0xdcd9d0));
        m[Slot::Frame] = rough(finish("buggy_frame", p.frame, 0.42f, 0.2f), coarse, 0.12f);
        m[Slot::Plastic] = rough(finish("buggy_plastic", Color(0x18191b), 0.62f), coarse, 0.35f);
        m[Slot::Rubber] = rough(finish("buggy_rubber", Color(0x161615), 0.88f), coarse, 0.5f);
        m[Slot::Rim] = finish("buggy_rim", Color(0x26282b), 0.34f, 0.85f);
        m[Slot::Ring] = finish("buggy_ring", Color(0x8d9095), 0.32f, 0.95f);
        m[Slot::Steel] = finish("buggy_steel", Color(0x9a9b9d), 0.36f, 0.95f);
        m[Slot::Chrome] = finish("buggy_chrome", Color(0xe4e6e8), 0.10f, 1.f);
        m[Slot::Accent] = finish("buggy_accent", p.accent, 0.30f, 0.9f);
        m[Slot::Spring] = finish("buggy_spring", p.springs, 0.36f);
        m[Slot::Cast] = rough(finish("buggy_cast", Color(0x6f7174), 0.55f, 0.75f), coarse, 0.6f);
        m[Slot::Aluminium] = finish("buggy_aluminium", Color(0xb9bcbf), 0.38f, 0.95f);
        m[Slot::Seat] = rough(finish("buggy_seat", Color(0x17181a), 0.58f), coarse, 0.45f);
        m[Slot::Insert] = rough(finish("buggy_seat_insert", Color(p.paint).multiplyScalar(0.34f), 0.86f), cloth, 0.7f);
        m[Slot::Belt] = rough(finish("buggy_belt", Color(0x8f1712), 0.72f), cloth, 0.5f);
        m[Slot::Hook] = finish("buggy_red", Color(0xa81410), 0.38f);
        m[Slot::Grille] = finish("buggy_dark", Color(0x08090a), 0.8f);
        m[Slot::Hot] = finish("buggy_exhaust", Color(0x8a7460), 0.42f, 0.9f);
        m[Slot::Lens] = finish("buggy_lens", Color(0xdfe6ea), 0.08f);
        const auto lamp = [](const char* name, const Color& colour, const Color& light, float strength) {
            auto l = finish(name, colour, 0.18f);
            l->emissive = light;
            l->emissiveIntensity = strength;
            return l;
        };
        m[Slot::Led] = lamp("buggy_headlamp", Color(0xe9eef2), Color(0xeaf2ff), 0.35f);
        m[Slot::TailLed] = lamp("buggy_taillamp", Color(0x7a0a08), Color(0xff1a0c), 0.5f);
        m[Slot::Reverse] = lamp("buggy_reverselamp", Color(0xc9ccce), Color(0xffffff), 0.f);
        m[Slot::Screen] = lamp("buggy_dial", Color(0xd8dde0), Color(0xdfe9f2), 0.5f);
        m[Slot::Needle] = lamp("buggy_needle", Color(0xc8200e), Color(0xff2a10), 0.8f);
    }

    Node node(Object3D& to, const std::string& name, const Shape& shape, bool shadow = true) {

        Node n{Group::create()};
        n.group->name = name;
        for (const auto& [slot, geometry] : shape) {
            auto mesh = Mesh::create(geometry, materials.at(slot));
            mesh->name = name + "_" + materials.at(slot)->name.substr(6);
            mesh->castShadow = shadow && slot != Slot::Led && slot != Slot::TailLed && slot != Slot::Reverse && slot != Slot::Screen && slot != Slot::Needle;
            mesh->receiveShadow = true;
            n.group->add(mesh);
        }
        to.add(n.group);
        return n;
    }

    static constexpr float dialSpeed = 45.f;// m/s, the last mark

    // The screen in the middle: contours of a country, with a way through it.
    void addMap(Object3D& to) {

        constexpr int w = 320, h = 196;
        math::Rng rng(23);
        const auto wide = texgen::noiseLattice(rng, 5), fine = texgen::noiseLattice(rng, 11);
        const auto ground = [&](float u, float v) { return 0.72f * texgen::sampleLattice(wide, 5, u, v) + 0.28f * texgen::sampleLattice(fine, 11, u, v); };
        std::vector<unsigned char> px(static_cast<std::size_t>(w) * h * 4);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / w * 0.98f, v = (static_cast<float>(y) + 0.5f) / w;
                const float g = ground(u, v), e = 0.6f / w;
                const float slope = std::hypot(ground(u + e, v) - ground(u - e, v), ground(u, v + e) - ground(u, v - e)) + 1e-5f;
                const auto line = [&](float every, float width) {
                    const float k = g / every;
                    return std::clamp(width - std::abs(k - std::round(k)) * every / slope, 0.f, 1.f);
                };
                Color c = Color(0x07110f).lerp(Color(0x1c3d33), g);
                c.lerp(Color(0x4f8f78), 0.55f * line(0.045f, 0.9f)).lerp(Color(0x8fd0b4), 0.7f * line(0.225f, 1.2f));
                // the way, and where the car is on it
                const float way = 0.30f + 0.085f * std::sin(7.f * u + 0.6f) + 0.030f * std::sin(17.f * u), d = std::abs(v - way) * w / std::hypot(1.f, 0.6f * std::cos(7.f * u + 0.6f) + 0.5f * std::cos(17.f * u));
                c.lerp(Color(0xffa028), std::clamp(2.6f - d, 0.f, 1.f));
                const float here = std::hypot(u - 0.46f, v - (0.30f + 0.085f * std::sin(3.82f) + 0.030f * std::sin(7.82f))) * w;
                c.lerp(Color(0xffffff), std::clamp(7.f - here, 0.f, 1.f)).lerp(Color(0x1470ff), std::clamp(5.f - here, 0.f, 1.f));
                auto* p = &px[(static_cast<std::size_t>(y) * w + x) * 4];
                p[0] = noise::toByte(c.r);
                p[1] = noise::toByte(c.g);
                p[2] = noise::toByte(c.b);
                p[3] = 255;
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, w, h);
        texgen::finishTexture(t, false, false, 4);
        auto m = finish("buggy_map", Color(0x050607), 0.16f);
        m->emissive = Color(0xffffff);
        m->emissiveMap = t;
        m->emissiveIntensity = 0.9f;
        auto mesh = Mesh::create(PlaneGeometry::create(0.180f, 0.110f), m);
        mesh->name = "map";
        // the plane's z to the driver, its x to the driver's right
        Matrix4 at = layout::mapScreen();
        Vector3 x, y, z;
        at.extractBasis(x, y, z);
        Matrix4 turn;
        turn.makeBasis(x * -1.f, z, y);
        mesh->quaternion.setFromRotationMatrix(turn);
        mesh->position.setFromMatrixPosition(at);
        mesh->position += y * 0.0026f;
        to.add(mesh);
    }

    explicit Impl(Buggy& car): body_(bodyShape(car.params_)) {

        makeMaterials(car.params_);
        node(car, "body", *body_);

        static constexpr const char* names[] = {"front_left", "front_right", "rear_left", "rear_right"};
        for (int i = 0; i < 4; ++i) {
            const bool back = i >= RearLeft;
            const int right = i % 2;
            const auto& parts = back ? shapes_->rear.parts : shapes_->front.parts;
            const auto put = [&](const std::string& part) { return node(car, std::string(names[i]) + "_" + part, parts.at(part)[right]); };
            auto& c = corners[i];
            c.wheel = put("wheel");
            c.disc = put("disc");
            c.shockBody = put("shockBody");
            c.shockRod = put("shockRod");
            c.shaft = put("shaft");
            for (int k = 0; k < kCoils; ++k) {
                c.coil[k] = put("coil" + std::to_string(k));
                c.coil[k].group->visible = false;
                c.coil[k].group->traverse([](Object3D& o) { o.resident = true; });
            }
            if (back) {
                c.arm = put("arm");
                c.carrier = put("carrier");
                c.upperRod = put("upperRod");
                c.lowerRod = put("lowerRod");
            } else {
                c.knuckle = put("knuckle");
                c.lowerArm = put("lowerArm");
                c.upperArm = put("upperArm");
                c.tieRod = put("tieRod");
                c.bellows = put("bellows");
            }
        }
        steeringWheel = node(car, "steering_wheel", shapes_->steeringWheel);
        throttle = node(car, "throttle", shapes_->throttle);
        brake = node(car, "brake", shapes_->brake);
        for (int i = 0; i < 2; ++i) needles[i] = node(car, i ? "speedometer" : "rev_counter", shapes_->needle, false);
        addMap(car);
        // Two that reach far, and a wide one from as high up as there are lamps: a low one only grazes the ground.
        const auto beam = [&](const char* name, const Vector3& from, const Vector3& way, float strength, float angle) {
            auto light = SpotLight::create(Color(0xf2f6ff), strength, 70.f, angle, 1.f, 1.2f);
            light->name = name;
            light->position.copy(from);
            auto aim = Object3D::create();
            aim->position.copy(from).addScaledVector(way, 14.f);
            car.add(aim);
            light->setTarget(*aim);
            light->visible = false;
            car.add(light);
            return light;
        };
        const Vector3 nose(0.42f, 0.84f, 1.72f);
        beams = {beam("beam_left", nose, {0.105f, 0.017f, 1.f}, 50.f, 0.30f),
                 beam("beam_right", {-nose.x, nose.y, nose.z}, {-0.105f, 0.017f, 1.f}, 50.f, 0.30f),
                 beam("beam_wide", car.params().roof ? Vector3(0.f, 1.906f, 0.40f) : Vector3(0.f, nose.y, nose.z), {0.f, -0.087f, 1.f}, 40.f, 0.75f)};
    }

    void apply(const Pose& pose) {

        const auto turn = [](const Vector3& axis, float angle) {
            Quaternion q;
            q.setFromAxisAngle(axis, angle);
            return q;
        };
        for (int i = 0; i < 4; ++i) {
            const bool back = i >= RearLeft;
            const float side = i % 2 ? -1.f : 1.f;
            const auto& w = pose.wheels[i];
            auto& c = corners[i];
            const float lift = std::clamp(w.lift, -droop, bump);
            Quaternion upright;
            Vector3 hub, foot;
            const Vector3 z(0.f, 0.f, 1.f), x(1.f, 0.f, 0.f);
            if (back) {
                const auto at = layout::rearAt(lift);
                upright = at.arm;
                hub = at.hub;
                foot = at.shockFoot;
                c.arm.place(layout::rear.pivot, at.arm, side);
                c.carrier.place(hub, at.arm, side);
                c.upperRod.between(at.upperRod[0], at.upperRod[1], z, side);
                c.lowerRod.between(at.lowerRod[0], at.lowerRod[1], z, side);
            } else {
                const auto at = layout::frontAt(lift, side * std::clamp(w.steer, -maxSteer, maxSteer));
                upright = at.upright;
                hub = at.hub;
                foot = at.shockFoot;
                c.lowerArm.place(layout::front.lowerHinge[0], turn(z, at.lower), side);
                c.upperArm.place(layout::front.upperHinge[0], turn(z, at.upper), side);
                c.knuckle.place(hub, upright, side);
                c.tieRod.between(at.tieRod[0], at.tieRod[1], z, side);
                c.bellows.place(layout::rackEnd, Quaternion(), side);
                c.bellows.group->scale.x = bellowsLength(at.tieRod[0]) / bellowsLength(layout::front.tieRod[0]);
            }
            hubs[i].set(side * hub.x, hub.y, hub.z);

            Quaternion rolled = upright;
            rolled.multiply(turn(x, w.spin));
            c.wheel.place(hub, rolled, side);
            c.disc.place(hub, rolled, side);

            // the shaft plunges in its joints
            const auto& s = back ? layout::rear.shaft : layout::front.shaft;
            Vector3 out = s[1] - (back ? layout::rear.hub : layout::front.hub);
            out = hub + out.applyQuaternion(upright);
            Quaternion lie;
            lie.setFromRotationMatrix(build::along({}, out - s[0], z));
            c.shaft.place(s[0], lie.multiply(turn({0.f, 1.f, 0.f}, -w.spin)), side);
            c.shaft.group->scale.y = (out - s[0]).length() / length(s);

            // the coil-over between its eyes, its reservoir towards the middle of the car
            const Vector3& top = back ? layout::rear.shockTop : layout::front.shockTop;
            const Vector3 down = foot - top;
            c.shockBody.between(top, foot, z, side);
            c.shockRod.between(foot, top, z, side);
            const auto& st = stroke(back);
            const float coil = st.coil(down.length());
            int best = 0;
            for (int k = 1; k < kCoils; ++k) {
                if (std::abs(std::log(coil / st.coilAt(k))) < std::abs(std::log(coil / st.coilAt(best)))) best = k;
            }
            if (best != c.shown) {
                if (c.shown >= 0) c.coil[c.shown].group->visible = false;
                c.coil[best].group->visible = true;
                c.shown = best;
            }
            c.coil[best].between(top + build::unit(down) * layout::springHead, foot, z, side);
            c.coil[best].group->scale.y = coil / st.coilAt(best);
        }

        const auto place = cockpit();
        wheelAngle = 0.5f * (pose.wheels[FrontLeft].steer + pose.wheels[FrontRight].steer) * layout::steeringRatio;
        Quaternion q;
        q.setFromRotationMatrix(build::along({}, place.column, {0.f, 1.f, 0.f}));
        steeringWheel.place(place.steeringWheel, q.multiply(turn({0.f, 1.f, 0.f}, wheelAngle)), 1.f);
        for (int i = 0; i < 2; ++i) {
            const float share = i ? std::abs(pose.speed) / dialSpeed : pose.revs;
            Matrix4 m = layout::instruments();
            Vector3 p(i ? -layout::dialApart : layout::dialApart, 0.f, 0.f);
            p.applyMatrix4(m);
            Quaternion lie;
            lie.setFromRotationMatrix(m);
            needles[i].place(p, lie.multiply(turn({0.f, 1.f, 0.f}, layout::dialFrom + layout::dialSweep * std::clamp(share, 0.f, 1.f))), 1.f);
        }
        const auto push = [&](const Node& pedal, const Vector3& face, float by) {
            // about the axle it hangs on
            const float angle = -pedalSwing * by;
            const Vector3 hinge = face + place.pedalAxle;
            pedal.place(hinge + (place.pedalAxle * -1.f).applyQuaternion(turn({1.f, 0.f, 0.f}, angle)), turn({1.f, 0.f, 0.f}, 0.5f * math::PI - place.pedalPitch + angle), 1.f);
        };
        push(throttle, place.throttle, std::clamp(pose.throttle, 0.f, 1.f));
        push(brake, place.brake, std::clamp(pose.brake, 0.f, 1.f));
    }

    static void light(const std::shared_ptr<MeshStandardMaterial>& m, float strength) {
        if (m->emissiveIntensity != strength) m->emissiveIntensity = strength;
    }
};

Buggy::Buggy(const Params& params): params_(params) {

    name = "buggy";
    pimpl_ = std::make_unique<Impl>(*this);
    pimpl_->apply(pose_);
    pimpl_->removed = subscribe("remove", [this](Event&) { pimpl_->shade.leave(); });
}

Buggy::~Buggy() = default;

std::shared_ptr<Buggy> Buggy::create() { return create(Params()); }

std::shared_ptr<Buggy> Buggy::create(const Params& params) { return std::shared_ptr<Buggy>(new Buggy(params)); }

void Buggy::pose(const Pose& pose) {

    pose_ = pose;
    pimpl_->apply(pose_);
    Impl::light(pimpl_->materials[Slot::TailLed], pose_.brake > 0.02f ? 3.5f : headlights_ ? 1.6f : 0.5f);
    Impl::light(pimpl_->materials[Slot::Reverse], pose_.reverse ? 4.f : 0.f);
}

Vector3 Buggy::hub(Corner corner) const { return pimpl_->hubs[corner]; }

float Buggy::steeringWheelAngle() const { return pimpl_->wheelAngle; }

void Buggy::setHeadlights(bool on) {

    headlights_ = on;
    Impl::light(pimpl_->materials[Slot::Led], on ? 14.f : 0.35f);
    for (auto& b : pimpl_->beams) b->visible = on;
    pose(pose_);
}

void Buggy::shade(const std::shared_ptr<Material>& ground) { pimpl_->shade.add(ground); }

void Buggy::updateMatrixWorld(bool force) {

    Group::updateMatrixWorld(force);
    std::array<Vector4, 4> feet;
    for (int i = 0; i < 4; ++i) feet[i].set(pimpl_->hubs[i].x, pimpl_->hubs[i].y - hubHeight, pimpl_->hubs[i].z, pose_.wheels[i].steer);
    if (visible) {
        pimpl_->shade.move(*matrixWorld, feet);
    } else {
        pimpl_->shade.leave();
    }
}

std::vector<industrial::ColliderBox> Buggy::colliders() {

    std::vector<industrial::ColliderBox> out;
    const auto box = [&](const Vector3& centre, const Vector3& size, const Quaternion& turn = Quaternion()) { out.push_back({centre, size, turn}); };
    // the floor with what stands on it; the nose and the tail between the wheels; the cage
    box({0.f, 0.600f, 0.100f}, {1.500f, 0.420f, 1.250f});
    box({0.f, 0.720f, 1.260f}, {0.840f, 0.560f, 1.040f});
    box({0.f, 0.760f, -1.140f}, {0.800f, 0.640f, 1.200f});
    box({0.f, 1.120f, 1.150f}, {1.560f, 0.080f, 0.900f});
    box({0.f, 1.120f, -1.170f}, {1.560f, 0.080f, 0.980f});
    box({0.f, 1.825f, -0.200f}, {1.240f, 0.080f, 1.100f});
    box({0.600f, 1.400f, -0.580f}, {0.080f, 0.800f, 0.120f});
    box({-0.600f, 1.400f, -0.580f}, {0.080f, 0.800f, 0.120f});
    Quaternion slope;// the spare wheel on it
    slope.setFromAxisAngle({1.f, 0.f, 0.f}, -std::atan2(-layout::spareAxis.z, layout::spareAxis.y));
    box(layout::spareHub - layout::spareAxis * 0.02f, {0.840f, 0.340f, 0.840f}, slope);
    return out;
}
