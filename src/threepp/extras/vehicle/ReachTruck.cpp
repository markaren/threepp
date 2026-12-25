#include "threepp/extras/vehicle/ReachTruck.hpp"

#include "ReachTruckParts.hpp"

#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>

using namespace threepp;
using namespace threepp::vehicle;
using build::Part;
using build::Slot;
using truck::Mast;

namespace {

    using Pieces = std::map<Slot, std::shared_ptr<BufferGeometry>>;

    constexpr int kChains = 7;// lengths of a chain to choose from, so that its plates stay as long as they are

    // What trucks with the same mast share.
    struct Shapes {

        Pieces body, loadWheel[2], driveWheel, driveUnit, caster, steeringWheel;
        Pieces outer, middle, inner, rod, carriage, shifter, forks;
        std::array<Pieces, kChains> chain;
        std::array<float, kChains> chainLength{};

        Shapes(const Mast& mast, bool driverless) {

            body = truck::body({driverless}).build();
            loadWheel[0] = truck::loadWheel().build();
            loadWheel[1] = truck::loadWheel().mirrored().build();
            driveWheel = truck::driveWheel().build();
            driveUnit = truck::driveUnit().build();
            caster = truck::caster().build();
            steeringWheel = truck::steeringWheel().build();
            outer = truck::outerStage(mast).build();
            middle = truck::middleStage(mast).build();
            inner = truck::innerStage(mast).build();
            rod = truck::freeLiftRod(mast).build();
            carriage = truck::carriage().build();
            shifter = truck::shifter().build();
            forks = truck::forks().build({0.f, truck::kTiltY, truck::kTiltZ});

            float shortest = 1e9f, longest = 0.f;
            for (const float up : {0.f, mast.free, mast.lift}) {
                for (const auto& run : truck::chains(mast, up)) {
                    shortest = std::min(shortest, run.length);
                    longest = std::max(longest, run.length);
                }
            }
            shortest = std::max(shortest, 0.05f);
            for (int i = 0; i < kChains; ++i) {
                chainLength[i] = shortest * std::pow(longest / shortest, (static_cast<float>(i) + 0.5f) / kChains);
                chain[i] = truck::chain(chainLength[i]).build();
            }
        }
    };

    std::shared_ptr<const Shapes> shapesOf(const ReachTruck::Params& p) {

        static std::mutex shared;
        static std::map<std::pair<float, bool>, std::weak_ptr<const Shapes>> made;
        const std::lock_guard lock(shared);
        const Mast mast(p.lift);
        auto& slot = made[{mast.lift, p.driverless}];
        auto s = slot.lock();
        if (!s) slot = s = std::make_shared<const Shapes>(mast, p.driverless);
        return s;
    }

    float wrapped(float v) { return v - std::floor(v); }

    // Fine lumps: moulded plastic, powder coat, rubber.
    std::shared_ptr<DataTexture> grain(float metres) {

        constexpr int size = 256;
        math::Rng rng(17);
        const auto a = texgen::noiseLattice(rng, 64), b = texgen::noiseLattice(rng, 27);
        const auto height = [&](float u, float v) { return texgen::sampleLattice(a, 64, wrapped(u), wrapped(v)) + 0.7f * texgen::sampleLattice(b, 27, wrapped(u), wrapped(v)); };
        std::vector<unsigned char> px(static_cast<std::size_t>(size) * size * 4);
        constexpr float e = 1.f / size;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) * e, v = (static_cast<float>(y) + 0.5f) * e;
                const Vector3 n = build::unit(Vector3(height(u - e, v) - height(u + e, v), height(u, v - e) - height(u, v + e), 1.f));
                auto* p = &px[(static_cast<std::size_t>(y) * size + x) * 4];
                p[0] = noise::toByte(0.5f + 0.5f * n.x);
                p[1] = noise::toByte(0.5f + 0.5f * n.y);
                p[2] = noise::toByte(0.5f + 0.5f * n.z);
                p[3] = 255;
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, size, size);
        texgen::finishTexture(t, false, true, 8);
        t->repeat.set(1.f / metres, 1.f / metres);
        return t;
    }

    // A picture to write on.
    struct Sheet {
        int width, height;
        std::vector<unsigned char> px;

        Sheet(int width, int height, const Color& ground): width(width), height(height), px(static_cast<std::size_t>(width) * height * 4, 255) { fill(0, 0, width, height, ground); }

        void put(int x, int y, const Color& c, float cover) {// y from the top
            if (x < 0 || y < 0 || x >= width || y >= height) return;
            auto* p = &px[(static_cast<std::size_t>(height - 1 - y) * width + x) * 4];
            const float rgb[3]{c.r, c.g, c.b};
            for (int i = 0; i < 3; ++i) p[i] = static_cast<unsigned char>(std::lround(math::lerp(static_cast<float>(p[i]), 255.f * std::clamp(rgb[i], 0.f, 1.f), cover)));
        }
        void fill(int x0, int y0, int w, int h, const Color& c) {
            for (int y = y0; y < y0 + h; ++y) {
                for (int x = x0; x < x0 + w; ++x) put(x, y, c, 1.f);
            }
        }
        // Letters `size` tall, their middle at x and their top at y; and how wide they are.
        int write(const Font& font, const std::string& text, float size, int x, int y, const Color& c, bool middle = true) {
            const auto image = font.rasterize(text, size, Color(0, 0, 0), 4, TextBox::Line);
            const auto& from = image.data<unsigned char>();
            const int w = static_cast<int>(image.width()), h = static_cast<int>(image.height()), x0 = middle ? x - w / 2 : x;
            for (int j = 0; j < h; ++j) {
                for (int k = 0; k < w; ++k) put(x0 + k, y + j, c, static_cast<float>(from[(static_cast<std::size_t>(h - 1 - j) * w + k) * 4 + 3]) / 255.f);
            }
            return w;
        }
        [[nodiscard]] std::shared_ptr<DataTexture> texture() const {
            auto t = DataTexture::create(ImageData{px}, static_cast<unsigned int>(width), static_cast<unsigned int>(height));
            texgen::finishTexture(t, false, false, 8);
            return t;
        }
    };

}// namespace

struct ReachTruck::Impl {

    Mast mast;
    std::shared_ptr<const Shapes> shapes;
    std::map<Slot, std::shared_ptr<MeshStandardMaterial>> materials;
    std::shared_ptr<Group> outer, middle, inner, rod, carriage, shifter, forks;
    std::array<std::shared_ptr<Group>, 2> loadWheels;
    std::shared_ptr<Group> driveUnit, driveWheel, caster, steeringWheel;
    std::array<std::shared_ptr<Mesh>, truck::kRuns> chains;
    std::array<int, truck::kRuns> chainShown{};
    std::array<std::shared_ptr<SpotLight>, 2> beams;
    // The driver's screen: what is always on it, and what it shows now, in steps of 5 cm and of 50 kg.
    Font font = FontLoader().defaultFont();
    std::optional<Sheet> dial;
    std::shared_ptr<DataTexture> screen;
    int liftShown = -1, loadShown = 0;

    static std::shared_ptr<MeshStandardMaterial> finish(const char* name, const Color& colour, float roughness, float metalness = 0.f) {
        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->color = colour;
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    void makeMaterials(const Params& p) {

        const auto coarse = grain(0.11f);
        const auto rough = [&](const std::shared_ptr<MeshStandardMaterial>& m, float s) {
            m->normalMap = coarse;
            m->normalScale.set(s, s);
            return m;
        };
        const auto lamp = [](const char* name, const Color& colour, const Color& light, float strength) {
            auto l = finish(name, colour, 0.2f);
            l->emissive = light;
            l->emissiveIntensity = strength;
            return l;
        };
        auto paint = MeshPhysicalMaterial::create();
        paint->name = "truck_paint";
        paint->color = p.paint;
        paint->roughness = 0.45f;
        paint->clearcoat = 0.7f;
        paint->clearcoatRoughness = 0.12f;

        auto& m = materials;
        m[Slot::Paint] = paint;
        m[Slot::Frame] = rough(finish("truck_frame", p.frame, 0.46f, 0.1f), 0.12f);
        m[Slot::Mast] = rough(finish("truck_mast", Color(0x43484e), 0.42f, 0.15f), 0.08f);
        m[Slot::Fork] = rough(finish("truck_fork", Color(0x6a6d70), 0.46f, 0.7f), 0.30f);
        m[Slot::Plastic] = rough(finish("truck_plastic", Color(0x303337), 0.60f), 0.30f);
        m[Slot::Rubber] = rough(finish("truck_rubber", Color(0x1d1d1c), 0.88f), 0.45f);
        m[Slot::Tyre] = finish("truck_tyre", Color(0x7d3a14), 0.42f);
        m[Slot::Steel] = finish("truck_steel", Color(0x9fa1a3), 0.34f, 0.95f);
        m[Slot::Chrome] = finish("truck_chrome", Color(0xdfe2e4), 0.12f, 1.f);
        m[Slot::Cast] = rough(finish("truck_cast", Color(0x54575b), 0.52f, 0.7f), 0.5f);
        m[Slot::Seat] = rough(finish("truck_seat", Color(0x3a3d42), 0.66f), 0.35f);
        m[Slot::Insert] = rough(finish("truck_seat_insert", Color(0x646a72), 0.88f), 0.6f);
        m[Slot::Belt] = finish("truck_belt", Color(0x222326), 0.7f);
        m[Slot::Hook] = finish("truck_red", Color(0xb01510), 0.36f);
        m[Slot::Grille] = finish("truck_dark", Color(0x090a0b), 0.75f);
        m[Slot::Lens] = finish("truck_window", Color(0x0b0c10), 0.08f);
        m[Slot::Signal] = finish("truck_signal", Color(0xf2b300), 0.38f);
        m[Slot::Led] = lamp("truck_headlamp", Color(0xe9eef2), Color(0xeaf2ff), 0.4f);
        m[Slot::TailLed] = lamp("truck_taillamp", Color(0x7a0a08), Color(0xff1a0c), 0.8f);
        m[Slot::Beacon] = lamp("truck_beacon", Color(0x0a2c7a), Color(0x1c62ff), 5.f);
    }

    std::shared_ptr<Group> node(Object3D& to, const std::string& name, const Pieces& shape) {

        auto group = Group::create();
        group->name = name;
        for (const auto& [slot, geometry] : shape) {
            auto mesh = Mesh::create(geometry, materials.at(slot));
            mesh->name = name + "_" + materials.at(slot)->name.substr(6);
            mesh->castShadow = slot != Slot::Led && slot != Slot::TailLed && slot != Slot::Beacon;
            mesh->receiveShadow = true;
            group->add(mesh);
        }
        to.add(group);
        return group;
    }

    void addPlate(Object3D& to, const char* name, const truck::Sign& sign, float wide, const std::shared_ptr<MeshStandardMaterial>& material) {

        auto mesh = Mesh::create(PlaneGeometry::create(wide, sign.height), material);
        mesh->name = name;
        Matrix4 turn;
        turn.makeBasis(sign.across, sign.up, build::unit(build::crossed(sign.across, sign.up)));
        mesh->quaternion.setFromRotationMatrix(turn);
        mesh->position.copy(sign.middle);
        mesh->receiveShadow = true;
        to.add(mesh);
    }

    void addSigns(ReachTruck& to) {

        const Color dark(0x131416), light(0xf1f2ee);
        const auto written = [&](const char* name, Sheet& sheet) {
            auto m = finish(name, Color(0xffffff), 0.42f);
            m->map = sheet.texture();
            return m;
        };
        if (const auto& number = to.params_.number; !number.empty()) {
            constexpr int high = 160;
            Sheet measure(8, 8, dark);
            const int wide = measure.write(font, number, 128.f, 0, 0, dark) + 64;
            Sheet sheet(wide, high, dark);
            sheet.write(font, number, 128.f, wide / 2, 16, light);
            const auto m = written("truck_number", sheet);
            for (const auto& s : truck::numberSigns()) addPlate(to, "number", s, s.height * static_cast<float>(wide) / high, m);
        }
        {
            Sheet sheet(360, 72, dark);
            sheet.write(font, std::to_string(static_cast<int>(capacity)) + " kg", 56.f, 180, 8, light);
            const auto m = written("truck_capacity", sheet);
            for (const auto& s : truck::capacitySigns()) addPlate(to, "capacity", s, s.height * 5.f, m);
        }
        {
            const Color back(0x0a1420), mark(0x35d08a), pale(0x9fb4c6), white(0xf2f7fa);
            auto& sheet = dial.emplace(448, 288, back);
            sheet.fill(0, 0, 448, 46, Color(0x14304a));
            sheet.write(font, "TRUCK " + to.params_.number, 26.f, 14, 10, white, false);
            sheet.write(font, "LIFT", 24.f, 20, 66, pale, false);
            sheet.write(font, "LOAD", 24.f, 20, 184, pale, false);
            sheet.fill(330, 74, 86, 190, Color(0x1b2c3c));
            for (int i = 0; i < 8; ++i) sheet.fill(338, 240 - 22 * i, 70, 16, i < 7 ? mark : Color(0x24394c));
            auto m = finish("truck_screen", Color(0x050607), 0.14f);
            m->emissive = Color(0xffffff);
            m->emissiveMap = screen = sheet.texture();
            m->emissiveIntensity = 0.9f;
            const Vector3 across = build::unit(build::crossed({0.f, 1.f, 0.f}, truck::kScreenFace));
            addPlate(to, "screen", {truck::kScreen, across, build::unit(build::crossed(truck::kScreenFace, across)), 0.132f}, 0.205f, m);
        }
    }

    void showOnScreen(const Pose& pose) {

        const int lift = static_cast<int>(std::lround((pose.lift + forkLow) * 20.f));
        if (std::abs(pose.load - 50.f * static_cast<float>(loadShown)) < 40.f && lift == liftShown) return;
        if (std::abs(pose.load - 50.f * static_cast<float>(loadShown)) >= 40.f) loadShown = static_cast<int>(std::lround(pose.load / 50.f));
        liftShown = lift;
        const Color white(0xf2f7fa);
        Sheet sheet = *dial;
        char text[16];
        std::snprintf(text, sizeof text, "%.2f m", 0.05 * lift);
        sheet.write(font, text, 70.f, 20, 92, white, false);
        sheet.write(font, std::to_string(50 * loadShown) + " kg", 46.f, 20, 210, white, false);
        screen->setData(ImageData{std::move(sheet.px)});
        screen->needsUpdate();
    }

    explicit Impl(ReachTruck& to): mast(to.params_.lift), shapes(shapesOf(to.params_)) {

        makeMaterials(to.params_);
        const auto& s = *shapes;
        node(to, "body", s.body);
        for (int i = 0; i < 2; ++i) loadWheels[i] = node(to, i ? "load_wheel_right" : "load_wheel_left", s.loadWheel[i]);
        driveUnit = node(to, "drive_unit", s.driveUnit);
        driveWheel = node(*driveUnit, "drive_wheel", s.driveWheel);
        caster = node(to, "caster", s.caster);
        steeringWheel = node(to, "steering_wheel", s.steeringWheel);
        outer = node(to, "mast", s.outer);
        middle = node(*outer, "mast_middle", s.middle);
        inner = node(*outer, "mast_inner", s.inner);
        rod = node(*inner, "free_lift", s.rod);
        carriage = node(*inner, "carriage", s.carriage);
        shifter = node(*carriage, "side_shift", s.shifter);
        forks = node(*shifter, "forks", s.forks);
        for (int i = 0; i < truck::kRuns; ++i) {
            chains[i] = Mesh::create(s.chain[0].begin()->second, materials.at(Slot::Steel));
            chains[i]->name = "chain_" + std::to_string(i);
            chains[i]->castShadow = chains[i]->receiveShadow = true;
            outer->add(chains[i]);
        }
        addSigns(to);

        driveUnit->position.set(driveAside, 0.f, -wheelbase);
        driveWheel->position.set(0.f, driveWheelRadius, 0.f);
        caster->position.set(truck::kCasterAside, 0.f, -wheelbase);
        for (int i = 0; i < 2; ++i) loadWheels[i]->position.set((i ? -1.f : 1.f) * 0.5525f, loadWheelRadius, 0.f);
        steeringWheel->position.copy(truck::kSteeringHub);

        for (int i = 0; i < 2; ++i) {
            const Vector3 from(i ? -0.36f : 0.36f, 2.10f, -0.95f);
            auto light = SpotLight::create(Color(0xf2f6ff), 30.f, 30.f, 0.55f, 1.f, 1.2f);
            light->name = i ? "beam_right" : "beam_left";
            light->position.copy(from);
            auto aim = Object3D::create();
            aim->position.copy(from).add(Vector3(0.f, -2.f, 7.f));
            to.add(aim);
            light->setTarget(*aim);
            light->visible = false;
            to.add(light);
            beams[i] = light;
        }
    }

    void apply(const Pose& pose) {

        for (int i = 0; i < 2; ++i) loadWheels[i]->rotation.x = pose.loadRoll[i];
        driveUnit->rotation.y = pose.steer;
        driveWheel->rotation.x = pose.roll;
        // The little wheel goes the way that the floor under it does: round the point the drive wheel turns the truck about.
        const float spin = -std::sin(pose.steer) / wheelbase, ahead = std::cos(pose.steer) + spin * driveAside;
        const float way = std::atan2(-spin * wheelbase, ahead - spin * truck::kCasterAside);
        caster->rotation.y = way;
        Quaternion lie, turn;
        lie.setFromRotationMatrix(build::along({}, truck::kSteeringAxle, {0.f, 0.f, -1.f}));
        steeringWheel->quaternion.copy(lie.multiply(turn.setFromAxisAngle({0.f, 1.f, 0.f}, 3.f * pose.steer)));

        const auto stages = mast.at(pose.lift);
        outer->position.z = pose.reach;
        middle->position.y = stages.middle;
        inner->position.y = stages.inner;
        rod->position.y = 0.5f * stages.carriage;
        carriage->position.y = stages.carriage;
        shifter->position.x = pose.shift;
        forks->position.set(0.f, tiltAxleY, tiltAxleZ);
        forks->rotation.x = -pose.tilt;

        const auto runs = truck::chains(mast, pose.lift);
        for (int i = 0; i < truck::kRuns; ++i) {
            const float length = std::max(runs[i].length, 0.02f);
            int best = 0;
            for (int k = 1; k < kChains; ++k) {
                if (std::abs(std::log(length / shapes->chainLength[k])) < std::abs(std::log(length / shapes->chainLength[best]))) best = k;
            }
            if (best != chainShown[i]) {
                chains[i]->setGeometry(shapes->chain[best].begin()->second);
                chainShown[i] = best;
            }
            chains[i]->position.copy(runs[i].top);
            chains[i]->scale.y = length / shapes->chainLength[best];
        }
        showOnScreen(pose);
    }

    void light(Slot slot, float strength) {
        auto& m = materials.at(slot);
        if (m->emissiveIntensity != strength) m->emissiveIntensity = strength;
    }
};

ReachTruck::ReachTruck(const Params& params): params_(params) {

    name = "reach_truck";
    params_.lift = Mast(params.lift).lift;
    pimpl_ = std::make_unique<Impl>(*this);
    pimpl_->apply(pose_);
}

ReachTruck::~ReachTruck() = default;

std::shared_ptr<ReachTruck> ReachTruck::create() { return create(Params()); }

std::shared_ptr<ReachTruck> ReachTruck::create(const Params& params) { return std::shared_ptr<ReachTruck>(new ReachTruck(params)); }

void ReachTruck::pose(const Pose& pose) {

    pose_ = pose;
    pose_.reach = std::clamp(pose.reach, 0.f, reach);
    pose_.lift = std::clamp(pose.lift, 0.f, params_.lift);
    pose_.shift = std::clamp(pose.shift, -sideshift, sideshift);
    pose_.tilt = std::clamp(pose.tilt, -tiltForward, tiltBack);
    pimpl_->apply(pose_);
    pimpl_->light(Slot::TailLed, pose_.brake > 0.02f ? 4.f : 0.8f);
}

float ReachTruck::mastHeight(float lift) const {

    // the wheels of the chains on the middle stage, or the head of the inner one
    const auto s = pimpl_->mast.at(lift);
    return pimpl_->mast.top() + std::max(s.middle + 0.084f, s.inner - 0.008f);
}

ReachTruck::Stages ReachTruck::stages(float lift) const { return pimpl_->mast.at(lift); }

void ReachTruck::setHeadlights(bool on) {

    headlights_ = on;
    pimpl_->light(Slot::Led, on ? 14.f : 0.4f);
    for (auto& b : pimpl_->beams) b->visible = on;
}

ReachTruck::Colliders ReachTruck::colliders() const {

    Colliders out;
    const auto box = [](std::vector<industrial::ColliderBox>& to, float x0, float x1, float y0, float y1, float z0, float z1) {
        to.push_back({{0.5f * (x0 + x1), 0.5f * (y0 + y1), 0.5f * (z0 + z1)}, {x1 - x0, y1 - y0, z1 - z0}});
    };
    const auto both = [&](std::vector<industrial::ColliderBox>& to, float x0, float x1, float y0, float y1, float z0, float z1) {
        box(to, x0, x1, y0, y1, z0, z1);
        box(to, -x1, -x0, y0, y1, z0, z1);
    };
    constexpr float half = 0.5f * width, back = truck::kBodyFront;
    both(out.body, legInside, half, 0.075f, legHeight, back, front);
    // round at the back
    box(out.body, -half, half, 0.13f, 0.97f, -rear + 0.235f, back);
    box(out.body, -half + 0.235f, half - 0.235f, 0.13f, truck::kWall, -rear, -rear + 0.235f);
    box(out.body, -half + 0.069f, half - 0.069f, 0.13f, truck::kWall, -rear + 0.069f, -rear + 0.235f);
    box(out.body, -0.60f, -0.38f, 0.97f, 1.54f, -1.63f, -1.18f);// the seat's back
    if (params_.driverless) box(out.body, -0.054f, 0.054f, 0.347f, 0.474f, -rear - 0.048f, -rear);// the scanner
    box(out.body, -0.56f, 0.56f, truck::kRoof - 0.05f, truck::kRoof, -1.54f, back);
    both(out.body, 0.52f, 0.59f, 0.95f, truck::kRoof - 0.05f, back - 0.09f, back - 0.01f);
    both(out.body, 0.47f, 0.54f, truck::kWall, truck::kRoof - 0.05f, -1.68f, -1.47f);

    const auto& mast = pimpl_->mast;
    const float top = mast.top();
    both(out.mast, 0.35f, 0.435f, truck::kMastFoot, top, -0.88f, truck::kMastFront);
    box(out.mast, -0.35f, 0.35f, truck::kMastFoot, truck::kMastFoot + 0.16f, -0.84f, truck::kMastBack);
    both(out.middle, 0.315f, 0.371f, truck::kMastFoot, top + 0.10f, truck::kMastBack, truck::kMastFront);
    both(out.inner, 0.253f, 0.309f, truck::kMastFoot, top, truck::kMastBack, truck::kMastFront);
    box(out.carriage, -0.375f, 0.375f, 0.085f, 0.59f, -0.60f, -0.534f);

    const float heel = forkFace - 0.045f, tip = forkFace + forkLength, under = forkLow - forkThickness;
    box(out.forks, -0.35f, 0.35f, 0.10f, 0.535f, heel - 0.034f, heel);
    for (const float side : {-1.f, 1.f}) {
        const float x0 = 0.5f * (side * forkApart - forkWidth), x1 = x0 + forkWidth;
        box(out.forks, x0, x1, under, 0.56f, heel, forkFace);
        box(out.forks, x0, x1, under, forkLow, forkFace, tip - 0.32f);
        box(out.forks, x0 + 0.02f, x1 - 0.02f, under + 0.018f, forkLow - 0.001f, tip - 0.32f, tip);
    }
    return out;
}
