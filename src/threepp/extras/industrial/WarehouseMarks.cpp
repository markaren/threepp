// What the trucks' wheels have left on the floor of a Warehouse: streaks of rubber along the lanes, arcs where
// they turn into an aisle and where one of them turns to face a rack.

#include "WarehouseFittings.hpp"

#include "Steelwork.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <map>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    using Way = Warehouse::Way;

    // The picture's rows, each a whole stroke of a wheel: rolled lightly, driven, and turned on the spot.
    enum Row { Rolled = 0, Driven = 3, Turned = 6, Rows = 8 };

    std::shared_ptr<DataTexture> strokes() {

        constexpr int wide = 1024, high = 64;
        std::vector<unsigned char> px(static_cast<std::size_t>(wide) * high * Rows * 4);
        for (int row = 0; row < Rows; ++row) {
            const auto seed = 900u + 20u * static_cast<unsigned int>(row);
            const bool turned = row >= Turned, driven = row >= Driven && !turned;
            const float most = (turned ? 0.56f : driven ? 0.44f : 0.27f) * (0.85f + 0.3f * noise::hash1(row, 3)), edge = turned ? 0.1f : driven ? 0.16f : 0.28f;
            for (int j = 0; j < high; ++j) {
                const float t = (static_cast<float>(j) + 0.5f) / high;
                for (int i = 0; i < wide; ++i) {
                    const float s = (static_cast<float>(i) + 0.5f) / wide;
                    const auto cloud = [&](float along, float across, unsigned int k) { return noise::valueNoise(s * along, t * across, 1 << 12, seed + k); };
                    const float ends = noise::smooth(std::clamp(s / 0.22f, 0.f, 1.f)) * noise::smooth(std::clamp((1.f - s) / 0.3f, 0.f, 1.f));
                    const float off = std::min(t, 1.f - t) - 0.09f - 0.05f * cloud(30.f, 3.f, 1);
                    const float side = noise::smooth(std::clamp(off / edge, 0.f, 1.f));
                    // Fine lines along it, and patches where the wheel pressed less.
                    const float line = 0.6f * cloud(5.f, 15.f, 2) + 0.4f * cloud(16.f, 34.f, 3), patch = 0.6f * cloud(9.f, 2.f, 4) + 0.4f * cloud(34.f, 5.f, 5);
                    float a = most * ends * side * std::clamp(0.1f + 1.5f * (line - 0.2f), 0.f, 1.f) * std::clamp(0.25f + 1.4f * (patch - 0.22f), 0.f, 1.f);
                    if (turned) a *= 0.86f + 0.14f * std::sin(s * 210.f + 14.f * cloud(12.f, 3.f, 6));
                    a *= 0.72f + 0.5f * cloud(460.f, 40.f, 7);// the concrete's grain shows
                    auto* p = &px[(static_cast<std::size_t>(row * high + j) * wide + static_cast<std::size_t>(i)) * 4];
                    p[0] = 52, p[1] = 50, p[2] = 48;
                    p[3] = noise::toByte(a);
                }
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, wide, high * Rows);
        texgen::finishTexture(t, true, true, 8);
        return t;
    }

    // Where a wheel is, across the way of its truck, and how wide it is.
    struct Wheel {
        float off = 0.f, width = 0.f;
        bool drives = false;
    };
    // A reach truck: the wheels under its load, and the one behind that drives and steers it.
    constexpr Wheel kTruck[] = {{-0.54f, 0.12f, false}, {0.54f, 0.12f, false}, {0.1f, 0.17f, true}};

    class Brush {

    public:
        Brush(math::Rng rng): rng_(rng) {}

        math::Rng rng_;
        SolidBuilder marks;

        // One stroke along a line on the floor.
        void stroke(const std::vector<Vector2>& line, float width, int row) {

            std::vector<float> at{0.f};
            for (std::size_t i = 1; i < line.size(); ++i) at.push_back(at.back() + line[i].distanceTo(line[i - 1]));
            if (at.back() < 0.15f) return;
            const float v0 = static_cast<float>(row) / static_cast<float>(Rows), v1 = static_cast<float>(row + 1) / static_cast<float>(Rows);
            // Either way round, so that no two are alike.
            const bool back = rng_.nextFloat() < 0.5f, over = rng_.nextFloat() < 0.5f;
            unsigned int left = 0, right = 0;
            for (std::size_t i = 0; i < line.size(); ++i) {
                const Vector2 way = (line[std::min(i + 1, line.size() - 1)] - line[i > 0 ? i - 1 : 0]).normalize();
                const float u = back ? 1.f - at[i] / at.back() : at[i] / at.back();
                const auto put = [&](float side) {
                    return marks.vertex({line[i].x - way.y * side * 0.5f * width, 0.f, line[i].y + way.x * side * 0.5f * width}, {0, 1, 0}, u, (side < 0.f) == over ? v0 : v1);
                };
                const auto a = put(-1.f), b = put(1.f);
                if (i > 0) marks.quad(left, right, b, a);
                left = a, right = b;
            }
        }

        // The wheels of a truck that is driven along a way, of which `share` leaves marks.
        template<class Wheels>
        void drive(const std::vector<Vector2>& corners, float bend, const Wheels& wheels, float share, float longest = 6.f) {

            std::vector<Vector3> points;
            for (const auto& c : corners) points.emplace_back(c.x, 0.f, c.y);
            const auto bent = rounded(points, bend, 12);
            // Nobody drives straight.
            const float sway = rng_.nextFloat(0.03f, 0.11f), wave = rng_.nextFloat(0.35f, 0.8f), phase = rng_.nextFloat(0.f, math::TWO_PI);
            std::vector<Vector2> way, side;
            std::vector<float> at, turn;
            float gone = 0.f;
            for (std::size_t i = 0; i + 1 < bent.size(); ++i) {
                const Vector2 a(bent[i].x, bent[i].z), b(bent[i + 1].x, bent[i + 1].z);
                const float length = a.distanceTo(b);
                const Vector2 along = (b - a) / std::max(length, 1e-6f), across(-along.y, along.x);
                const int pieces = std::max(1, static_cast<int>(std::ceil(length / 0.45f)));
                for (int k = 0; k < pieces; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(pieces);
                    way.push_back(a + along * (length * t) + across * (sway * std::sin(wave * (gone + length * t) + phase)));
                    side.push_back(across);
                    at.push_back(gone + length * t);
                    turn.push_back(length < 0.42f ? 1.f : 0.f);
                }
                gone += length;
            }
            for (const Wheel& wheel : wheels) {
                std::size_t i = 0;
                float from = rng_.nextFloat(-1.5f, 1.5f);
                while (from < gone) {
                    const float to = from + rng_.nextFloat(0.35f, 1.f) * longest;
                    if (rng_.nextFloat() < share) {
                        std::vector<Vector2> line;
                        float turning = 0.f;
                        for (i = 0; i < way.size(); ++i) {
                            if (at[i] < from || at[i] > to) continue;
                            line.push_back(way[i] + side[i] * wheel.off);
                            turning += turn[i];
                        }
                        if (line.size() > 1) {
                            const bool turned = turning > 0.4f * static_cast<float>(line.size());
                            const int kind = wheel.drives ? (turned && rng_.nextFloat() < 0.6f ? Turned : Driven) : (turned && rng_.nextFloat() < 0.5f ? Driven : Rolled);
                            stroke(line, wheel.width, kind + static_cast<int>(rng_.nextFloat() * (kind == Turned ? 1.99f : 2.99f)));
                        }
                    }
                    from = to + rng_.nextFloat(-1.f, 1.2f);
                }
            }
        }

        // Round a point, from one direction to another.
        void arc(const Vector2& middle, float radius, float from, float to, float width, int row) {

            std::vector<Vector2> line;
            for (int k = 0; k <= 12; ++k) {
                const float a = from + (to - from) * static_cast<float>(k) / 12.f;
                line.emplace_back(middle.x + radius * std::cos(a), middle.y + radius * std::sin(a));
            }
            stroke(line, width, row);
        }
    };

    std::shared_ptr<MeshStandardMaterial> rubber() {

        auto m = finish("tyre marks", Color(1.f, 1.f, 1.f), 0.75f);
        m->map = strokes();
        // Laid over the floor's colour by both renderers.
        m->transparent = true;
        m->depthWrite = false;
        m->polygonOffset = true;
        m->polygonOffsetFactor = -2.f;
        m->polygonOffsetUnits = -2.f;
        return m;
    }

    void add(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material, float y) {

        if (b.empty()) return;
        auto mesh = Mesh::create(b.build(), material);
        mesh->name = name;
        mesh->position.y = y;
        mesh->receiveShadow = true;
        to.add(mesh);
    }

}// namespace

void build::addTyreMarks(Object3D& to, const WarehousePlan& plan) {

    Brush brush(math::Rng(plan.params.seed).fork(11));
    auto& rng = brush.rng_;
    const auto node = [&](int i) -> const Vector2& { return plan.nodes[static_cast<std::size_t>(i)]; };

    // How often each lane is used; one that ends at a dock most.
    std::map<int, std::vector<std::size_t>> meeting;
    for (std::size_t i = 0; i < plan.lanes.size(); ++i) {
        const auto& l = plan.lanes[i];
        if (l.way == Way::Foot) continue;
        meeting[l.from].push_back(i);
        meeting[l.to].push_back(i);
        const Vector2 a = node(l.from), b = node(l.to), way = (b - a).normalize(), across(-way.y, way.x);
        const float reach = std::max(0.f, 0.5f * l.width - 0.75f);// for the truck's middle
        const int passes = l.way == Way::Aisle ? 3 : l.way == Way::Cross ? 4 : 2;
        for (int k = 0; k < passes; ++k) {
            const Vector2 off = across * (rng.nextFloat(-1.f, 1.f) * std::min(reach, l.way == Way::Aisle ? 0.2f : 0.9f));
            brush.drive({a + off, b + off}, 0.f, kTruck, l.way == Way::Aisle ? 0.55f : 0.45f);
        }
    }
    // From one lane into another across it.
    for (const auto& [key, lanes] : meeting) {
        const int i = key;// which a lambda may capture in every compiler
        for (const auto one : lanes) {
            for (const auto other : lanes) {
                const auto &l = plan.lanes[one], &m = plan.lanes[other];
                if (l.way == Way::Cross || m.way != Way::Cross || rng.nextFloat() < 0.15f) continue;
                const auto end = [&](const Warehouse::Lane& lane) { return node(lane.from == i ? lane.to : lane.from); };
                const Vector2 here = node(i), in = (end(l) - here).normalize(), out = (end(m) - here).normalize();
                for (int k = rng.nextFloat() < 0.6f ? 2 : 1; k > 0; --k) {
                    const float aside = rng.nextFloatSpread(0.5f), over = rng.nextFloatSpread(1.1f);
                    const Vector2 corner = here + in * over + out * aside;
                    brush.drive({corner + in * 4.2f, corner, corner + out * 3.6f}, rng.nextFloat(1.7f, 2.4f), kTruck, 0.85f, 4.5f);
                }
            }
        }
    }
    // And in the aisles, to face a place in the racks: about the wheels under the load.
    const float bayLong = plan.racks.bayWidth + 0.1f;
    for (int aisle = 0; aisle < plan.aisles && plan.params.truck != Warehouse::Truck::Turret; ++aisle) {
        for (const auto& block : plan.blocks) {
            for (int n = std::max(1, static_cast<int>(0.9f * static_cast<float>(block.bays))); n > 0; --n) {
                const float side = rng.nextFloat() < 0.5f ? -1.f : 1.f, ahead = rng.nextFloat() < 0.5f ? -1.f : 1.f;
                const float off = side * rng.nextFloat(0.1f, 0.3f), along = 0.2f + (static_cast<float>(block.bays) - 0.4f) * rng.nextFloat();
                const Vector2 middle(plan.aisleX(aisle) + off, block.from + bayLong * along);
                // The wheel that drives goes from behind it in the aisle to over against the rack.
                const float behind = ahead * 0.5f * math::PI, facing = side > 0.f ? math::PI : 0.f;
                float swing = facing - behind;
                swing -= math::TWO_PI * std::round(swing / math::TWO_PI);
                const float radius = rng.nextFloat(1.2f, 1.42f), share = rng.nextFloat(0.8f, 1.f);
                brush.arc(middle, radius, behind - 0.1f * swing, behind + swing * share, 0.17f, Turned + (rng.nextFloat() < 0.5f ? 0 : 1));
                for (const float s : {-1.f, 1.f}) {
                    if (rng.nextFloat() < 0.6f) brush.arc(middle, 0.54f, behind + s * 0.5f * math::PI, behind + s * 0.5f * math::PI + swing, 0.12f, Driven + static_cast<int>(rng.nextFloat() * 2.99f));
                }
            }
        }
    }
    const auto material = rubber();
    add(to, "tyre marks", brush.marks, material, 0.f);

    // Out in the yard the lorries' twin tyres, that back up to the docks and leave.
    if (plan.params.yard < 8.f) return;
    Brush yard(math::Rng(plan.params.seed).fork(12));
    constexpr Wheel lorry[] = {{-1.08f, 0.26f, true}, {-0.76f, 0.26f, true}, {0.76f, 0.26f, true}, {1.08f, 0.26f, true}};
    const float wall = -plan.halfZ() - FactoryHall::wallThickness;
    for (const auto& d : plan.docks) {
        for (int k = 0; k < 3; ++k) {
            const float x = d.x + yard.rng_.nextFloatSpread(0.16f), far = yard.rng_.nextFloat(0.55f, 0.85f) * plan.params.yard;
            const float turn = yard.rng_.nextFloat(3.f, 9.f), aside = yard.rng_.nextFloat() < 0.5f ? -turn : turn;
            yard.drive({{x, wall - 2.6f}, {x, wall - 0.6f * far}, {x + aside, wall - far}}, 11.f, lorry, 0.7f, 9.f);
        }
    }
    add(to, "lorries' marks", yard.marks, material, -plan.params.dockHeight);
}
