#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/Warehouse.hpp"
#include "threepp/extras/industrial/WarehousePlan.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;
using Way = Warehouse::Way;
using Truck = Warehouse::Truck;

namespace {

    // A rectangle on the floor: x and z, the direction of its length, and half its sizes.
    struct Rect {
        Vector2 at, along;
        float length = 0.f, width = 0.f;
    };

    Rect rectOf(const Vector2& a, const Vector2& b, float width) {

        const float length = a.distanceTo(b);
        return {(a + b) * 0.5f, length > 0.f ? (b - a) / length : Vector2(1.f, 0.f), 0.5f * length, 0.5f * width};
    }

    // How deep a box, seen from above, reaches into a rectangle; negative by how far it is off.
    float into(const Rect& r, const ColliderBox& box) {

        std::array<Vector2, 3> sides;// half the box's edges, on the floor
        for (int i = 0; i < 3; ++i) {
            Vector3 edge(i == 0 ? box.size.x : 0.f, i == 1 ? box.size.y : 0.f, i == 2 ? box.size.z : 0.f);
            edge.multiplyScalar(0.5f).applyQuaternion(box.rotation);
            sides[static_cast<std::size_t>(i)] = {edge.x, edge.z};
        }
        const Vector2 across(-r.along.y, r.along.x), off(box.center.x - r.at.x, box.center.z - r.at.y);
        float least = std::numeric_limits<float>::infinity();
        const auto test = [&](Vector2 axis) {
            const float n = axis.length();
            if (n < 1e-6f) return;
            axis = axis / n;
            float reach = std::abs(r.along.dot(axis)) * r.length + std::abs(across.dot(axis)) * r.width;
            for (const auto& s : sides) reach += std::abs(s.dot(axis));
            least = std::min(least, reach - std::abs(off.dot(axis)));
        };
        test(r.along);
        test(across);
        for (const auto& s : sides) test({-s.y, s.x});
        return least;
    }

    ColliderBox boxOf(const Rect& r, float height) {

        ColliderBox b;
        b.center.set(r.at.x, 0.5f * height, r.at.y);
        b.size.set(2.f * r.length, height, 2.f * r.width);
        b.rotation.setFromAxisAngle({0, 1, 0}, -std::atan2(r.along.y, r.along.x));
        return b;
    }

    // Whether it is in the way of someone or something on the floor.
    bool standsIn(const ColliderBox& box) {

        float half = 0.f;
        for (int i = 0; i < 3; ++i) {
            Vector3 edge(i == 0 ? box.size.x : 0.f, i == 1 ? box.size.y : 0.f, i == 2 ? box.size.z : 0.f);
            half += 0.5f * std::abs(edge.applyQuaternion(box.rotation).y);
        }
        return box.center.y + half > 0.05f && box.center.y - half < 2.f;
    }

    std::vector<ColliderBox> standing(std::vector<ColliderBox> boxes) {

        std::erase_if(boxes, [](const ColliderBox& b) { return !standsIn(b); });
        return boxes;
    }

    // Those of a pallet and its goods, where it stands.
    template<class Place>
    std::vector<ColliderBox> placed(const Place& place) {

        auto out = place.colliders;
        Quaternion turn;
        turn.setFromAxisAngle({0, 1, 0}, place.yaw);
        for (auto& b : out) {
            b.center.applyQuaternion(turn).add(place.position);
            b.rotation.premultiply(turn);
        }
        return out;
    }

    std::vector<Rect> lanesOf(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes) {

        std::vector<Rect> out;
        for (const auto& l : lanes) out.push_back(rectOf(nodes[static_cast<std::size_t>(l.from)], nodes[static_cast<std::size_t>(l.to)], l.width));
        return out;
    }

    // The deepest that any of the boxes reaches into any of the rectangles, and which of them it is.
    struct Deepest {
        float by = -std::numeric_limits<float>::infinity();
        Rect rect;
        ColliderBox box;

        Deepest(const std::vector<Rect>& rects, const std::vector<ColliderBox>& boxes) {
            for (const auto& b : boxes) {
                for (const auto& r : rects) {
                    if (const float d = into(r, b); d > by) by = d, rect = r, box = b;
                }
            }
        }

        [[nodiscard]] std::string where() const {
            char text[256];
            std::snprintf(text, sizeof text, "a box of %.2f x %.2f x %.2f m at (%.2f, %.2f, %.2f), %.3f m into the strip at (%.2f, %.2f), %.2f m long along (%.0f, %.0f) and %.2f m wide",
                          box.size.x, box.size.y, box.size.z, box.center.x, box.center.y, box.center.z, by, rect.at.x, rect.at.y, 2.f * rect.length, rect.along.x, rect.along.y, 2.f * rect.width);
            return text;
        }
    };

    void checkFree(const std::vector<Rect>& rects, const std::vector<ColliderBox>& boxes, float tolerance = 1e-3f) {

        const Deepest worst(rects, boxes);
        INFO(worst.where());
        CHECK(worst.by < tolerance);
    }

    std::string describe(const Warehouse::Params& p) {

        char text[256];
        std::snprintf(text, sizeof text, "%.2f x %.2f x %.2f m, truck %d, %d docks %.2f m high, %d levels of %.2f m, staging %.1f m, ramp %d",
                      p.length, p.width, p.clearHeight, static_cast<int>(p.truck), p.docks, p.dockHeight, p.levels, p.levelHeight, p.staging, p.driveIn);
        return text;
    }

    Warehouse::Params anyParams(math::Rng& rng, float largest) {

        Warehouse::Params p;
        p.length = rng.nextFloat(6.f, largest);
        p.width = rng.nextFloat(12.f, largest);
        p.clearHeight = rng.nextFloat(4.f, 16.f);
        p.truck = static_cast<Truck>(std::min(2, static_cast<int>(rng.nextFloat(0.f, 3.f))));
        p.docks = static_cast<int>(rng.nextFloat(0.f, 12.f));
        p.dockHeight = rng.nextFloat(1.f, 1.35f);
        p.dockOpen = 1.f;// a gate that is shut stands in the way out to the ramp
        p.driveIn = rng.nextFloat() < 0.7f;
        p.levels = static_cast<int>(rng.nextFloat(0.f, 7.f));
        p.levelHeight = rng.nextFloat(0.9f, 2.4f);
        p.staging = rng.nextFloat(3.f, rng.nextFloat() < 0.7f ? 14.f : 32.f);
        p.seed = static_cast<std::uint64_t>(rng.nextFloat(1.f, 1000.f));
        return p;
    }

    // The nodes that can be reached from the first one, along lanes of these ways.
    std::size_t reached(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes, bool onFoot, std::set<int>* wanted = nullptr) {

        const auto open = [&](const Warehouse::Lane& l) { return onFoot || l.way != Way::Foot; };
        std::vector<std::vector<int>> next(nodes.size());
        std::set<int> all;
        for (const auto& l : lanes) {
            if (!open(l)) continue;
            next[static_cast<std::size_t>(l.from)].push_back(l.to);
            next[static_cast<std::size_t>(l.to)].push_back(l.from);
            all.insert({l.from, l.to});
        }
        if (wanted) *wanted = all;
        if (all.empty()) return 0;
        std::set<int> seen{*all.begin()};
        std::vector<int> todo{*all.begin()};
        while (!todo.empty()) {
            const int at = todo.back();
            todo.pop_back();
            for (const int to : next[static_cast<std::size_t>(at)]) {
                if (seen.insert(to).second) todo.push_back(to);
            }
        }
        return seen.size();
    }

    // Triangles that are seen from the side their vertices' normals point away from.
    int turned(const BufferGeometry& g) {

        const auto& p = g.getAttribute<float>("position")->array();
        const auto& n = g.getAttribute<float>("normal")->array();
        const auto& index = g.getIndex()->array();
        int count = 0;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            std::array<Vector3, 3> at, normal;
            for (std::size_t k = 0; k < 3; ++k) {
                const auto v = static_cast<std::size_t>(index[i + k]) * 3;
                at[k].set(p[v], p[v + 1], p[v + 2]);
                normal[k].set(n[v], n[v + 1], n[v + 2]);
            }
            Vector3 face;
            face.crossVectors(at[1].sub(at[0]), at[2].sub(at[0]));
            if (face.length() < 1e-9f) continue;
            for (const auto& each : normal) {
                if (face.dot(each) < 0.f) {
                    ++count;
                    break;
                }
            }
        }
        return count;
    }

    const Mesh& part(const Object3D& in, const std::string& name) {

        const Mesh* found = nullptr;
        const_cast<Object3D&>(in).traverseType<Mesh>([&](Mesh& m) {
            if (m.name == name) found = &m;
        });
        if (!found) throw std::runtime_error("no " + name);
        return *found;
    }

}// namespace

TEST_CASE("Whatever its size, nothing stands in a warehouse's lanes, and every place can be reached") {

    math::Rng rng(20);
    for (int i = 0; i < 160; ++i) {
        const auto plan = build::planWarehouse(anyParams(rng, i % 4 == 0 ? 170.f : 70.f));
        INFO("layout " << i << ": " << describe(plan.params));

        const auto lanes = lanesOf(plan.nodes, plan.lanes);
        const auto hall = standing(FactoryHall::colliders(plan.hall));
        REQUIRE_FALSE(hall.empty());
        checkFree(lanes, hall);

        // The racks with what reaches out of them, and the goods by the docks as crooked as they are put.
        std::vector<Rect> racks, goods;
        for (const auto& r : plan.racks.runs) {
            const float half = 0.5f * (static_cast<float>(r.bays) * 2.8f + 0.1f);
            racks.push_back(rectOf({r.x, r.z - half}, {r.x, r.z + half}, plan.racks.depth + 0.1f));
            CHECK_THAT(std::abs(r.yaw), WithinAbs(0.5 * math::PI, 1e-5));
        }
        for (const auto& s : plan.staged) goods.push_back(rectOf({s.position.x, s.position.z - 0.65f}, {s.position.x, s.position.z + 0.65f}, 0.89f));
        std::vector<ColliderBox> loads;
        for (const auto* list : {&racks, &goods}) {
            checkFree(*list, hall);// no column goes through them
            for (const auto& r : *list) loads.push_back(boxOf(r, 1.f));
        }
        checkFree(lanes, loads);
        // Nor the barriers, but for the ways through them.
        std::vector<ColliderBox> rails;
        for (const auto& b : plan.barriers) {
            const Rect whole = rectOf(b.path.front(), b.path.back(), 0.2f);
            float from = 0.f;
            auto gaps = b.openings;
            std::sort(gaps.begin(), gaps.end(), [](const auto& a, const auto& c) { return a.at < c.at; });
            gaps.push_back({0, 2.f * whole.length + 0.5f, 1.f});
            for (const auto& g : gaps) {
                const float to = g.at - 0.5f * g.width;
                if (to > from) rails.push_back(boxOf(rectOf(b.path.front() + whole.along * from, b.path.front() + whole.along * to, 0.2f), 1.f));
                from = g.at + 0.5f * g.width;
            }
        }
        checkFree(lanes, rails);
        checkFree(racks, rails);
        checkFree(goods, rails);
        for (const auto& d : plan.hall.pits) checkFree(goods, {boxOf(rectOf({d.x0, 0.5f * (d.z0 + d.z1)}, {d.x1, 0.5f * (d.z0 + d.z1)}, d.z1 - d.z0), 1.f)});

        // Racks and goods do not share the floor either.
        float shared = -1.f;
        for (std::size_t a = 0; a < loads.size(); ++a) {
            for (std::size_t b = a + 1; b < loads.size(); ++b) shared = std::max(shared, into(a < racks.size() ? racks[a] : goods[a - racks.size()], loads[b]));
        }
        CHECK(shared < 1e-3f);

        // One can get from everywhere to everywhere: a truck by the lanes for trucks, people by all of them.
        std::set<int> all;
        const auto driven = reached(plan.nodes, plan.lanes, false, &all);
        CHECK(driven == all.size());
        const auto walked = reached(plan.nodes, plan.lanes, true, &all);
        CHECK(walked == all.size());
        CHECK(walked == plan.nodes.size());

        // Every dock is at the end of an aisle, and its goods beside it.
        CHECK(plan.docks.size() == static_cast<std::size_t>(std::clamp(plan.params.docks, 0, plan.aisles)));
        for (std::size_t k = 0; k < plan.docks.size(); ++k) {
            CHECK(plan.docks[k].number == static_cast<int>(k) + 1);
            float off = 1.f;
            for (int a = 0; a < plan.aisles; ++a) off = std::min(off, std::abs(plan.aisleX(a) - plan.docks[k].x));
            CHECK(off < 1e-3f);
        }

        // No farther out than the rules let it be, where there is room for doors enough.
        const float far = build::farthest(plan.nodes, plan.lanes, plan.exits);
        const auto front = std::count_if(plan.openings.begin(), plan.openings.end(), [](const auto& o) { return o.kind == FactoryHall::Opening::Kind::Door && o.side == FactoryHall::Side::Front; });
        CHECK((far <= build::kExitMost || front == plan.aisles));

        // The trusses reach no farther than they must, and rest on no more columns than that takes.
        std::vector<float> rests{-plan.halfZ()};
        rests.insert(rests.end(), plan.hall.innerColumns.begin(), plan.hall.innerColumns.end());
        rests.push_back(plan.halfZ());
        for (std::size_t k = 0; k + 1 < rests.size(); ++k) {
            const float reach = rests[k + 1] - rests[k];
            const float first = plan.blocks.front().from + 1.45f - rests.front();// to the racks behind the goods by the docks
            CHECK(reach <= (k == 0 ? std::max(26.f, first) : 26.f) + 1e-3f);
            CHECK((rests.size() == 2 || reach > 8.f));
        }

        // The topmost goods stay under the trusses.
        CHECK(static_cast<float>(plan.racks.levels + 1) * plan.racks.levelHeight - plan.racks.clearance <= std::max(plan.params.clearHeight - 0.3f, 2.f * plan.racks.levelHeight));
    }
}

TEST_CASE("What is built keeps out of the lanes, as it is drawn and as it collides") {

    math::Rng rng(31);
    for (int i = 0; i < 6; ++i) {
        auto params = i == 0 ? Warehouse::Params{} : anyParams(rng, 34.f);
        params.dockOpen = 1.f;
        params.fill = params.stagingFill = 1.f;
        const auto warehouse = Warehouse::create(params);
        INFO("layout " << i << ": " << describe(warehouse->params()));
        const auto lanes = lanesOf(warehouse->nodes(), warehouse->lanes());

        checkFree(lanes, standing(warehouse->colliders()), 2e-3f);
        std::vector<ColliderBox> pallets;
        for (const auto& p : warehouse->racks().places()) {
            const auto boxes = placed(p);
            pallets.insert(pallets.end(), boxes.begin(), boxes.end());
        }
        for (const auto& s : warehouse->staged()) {
            const auto boxes = placed(s);
            pallets.insert(pallets.end(), boxes.begin(), boxes.end());
        }
        checkFree(lanes, standing(pallets), 2e-3f);
        warehouse->traverseType<Mesh>([&](Mesh& m) {
            INFO(m.name);
            CHECK(turned(*m.geometry()) == 0);
        });
        if (i == 0) continue;

        // Something may be drawn that has no collider.
        warehouse->updateMatrixWorld(true);
        std::map<std::string, float> most;
        warehouse->traverseType<Mesh>([&](Mesh& m) {
            const auto& p = m.geometry()->getAttribute<float>("position")->array();
            const auto* many = dynamic_cast<const InstancedMesh*>(&m);
            for (std::size_t k = 0; k < (many ? many->count() : 1); ++k) {
                Matrix4 at = *m.matrixWorld;
                if (many) {
                    Matrix4 own;
                    many->getMatrixAt(k, own);
                    at.multiply(own);
                }
                for (std::size_t v = 0; v + 2 < p.size(); v += 3) {
                    const Vector3 q = Vector3(p[v], p[v + 1], p[v + 2]).applyMatrix4(at);
                    if (q.y < 0.05f || q.y > 2.f) continue;
                    for (const auto& r : lanes) {
                        const Vector2 off(q.x - r.at.x, q.z - r.at.y);
                        const float in = std::min(r.length - std::abs(off.dot(r.along)), r.width - std::abs(off.x * r.along.y - off.y * r.along.x));
                        if (auto& deep = most[m.name]; in > deep) deep = in;
                    }
                }
            }
        });
        for (const auto& [name, deep] : most) {
            INFO(name);
            CHECK(deep < 0.012f);
        }
    }
}

TEST_CASE("Every place has a code that says where it is") {

    Warehouse::Params params;
    params.truck = GENERATE(Truck::Counterbalance, Truck::Reach, Truck::Turret);
    params.length = 40.f;
    params.width = 70.f;// two blocks of racks with a lane between
    params.levels = 2;
    const auto warehouse = Warehouse::create(params);
    const auto& all = warehouse->locations();
    const auto& places = warehouse->racks().places();
    REQUIRE(all.size() == places.size());

    std::set<std::string> codes;
    std::set<std::size_t> used;
    std::map<std::pair<int, int>, std::vector<const Warehouse::Location*>> sides;// by aisle and side, on the floor
    for (const auto& l : all) {
        INFO(l.code);
        codes.insert(l.code);
        used.insert(l.place);
        CHECK(warehouse->find(l.code) == &l);
        char code[32];
        std::snprintf(code, sizeof code, "%02d-%02d-%d-%d", l.aisle, l.bay, l.level, l.column);
        CHECK(l.code == code);
        CHECK(l.level == places[l.place].level);
        CHECK(l.position.distanceTo(places[l.place].position) < 1e-6f);

        // Whoever stands there looks straight at it, from the middle of the aisle. No pallet is put down quite
        // where it belongs.
        const Vector2 to(l.position.x - l.stand.x, l.position.z - l.stand.y);
        CHECK_THAT(to.length(), WithinAbs(0.5 * warehouse->aisleWidth() + 0.6, 0.03));
        CHECK_THAT(to.x / to.length() - std::sin(l.heading), WithinAbs(0., 1e-4));
        CHECK_THAT(to.y / to.length() - std::cos(l.heading), WithinAbs(0., 1e-4));
        CHECK((l.bay % 2 == 1) == (to.x < 0.f));
        if (l.level == 0) sides[{l.aisle, l.bay % 2}].push_back(&l);
    }
    CHECK(codes.size() == all.size());
    CHECK(used.size() == all.size());
    CHECK(warehouse->find("99-01-0-1") == nullptr);
    CHECK(warehouse->find("") == nullptr);

    // Bays and places count up from the docks.
    CHECK(static_cast<int>(sides.size()) == 2 * warehouse->aisles());
    for (auto& [side, list] : sides) {
        std::sort(list.begin(), list.end(), [](const auto* a, const auto* b) { return a->position.z < b->position.z; });
        for (std::size_t i = 0; i < list.size(); ++i) {
            CHECK((list[i]->bay - 1) / 2 == static_cast<int>(i) / 3);
            CHECK(list[i]->column == static_cast<int>(i) % 3 + 1);
        }
    }
}

TEST_CASE("The way to a place goes along the lanes") {

    Warehouse::Params params;
    params.width = 70.f;
    params.length = 34.f;
    params.fill = params.stagingFill = 0.f;
    const auto warehouse = Warehouse::create(params);
    const auto lanes = lanesOf(warehouse->nodes(), warehouse->lanes());
    const auto& all = warehouse->locations();

    const auto lengthOf = [](const std::vector<Vector2>& way) {
        float sum = 0.f;
        for (std::size_t i = 1; i < way.size(); ++i) sum += way[i].distanceTo(way[i - 1]);
        return sum;
    };
    for (const auto& dock : warehouse->docks()) {
        for (std::size_t i = 0; i < all.size(); i += 17) {
            INFO("dock " << dock.number << " to " << all[i].code);
            const auto way = warehouse->route(dock.stand, all[i].stand);
            REQUIRE(way.size() > 1);
            CHECK(way.front().distanceTo(dock.stand) < 1e-3f);
            CHECK(way.back().distanceTo(all[i].stand) < 1e-3f);
            // Every step of it lies in the middle of a lane for trucks.
            for (std::size_t k = 1; k < way.size(); ++k) {
                for (float t = 0.05f; t < 1.f; t += 0.1f) {
                    const Vector2 p = way[k - 1] + (way[k] - way[k - 1]) * t;
                    float off = 1.f;
                    for (std::size_t n = 0; n < lanes.size(); ++n) {
                        if (warehouse->lanes()[n].way == Way::Foot) continue;
                        const Vector2 d = p - lanes[n].at;
                        if (std::abs(d.dot(lanes[n].along)) <= lanes[n].length + 1e-3f) off = std::min(off, std::abs(d.x * lanes[n].along.y - d.y * lanes[n].along.x));
                    }
                    CHECK(off < 1e-3f);
                }
            }
            // As short as one along a grid can be, or longer by a way round; and the same back.
            CHECK(lengthOf(way) > std::abs(dock.stand.x - all[i].stand.x) + std::abs(dock.stand.y - all[i].stand.y) - 1e-2f);
            CHECK_THAT(lengthOf(warehouse->route(all[i].stand, dock.stand)), WithinAbs(lengthOf(way), 1e-2));
        }
    }
    // A door can be walked to but not driven to, and nobody walks farther than the building says.
    const auto& door = warehouse->exits().front();
    CHECK(warehouse->route(all.front().stand, door, true).back().distanceTo(door) < 1e-3f);
    CHECK(warehouse->route(all.front().stand, door).back().distanceTo(door) > 0.5f);
    for (const auto& l : all) {
        float nearest = 1e9f;
        for (const auto& e : warehouse->exits()) nearest = std::min(nearest, lengthOf(warehouse->route(l.stand, e, true)));
        CHECK(nearest <= warehouse->farthestFromExit() + 1e-2f);
    }
}

TEST_CASE("A scanner reads the code on every label") {

    // What Code 128 has for the characters of a code, in modules of bar, space, bar, space, bar, space.
    const std::map<std::string, std::pair<int, char>> known{
            {"122132", {13, '-'}}, {"123122", {16, '0'}}, {"123221", {17, '1'}}, {"223211", {18, '2'}}, {"221132", {19, '3'}}, {"221231", {20, '4'}},
            {"213212", {21, '5'}}, {"223112", {22, '6'}}, {"312131", {23, '7'}}, {"311222", {24, '8'}}, {"321122", {25, '9'}}};

    Warehouse::Params params;
    params.length = 34.f;
    const auto warehouse = Warehouse::create(params);
    const auto& mesh = part(*warehouse, "location labels");
    const auto& p = mesh.geometry()->getAttribute<float>("position")->array();
    const auto& uv = mesh.geometry()->getAttribute<float>("uv")->array();
    const auto& texture = *mesh.material()->as<MeshStandardMaterial>()->map;
    const auto& image = texture.image();
    const auto& px = image.data<unsigned char>();
    const auto wide = static_cast<int>(image.width()), high = static_cast<int>(image.height());

    // Four corners a piece: from below left, against the clock. The first of a label is its paper.
    struct Piece {
        Vector3 from, right;
        float width = 0.f, y0 = 0.f, y1 = 0.f, u0 = 0.f, u1 = 0.f, v = 0.f;
    };
    std::vector<std::vector<Piece>> labels;
    for (std::size_t i = 0; i + 11 < p.size(); i += 12) {
        Piece q;
        q.from.set(p[i], p[i + 1], p[i + 2]);
        q.right.set(p[i + 3], p[i + 4], p[i + 5]);
        q.right.sub(q.from);
        q.width = q.right.length();
        q.right.normalize();
        q.y0 = p[i + 1], q.y1 = p[i + 7];
        q.u0 = uv[i / 3 * 2], q.u1 = uv[i / 3 * 2 + 2];
        q.v = 0.5f * (uv[i / 3 * 2 + 1] + uv[i / 3 * 2 + 5]);
        if (q.width > 0.19f) labels.emplace_back();
        labels.back().push_back(q);
    }
    const auto& all = warehouse->locations();
    REQUIRE(labels.size() == all.size());

    int checked = 0;
    for (std::size_t n = 0; n < all.size(); n += 5) {
        INFO(all[n].code);
        const auto& pieces = labels[n];
        const auto& paper = pieces.front();
        // By the place it is for, on the aisle's side of the beam.
        CHECK(std::abs(paper.from.z + 0.5f * paper.right.z * paper.width - all[n].position.z) < 0.14f);
        CHECK(std::abs(paper.from.x - all[n].stand.x) > 0.5f * warehouse->aisleWidth());
        CHECK(std::abs(paper.from.x - all[n].stand.x) < std::abs(all[n].position.x - all[n].stand.x) - 0.5f);

        // A line across the lower half of it, and what is black there.
        const float y = paper.y0 + 0.02f;
        std::vector<int> runs;
        bool dark = false;
        constexpr int steps = 12000;
        int since = 0;
        for (int s = 0; s < steps; ++s) {
            const float x = paper.width * (static_cast<float>(s) + 0.5f) / steps;
            bool black = false;
            for (const auto& q : pieces) {
                const float at = x - paper.right.dot(Vector3(q.from).sub(paper.from));
                if (at < 0.f || at >= q.width || y < q.y0 || y > q.y1) continue;
                const int u = std::clamp(static_cast<int>((q.u0 + (q.u1 - q.u0) * at / q.width) * static_cast<float>(wide)), 0, wide - 1);
                const int v = std::clamp(static_cast<int>(q.v * static_cast<float>(high)), 0, high - 1);
                black = px[(static_cast<std::size_t>(v) * wide + static_cast<std::size_t>(u)) * 4] < 128;
            }
            if (black != dark) {
                runs.push_back(s - since);
                since = s;
                dark = black;
            }
        }
        REQUIRE(runs.size() > 14);
        const int margin = runs.front(), after = steps - since;
        runs.erase(runs.begin());
        const float module = static_cast<float>(*std::min_element(runs.begin(), runs.end()));
        CHECK(static_cast<float>(std::min(margin, after)) > 9.5f * module);// white enough for a scanner
        std::string widths;
        for (const int r : runs) widths += static_cast<char>('0' + std::lround(static_cast<float>(r) / module));

        REQUIRE(widths.size() == 6 * (all[n].code.size() + 2) + 7);
        CHECK(widths.substr(0, 6) == "211214");// start, set B
        CHECK(widths.substr(widths.size() - 7) == "2331112");
        std::string read;
        int sum = 104;
        for (std::size_t c = 0; c < all[n].code.size(); ++c) {
            const auto found = known.find(widths.substr(6 * (c + 1), 6));
            REQUIRE(found != known.end());
            read += found->second.second;
            sum += static_cast<int>(c + 1) * found->second.first;
        }
        CHECK(read == all[n].code);
        // The check, where it is one of those known here.
        const auto check = widths.substr(6 * (all[n].code.size() + 1), 6);
        CHECK(std::accumulate(check.begin(), check.end(), 0, [](int a, char c) { return a + c - '0'; }) == 11);
        for (const auto& [symbol, value] : known) {
            if (value.first != sum % 103) continue;
            CHECK(check == symbol);
            ++checked;
        }
    }
    CHECK(checked > 5);
}

TEST_CASE("The same parameters give the same warehouse, and what cannot be built is made to fit") {

    Warehouse::Params params;
    params.length = 23.f;
    params.width = 32.f;
    const auto a = Warehouse::create(params), b = Warehouse::create(params);
    CHECK(a->params() == b->params());
    const auto loads = [](const Warehouse& w) {
        std::vector<int> out;
        for (const auto& p : w.racks().places()) out.push_back(static_cast<int>(p.load));
        for (const auto& s : w.staged()) out.push_back(static_cast<int>(s.load));
        return out;
    };
    CHECK(loads(*a) == loads(*b));
    params.seed = 2;
    CHECK(loads(*a) != loads(*Warehouse::create(params)));

    Warehouse::Params tiny;
    tiny.length = tiny.width = tiny.clearHeight = 0.f;
    tiny.levels = std::numeric_limits<int>::max();
    tiny.docks = 50;
    tiny.yard = -1.f;
    const auto small = Warehouse::create(tiny);
    CHECK(small->aisles() >= 1);
    CHECK_FALSE(small->locations().empty());
    CHECK(static_cast<int>(small->docks().size()) == small->aisles());
    CHECK_FALSE(small->exits().empty());
}
