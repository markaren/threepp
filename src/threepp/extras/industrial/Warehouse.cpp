#include "threepp/extras/industrial/Warehouse.hpp"

#include "PalletStock.hpp"
#include "WarehouseFittings.hpp"
#include "WarehousePlan.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    std::string padded(int number, std::size_t digits) {

        auto text = std::to_string(number);
        return text.size() < digits ? std::string(digits - text.size(), '0') + text : text;
    }

    // The places in the racks by their codes, in the order of these.
    std::vector<Warehouse::Location> locate(const build::WarehousePlan& plan, const PalletRack& racks) {

        std::vector<Warehouse::Location> out;
        const int columns = PalletRack::palletsPerBay(plan.racks.bayWidth);
        int bays = 0;
        for (std::size_t i = 0; i < racks.places().size(); ++i) {
            const auto& place = racks.places()[i];
            const auto& row = plan.rows[static_cast<std::size_t>(place.run)];
            const auto& run = plan.racks.runs[static_cast<std::size_t>(place.run)];
            // Racks on the aisle's -x side have their own -x at the end away from the docks.
            const bool turned = row.side < 0.f;
            const int bay = row.firstBay + (turned ? run.bays - 1 - place.bay : place.bay);
            Warehouse::Location l;
            l.aisle = row.aisle + 1;
            l.bay = 2 * bay + (turned ? 1 : 2);
            l.level = place.level;
            l.column = turned ? columns - place.column : place.column + 1;
            l.place = i;
            l.position = place.position;
            l.stand.set(plan.aisleX(row.aisle), place.position.z);
            l.heading = 0.5f * math::PI * row.side;
            bays = std::max(bays, l.bay);
            out.push_back(l);
        }
        const auto digits = [](int most) { return std::max<std::size_t>(2, std::to_string(most).size()); };
        for (auto& l : out) {
            l.code = padded(l.aisle, digits(plan.aisles)) + "-" + padded(l.bay, digits(bays)) + "-" + std::to_string(l.level) + "-" + std::to_string(l.column);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.code < b.code; });
        return out;
    }

    // The point of a lane that is nearest to one, and how far off that is.
    struct Near {
        std::size_t lane = 0;
        Vector2 point;
        float off = std::numeric_limits<float>::infinity();
    };

}// namespace

Warehouse::Warehouse(const Params& params) {

    const auto plan = build::planWarehouse(params);
    params_ = plan.params;
    name = "Warehouse";
    aisles_ = plan.aisles;
    docks_ = plan.docks;
    nodes_ = plan.nodes;
    lanes_ = plan.lanes;
    exits_ = plan.exits;

    hall_ = FactoryHall::create(plan.hall);
    add(hall_);
    racks_ = PalletRack::create(plan.racks);
    add(racks_);
    locations_ = locate(plan, *racks_);

    const auto fittings = Group::create();
    fittings->name = "fittings";
    build::addDocks(*fittings, plan, fixtures_);
    build::addYard(*fittings, plan, fixtures_);
    build::addStairs(*fittings, plan, fixtures_);
    build::addRamp(*fittings, plan, fixtures_);
    build::addBarriers(*fittings, plan, fixtures_);
    build::addTyreMarks(*fittings, plan);
    build::addAisleSigns(*fittings, plan);
    build::addLabels(*fittings, plan, locations_);
    add(fittings);

    // Goods wait in lines that begin at the wall, as they are carried out from there in turn.
    staged_ = plan.staged;
    stagedGoods_ = Group::create();
    stagedGoods_->name = "goods by the docks";
    math::Rng rng = math::Rng(params_.seed).fork(7);
    build::PalletStock stock(params_.seed + 1, 1.35f);
    for (std::size_t first = 0; first < staged_.size();) {
        std::size_t last = first + 1;
        while (last < staged_.size() && staged_[last].position.x == staged_[first].position.x) ++last;
        const float share = params_.stagingFill * rng.nextFloat(0.f, 2.f);
        const auto n = static_cast<std::size_t>(std::clamp(std::lround(share * static_cast<float>(last - first)), 0L, static_cast<long>(last - first)));
        for (std::size_t i = last - n; i < last; ++i) {
            auto& s = staged_[i];
            s.position.x += rng.nextFloatSpread(0.06f);
            s.position.z += rng.nextFloatSpread(0.06f);
            s.yaw += rng.nextFloatSpread(0.05f);
            Matrix4 where;
            where.makeRotationY(s.yaw).setPosition(s.position);
            auto laid = stock.lay(rng, where, i);
            s.occupied = true;
            s.load = laid.load;
            s.loadRoom = laid.room;
            s.loadSeed = laid.seed;
            s.colliders = std::move(laid.colliders);
        }
        first = last;
    }
    stock.addTo(*stagedGoods_, &stagedStock_);
    add(stagedGoods_);
}

std::shared_ptr<Warehouse> Warehouse::create() { return create(Params{}); }

std::shared_ptr<Warehouse> Warehouse::create(const Params& params) { return std::shared_ptr<Warehouse>(new Warehouse(params)); }

const Warehouse::Location* Warehouse::find(const std::string& code) const {

    const auto at = std::lower_bound(locations_.begin(), locations_.end(), code, [](const Location& l, const std::string& c) { return l.code < c; });
    return at != locations_.end() && at->code == code ? &*at : nullptr;
}

std::vector<Vector2> Warehouse::route(const Vector2& from, const Vector2& to, bool onFoot) const {

    const auto open = [&](const Lane& l) { return onFoot || l.way != Way::Foot; };
    const auto node = [&](int i) -> const Vector2& { return nodes_[static_cast<std::size_t>(i)]; };
    const auto nearest = [&](const Vector2& p) {
        Near best;
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            if (!open(lanes_[i])) continue;
            const auto &a = node(lanes_[i].from), &b = node(lanes_[i].to);
            const Vector2 way = b - a, off = p - a;
            const float t = std::clamp(off.dot(way) / std::max(way.dot(way), 1e-9f), 0.f, 1.f);
            const Vector2 at(a.x + t * way.x, a.y + t * way.y);
            if (const float d = at.distanceTo(p); d < best.off) best = {i, at, d};
        }
        return best;
    };
    const auto start = nearest(from), end = nearest(to);
    if (!std::isfinite(start.off) || !std::isfinite(end.off)) return {};

    std::vector<Vector2> out{start.point};
    if (start.lane != end.lane) {
        std::vector<std::vector<std::pair<int, float>>> next(nodes_.size());
        for (const auto& l : lanes_) {
            if (!open(l)) continue;
            const float length = node(l.from).distanceTo(node(l.to));
            next[static_cast<std::size_t>(l.from)].emplace_back(l.to, length);
            next[static_cast<std::size_t>(l.to)].emplace_back(l.from, length);
        }
        std::vector<float> far(nodes_.size(), std::numeric_limits<float>::infinity());
        std::vector<int> before(nodes_.size(), -1);
        using Entry = std::pair<float, int>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> waiting;
        for (const int i : {lanes_[start.lane].from, lanes_[start.lane].to}) {
            far[static_cast<std::size_t>(i)] = node(i).distanceTo(start.point);
            waiting.emplace(far[static_cast<std::size_t>(i)], i);
        }
        while (!waiting.empty()) {
            const auto [d, i] = waiting.top();
            waiting.pop();
            if (d > far[static_cast<std::size_t>(i)]) continue;
            for (const auto& [k, length] : next[static_cast<std::size_t>(i)]) {
                if (d + length >= far[static_cast<std::size_t>(k)]) continue;
                far[static_cast<std::size_t>(k)] = d + length;
                before[static_cast<std::size_t>(k)] = i;
                waiting.emplace(d + length, k);
            }
        }
        const auto& last = lanes_[end.lane];
        const auto by = [&](int i) { return far[static_cast<std::size_t>(i)] + node(i).distanceTo(end.point); };
        int i = by(last.from) <= by(last.to) ? last.from : last.to;
        if (!std::isfinite(by(i))) return {};
        std::vector<Vector2> back;
        for (; i >= 0; i = before[static_cast<std::size_t>(i)]) back.push_back(node(i));
        out.insert(out.end(), back.rbegin(), back.rend());
    }
    out.push_back(end.point);

    // Only the corners of it.
    std::vector<Vector2> corners;
    for (const auto& p : out) {
        if (!corners.empty() && corners.back().distanceTo(p) < 1e-3f) continue;
        if (corners.size() > 1) {
            const Vector2 a = (corners.back() - corners[corners.size() - 2]).normalize(), b = (p - corners.back()).normalize();
            if (a.dot(b) > 0.99999f) corners.pop_back();
        }
        corners.push_back(p);
    }
    return corners;
}

float Warehouse::farthestFromExit() const { return build::farthest(nodes_, lanes_, exits_); }

float Warehouse::aisleWidth() const {

    for (const auto& l : lanes_) {
        if (l.way == Way::Aisle) return l.width + 0.1f;
    }
    return 0.f;
}

std::vector<ColliderBox> Warehouse::colliders() const {

    auto out = hall_->colliders();
    const auto racks = racks_->colliders();
    out.insert(out.end(), racks.begin(), racks.end());
    out.insert(out.end(), fixtures_.begin(), fixtures_.end());
    return out;
}

void Warehouse::setLampIntensity(float radiance) {

    params_.lampIntensity = radiance;
    hall_->setLampIntensity(radiance);
}

void Warehouse::setDaylight(float radiance) {

    params_.daylight = radiance;
    hall_->setDaylight(radiance);
}
