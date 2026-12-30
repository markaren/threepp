// What was laid, for those who need to know what each thing is: how far it is to a road, what a camera sees, what a car hits.

#include "CorridorsImpl.hpp"

#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/Group.hpp"

#include <algorithm>
#include <cmath>
#include <string>

using namespace threepp;
using namespace threepp::terrain;

std::vector<LaidWay> Corridors::ways() const {

    const auto& all = laid();
    std::vector<LaidWay> out;
    for (int i = 0; i < static_cast<int>(all.given.size()); ++i) {
        const Road& road = all.given[i].line;
        out.push_back({road.isWalkway ? LaidWay::Kind::Walkway : LaidWay::Kind::Road, i, road.options.width, centreline(i)});
    }
    for (int i = 0; i < static_cast<int>(all.trails.size()); ++i) out.push_back({LaidWay::Kind::Trail, i, all.trails[i].options.width, trail(i)});
    for (int i = 0; i < static_cast<int>(all.streams.size()); ++i) out.push_back({LaidWay::Kind::Stream, i, all.streams[i].options.width, stream(i)});
    return out;
}

std::vector<OnLand> Corridors::things(const std::shared_ptr<Group>& built) const {

    const auto& all = laid();
    std::vector<OnLand> out;
    if (!built) return out;

    const auto rails = [&] {
        LandBodies bodies;
        for (const auto& rail : all.rails()) {
            const auto& line = rail.line;
            const std::size_t n = line.size();
            constexpr float up = kRailUp + 0.155f;// the beam's upper edge; a wheel does not get in under it either
            for (std::size_t i = 0; i + 1 < n + (rail.closed ? 1 : 0); i += 2) {
                const Vector3 &a = line[i], &b = i + 2 < n ? line[i + 2] : rail.closed ? line[0] : line[n - 1];
                const Vector3 way = b - a;
                const float level = std::hypot(way.x, way.z);
                if (level < 1e-3f) continue;
                Quaternion turn, tilt;
                turn.setFromAxisAngle({0, 1, 0}, std::atan2(way.x, way.z));
                tilt.setFromAxisAngle({1, 0, 0}, -std::atan2(way.y, level));
                Vector3 middle = (a + b) * 0.5f;
                middle.y += 0.155f - 0.5f * up;
                bodies.boxes.push_back({middle, {0.12f, up, way.length() + 0.05f}, turn.multiply(tilt)});
            }
        }
        return bodies;
    };
    const auto signs = [&] {
        LandBodies bodies;
        for (const auto& post : all.signPosts()) bodies.posts.push_back({post.foot, 0.03f, std::max(post.top - post.foot.y, 0.5f)});
        return bodies;
    };
    const auto poles = [&](int number) {
        LandBodies bodies;
        const auto& line = all.lines.at(number);
        for (const auto& foot : all.poles(line)) bodies.posts.push_back({foot, 0.085f + 0.006f * line.options.height, line.options.height});
        return bodies;
    };

    LandBodies surface;
    surface.surface = true;
    for (const auto& child : built->children) {
        const std::string& name = child->name;
        const auto shared = std::dynamic_pointer_cast<Object3D>(child->shared_from_this());
        const auto is = [&](const char* start) { return name.rfind(start, 0) == 0; };
        if (is("road ")) out.push_back({shared, LandClass::Road, surface});
        else if (is("trails")) out.push_back({shared, LandClass::Trail, surface});
        else if (is("tunnels")) out.push_back({shared, LandClass::Tunnel, surface});
        else if (is("stream crossings")) out.push_back({shared, LandClass::Bridge, surface});
        else if (is("streams")) out.push_back({shared, LandClass::Streambed, {}});// the ground is right under it
        else if (is("guardrails")) out.push_back({shared, LandClass::Guardrail, rails()});
        else if (is("signs")) out.push_back({shared, LandClass::Sign, signs()});
        else if (is("pole line ")) out.push_back({shared, LandClass::Pole, poles(std::stoi(name.substr(10)))});
    }
    return out;
}
