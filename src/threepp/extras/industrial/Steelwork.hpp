// What the fence, the guard rails and the ladder share: finishes, bolts, and the division of a line on
// the floor into sides, openings and posts.

#ifndef THREEPP_INDUSTRIAL_STEELWORK_HPP
#define THREEPP_INDUSTRIAL_STEELWORK_HPP

#include "SolidBuilder.hpp"

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace threepp {

    class Material;
    class MeshStandardMaterial;
    class Object3D;

}// namespace threepp

namespace threepp::industrial::build {

    // Hot-dip zinc: crystals a centimetre across, each a shade of its own. One repeat is 0.25 m.
    std::shared_ptr<DataTexture> zincTexture();

    std::shared_ptr<MeshStandardMaterial> finish(const char* name, const Color& colour, float roughness, float metalness = 0.f);
    std::shared_ptr<MeshStandardMaterial> galvanised(const Color& colour = Color(0xb4babd));

    // Paint that has been knocked and rubbed: chips, scratches and streaks of rubber. A repeat is kPaintLong metres
    // along u and kPaintHigh along v. Up to kPaintSplit along v most of it is in the first half of u, as it is on
    // the foot of an upright; over that it is spread evenly.
    inline constexpr float kPaintLong = 2.7f, kPaintHigh = 0.675f, kPaintSplit = 0.4f;
    std::shared_ptr<MeshStandardMaterial> wornPaint(const char* name, const Color& colour, float roughness);
    // For it, from uvs in metres.
    inline Vector2 paintScale() { return {1.f / kPaintLong, 1.f / kPaintHigh}; }

    // Meshes that cast and receive shadows, one or many; none for an empty builder.
    void addSolid(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material);
    void addMany(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where);

    // A hexagon head on its washer, on a face with the frame's z for normal. `across` is the washer's radius.
    void hexBolt(SolidBuilder& b, const Vector3& at, float across = 0.0125f);
    // The same standing up from a floor or a base plate, on the end of its anchor.
    void anchor(SolidBuilder& b, const Vector3& at, float across = 0.0125f);

    // A path with its corners rounded, in space.
    std::vector<Vector3> rounded(const std::vector<Vector3>& points, float bend, int steps = 8);

    // One straight side of a line on the floor; `front` is to the right of `way`.
    struct Leg {
        Vector2 from, to, way, front;
        float length = 0.f;

        [[nodiscard]] Vector2 at(float along, float out = 0.f) const {
            return {from.x + way.x * along + front.x * out, from.y + way.y * along + front.y * out};
        }
        // x along it, y up, z to its front, with the origin at at(along).
        [[nodiscard]] Matrix4 frame(float along = 0.f, float y = 0.f) const {
            Matrix4 m;
            const auto p = at(along);
            m.makeBasis({way.x, 0, way.y}, {0, 1, 0}, {front.x, 0, front.y});
            m.setPosition(Vector3(p.x, y, p.y));
            return m;
        }
    };

    // A box about `centre` in the frame `m`, which may be turned about y and mirrored in x.
    inline ColliderBox solidAt(const Matrix4& m, const Vector3& centre, const Vector3& size) {

        ColliderBox box;
        box.center = Vector3(centre).applyMatrix4(m);
        box.size = size;
        box.rotation.setFromAxisAngle({0, 1, 0}, std::atan2(m.elements[8], m.elements[10]));
        return box;
    }

    // The path without corners that are less than 5 cm from the one before. `became` gets the number in it of
    // each corner that was given, or of the one that stands for it.
    std::vector<Vector2> tidied(const std::vector<Vector2>& path, bool closed, std::vector<int>* became = nullptr);
    std::vector<Leg> sidesOf(const std::vector<Vector2>& path, bool closed);

    // From a square post's middle to its face in the direction `d`; the post is square to `way`.
    inline float reach(float half, const Vector2& way, const Vector2& d) {

        const float a = std::abs(way.x * d.x + way.y * d.y), b = std::abs(way.x * d.y - way.y * d.x);
        return half / std::max(a, b);
    }

    // Openings {side, at, width} moved to where they fit, `post` being how thick the posts beside them
    // are. One that would leave less than `least` to a corner or to the next one goes up against it.
    template<class Opening>
    std::vector<Opening> placed(std::vector<Opening> wanted, const std::vector<Leg>& sides, float post, float least) {

        std::vector<Opening> out;
        for (std::size_t i = 0; i < sides.size(); ++i) {
            std::vector<Opening> here;
            for (const auto& o : wanted) {
                if (o.side == static_cast<int>(i)) here.push_back(o);
            }
            std::stable_sort(here.begin(), here.end(), [](const Opening& a, const Opening& b) { return a.at < b.at; });
            float taken = 0.f;// up to the middle of the last post
            const float length = sides[i].length;
            for (auto& o : here) {
                o.width = std::max(o.width, 0.3f);
                const float half = 0.5f * (o.width + post);
                float low = o.at - half;
                if (low < taken + least) low = low < taken + 0.5f * least ? taken : taken + least;
                if (low + 2 * half > length - least) low = length - 2 * half;
                if (low < taken - 1e-4f) continue;
                if (low > taken + 1e-4f && low < taken + least - 1e-4f) low = taken;
                // no room for a post or a panel after it
                if (length - low - 2 * half < least) o.width += length - low - 2 * half;
                o.at = low + 0.5f * (o.width + post);
                taken = low + o.width + post;
                out.push_back(o);
            }
        }
        return out;
    }

    // From the middle of a post to that of the next, along a side.
    struct Bay {
        float from, to;
    };

    // What the openings leave of side `i`, whose posts are `post` thick, divided evenly into bays of
    // `most` at most.
    template<class Opening>
    std::vector<Bay> baysOf(const std::vector<Leg>& sides, std::size_t i, const std::vector<Opening>& openings, float post, float most) {

        std::vector<Bay> out;
        const auto divide = [&](float from, float to) {
            if (to - from < 1e-3f) return;
            const int n = std::max(1, static_cast<int>(std::ceil((to - from) / most - 1e-3f)));
            for (int k = 0; k < n; ++k) {
                const auto at = [&](int j) { return j == n ? to : from + (to - from) * static_cast<float>(j) / static_cast<float>(n); };
                out.push_back({at(k), at(k + 1)});
            }
        };
        float from = 0.f;
        for (const auto& o : openings) {
            if (o.side != static_cast<int>(i)) continue;
            const float half = 0.5f * (o.width + post);
            divide(from, o.at - half);
            from = o.at + half;
        }
        divide(from, sides[i].length);
        return out;
    }

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_STEELWORK_HPP
