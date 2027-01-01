#include "Skin.hpp"

#include "Holds.hpp"
#include "Shape.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <cstring>

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::gull;

namespace {

    using Piece = Shape::Piece;
    using eagle::mix;
    using eagle::radians;
    using eagle::ramp;
    using eagle::saturate;
    using eagle::square;
    using sdf::noise;

    constexpr int kSize = 1536;                            // texels to a side of the baked picture
    constexpr int kStrip = 192, kMargin = 6;               // the strip beside it, and what it keeps free at its edges
    constexpr float kCell = 1.6f;                          // mm; where it is finer, it is so by halves
    constexpr std::array<float, 2> kOff{0.22f, 1.60f};     // mm, how far thinning may move the skin at each level

    const Vector3 kWhite{0.86f, 0.865f, 0.87f}, kGrey{0.31f, 0.345f, 0.39f};
    const Vector3 kYellow{0.80f, 0.49f, 0.06f}, kRed{0.60f, 0.045f, 0.018f}, kHorn{0.74f, 0.62f, 0.34f}, kFlesh{0.67f, 0.37f, 0.31f}, kClaw{0.05f, 0.04f, 0.036f};

    struct Paint {
        Vector3 colour;
        float height, rough;// (mm)

        void over(const Vector3& c, float share) { colour = mix(colour, c, saturate(share)); }
        void turn(float share, float toHeight, float toRough) { height = mix(height, toHeight, saturate(share)), rough = mix(rough, toRough, saturate(share)); }
    };

    // ---------------------------------------------------------------- small feathers

    // The feather that is on top at a place, in rows that each lie over the one behind: `s` counts the rows from the bill back, and
    // `a` the feathers across. With `round` of them they close to a ring.
    struct Tile {
        float along = 1.f, across = 0.f, number = 0.5f;
    };
    Tile tileAt(float s, float a, int round, int seed) {
        constexpr float kLong = 2.7f, kHalf = 0.72f;
        const int last = static_cast<int>(std::floor(s));
        for (int row = last - 3; row <= last; ++row) {
            const float shift = (row & 1) ? 0.5f : 0.f;
            const int near = static_cast<int>(std::floor(a - shift));
            Tile best;
            float closest = 1.f;
            for (int k = near - 1; k <= near + 2; ++k) {
                const int of = round > 0 ? ((k % round) + round) % round : k;
                const auto h = sdf::detail::hash(row, of, 0, seed);
                const auto die = [&](int bits) { return static_cast<float>((h >> bits) & 255u) / 255.f; };
                const float u = (s - static_cast<float>(row) - 0.5f * (die(0) - 0.5f)) / (kLong * (0.9f + 0.2f * die(8)));
                const float v = (a - shift - static_cast<float>(k) - 0.36f * (die(16) - 0.5f) - 0.3f * (die(4) - 0.5f) * u) / kHalf;
                if (u < 0.f || u > 1.f) continue;
                const float wide = u < 0.55f ? 1.f : std::sqrt(1.f - square((u - 0.55f) / 0.45f)), in = std::abs(v) / std::max(wide, 1e-3f);
                if (in < closest) closest = in, best = {u, v, die(24)};
            }
            if (closest < 1.f) return best;
        }
        return {};
    }
    // How high it stands there, 0..1, lifting toward its tip, with barbs that leave its shaft at a slant.
    float raised(const Tile& t) {
        const float barb = std::sin(2.f * math::PI * (13.f * t.along - 3.2f * std::abs(t.across)));
        return t.along * (1.f - 0.25f * square(t.across)) + 0.035f * barb * ramp(0.2f, 0.7f, t.along) + 0.05f * std::exp(-square(t.across / 0.07f));
    }

    // ---------------------------------------------------------------- the painter

    class Painter {
    public:
        Painter(const Shape& shape, const GullRig& rig): shape_(shape), rig_(rig) {
            // The feathers are as large as the bird is thick.
            float s = 0.f;
            for (size_t i = 0; i < rows_.size(); ++i) {
                rows_[i] = s;
                s += 1.f / std::clamp(0.125f * radius(kFront - static_cast<float>(i)), 2.0f, 8.f);
            }
        }

        [[nodiscard]] Paint operator()(const Vector3& at, const Vector3& facing) const {
            const Vector3 p = Shape::home(at);
            switch (Shape::pieceAt(at)) {
                case Piece::Arm: return arm(p, facing);
                case Piece::Leg: return leg(p);
                default: return body(p);
            }
        }

    private:
        static constexpr float kFront = 265.f;// mm, where the rows of feathers begin
        const Shape& shape_;
        const GullRig& rig_;
        std::array<float, 480> rows_{};

        static float radius(float z) {
            const Vector3 up = gullTrunk(z / kMetre, 0.f), down = gullTrunk(z / kMetre, math::PI), side = gullTrunk(z / kMetre, 0.5f * math::PI);
            return 0.25f * kMetre * (up.y - down.y + 2.f * side.x);
        }
        [[nodiscard]] float rowAt(float z) const {
            const float at = std::clamp(kFront - z, 0.f, static_cast<float>(rows_.size()) - 1.001f);
            const auto i = static_cast<size_t>(at);
            return mix(rows_[i], rows_[i + 1], at - static_cast<float>(i));
        }

        // Grey over the back and between the wings, white before and behind.
        static float mantle(const Vector3& p, float angle) {
            const float z = p.z / kMetre, edge = 0.10f * noise(p * 0.075f, 3) + 0.06f * noise(p * 0.19f, 4);
            const float side = radians(76.f) * ramp(0.128f, 0.095f, z) * mix(0.55f, 1.f, ramp(-0.095f, -0.03f, z));
            return (1.f - ramp(-0.05f, 0.05f, angle - side + edge)) * ramp(-0.080f, -0.072f, z + 0.02f * edge) * (1.f - ramp(0.100f, 0.118f, z + 0.03f * edge));
        }

        static Paint plumage(const Tile& t, float grey, const Vector3& p, float high) {
            const float edge = ramp(0.80f, 1.f, t.along), tone = 1.f + 0.05f * (t.number - 0.5f) * (0.5f + grey) + 0.035f * edge - 0.05f * (1.f - ramp(0.1f, 0.6f, t.along));
            const Vector3 colour = mix(kWhite, kGrey, grey) * (tone * (1.f + 0.02f * noise(p * 0.13f, 5)));
            return {colour, high * raised(t), 0.74f + 0.05f * noise(p * 0.3f, 6)};
        }

        [[nodiscard]] Paint body(const Vector3& p) const {
            constexpr int kRound = 46;
            const float middle = 0.5f * kMetre * (gullTrunk(p.z / kMetre, 0.f).y + gullTrunk(p.z / kMetre, math::PI).y), angle = std::atan2(p.x, p.y - middle);
            const Tile t = tileAt(rowAt(p.z), angle / (2.f * math::PI) * kRound, kRound, 1);
            const float grey = mantle(p, std::abs(angle)), head = ramp(120.f, 190.f, p.z);
            // Those of the head are fine as silk.
            Paint out = plumage(t, grey, p, mix(mix(0.15f, 0.34f, grey), 0.05f, head));
            if (p.z > 180.f) face(out, p);
            return out;
        }

        void face(Paint& out, const Vector3& at) const {
            const Vector3 p(std::abs(at.x), at.y, at.z);
            const auto n = [&](float size, int seed) { return noise(at * (1.f / size), seed); };
            const Vector3 &gaze = shape_.gaze(), q = p - shape_.eye();
            const float far = q.length(), along = q.dot(gaze), ring = (q - gaze * along).length();

            // A little dusk before the eye and behind it.
            out.colour *= 1.f - 0.06f * std::exp(-(square((p.z - 224.f) / 8.f) + square((p.y - 32.f) / 3.5f))) - 0.10f * std::exp(-square((ring - 7.6f) / 1.3f)) * ramp(0.f, 2.f, along);

            // The bill: yellow, the hook paler, red at the angle of the keel.
            const float mouth = Shape::mouth(p.z), edge = Shape::billEdge(p.y) + 0.7f * n(1.1f, 7), lips = ramp(1.7f, 1.1f, std::abs(p.y - mouth) + 0.25f * n(1.5f, 8)) * ramp(223.5f, 226.f, p.z);
            const float bare = std::max(ramp(-0.35f, 0.35f, p.z - edge), p.z < 252.f ? lips : 0.f);
            if (bare > 0.f) {
                const float line = noise({p.z / 5.f, p.y / 0.7f, p.x / 3.f}, 9);
                Vector3 c = mix(kYellow, kHorn, 0.85f * ramp(283.f, 297.f, p.z)) * (1.f + 0.06f * n(4.f, 10) + 0.05f * line);
                c = mix(c, kYellow * 0.85f + kRed * 0.12f, 0.5f * ramp(250.f, 240.f, p.z));
                const float below = mouth - p.y;
                c = mix(c, kRed * (1.f + 0.15f * n(2.f, 11)), ramp(266.f, 270.f, p.z + 0.8f * n(3.f, 12)) * ramp(286.f, 281.f, p.z + 0.8f * n(3.f, 13)) * ramp(0.9f, 2.3f, below + 0.4f * n(2.f, 14)));
                out.over(c, bare);
                out.turn(bare, 0.022f * line, 0.30f + 0.06f * n(3.f, 16));
                // Stained along the cutting edge, dark between the lips and in the nostril.
                out.colour *= 1.f - 0.30f * std::exp(-square((p.y - mouth) / 0.8f)) * bare;
                out.over({0.07f, 0.03f, 0.015f}, ramp(0.38f, 0.12f, std::abs(p.y - mouth + 0.05f)) * ramp(225.f, 229.f, p.z) * ramp(298.f, 294.f, p.z));
                if (p.x > 2.f) out.over({0.05f, 0.03f, 0.015f}, ramp(0.95f, 0.55f, shape_.nostril(p)));
            }

            // The eye: a pale yellow iris in a ring of orange skin.
            if (far < kEyeRadius + 2.6f && along > 0.f) {
                const float skin = ramp(6.3f, 5.8f, ring + 0.15f * n(0.9f, 17));
                out.over(Vector3(0.78f, 0.33f, 0.05f) * (1.f + 0.12f * n(0.8f, 18)), skin);
                out.turn(skin, 0.05f * n(0.6f, 19), 0.42f);
                if (const float ball = ramp(kEyeRadius + 0.22f, kEyeRadius + 0.08f, far); ball > 0.f) {
                    const Vector3 up = eagle::unit(Vector3(0.f, 1.f, 0.f) - gaze * gaze.y), side = eagle::cross(up, gaze);
                    const float turn = std::atan2(q.dot(up), q.dot(side)), ray = noise({3.2f * std::cos(turn) * 3.f, 3.2f * std::sin(turn) * 3.f, ring * 0.4f}, 20);
                    Vector3 c = Vector3(0.74f, 0.62f, 0.25f) * (1.f + 0.16f * ray) * mix(0.82f, 1.f, ramp(1.9f, 2.9f, ring)) * mix(1.f, 0.45f, ramp(3.6f, 4.3f, ring));
                    c = mix(c, {0.004f, 0.004f, 0.005f}, ramp(2.05f, 1.85f, ring));
                    out.over(mix(c, {0.02f, 0.012f, 0.006f}, ramp(4.0f, 4.4f, ring)), ball);
                    out.turn(ball, 0.f, 0.05f);
                }
            }
        }

        // The large feathers lie over its hind part; before them the small coverts show.
        [[nodiscard]] Paint arm(const Vector3& p, const Vector3& facing) const {
            const float x = p.x / kMetre, back = kMetre * armFront(x) - p.z, over = ramp(-0.55f, -0.15f, facing.y);
            const Tile t = tileAt(back / 7.f + 0.02f * p.x, (p.x + 0.30f * back * ramp(300.f, 480.f, p.x)) / 8.5f, 0, facing.y > 0.f ? 21 : 22);
            return plumage(t, over * ramp(-0.5f, 1.8f, back + 0.8f * noise(p * 0.25f, 23)), p, 0.34f * ramp(0.f, 9.f, back));
        }

        [[nodiscard]] Paint leg(const Vector3& p) const {
            const auto n = [&](float size, int seed) { return noise(p * (1.f / size), seed); };
            const Vector3 &ankle = shape_.ankle(), &sole = shape_.sole();
            // The feathered thigh.
            const float trousers = ankle.y + 21.f + 2.2f * n(3.f, 30), cloth = ramp(-0.8f, 0.8f, p.y - trousers);
            if (cloth >= 1.f) {
                const Tile t = tileAt((ankle.y + 90.f - p.y) / 5.5f, std::atan2(p.x - ankle.x, p.z - ankle.z) / (2.f * math::PI) * 15.f, 15, 31);
                return plumage(t, 0.f, p, 0.12f);
            }
            // Skin of small round grains, with a row of plates down the front of the shank and over each toe.
            const auto grain = sdf::cells(p * (1.f / 1.35f), 32);
            const float gap = saturate((grain.next - grain.nearest) / 0.3f);
            float line = gap, high = 0.10f * gap, phase = -1.f;
            Paint out{kFlesh * (1.f + 0.05f * n(9.f, 33)), 0.f, 0.46f};
            if (p.y > sole.y + 1.f) {
                const float front = ramp(0.9f, 0.5f, std::abs(std::atan2(1.28f * (p.x - sole.x), p.z - sole.z)));
                if (p.y < ankle.y + 2.f && front > 0.f) phase = (p.y + 0.5f * std::abs(p.x - sole.x)) / 3.3f;
                if (phase != -1.f) {
                    const float f = phase - std::floor(phase), plate = ramp(0.f, 0.12f, f) * ramp(1.f, 0.9f, f);
                    line = mix(line, plate, front), high = mix(high, 0.20f * plate * (0.6f + 0.4f * f), front);
                }
                out.colour *= 1.f - 0.10f * std::exp(-square((p.y - ankle.y) / 7.f));
            } else {
                float near = 1e9f, toward = 0.f, toClaw = 0.f;
                for (const auto& t : shape_.toes()) {
                    const Vector3 way = t.tip - t.from;
                    const float a = saturate((p - t.from).dot(way) / way.dot(way)), d = (p - t.from - way * a).length();
                    if (d < near) near = d, toward = a * way.length();
                    if (const Vector3 past = p - t.tip; past.length() < 9.f) toClaw = std::max(toClaw, past.dot(eagle::unit(t.claw - t.tip)));
                }
                const float web = ramp(2.4f, 3.6f, near), top = ramp(-0.1f, 0.5f, p.y - (sole.y - 5.5f));
                const float f = toward / 2.3f - std::floor(toward / 2.3f), plate = ramp(0.f, 0.15f, f) * ramp(1.f, 0.88f, f);
                line = mix(mix(line, plate, top), 0.85f + 0.15f * gap, web), high = mix(mix(high, 0.16f * plate, top), 0.05f * gap, web);
                // The webs are thinner and redder, with folds that run out to their edge.
                const float turn = std::atan2(p.x - sole.x, p.z - sole.z);
                out.over(Vector3(0.70f, 0.35f, 0.28f) * (1.f + 0.05f * noise({turn * 30.f, 0.f, 0.f}, 34)), 0.8f * web);
                high += web * 0.10f * noise({turn * 26.f, 0.02f * (p.z - sole.z), 0.f}, 35);
                if (const float claw = ramp(1.9f, 2.5f, toClaw); claw > 0.f) {
                    out.over(kClaw * (1.f + 0.2f * n(1.f, 36)), claw);
                    out.rough = mix(out.rough, 0.30f, claw), line = mix(line, 1.f, claw), high = mix(high, 0.f, claw);
                }
            }
            out.colour *= mix(0.80f, 1.03f, line);
            out.height = high;
            if (cloth > 0.f) out.over(kWhite, cloth), out.turn(cloth, 0.1f, 0.75f);
            return out;
        }
    };

    // ---------------------------------------------------------------- the picture of a vane

    struct Vane {
        std::vector<std::array<unsigned char, 4>> colour, normals, surface;
    };
    Vane makeVane() {
        constexpr int kBarbs = 170;
        const auto inside = [](int column) { return (static_cast<float>(column - kMargin) + 0.5f) / (kStrip - 2 * kMargin) * 2.f - 1.f; };
        struct Look {
            float shade, height, shaft;
        };
        std::vector<Look> looks(static_cast<size_t>(kSize) * kStrip);
        ThreadPool::shared().parallelFor(0, kSize, [&](int row) {
            const float u = (static_cast<float>(row) + 0.5f) / kSize;
            for (int column = 0; column < kStrip; ++column) {
                const float v = std::clamp(inside(column), -1.f, 1.f), d = std::abs(v), barb = (u - 0.055f * d * (0.75f + 0.45f * d) + 1.f) * kBarbs, f = barb - std::floor(barb);
                const auto h = sdf::detail::hash(static_cast<int>(std::floor(barb)), v > 0.f ? 1 : 0, 0, 7);
                const float tone = static_cast<float>(h & 255u) / 255.f - 0.5f, thick = 0.050f * (1.f - 0.75f * u), shaft = ramp(1.25f * thick, 0.75f * thick, d);
                // Darker along the shaft and lighter along its rim, which is what tells one from the next.
                float shade = mix(0.93f, 1.f, ramp(0.f, 0.45f, d)) * (1.f + 0.09f * ramp(0.7f, 1.f, d)) * mix(0.90f, 1.f, ramp(0.f, 0.5f, u));
                shade *= 1.f + 0.07f * tone + 0.03f * (std::abs(f - 0.5f) < 0.25f ? 1.f : -1.f);
                looks[static_cast<size_t>(row) * kStrip + static_cast<size_t>(column)] = {mix(shade, 0.80f, 0.75f * shaft), (0.5f - std::abs(f - 0.5f)) * (1.f - shaft) + 1.5f * std::sqrt(saturate(1.f - square(d / (1.3f * thick)))), shaft};
            }
        });
        const auto byte = [](float x) { return static_cast<unsigned char>(saturate(x) * 255.f + 0.5f); };
        const auto coded = [](float x) { return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f; };
        Vane out;
        for (auto* picture : {&out.colour, &out.normals, &out.surface}) picture->resize(looks.size());
        ThreadPool::shared().parallelFor(0, kSize, [&](int row) {
            for (int column = 0; column < kStrip; ++column) {
                const auto at = [&](int i, int j) -> const Look& { return looks[static_cast<size_t>(std::clamp(i, 0, kSize - 1)) * kStrip + static_cast<size_t>(std::clamp(j, 0, kStrip - 1))]; };
                const size_t i = static_cast<size_t>(row) * kStrip + static_cast<size_t>(column);
                const Look& here = looks[i];
                const unsigned char c = byte(coded(here.shade / kVaneWhite));
                out.colour[i] = {c, c, c, 255};
                const Vector3 n = eagle::unit({0.35f * (at(row, column - 1).height - at(row, column + 1).height), 0.35f * (at(row - 1, column).height - at(row + 1, column).height), 1.f});
                out.normals[i] = {byte(0.5f + 0.5f * n.x), byte(0.5f + 0.5f * n.y), byte(0.5f + 0.5f * n.z), 255};
                out.surface[i] = {255, byte(mix(0.72f, 0.5f, here.shaft)), 0, 255};
            }
        });
        return out;
    }

    // The baked picture with the strip on its right.
    std::shared_ptr<DataTexture> beside(const DataTexture& baked, const std::vector<std::array<unsigned char, 4>>& strip) {
        const auto& from = baked.image().data<unsigned char>();
        constexpr size_t wide = kSize + kStrip;
        std::vector<unsigned char> pixels(4 * wide * kSize);
        for (size_t row = 0; row < kSize; ++row) {
            std::memcpy(&pixels[4 * row * wide], &from[4 * row * kSize], 4 * kSize);
            std::memcpy(&pixels[4 * (row * wide + kSize)], &strip[row * kStrip], 4 * kStrip);
        }
        auto out = DataTexture::create(ImageData(std::move(pixels)), static_cast<unsigned int>(wide), static_cast<unsigned int>(kSize));
        out->colorSpace = baked.colorSpace;
        out->magFilter = baked.magFilter, out->minFilter = baked.minFilter, out->generateMipmaps = baked.generateMipmaps;
        out->wrapS = baked.wrapS, out->wrapT = baked.wrapT;
        out->anisotropy = 4;
        out->needsUpdate();
        return out;
    }

    // ---------------------------------------------------------------- the mesh

    // Gives the vertices of the sculpture their places on the bird (m) and their bones.
    void dress(BufferGeometry& g, const GullRig& rig, const std::vector<Vector3>& at) {
        std::vector<float> place(3 * at.size()), bone(4 * at.size(), 0.f), weight(4 * at.size(), 0.f);
        ThreadPool::shared().parallelFor(0, static_cast<int>(at.size()), [&](int i) {
            const auto v = static_cast<size_t>(i);
            const Vector3 p = Shape::home(at[v]) * (1.f / kMetre);
            place[3 * v] = p.x, place[3 * v + 1] = p.y, place[3 * v + 2] = p.z;
            const Piece piece = Shape::pieceAt(at[v]);
            const Hold h = piece == Piece::Arm ? alongArm(rig, p) : piece == Piece::Leg ? alongLeg(rig, p) : alongTrunk(p.z);
            float all = 0.f;
            for (const auto& [b, w] : h) all += w;
            for (size_t k = 0; k < 4; ++k) {
                if (h[k].second > 0.f) bone[4 * v + k] = static_cast<float>(h[k].first), weight[4 * v + k] = h[k].second / all;
            }
        }, 1024);
        g.setAttribute("position", FloatBufferAttribute::create(std::move(place), 3));
        g.setAttribute("skinIndex", FloatBufferAttribute::create(std::move(bone), 4));
        g.setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weight), 4));
    }

    // Thinning spares what is small, but not as much as the pictures do; the arm is nearly all under feathers.
    std::vector<float> worth(const sdf::Parts& solid, const std::vector<Vector3>& at) {
        auto out = solid.detail(at);
        for (size_t i = 0; i < out.size(); ++i) {
            const Piece piece = Shape::pieceAt(at[i]);
            out[i] = piece == Piece::Arm ? 0.4f : std::sqrt(out[i]);
            if (piece == Piece::Body) out[i] *= 1.f + 0.9f * ramp(90.f, 140.f, at[i].z) * ramp(250.f, 225.f, at[i].z);// the outline of neck and head
        }
        return out;
    }

    std::vector<Vector3> placesOf(const BufferGeometry& g) {
        const auto& at = g.getAttribute<float>("position")->array();
        std::vector<Vector3> out;
        for (size_t i = 0; i < at.size(); i += 3) out.emplace_back(at[i], at[i + 1], at[i + 2]);
        return out;
    }

    // With the right leg and the right arm, which are the left ones in a mirror and show the same of the pictures.
    std::shared_ptr<BufferGeometry> whole(const BufferGeometry& g) {
        const auto take = [&](const char* name) { return g.getAttribute<float>(name)->array(); };
        auto at = take("position"), facing = take("normal"), uv = take("uv"), bone = take("skinIndex"), weight = take("skinWeight");
        std::vector<unsigned int> index(g.getIndex()->array().begin(), g.getIndex()->array().end());
        constexpr unsigned int kNone = ~0u;
        std::vector<unsigned int> twin(at.size() / 3, kNone);
        for (size_t i = 0, n = index.size(); i < n; i += 3) {
            const bool limb = std::ranges::any_of(std::array{0, 1, 2}, [&](int k) {
                const size_t v = index[i + static_cast<size_t>(k)];
                for (size_t c = 4 * v; c < 4 * v + 4; ++c) {
                    if (weight[c] > 0.f && static_cast<int>(bone[c]) >= GullRig::TibiaLeft) return true;
                }
                return false;
            });
            if (!limb) continue;
            for (const size_t k : {size_t(0), size_t(2), size_t(1)}) {
                const size_t v = index[i + k];
                if (twin[v] == kNone) {
                    twin[v] = static_cast<unsigned int>(at.size() / 3);
                    at.insert(at.end(), {-at[3 * v], at[3 * v + 1], at[3 * v + 2]});
                    facing.insert(facing.end(), {-facing[3 * v], facing[3 * v + 1], facing[3 * v + 2]});
                    uv.insert(uv.end(), {uv[2 * v], uv[2 * v + 1]});
                    for (size_t c = 4 * v; c < 4 * v + 4; ++c) {
                        bone.push_back(weight[c] > 0.f ? static_cast<float>(otherSide(static_cast<int>(bone[c]))) : 0.f);
                        weight.push_back(weight[c]);
                    }
                }
                index.push_back(twin[v]);
            }
        }
        auto out = BufferGeometry::create();
        out->setAttribute("position", FloatBufferAttribute::create(std::move(at), 3));
        out->setAttribute("normal", FloatBufferAttribute::create(std::move(facing), 3));
        out->setAttribute("uv", FloatBufferAttribute::create(std::move(uv), 2));
        out->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(bone), 4));
        out->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weight), 4));
        out->setIndex(index);
        return out;
    }

}// namespace

Vector2 gull::onVane(float along, float across) {
    return {(kSize + kMargin + (kStrip - 2 * kMargin) * (0.5f + 0.5f * across)) / (kSize + kStrip), mix(0.002f, 0.998f, along)};
}

Skin gull::makeSkin(const GullRig& rig) {

    const Shape shape(rig);
    const auto& solid = shape.solid();
    const auto sculpt = sdf::mesh(solid, shape.box(), kCell);
    const auto detailed = sculpt.geometry();
    Skin out;
    out.made = sculpt.index.size() / 3;

    // In as few triangles as do, without normals: those come with the picture.
    auto light = BufferGeometry::create();
    light->setIndex(sculpt.index);
    dress(*light, rig, sculpt.positions);
    light->setIndex(thinnedInPoses(*light, rig, kOff[0] / kMetre, worth(solid, sculpt.positions)));
    {
        // The unwrap and the bake are done where the parts lie apart.
        std::vector<float> places;
        places.reserve(3 * sculpt.positions.size());
        for (const auto& p : sculpt.positions) places.insert(places.end(), {p.x, p.y, p.z});
        light->setAttribute("position", FloatBufferAttribute::create(std::move(places), 3));
    }
    light = thinGeometry(*light, 0.f);
    light->computeVertexNormals();
    light = unwrap(*light, {.size = kSize, .detail = solid.detail(placesOf(*light))}).geometry;

    // ---- the pictures
    const Painter painter(shape, rig);
    const Bake bake(*light, kSize);
    const auto spots = bake.onto(*detailed, 1.2f);
    const auto open = spots.interpolate(sdf::occlusion([&](const Vector3* p, float* d, std::size_t n) { solid(p, d, n); }, sculpt.positions, sculpt.normals, 14.f), 1);
    const size_t count = spots.positions.size();
    std::vector<float> colour(3 * count), heights(count), surface(3 * count, 0.f);
    ThreadPool::shared().parallelFor(0, static_cast<int>(count), [&](int i) {
        const auto k = static_cast<size_t>(i);
        const Paint p = painter(spots.positions[k], spots.normals[k]);
        colour[3 * k] = saturate(p.colour.x), colour[3 * k + 1] = saturate(p.colour.y), colour[3 * k + 2] = saturate(p.colour.z);
        heights[k] = p.height;
        surface[3 * k] = saturate(open[k]), surface[3 * k + 1] = std::clamp(p.rough, 0.04f, 1.f);
    }, 1024);
    const Vane vane = makeVane();
    out.colour = beside(*bake.texture(colour, 3, true), vane.colour);
    out.normals = beside(*bake.normalMap(bake.relief(heights, spots.positions, spots.normals)), vane.normals);
    out.surface = beside(*bake.texture(surface, 3, false), vane.surface);

    // ---- on the bird
    const auto apart = placesOf(*light);
    const auto detail = worth(solid, apart);
    dress(*light, rig, apart);
    auto uv = light->getAttribute<float>("uv")->array();
    for (size_t i = 0; i < uv.size(); i += 2) uv[i] *= static_cast<float>(kSize) / (kSize + kStrip);
    light->setAttribute("uv", FloatBufferAttribute::create(std::move(uv), 2));
    out.levels[0] = whole(*light);
    light->setIndex(thinnedInPoses(*light, rig, kOff[1] / kMetre, detail));
    out.levels[1] = whole(*thinGeometry(*light, 0.f));
    return out;
}
