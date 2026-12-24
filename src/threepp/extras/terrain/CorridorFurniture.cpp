// What the guardrails and the signs of Corridors look like; CorridorSides.cpp says where they stand. The faces of the
// signs are drawn here, after the pictures in the Norwegian handbook 050.

#include "CorridorSurface.hpp"
#include "CorridorsImpl.hpp"

#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/core/Shape.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <map>
#include <string>
#include <tuple>

using namespace threepp;
using namespace threepp::terrain;

std::shared_ptr<MeshStandardMaterial> terrain::galvanisedSteel() {

    constexpr int n = 256, cells = 40;// to the metre
    std::vector<unsigned char> px(n * n * 4, 255);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const float fx = static_cast<float>(x * cells) / n, fy = static_cast<float>(y * cells) / n;
            const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
            float nearest = 9.f, tone = 0;
            for (int j = iy - 1; j <= iy + 1; ++j) {
                for (int i = ix - 1; i <= ix + 1; ++i) {
                    const int wi = (i + cells) % cells, wj = (j + cells) % cells;
                    const float dx = static_cast<float>(i) + noise::hash2(wi, wj, 5u) - fx, dy = static_cast<float>(j) + noise::hash2(wi, wj, 6u) - fy;
                    if (const float d = dx * dx + dy * dy; d < nearest) {
                        nearest = d;
                        tone = noise::hash2(wi, wj, 7u);
                    }
                }
            }
            const float v = 0.70f + 0.06f * (tone - 0.5f) + 0.03f * (noise::hash2(x, y, 8u) - 0.5f);
            px[(y * n + x) * 4] = noise::toByte(v);
            px[(y * n + x) * 4 + 1] = noise::toByte(v + 0.006f);
            px[(y * n + x) * 4 + 2] = noise::toByte(v + 0.012f);
        }
    }
    auto t = DataTexture::create(ImageData{std::move(px)}, n, n);
    texgen::finishTexture(t, true, true, 8);
    auto m = MeshStandardMaterial::create();
    m->map = t;
    m->metalness = 0.55f;
    m->roughness = 0.5f;
    return m;
}

std::shared_ptr<MeshStandardMaterial> terrain::weatheredWood() {

    constexpr int w = 64, h = 256;
    std::vector<unsigned char> px(w * h * 4, 255);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const auto streak = [&](int across, int along, unsigned int seed) {
                const float fy = static_cast<float>(y) * static_cast<float>(along) / h;
                const int iy = static_cast<int>(fy), ix = x * across / w;
                return mix(noise::hash2(ix, iy, seed), noise::hash2(ix, (iy + 1) % along, seed), fy - static_cast<float>(iy));
            };
            const float g = 0.5f * streak(64, 8, 3u) + 0.3f * streak(21, 4, 5u) + 0.2f * streak(64, 64, 7u);
            const std::array<float, 3> c = {0.33f + 0.20f * g, 0.29f + 0.19f * g, 0.24f + 0.18f * g};
            for (int k = 0; k < 3; ++k) px[(y * w + x) * 4 + k] = noise::toByte(c[k]);
        }
    }
    auto t = DataTexture::create(ImageData{std::move(px)}, w, h);
    t->colorSpace = ColorSpace::sRGB;
    t->magFilter = Filter::Linear;
    t->minFilter = Filter::LinearMipmapLinear;
    t->generateMipmaps = true;
    t->anisotropy = 8;
    t->wrapS = t->wrapT = TextureWrapping::Repeat;
    auto m = MeshStandardMaterial::create();
    m->map = t;
    m->roughness = 0.95f;
    return m;
}

namespace {

    using Outline = std::vector<Vector2>;
    using Rgb = std::array<float, 3>;

    // ── a guardrail's beam ──────────────────────────────────────────────────

    // The sheet, from its upper edge to its lower one: how high above its middle, and how far towards the road.
    struct Profile {
        static constexpr float kThick = 0.004f;
        std::vector<Vector2> at, normal;// x towards the road, y up
        std::vector<float> run;

        Profile() {
            const std::array<Vector2, 11> half{{{0.020f, 0.155f}, {0.030f, 0.150f}, {0.066f, 0.126f}, {0.077f, 0.117f}, {0.081f, 0.106f}, {0.081f, 0.091f},
                                                {0.077f, 0.080f}, {0.066f, 0.070f}, {0.014f, 0.036f}, {0.004f, 0.027f}, {0.f, 0.015f}}};
            for (const auto& p : half) at.push_back(p);
            for (auto p = half.rbegin(); p != half.rend(); ++p) at.emplace_back(p->x, -p->y);
            const int n = static_cast<int>(at.size());
            for (int i = 0; i < n; ++i) {
                const Vector2 &a = at[std::max(i - 1, 0)], &b = at[std::min(i + 1, n - 1)];
                const float dx = b.x - a.x, dy = b.y - a.y, l = std::hypot(dx, dy);
                normal.emplace_back(-dy / l, dx / l);// going down, the road is on the left
                run.push_back(i == 0 ? 0.f : run.back() + std::hypot(at[i].x - at[i - 1].x, at[i].y - at[i - 1].y));
            }
        }

        // Where it is and how it leans so high up.
        [[nodiscard]] std::pair<float, Vector2> level(float y) const {
            std::size_t i = 1;
            while (i + 1 < at.size() && at[i].y > y) ++i;
            const float t = std::clamp((at[i - 1].y - y) / (at[i - 1].y - at[i].y), 0.f, 1.f);
            Vector2 n(mix(normal[i - 1].x, normal[i].x, t), mix(normal[i - 1].y, normal[i].y, t));
            const float l = std::hypot(n.x, n.y);
            return {mix(at[i - 1].x, at[i].x, t), Vector2(n.x / l, n.y / l)};
        }
    };

    // A flat box between two levels, for a post: its corners in the plane, anticlockwise from above.
    void column(Surface& to, const Outline& outline, const Vector3& foot, const Vector3& u, const Vector3& v, float low, float high) {
        const int n = static_cast<int>(outline.size());
        const auto at = [&](int i, float y) {
            const auto& p = outline[(i + n) % n];
            return Vector3(foot.x + u.x * p.x + v.x * p.y, y, foot.z + u.z * p.x + v.z * p.y);
        };
        const float up = u.z * v.x - u.x * v.z;// whether u to v is anticlockwise from above
        float run = 0;
        for (int i = 0; i < n; ++i) {
            const Vector3 a = at(i, low), b = at(i + 1, low);
            Vector3 normal(-(b.z - a.z), 0, b.x - a.x);
            if (up < 0.f) normal.multiplyScalar(-1.f);
            const float wide = normal.length();
            normal.normalize();
            const auto k = to.add(a, normal, run, low);
            to.add(b, normal, run + wide, low);
            to.add(at(i + 1, high), normal, run + wide, high);
            to.add(at(i, high), normal, run, high);
            run += wide;
            if (up > 0.f) {
                to.face(k, k + 1, k + 2);
                to.face(k, k + 2, k + 3);
            } else {
                to.face(k, k + 2, k + 1);
                to.face(k, k + 3, k + 2);
            }
        }
    }

    // The round head of a bolt.
    void bolt(Surface& to, const Vector3& at, const Vector3& out, const Vector3& along) {
        Vector3 across = out;
        across.cross(along).normalize();
        Vector3 with = across;
        with.cross(out).normalize();
        constexpr int kSides = 8;
        constexpr std::array<std::pair<float, float>, 3> kRings{{{0.017f, 0.f}, {0.014f, 0.007f}, {0.006f, 0.011f}}};
        unsigned int before = 0;
        for (std::size_t r = 0; r < kRings.size(); ++r) {
            const auto [radius, high] = kRings[r];
            const auto first = static_cast<unsigned int>(to.position.size() / 3);
            for (int i = 0; i < kSides; ++i) {
                const float a = math::TWO_PI * static_cast<float>(i) / kSides;
                const Vector3 side = with * std::cos(a) + across * std::sin(a);
                const float lean = r == 0 ? 0.2f : r == 1 ? 0.7f : 0.95f;
                Vector3 n = side * std::sqrt(1.f - lean * lean) + out * lean;
                to.add(at + side * radius + out * high, n, 0.5f, 0.5f);
            }
            for (unsigned int i = 0; i < kSides; ++i) {
                const unsigned int j = (i + 1) % kSides;
                if (r > 0) {
                    to.face(before + i, before + j, first + j);
                    to.face(before + i, first + j, first + i);
                }
                if (r + 1 == kRings.size() && i > 0 && i + 1 < kSides) to.face(first, first + i, first + i + 1);
            }
            before = first;
        }
    }

    // ── drawing a sign's face ───────────────────────────────────────────────

    // In units of the sign's width, y up, the middle at 0.
    class Picture {

    public:
        Picture(float width, float height, const Rgb& ground)
            : width_(width), height_(height), px_(static_cast<std::size_t>(kSize) * kSize, ground) {}

        // Everything within the loops, those within others being holes, and `grow` further out.
        void fill(const std::vector<Outline>& loops, const Rgb& colour, float grow = 0.f) {
            float x0 = 9.f, x1 = -9.f, y0 = 9.f, y1 = -9.f;
            for (const auto& l : loops) {
                for (const auto& p : l) {
                    x0 = std::min(x0, p.x);
                    x1 = std::max(x1, p.x);
                    y0 = std::min(y0, p.y);
                    y1 = std::max(y1, p.y);
                }
            }
            const float pixel = height_ / kSize, reach = grow + 2.f * pixel;
            ThreadPool::shared().parallelFor(0, kSize, [&](int j) {
                const float y = ((static_cast<float>(j) + 0.5f) / kSize - 0.5f) * height_;
                if (y < y0 - reach || y > y1 + reach) return;
                for (int i = 0; i < kSize; ++i) {
                    const float x = ((static_cast<float>(i) + 0.5f) / kSize - 0.5f) * width_;
                    if (x < x0 - reach || x > x1 + reach) continue;
                    float near = 1e9f;
                    bool in = false;
                    for (const auto& l : loops) {
                        for (std::size_t a = 0, b = l.size() - 1; a < l.size(); b = a++) {
                            const Vector2 &p = l[a], &q = l[b];
                            const float ex = q.x - p.x, ey = q.y - p.y, wx = x - p.x, wy = y - p.y;
                            const float t = std::clamp((wx * ex + wy * ey) / std::max(ex * ex + ey * ey, 1e-12f), 0.f, 1.f);
                            near = std::min(near, (wx - ex * t) * (wx - ex * t) + (wy - ey * t) * (wy - ey * t));
                            if ((p.y > y) != (q.y > y) && x < (q.x - p.x) * (y - p.y) / (q.y - p.y) + p.x) in = !in;
                        }
                    }
                    const float out = (in ? -std::sqrt(near) : std::sqrt(near)) - grow, k = std::clamp(0.5f - out / pixel, 0.f, 1.f);
                    auto& to = px_[static_cast<std::size_t>(j) * kSize + i];
                    for (int c = 0; c < 3; ++c) to[c] = mix(to[c], colour[c], k);
                }
            });
        }

        // A line of dots of so great a radius: arms and legs.
        void limb(const Outline& path, const Rgb& colour, float radius) {
            for (std::size_t i = 1; i < path.size(); ++i) fill({{path[i - 1], path[i]}}, colour, radius);
        }

        [[nodiscard]] std::shared_ptr<Texture> texture() const {
            std::vector<unsigned char> px(px_.size() * 4, 255);
            for (std::size_t i = 0; i < px_.size(); ++i) {
                for (int c = 0; c < 3; ++c) px[4 * i + c] = noise::toByte(px_[i][c]);
            }
            auto t = DataTexture::create(ImageData{std::move(px)}, kSize, kSize);
            texgen::finishTexture(t, true, false, 16);
            return t;
        }

    private:
        static constexpr int kSize = 512;
        float width_, height_;
        std::vector<Rgb> px_;
    };

    constexpr Rgb kRed{0.74f, 0.06f, 0.10f}, kBlue{0.0f, 0.24f, 0.58f}, kYellow{0.98f, 0.76f, 0.05f}, kWhite{0.93f, 0.93f, 0.92f}, kBlack{0.03f, 0.03f, 0.035f};

    Outline regular(int sides, float radius, float turn) {
        Outline out;
        for (int i = 0; i < sides; ++i) {
            const float a = turn + math::TWO_PI * static_cast<float>(i) / static_cast<float>(sides);
            out.emplace_back(radius * std::cos(a), radius * std::sin(a));
        }
        return out;
    }

    // An anticlockwise convex loop drawn in by `in`, its corners rounded.
    Outline within(const Outline& loop, float in, float round = 0.f) {
        const int n = static_cast<int>(loop.size());
        Outline out;
        for (int i = 0; i < n; ++i) {
            const Vector2 &a = loop[(i + n - 1) % n], &b = loop[i], &c = loop[(i + 1) % n];
            const float g = std::atan2(b.y - a.y, b.x - a.x), h = std::atan2(c.y - b.y, c.x - b.x);
            const float turn = h - g + (h < g ? math::TWO_PI : 0.f), half = 0.5f * turn, way = g + half + 0.5f * math::PI;
            const float back = (in + round) / std::cos(half);
            const float cx = b.x + back * std::cos(way), cy = b.y + back * std::sin(way);
            const int steps = round > 0.f ? std::max(2, static_cast<int>(turn / 0.2f)) : 0;
            for (int k = 0; k <= steps; ++k) {
                const float at = g - 0.5f * math::PI + (steps > 0 ? turn * static_cast<float>(k) / static_cast<float>(steps) : 0.f);
                out.emplace_back(cx + round * std::cos(at), cy + round * std::sin(at));
            }
        }
        return out;
    }

    // A line as wide as 2 * half from the first point to the last, with a head on it.
    Outline arrow(const Outline& path, float half, float headHalf, float headLong) {
        Outline left, right;
        for (std::size_t i = 0; i < path.size(); ++i) {
            const Vector2 &a = path[i == 0 ? 0 : i - 1], &b = path[std::min(i + 1, path.size() - 1)];
            const float l = std::hypot(b.x - a.x, b.y - a.y), nx = -(b.y - a.y) / l, ny = (b.x - a.x) / l;
            left.emplace_back(path[i].x + nx * half, path[i].y + ny * half);
            right.emplace_back(path[i].x - nx * half, path[i].y - ny * half);
            if (i + 1 == path.size()) {
                left.emplace_back(path[i].x + nx * headHalf, path[i].y + ny * headHalf);
                left.emplace_back(path[i].x + ny * headLong, path[i].y - nx * headLong);
                left.emplace_back(path[i].x - nx * headHalf, path[i].y - ny * headHalf);
            }
        }
        left.insert(left.end(), right.rbegin(), right.rend());
        return left;
    }

    // On from the path's end, straight or round to a new direction (angles anticlockwise from the right).
    void bend(Outline& path, float from, float to, float radius) {
        const Vector2 at = path.back();
        const float side = to > from ? 1.f : -1.f, cx = at.x - side * radius * std::sin(from), cy = at.y + side * radius * std::cos(from);
        for (int i = 1; i <= 12; ++i) {
            const float a = mix(from, to, static_cast<float>(i) / 12.f);
            path.emplace_back(cx + side * radius * std::sin(a), cy - side * radius * std::cos(a));
        }
    }

    Outline mirrored(Outline loop) {
        for (auto& p : loop) p.x = -p.x;
        std::reverse(loop.begin(), loop.end());
        return loop;
    }

    // Letters so high, in the middle.
    std::vector<Outline> letters(const std::string& text, float high, float squeeze = 1.f) {
        static const Font font = FontLoader().defaultFont();
        std::vector<Outline> out;
        for (const auto& shape : font.generateShapes(text, 1.f)) {
            const auto parts = shape.extractPoints(8);
            out.push_back(parts.shape);
            for (const auto& hole : parts.holes) out.push_back(hole);
        }
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (const auto& l : out) {
            for (const auto& p : l) {
                x0 = std::min(x0, p.x);
                x1 = std::max(x1, p.x);
                y0 = std::min(y0, p.y);
                y1 = std::max(y1, p.y);
            }
        }
        const float k = high / (y1 - y0);
        for (auto& l : out) {
            for (auto& p : l) p.set((p.x - 0.5f * (x0 + x1)) * k * squeeze, (p.y - 0.5f * (y0 + y1)) * k);
        }
        return out;
    }

    // One who walks over the stripes of a crossing.
    void walker(Picture& to, bool left) {
        const auto way = [&](Outline l) { return left ? mirrored(std::move(l)) : l; };
        const auto person = [&](const Rgb& colour, float more) {
            Outline head = regular(24, 0.045f, 0.f);
            for (auto& p : head) p.set(p.x + 0.012f, p.y + 0.215f);
            to.fill({way(head)}, colour, more);
            to.fill({way({{-0.040f, -0.055f}, {0.036f, -0.055f}, {0.044f, 0.135f}, {-0.044f, 0.135f}})}, colour, 0.014f + more);
            to.limb(way({{0.040f, 0.125f}, {0.078f, 0.045f}, {0.108f, -0.030f}}), colour, 0.017f + more);
            to.limb(way({{-0.040f, 0.125f}, {-0.082f, 0.040f}, {-0.072f, -0.045f}}), colour, 0.017f + more);
            to.limb(way({{0.016f, -0.055f}, {0.060f, -0.175f}, {0.082f, -0.305f}, {0.115f, -0.310f}}), colour, 0.024f + more);
            to.limb(way({{-0.014f, -0.055f}, {-0.034f, -0.185f}, {-0.102f, -0.290f}, {-0.078f, -0.315f}}), colour, 0.024f + more);
        };
        person(kWhite, 0.014f);
        person(kBlack, 0.f);
    }

    // A sign's face and its outline, in units of its width.
    struct Plate {
        Outline outline;
        std::shared_ptr<Texture> face;
    };

    const Outline kUpright{{-0.5f, -0.4330f}, {0.5f, -0.4330f}, {0.f, 0.4330f}};// a triangle with sides of 1

    Outline box(float w, float h) { return {{-0.5f * w, -0.5f * h}, {0.5f * w, -0.5f * h}, {0.5f * w, 0.5f * h}, {-0.5f * w, 0.5f * h}}; }

    Plate plateOf(Sign sign, int speed, bool turned) {
        switch (sign) {
            case Sign::BendRight:
            case Sign::BendLeft:
            case Sign::BendsRight:
            case Sign::BendsLeft: {
                Picture p(1.f, 0.866f, kRed);
                p.fill({within(kUpright, 0.1f)}, kWhite);
                constexpr float up = 0.5f * math::PI;
                Outline path;
                if (sign == Sign::BendRight || sign == Sign::BendLeft) {
                    path = {{-0.127f, -0.303f}, {-0.127f, -0.168f}};
                    bend(path, up, 0.34f, 0.19f);
                } else {// first to the left
                    path = {{0.110f, -0.303f}, {0.110f, -0.175f}};
                    bend(path, up, up + 1.4f, 0.075f);
                    path.emplace_back(path.back().x - 0.045f * std::sin(1.4f), path.back().y + 0.045f * std::cos(1.4f));
                    bend(path, up + 1.4f, up, 0.075f);
                    path.emplace_back(path.back().x, path.back().y + 0.02f);
                }
                const Outline a = arrow(path, 0.036f, 0.078f, 0.115f);
                p.fill({sign == Sign::BendLeft || sign == Sign::BendsRight ? mirrored(a) : a}, kBlack);
                return {within(kUpright, 0.f, 1.f / 30.f), p.texture()};
            }
            case Sign::GiveWay: {
                Outline down = kUpright;
                for (auto& v : down) v.set(-v.x, -v.y);
                Picture p(1.f, 0.866f, kRed);
                p.fill({within(down, 0.105f)}, kWhite);
                return {within(down, 0.f, 1.f / 30.f), p.texture()};
            }
            case Sign::Stop: {
                const Outline eight = regular(8, 0.5f / std::cos(math::PI / 8.f), math::PI / 8.f);
                Picture p(1.f, 1.f, kWhite);
                p.fill({within(eight, 0.03f)}, kRed);
                p.fill(letters("STOP", 0.31f, 0.86f), kWhite);
                return {within(eight, 0.f, 0.02f), p.texture()};
            }
            case Sign::Priority: {// a square on its corner; the width is its diagonal
                const Outline outer = regular(4, 0.5f, 0.f);
                Picture p(1.f, 1.f, kBlack);
                p.fill({within(outer, 0.022f, 0.02f)}, kWhite);
                p.fill({within(outer, 0.118f)}, kBlack);
                p.fill({within(outer, 0.134f)}, kYellow);
                return {within(outer, 0.f, 0.035f), p.texture()};
            }
            case Sign::Roundabout: {
                Picture p(1.f, 1.f, kWhite);
                p.fill({regular(96, 0.487f, 0.f)}, kBlue);
                for (int k = 0; k < 3; ++k) {
                    const float from = math::TWO_PI * static_cast<float>(k) / 3.f - 0.5f * math::PI;
                    Outline path;
                    for (int i = 0; i <= 16; ++i) {
                        const float a = from + 1.38f * static_cast<float>(i) / 16.f;
                        path.emplace_back(0.262f * std::cos(a), 0.262f * std::sin(a));
                    }
                    p.fill({arrow(path, 0.043f, 0.098f, 0.135f)}, kWhite);
                }
                return {regular(48, 0.5f, 0.f), p.texture()};
            }
            case Sign::Crossing: {
                Picture p(1.f, 1.f, kWhite);
                p.fill({within(box(1.f, 1.f), 0.02f, 0.03f)}, kBlue);
                p.fill({{{-0.455f, -0.392f}, {0.455f, -0.392f}, {0.f, 0.397f}}}, kWhite);
                for (int k = -2; k <= 2; ++k) {
                    const float x = 0.152f * static_cast<float>(k);
                    p.fill({{{1.16f * x - 0.045f, -0.366f}, {1.16f * x + 0.045f, -0.366f}, {0.9f * x + 0.036f, -0.225f}, {0.9f * x - 0.036f, -0.225f}}}, kBlack);
                }
                walker(p, !turned);
                return {within(box(1.f, 1.f), 0.f, 0.045f), p.texture()};
            }
            case Sign::SpeedLimit: {
                Picture p(1.f, 1.f, kRed);
                p.fill({regular(96, 0.395f, 0.f)}, kWhite);
                const auto text = std::to_string(speed);
                p.fill(letters(text, text.size() > 2 ? 0.30f : 0.37f, text.size() > 2 ? 0.78f : 0.92f), kBlack);
                return {regular(48, 0.5f, 0.f), p.texture()};
            }
            default: {// the arrows round a bend
                const float high = 0.945f;
                Picture p(1.f, high, kBlack);
                Outline chevron{{-0.46f, -0.5f * high}, {0.02f, -0.5f * high}, {0.46f, 0.f}, {0.02f, 0.5f * high}, {-0.46f, 0.5f * high}, {-0.02f, 0.f}};
                p.fill({sign == Sign::ArrowRight ? chevron : mirrored(chevron)}, kYellow);
                return {within(box(1.f, high), 0.f, 0.03f), p.texture()};
            }
        }
    }

}// namespace

std::shared_ptr<Group> Corridors::Impl::buildRails() const {

    const auto& all = rails();
    if (all.empty()) return nullptr;
    auto group = Group::create();
    group->name = "guardrails";
    const auto material = galvanisedSteel();
    const Profile profile;
    const auto rows = static_cast<unsigned int>(profile.at.size());

    std::vector<Surface> made(all.size());
    ThreadPool::shared().parallelFor(0, static_cast<int>(all.size()), [&](int r) {
        const Rail& rail = all[r];
        Surface& to = made[r];
        const auto& line = rail.line;
        const int n = static_cast<int>(line.size()) - 1;// four to a beam
        const auto way = [&](int i) {
            const auto& a = i > 0 ? line[i - 1] : rail.closed ? line[n - 1] : line[0];
            const auto& b = i < n ? line[i + 1] : rail.closed ? line[1] : line[n];
            return (b - a).normalize();
        };
        // The road is on the left of the line.
        const auto towards = [](const Vector3& t) { return Vector3(t.z, 0, -t.x).normalize(); };

        for (int beam = 0; beam < n / 4; ++beam) {
            // As few pieces as the bend it follows lets it.
            const int i0 = 4 * beam;
            const Vector3 chord = (line[i0] + line[i0 + 4]) * 0.5f - line[i0 + 2];
            const int step = chord.length() < 0.006f ? 4 : chord.length() < 0.03f ? 2 : 1;

            // Each lies over the start of the next, and by the thickness of the sheet nearer the road there.
            std::vector<std::tuple<Vector3, Vector3, float, float>> rings;
            const auto ring = [&](const Vector3& p, const Vector3& t, float along) {
                rings.emplace_back(p, t, 0.0045f * along, (static_cast<float>(beam) + along) * kRailBeam);
            };
            for (int i = 0; i <= 4; i += step) {
                const Vector3 t = way(i0 + i), &p = line[i0 + i];
                const bool first = i == 0 && (beam > 0 || rail.closed), last = i == 4 && (beam + 1 < n / 4 || rail.closed);
                ring(first ? p - t * 0.16f : last ? p + t * 0.16f : p, t, 0.25f * static_cast<float>(i));
            }
            for (const bool front : {true, false}) {
                unsigned int before = 0;
                for (std::size_t k = 0; k < rings.size(); ++k) {
                    const auto& [p, t, out, u] = rings[k];
                    const Vector3 near = towards(t);
                    Vector3 up = near;
                    up.cross(t);// level across, along with the grade
                    if (up.y < 0.f) up.multiplyScalar(-1.f);
                    const auto first = static_cast<unsigned int>(to.position.size() / 3);
                    for (unsigned int q = 0; q < rows; ++q) {
                        const auto& a = profile.at[q];
                        const auto& m = profile.normal[q];
                        const float deep = front ? 0.f : Profile::kThick;
                        const Vector3 normal = (near * m.x + up * m.y) * (front ? 1.f : -1.f);
                        to.add(p + near * (a.x + out - m.x * deep) + up * (a.y - m.y * deep), normal, u, profile.run[q]);
                    }
                    if (k > 0) {
                        for (unsigned int q = 0; q + 1 < rows; ++q) {
                            const unsigned int a = before + q, b = before + q + 1, c = first + q + 1, d = first + q;
                            // Seen from the road, the line runs from right to left.
                            front ? to.face(a, c, b) : to.face(a, b, c);
                            front ? to.face(a, d, c) : to.face(a, c, d);
                        }
                    }
                    before = first;
                }
            }
            // The edges of the sheet, above and below.
            for (const bool top : {true, false}) {
                unsigned int before = 0;
                for (std::size_t k = 0; k < rings.size(); ++k) {
                    const auto& [p, t, out, u] = rings[k];
                    const Vector3 near = towards(t);
                    Vector3 up = near;
                    up.cross(t);
                    if (up.y < 0.f) up.multiplyScalar(-1.f);
                    const auto& a = top ? profile.at.front() : profile.at.back();
                    const auto& m = top ? profile.normal.front() : profile.normal.back();
                    const Vector3 edge = p + near * (a.x + out) + up * a.y, normal = up * (top ? 1.f : -1.f);
                    const auto first = to.add(edge, normal, u, 0.f);
                    to.add(edge - (near * m.x + up * m.y) * Profile::kThick, normal, u, Profile::kThick);
                    if (k > 0) {
                        top ? to.face(before, first + 1, first) : to.face(before, first, first + 1);
                        top ? to.face(before, before + 1, first + 1) : to.face(before, first + 1, before + 1);
                    }
                    before = first;
                }
            }
        }

        // A post at every joint, as long as the beam is well above the ground, and the bolts.
        for (int joint = 0; joint <= n / 4 - (rail.closed ? 1 : 0); ++joint) {
            const Vector3 &p = line[4 * joint], t = way(4 * joint), near = towards(t);
            const float ground = footing(p.x - near.x * 0.06f, p.z - near.z * 0.06f);
            if (p.y - ground < 0.12f) continue;
            const Vector3 along(t.x, 0, t.z);
            float deck;
            const bool isOnBridge = bridgeOver(p.x, p.z, deck);// whose parapet it is fixed to
            // An open section, its back to the beam.
            const Outline section{{-0.028f, -0.100f}, {-0.012f, -0.100f}, {-0.012f, -0.096f}, {-0.024f, -0.096f}, {-0.024f, -0.004f}, {0.024f, -0.004f},
                               {0.024f, -0.096f}, {0.012f, -0.096f}, {0.012f, -0.100f}, {0.028f, -0.100f}, {0.028f, 0.f}, {-0.028f, 0.f}};
            const float high = std::min(p.y + 0.10f, ground + 0.74f);
            if (!isOnBridge) column(to, section, p, along, near, ground - 0.5f, high);
            // closed at the top, seen from above
            const auto cap = [&](std::array<int, 4> corners) {
                std::array<unsigned int, 4> v{};
                for (int k = 0; k < 4; ++k) {
                    const auto& c = section[corners[k]];
                    v[k] = to.add(Vector3(p.x + along.x * c.x + near.x * c.y, high, p.z + along.z * c.x + near.z * c.y), {0, 1, 0}, c.x, c.y);
                }
                to.quad(v[0], v[1], v[2], v[3]);
            };
            if (!isOnBridge) {
                cap({4, 5, 10, 11});
                cap({0, 3, 4, 11});
                cap({9, 10, 5, 6});
            }

            Vector3 up(near);
            up.cross(t);
            if (up.y < 0.f) up.multiplyScalar(-1.f);
            const auto head = [&](float s, float y) {
                const auto [x, m] = profile.level(y);
                bolt(to, p + t * s + near * (x + 0.0045f) + up * y, near * m.x + up * m.y, t);
            };
            head(0.f, 0.f);
            if (!rail.closed && (joint == 0 || joint == n / 4)) continue;
            for (const float s : {-0.108f, 0.108f}) {
                for (const float y : {0.137f, 0.053f, -0.053f, -0.137f}) head(s, y);
            }
        }
    });
    for (const auto& m : made) {
        auto mesh = m.mesh(material, "guardrail");
        mesh->castShadow = true;
        group->add(mesh);
    }
    return group;
}

std::shared_ptr<Group> Corridors::Impl::buildSigns() const {

    const auto posts = signPosts();
    if (posts.empty()) return nullptr;
    auto group = Group::create();
    group->name = "signs";

    struct Kind {
        Plate plate;
        Surface faces;
    };
    std::map<std::tuple<Sign, int, bool>, Kind> kinds;
    Surface backs, tubes;

    const auto hang = [&](const SignPost::Plate& p) {
        auto [it, fresh] = kinds.try_emplace({p.sign, p.speed, p.turned});
        auto& kind = it->second;
        if (fresh) kind.plate = plateOf(p.sign, p.speed, p.turned);
        const Plate& plate = kind.plate;
        const Vector3 &f = p.facing, right(f.z, 0, -f.x), back = f * -1.f;
        const float high = p.high / p.width;
        const int n = static_cast<int>(plate.outline.size());
        const auto place = [&](const Vector2& v, float deep) { return p.middle - f * deep + right * (v.x * p.width) + Vector3(0, v.y * p.width, 0); };

        constexpr float kFold = 0.014f;// the plate's edge is folded back
        const auto front = kind.faces.add(place({0, 0}, 0), f, 0.5f, 0.5f), behind = backs.add(place({0, 0}, kFold), back, 0, 0);
        for (const auto& v : plate.outline) {
            kind.faces.add(place(v, 0), f, v.x + 0.5f, v.y / high + 0.5f);
            backs.add(place(v, kFold), back, v.x * p.width, v.y * p.width);
        }
        for (int i = 0; i < n; ++i) {
            const unsigned int a = 1 + i, b = 1 + (i + 1) % n;
            kind.faces.face(front, front + a, front + b);
            backs.face(behind, behind + b, behind + a);
            const auto &p0 = plate.outline[i], &p1 = plate.outline[(i + 1) % n];
            const float l = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const Vector3 side = right * ((p1.y - p0.y) / l) + Vector3(0, -(p1.x - p0.x) / l, 0);
            const auto k = backs.add(place(p0, 0), side, 0, 0);
            backs.add(place(p0, kFold), side, 0, kFold);
            backs.add(place(p1, kFold), side, l, kFold);
            backs.add(place(p1, 0), side, l, 0);
            backs.face(k, k + 1, k + 2);
            backs.face(k, k + 2, k + 3);
        }
        // Two rails across the back, held to the post by clamps.
        for (const float share : {-0.27f, 0.27f}) {
            const float y = share * high;
            float half = 0.f;// as wide as the plate is there
            for (int i = 0; i < n; ++i) {
                const auto &p0 = plate.outline[i], &p1 = plate.outline[(i + 1) % n];
                if ((p0.y > y) != (p1.y > y)) half = std::max(half, std::abs(mix(p0.x, p1.x, (y - p0.y) / (p1.y - p0.y))));
            }
            half = half * p.width - 0.05f;
            if (half < 0.05f) continue;
            const Vector3 rail = p.middle - f * (kFold + 0.012f) + Vector3(0, y * p.width, 0), post = p.middle - f * kSignFace + Vector3(0, y * p.width, 0);
            bar(tubes, rail - right * half, rail + right * half, 0.014f, 0.014f, 4, 0.1f);
            bar(tubes, post - Vector3(0, 0.02f, 0), post + Vector3(0, 0.02f, 0), kSignTube + 0.006f, kSignTube + 0.006f, 14, 0.2f);
        }
    };

    for (const auto& post : posts) {
        for (const auto& p : post.plates) hang(p);
        bar(tubes, post.foot - Vector3(0, 0.5f, 0), Vector3(post.foot.x, post.top, post.foot.z), kSignTube, kSignTube, 16, 0.2f);
    }

    const auto put = [&](const Surface& what, const std::shared_ptr<Material>& material, const std::string& name) {
        auto mesh = what.mesh(material, name);
        mesh->castShadow = true;
        group->add(mesh);
    };
    for (const auto& [key, kind] : kinds) {
        auto m = MeshStandardMaterial::create();
        m->map = kind.plate.face;
        m->roughness = 0.45f;
        put(kind.faces, m, "sign faces");
    }
    auto grey = MeshStandardMaterial::create();
    grey->color = Color(0.19f, 0.20f, 0.21f);
    grey->roughness = 0.6f;
    put(backs, grey, "sign backs");
    put(tubes, galvanisedSteel(), "sign posts");
    return group;
}

