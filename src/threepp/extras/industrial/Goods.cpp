#include "Goods.hpp"

#include "Packaging.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    using Piece = Packaging::Piece;

    // Densities of the goods, their boxes counted as full. kg/m3.
    constexpr float kCartons = 250.f, kCrates = 200.f, kSacks = 930.f;
    constexpr float kHalfX = 0.5f * kPalletLength, kHalfZ = 0.5f * kPalletWidth;

    // A rectangle as it is seen from its front, from its lower left corner, showing a piece of the picture.
    void face(SolidBuilder& b, const Vector3& corner, const Vector3& right, const Vector3& up, const Piece& piece) {

        Vector3 n;
        n.crossVectors(right, up).normalize();
        const auto at = [&](float s, float t) {
            const auto uv = piece.at(s, t);
            return b.vertex({corner.x + right.x * s + up.x * t, corner.y + right.y * s + up.y * t, corner.z + right.z * s + up.z * t}, n, uv.x, uv.y);
        };
        b.quad(at(0, 0), at(1, 0), at(1, 1), at(0, 1));
    }

    // What is dark between the goods, `in` from their outline, and their underside as it shows between a pallet's boards.
    void addCore(SolidBuilder& b, float in, float tall, const Color& dark, const Color& under) {

        const float x = kHalfX - in, z = kHalfZ - in, y0 = 0.004f, h = tall - y0;
        const auto plain = Packaging::plain();
        b.colour = dark;
        face(b, {-x, y0, z}, {2 * x, 0, 0}, {0, h, 0}, plain);
        face(b, {x, y0, -z}, {-2 * x, 0, 0}, {0, h, 0}, plain);
        face(b, {x, y0, z}, {0, 0, -2 * z}, {0, h, 0}, plain);
        face(b, {-x, y0, -z}, {0, 0, 2 * z}, {0, h, 0}, plain);
        face(b, {-x, tall, z}, {2 * x, 0, 0}, {0, 0, -2 * z}, plain);
        b.colour = under;
        face(b, {-kHalfX + 0.01f, y0, -kHalfZ + 0.01f}, {kPalletLength - 0.02f, 0, 0}, {0, 0, kPalletWidth - 0.02f}, plain);
    }

    // ----------------------------------------------------------------- cartons

    struct Format {
        float length, width;
        float low, high;// how tall
    };
    constexpr Format kFormats[] = {
            {0.6f, 0.4f, 0.24f, 0.4f},
            {0.4f, 0.4f, 0.22f, 0.32f},
            {0.4f, 0.8f / 3.f, 0.18f, 0.3f},
            {0.4f, 0.3f, 0.2f, 0.32f},
            {0.4f, 0.2f, 0.15f, 0.26f},
            {0.3f, 0.2f, 0.15f, 0.22f}};
    constexpr float kLowest = 0.15f;

    // A carton's middle in its layer. Turned, its long side is along z.
    struct Spot {
        float x, z;
        bool turned;
    };

    // The layers of the smaller formats are laid across each other in turn, which binds the stack.
    std::vector<Spot> spots(int format, bool odd) {

        std::vector<Spot> out;
        const auto block = [&](float x0, float z0, int nx, int nz, bool turned) {
            const auto& f = kFormats[format];
            const float dx = turned ? f.width : f.length, dz = turned ? f.length : f.width;
            for (int i = 0; i < nx; ++i) {
                for (int k = 0; k < nz; ++k) out.push_back({x0 + (static_cast<float>(i) + 0.5f) * dx, z0 + (static_cast<float>(k) + 0.5f) * dz, turned});
            }
        };
        switch (format) {
            case 0: block(-0.6f, -0.4f, 2, 2, false); break;
            case 1: block(-0.6f, -0.4f, 3, 2, odd); break;
            case 2: block(-0.6f, -0.4f, 3, 3, false); break;
            case 3: block(-0.6f, -0.4f, 4, 2, true); break;
            case 4: odd ? block(-0.6f, -0.4f, 6, 2, true) : block(-0.6f, -0.4f, 3, 4, false); break;
            default:
                block(odd ? 0.f : -0.6f, -0.4f, 2, 4, false);
                block(odd ? -0.6f : 0.f, odd ? -0.2f : -0.4f, 3, 2, true);
                block(odd ? -0.6f : 0.f, odd ? -0.4f : 0.2f, 2, 1, false);
        }
        return out;
    }

    struct Look {
        int print = 0, label = -1;// -1: none
        bool stapled = false;     // or taped
        Color board;
    };

    // The edges round the sides that show, rubbed, each from the face on one side of it to that on the other. None from afar.
    void addEdges(SolidBuilder& b, math::Rng& rng, const Vector3& size, float r, unsigned shown) {

        const std::array<float, 3> h{0.5f * size.x, 0.5f * size.y, 0.5f * size.z};
        const auto piece = Packaging::edge();
        const auto shows = [&](int axis, bool far) { return (shown & 1u << (2 * axis + (far ? 1 : 0))) != 0; };
        // The corner's vertex on the side facing along the axis.
        const auto at = [&](int corner, int axis, float s, float t) {
            std::array<float, 3> p{}, n{};
            for (int k = 0; k < 3; ++k) {
                const float sign = (corner >> k) & 1 ? 1.f : -1.f;
                p[k] = sign * (k == axis ? h[k] : h[k] - r);
                n[k] = k == axis ? sign : 0.f;
            }
            const auto uv = piece.at(s, t);
            return b.vertex({p[0], p[1] + h[1], p[2]}, {n[0], n[1], n[2]}, uv.x, uv.y);
        };
        for (int axis = 0; axis < 3; ++axis) {
            const int p = (axis + 1) % 3, q = (axis + 2) % 3, a = 1 << p, c = 1 << q, far = 1 << axis;
            for (const int e : {0, a, c, a | c}) {
                if (!shows(p, e & a) && !shows(q, e & c)) continue;
                const float part = std::min(1.f, 2.f * h[axis] / 0.6f), s = rng.nextFloat() * (1.f - part);
                if (b.afar) continue;
                b.quad(at(e, p, s, 0), at(e | far, p, s + part, 0), at(e | far, q, s + part, 1), at(e, q, s, 1));
            }
        }
        for (int corner = 0; corner < 8; ++corner) {
            if (!shows(0, corner & 1) && !shows(1, corner & 2) && !shows(2, corner & 4)) continue;
            const float s = rng.nextFloat(0.f, 0.95f);
            if (b.afar) continue;
            b.triangle(at(corner, 0, s, 0), at(corner, 1, s + 0.01f, 0), at(corner, 2, s, 1));
        }
    }

    struct Sticker {
        Vector3 corner, right, up;// as face() has them
        Color colour;
        Piece piece;
    };

    // A label on a side, a little askew.
    Sticker sticker(math::Rng& rng, const Vector3& middle, const Vector3& right, float wide, float high, const Piece& piece) {

        const float turn = rng.nextFloatSpread(0.03f), c = std::cos(turn), s = std::sin(turn);
        const Vector3 x(right.x * c * wide, s * wide, right.z * c * wide), y(-right.x * s * high, c * high, -right.z * s * high);
        return {{middle.x - 0.5f * (x.x + y.x), middle.y - 0.5f * (x.y + y.y), middle.z - 0.5f * (x.z + y.z)}, x, y, shade(Color(1.f, 1.f, 1.f), rng.nextFloat(0.9f, 1.f)), piece};
    }

    void addSticker(SolidBuilder& b, const Sticker& s) {

        b.colour = s.colour;
        face(b, s.corner, s.right, s.up, s.piece);
    }

    // The part of a label on the load that is stuck to this carton, if any. It tears where the cartons part.
    bool addTorn(SolidBuilder& b, const LoadPiece& carton, const Vector3& size, float gap, const Sticker& s) {

        const Vector3 axis(0.f, 1.f, 0.f);
        const auto inside = [&](Vector3 v) { return v.applyAxisAngle(axis, -carton.yaw); };
        const Vector3 corner = inside(s.corner - carton.position), right = inside(s.right), up = inside(s.up);
        // Its side that the label looks away from: an end, or a long one.
        const bool end = std::abs(right.z) > std::abs(right.x);
        const int along = end ? 2 : 0, out = end ? 0 : 2;
        const float half = 0.5f * size[out], away = corner[out] + 0.5f * (right[out] + up[out]);
        const float looks = (end ? -right.z : right.x) > 0.f ? 1.f : -1.f;
        if (std::abs(away * looks - half) > 0.03f) return false;
        const auto between = [](float from, float by, float least, float most) {
            const float p = (least - from) / by, q = (most - from) / by;
            return std::pair(std::clamp(std::min(p, q), 0.f, 1.f), std::clamp(std::max(p, q), 0.f, 1.f));
        };
        const float wide = 0.5f * (size[along] + gap);
        const auto [s0, s1] = between(corner[along] + 0.5f * up[along], right[along], -wide, wide);
        const auto [t0, t1] = between(corner.y + 0.5f * right.y, up.y, 0.f, size.y + 0.001f);
        if (s1 - s0 < 0.01f || t1 - t0 < 0.01f) return false;
        Vector3 at = corner + right * s0 + up * t0, r = right * (s1 - s0), u = up * (t1 - t0);
        at[out] = looks * (half + 0.0016f);
        r[out] = u[out] = 0.f;
        addSticker(b, {at, r, u, s.colour, s.piece.part(s0, s1, t0, t1)});
        return true;
    }

    // What `draw` draws on y = 0 of a builder of its own, as a piece with one box. It is drawn a little askew of its place at
    // (x, z), into its neighbours. The box is not, as bodies that overlap push each other away.
    template<class F>
    SolidBuilder addPiece(std::vector<LoadPiece>& to, const Vector3& position, float yaw, float x, float z, float square, const Vector3& size, float density, F&& draw) {

        SolidBuilder b;
        draw(b);
        const Vector3 up(0.f, 1.f, 0.f);
        Vector3 off(x - position.x, 0.5f * size.y, z - position.z);
        off.applyAxisAngle(up, -yaw);
        to.push_back({b.build(), position, yaw, {{off, size, Quaternion().setFromAxisAngle(up, square - yaw), density}}});
        return b;
    }

    // Of a piece that stands on its own.
    void addUnderside(SolidBuilder& b, const Vector3& size, const Color& colour, const Piece& piece) {

        const float x = 0.5f * size.x - 0.004f, z = 0.5f * size.z - 0.004f;
        b.colour = shade(colour, 0.9f);
        face(b, {-x, 0.0005f, -z}, {2 * x, 0, 0}, {0, 0, 2 * z}, piece);
    }

    // The middle of what is printed on the long sides and on the ends, up their pictures.
    constexpr float kSideMiddle[] = {0.5f, 0.42f, 0.44f, 0.55f, 0.49f, 0.49f};
    constexpr float kEndMiddle[] = {0.3f, 0.31f, 0.25f, 0.5f, 0.32f, 0.29f};

    // A carton with its long side along x, on y = 0. `shown` are the sides that can be seen.
    void addCarton(SolidBuilder& b, math::Rng& rng, const Vector3& size, unsigned shown, const Look& look) {

        const float r = b.afar ? 0.f : 0.0035f, lift = b.afar ? 0.004f : 0.0008f;
        const float hx = 0.5f * size.x - r, hz = 0.5f * size.z - r, tall = size.y - 2 * r;
        const Color board = shade(look.board, rng.nextFloat(0.88f, 1.07f));
        b.colour = board;
        for (const float s : {1.f, -1.f}) {
            if (shown & (s > 0 ? SolidBuilder::Front : SolidBuilder::Back)) {
                // Of a low carton's print the plain board over and under it is left out.
                const float f = std::clamp(1.5f * size.y / size.x, 0.66f, 1.f), t = std::clamp(kSideMiddle[look.print] - 0.5f * f, 0.f, 1.f - f);
                face(b, {-s * hx, r, s * 0.5f * size.z}, {s * 2 * hx, 0, 0}, {0, tall, 0}, Packaging::side(look.print).part(0, 1, t, t + f));
            }
            if (shown & (s > 0 ? SolidBuilder::Right : SolidBuilder::Left)) {
                // The end of the tape in its true size, and under it the print.
                const float strip = look.stapled ? 0.f : std::min(0.104f, 0.45f * tall), rest = tall - strip, wide = 2 * hz;
                const float f = std::clamp(rest / wide, 0.3f, 0.74f), t = std::clamp(kEndMiddle[look.print] - 0.5f * f, 0.f, 0.74f - f);
                const auto piece = Packaging::end(look.print);
                const Vector3 right(0, 0, -s * wide);
                face(b, {s * 0.5f * size.x, r, s * hz}, right, {0, rest, 0}, piece.part(0, 1, t, t + f));
                if (strip > 0.f) {
                    const float u = std::min(0.5f, wide / 0.8f);
                    face(b, {s * 0.5f * size.x, r + rest, s * hz}, right, {0, strip, 0}, piece.part(0.5f - u, 0.5f + u, 1.f - strip / 0.4f, 1));
                }
            }
        }
        if (shown & SolidBuilder::Above) {
            const float u = std::min(0.5f, hx / 0.6f), v = std::min(0.5f, hz / 0.4f);
            face(b, {-hx, size.y, hz}, {2 * hx, 0, 0}, {0, 0, -2 * hz}, Packaging::top(look.stapled ? 3 : look.print % 3).part(0.5f - u, 0.5f + u, 0.5f - v, 0.5f + v));
        }
        addEdges(b, rng, size, r, shown);

        if (look.label < 0) return;
        // On two sides that meet, as they are put on. A smaller one where the usual does not fit.
        const float scale = std::min(size.z - 0.05f, 1.41f * (size.y - 0.04f)) > 0.15f ? 1.f : 0.7f;
        const float wide = 0.148f * scale, high = 0.111f * scale, y = std::max(0.02f + 0.5f * high, 0.4f * size.y);
        const float askew = rng.nextFloatSpread(0.012f);
        if (shown & SolidBuilder::Right) {
            addSticker(b, sticker(rng, {0.5f * size.x + lift, y, -std::max(0.f, 0.5f * size.z - 0.5f * wide - 0.025f) + askew}, {0, 0, -1}, wide, high, Packaging::label(look.label)));
        }
        if (shown & SolidBuilder::Front) {
            addSticker(b, sticker(rng, {0.5f * size.x - 0.5f * wide - 0.03f + askew, 0.02f + 0.5f * high, 0.5f * size.z + lift}, {1, 0, 0}, wide, high, Packaging::label(look.label)));
        }
    }

    // A strap over the load and down two sides, over a piece of angle board at each edge.
    void addStrap(SolidBuilder& b, float at, float tall, bool lengthwise, const Color& colour) {

        constexpr float wide = 0.015f, off = 0.0085f, arm = 0.04f, piece = 0.1f;
        const float half = (lengthwise ? kHalfX : kHalfZ) + off, top = tall + 0.003f, side = lengthwise ? kHalfZ : kHalfX;
        // `a` across the strap, `o` from the load's middle.
        const auto axes = [&](float a, float y, float o) { return lengthwise ? Vector3(o, y, -a) : Vector3(a, y, o); };
        const float c = std::clamp(at, -side + 0.5f * piece, side - 0.5f * piece);
        for (const float s : {1.f, -1.f}) {
            b.colour = Color(0xc7ab82);
            const float in = 0.0012f;
            face(b, axes(c - s * 0.5f * piece, top - in - arm, s * (half - in)), axes(s * piece, 0, 0), {0, arm, 0}, Packaging::protector().part(0, 0.2f, 0, 0.8f));
            face(b, axes(c - s * 0.5f * piece, top - in, s * (half - in)), axes(s * piece, 0, 0), axes(0, 0, -s * arm), Packaging::protector().part(0.3f, 0.5f, 0, 0.8f));
            b.colour = colour;
            face(b, axes(at - s * 0.5f * wide, 0, s * half), axes(s * wide, 0, 0), {0, top, 0}, Packaging::strap().part(0, 0.03f, 0, 1));
        }
        face(b, axes(at - 0.5f * wide, top, half), axes(wide, 0, 0), axes(0, 0, -2 * half), Packaging::strap().part(0, 0.03f, 0, 1));
    }

    // ------------------------------------------------------------------ crates

    // A stacking container, 600 x 400 mm, on y = 0: the sides that show with their ribs and grips, and its inside or lid when
    // it is the top one.
    struct Crate {
        float tall = 0.22f;
        unsigned shown = 0;
        enum Top { Covered,// by another
                   Open,
                   Filled,
                   Lidded } top = Covered;
        Color colour;
        int card = -1;
    };

    void addCrate(SolidBuilder& b, math::Rng& rng, const Crate& crate) {

        constexpr float length = 0.596f, width = 0.396f, rim = 0.012f, wall = 0.003f, rimTall = 0.026f, cut = 0.011f;
        const float body = crate.tall - 0.004f, under = body - rimTall;
        // Its shade in the picture is not white.
        const Color plastic = shade(crate.colour, 1.f / std::pow(Packaging::kPlastic, 2.2f));
        b.colour = plastic;

        // One side after the other, to the right as they are seen from outside: front, right, back, left.
        struct Wall {
            Vector3 right, out;
            float half, deep;
            [[nodiscard]] Vector3 at(float a, float y, float o) const { return {right.x * a + out.x * (deep + o), y, right.z * a + out.z * (deep + o)}; }
        };
        const float hl = 0.5f * length, hw = 0.5f * width;
        const std::array<Wall, 4> walls{{{{1, 0, 0}, {0, 0, 1}, hl, hw}, {{0, 0, -1}, {1, 0, 0}, hw, hl}, {{-1, 0, 0}, {0, 0, -1}, hl, hw}, {{0, 0, 1}, {-1, 0, 0}, hw, hl}}};
        constexpr std::array<unsigned, 4> bits{SolidBuilder::Front, SolidBuilder::Right, SolidBuilder::Back, SolidBuilder::Left};
        const auto shows = [&](std::size_t k) { return (crate.shown & bits[k % 4]) != 0; };

        for (std::size_t k = 0; k < 4; ++k) {
            const auto& w = walls[k];
            const auto& next = walls[(k + 1) % 4];
            const bool end = k % 2 == 1, shown = shows(k);
            const float half = w.half;
            // The corners between two sides that show are cut.
            const float cutLeft = shown && shows(k + 3) && !b.afar ? cut : 0.f, cutRight = shown && shows(k + 1) && !b.afar ? cut : 0.f;
            // Each side takes its wear from another part of the picture.
            const float shift = rng.nextFloat(-0.5f, 0.5f) * (0.6f - 2 * half) / 0.6f, up = rng.nextFloat() * (0.32f - crate.tall) / 0.32f, flip = rng.nextFloat() < 0.5f ? -1.f : 1.f;
            const auto spot = [&](float a, float y) { return Packaging::crate().at(std::clamp(0.5f + shift + flip * a / 0.6f, 0.f, 1.f), std::clamp(up + y / 0.32f, 0.f, 1.f)); };
            const auto put = [&](const Vector3& p, const Vector3& n, const Vector2& uv) { return b.vertex(p, n, uv.x, uv.y); };
            const auto plate = [&](float a0, float a1, float y0, float y1, float o) {
                b.quad(put(w.at(a0, y0, o), w.out, spot(a0, y0)), put(w.at(a1, y0, o), w.out, spot(a1, y0)), put(w.at(a1, y1, o), w.out, spot(a1, y1)), put(w.at(a0, y1, o), w.out, spot(a0, y1)));
            };
            // What stands out a few millimetres is round at its edge and in its corner, so it faces outwards too. With
            // straight ones the ribs shine in white specks far off, as they are seen along their tops.
            constexpr float over = 0.5f, forth = 0.866f;
            const auto shelf = [&](float a0, float a1, float y, float o0, float o1, float way) {
                const Vector3 n(w.out.x * forth, way * over, w.out.z * forth);
                b.quad(put(w.at(a0, y, o0), n, spot(a0, y)), put(w.at(a1, y, o0), n, spot(a1, y)), put(w.at(a1, y, o1), n, spot(a1, y + o1 - o0)), put(w.at(a0, y, o1), n, spot(a0, y + o1 - o0)));
            };
            const auto cheek = [&](float a, float y0, float y1, float o0, float o1, float way) {
                const Vector3 n(w.right.x * way * over + w.out.x * forth, 0, w.right.z * way * over + w.out.z * forth);
                b.quad(put(w.at(a, y0, o0), n, spot(a, y0)), put(w.at(a, y0, o1), n, spot(a + o1 - o0, y0)), put(w.at(a, y1, o1), n, spot(a + o1 - o0, y1)), put(w.at(a, y1, o0), n, spot(a, y1)));
            };
            // Round the corner to the next side.
            const auto turn = [&](float y0, float y1, float o) {
                if (cutRight <= 0.f) return;
                const float a = half + o - cut, c = -(next.half + o - cut);
                b.quad(put(w.at(a, y0, o), w.out, spot(a, y0)), put(next.at(c, y0, o), next.out, spot(a + cut, y0)),
                       put(next.at(c, y1, o), next.out, spot(a + cut, y1)), put(w.at(a, y1, o), w.out, spot(a, y1)));
            };

            // The bare wall is enough where another crate stands beside it.
            plate(-half + rim + cutLeft, half - rim - cutRight, -0.003f, under, -rim);
            const Vector3 above(0, 1, 0);
            if (crate.top != Crate::Covered) {
                // The rim's top and the inside of the wall.
                const float in = half - rim - wall;
                const auto top = [&](float a, float o, float v) { return put(w.at(a, body, o), above, spot(a, v)); };
                b.quad(top(-half + cutLeft, 0, body), top(half - cutRight, 0, body), top(in, -rim - wall, body - 0.015f), top(-in, -rim - wall, body - 0.015f));
                if (crate.top != Crate::Lidded) {
                    const Vector3 inwards(-w.out.x, 0, -w.out.z);
                    const float o = -rim - wall;
                    b.quad(put(w.at(-in, 0.006f, o), inwards, spot(-in, 0.f)), put(w.at(in, 0.006f, o), inwards, spot(in, 0.f)),
                           put(w.at(in, body, o), inwards, spot(in, body)), put(w.at(-in, body, o), inwards, spot(-in, body)));
                }
            } else if (shown) {
                shelf(-half + cutLeft, half - cutRight, body, -rim, 0.f, 1.f);
            }
            if (!shown) continue;
            if (cutRight > 0.f) {
                turn(-0.003f, under, -rim);
                turn(under, body, 0.f);
                const float a = half - cut;
                b.triangle(put(w.at(a, body, 0), above, spot(a, body)), put(next.at(-(next.half - cut), body, 0), above, spot(half, body)),
                           put(w.at(half - rim - wall, body, -rim - wall), above, spot(a, body - 0.015f)));
            }
            plate(-half + cutLeft, half - cutRight, under, body, 0.f);
            shelf(-half + cutLeft, half - cutRight, under, -rim, 0.f, -1.f);
            // Two bands round it, and upright ribs. They are a pixel or less from afar.
            const float second = under - 0.022f, middle = 0.4f * crate.tall;
            for (const float y : {second, middle}) {
                if (b.afar || (end && y == second)) continue;// the grips are there
                const float o = -0.0035f, a0 = cutLeft > 0.f ? half + o - cut : half - rim, a1 = cutRight > 0.f ? half + o - cut : half - rim;
                plate(-a0, a1, y, y + 0.007f, o);
                shelf(-a0, a1, y + 0.007f, -rim, o, 1.f);
                shelf(-a0, a1, y, -rim, o, -1.f);
                if (y == middle) turn(y, y + 0.007f, o);
            }
            const auto rib = [&](float a, float y1) {
                if (b.afar) return;
                plate(a - 0.003f, a + 0.003f, 0.004f, y1, -0.003f);
                cheek(a - 0.003f, 0.004f, y1, -rim, -0.003f, -1.f);
                cheek(a + 0.003f, 0.004f, y1, -rim, -0.003f, 1.f);
            };
            if (end) {
                for (const float a : {-0.162f, -0.095f, 0.095f, 0.162f}) rib(a, under);
                // The grip: a frame with a dark opening.
                const float y0 = under - 0.05f, g = 0.078f;
                plate(-g, g, y0, under, -0.001f);
                if (!b.afar) {
                    shelf(-g, g, y0, -rim, -0.001f, -1.f);
                    cheek(-g, y0, under, -rim, -0.001f, -1.f);
                    cheek(g, y0, under, -rim, -0.001f, 1.f);
                }
                b.colour = shade(crate.colour, 0.1f);
                face(b, w.at(-g + 0.018f, y0 + 0.011f, -0.0002f), Vector3(w.right.x * (2 * g - 0.036f), 0, w.right.z * (2 * g - 0.036f)), {0, 0.028f, 0}, Packaging::plain());
                b.colour = plastic;
            } else {
                for (const float a : {-0.255f, -0.165f, 0.165f, 0.255f}) rib(a, second);
                for (const float a : {-0.075f, 0.075f}) rib(a, middle);
            }
            if (crate.card >= 0 && k == 0) {
                b.colour = Color(1.f, 1.f, 1.f);
                face(b, w.at(-0.05f, middle + 0.016f, -0.0085f), Vector3(w.right.x * 0.1f, 0, w.right.z * 0.1f), {0, std::min(0.066f, second - middle - 0.022f), 0}, Packaging::card(crate.card));
                b.colour = plastic;
            }
        }

        const auto lid = Packaging::lid();
        const float ix = 0.5f * length - rim - wall, iz = 0.5f * width - rim - wall;
        if (crate.top == Crate::Open || crate.top == Crate::Filled) {
            const bool full = crate.top == Crate::Filled;
            if (full) b.colour = mixed(Color(0xc9a47c), Color(0xa27b53), rng.nextFloat());
            const float y = full ? body - rng.nextFloat(0.02f, 0.07f) : 0.006f;
            face(b, {-ix, y, iz}, {2 * ix, 0, 0}, {0, 0, -2 * iz}, full ? Packaging::board() : lid);
        } else if (crate.top == Crate::Lidded && b.afar) {
            face(b, {-hl, crate.tall, hw}, {length, 0, 0}, {0, 0, -width}, lid);
        } else if (crate.top == Crate::Lidded) {
            // Its outline with the corners cut, and a rounded edge.
            constexpr float r = 0.005f;
            std::vector<std::pair<Vector3, Vector3>> outline;// a point and which way it looks
            for (const auto& w : walls) {
                outline.emplace_back(w.at(-w.half + cut, 0, 0), w.out);
                outline.emplace_back(w.at(w.half - cut, 0, 0), w.out);
            }
            const auto spot = [&](const Vector3& p) { return lid.at(0.5f + p.x / length, 0.5f - p.z / width); };
            const auto ring = [&](std::size_t i, bool top) {
                const auto& [p, out] = outline[i % outline.size()];
                const auto uv = spot(p);
                return b.vertex({p.x - (top ? r * out.x : 0.f), top ? crate.tall : body - 0.001f, p.z - (top ? r * out.z : 0.f)}, top ? Vector3(0, 1, 0) : out, uv.x, uv.y);
            };
            std::vector<unsigned int> plate;
            for (std::size_t i = 0; i < outline.size(); ++i) {
                b.quad(ring(i, false), ring(i + 1, false), ring(i + 1, true), ring(i, true));
                plate.push_back(ring(i, true));
            }
            for (std::size_t i = 1; i + 1 < plate.size(); ++i) b.triangle(plate[0], plate[i], plate[i + 1]);
        }
    }

    // ------------------------------------------------------------------- sacks

    struct Sack {
        float length = 0.56f, width = 0.38f, thick = 0.13f;
        float square = 5.f;// how box-like: the profile's exponent
        int kind = 0;
        Color colour;
    };

    // A filled sack lying flat, its middle at the origin of the builder's frame, its seam's height that of its middle.
    // `seen` says of a point whether anyone can see there, for the upper and the under side.
    template<class F>
    void addSack(SolidBuilder& b, math::Rng& rng, const Sack& sack, F&& seen) {

        // Closer where it bends most. From afar each corner is as high as a point farther in, so that the straight pieces are
        // as much above the curve as below it: else there are gaps between the layers.
        static constexpr std::array<float, 11> fine{-1.f, -0.965f, -0.87f, -0.68f, -0.35f, 0.f, 0.35f, 0.68f, 0.87f, 0.965f, 1.f};
        static constexpr std::array<float, 6> coarse{-1.f, -0.955f, -0.63f, 0.63f, 0.955f, 1.f}, farther{-1.f, -0.9f, -0.5f, 0.5f, 0.9f, 1.f};
        const std::span<const float> grid = b.afar ? std::span<const float>(coarse) : std::span<const float>(fine);
        const std::span<const float> rise = b.afar ? std::span<const float>(farther) : grid;
        const int n = static_cast<int>(grid.size());
        const float phase = rng.nextFloat(0.f, math::TWO_PI), lumps = rng.nextFloat(0.05f, 0.12f), lean = rng.nextFloatSpread(0.05f), roll = rng.nextFloatSpread(0.07f);
        const float ripple = rng.nextFloat(0.008f, 0.02f), wave = rng.nextFloat(6.f, 9.f);
        const auto profile = [&](float x, float power) { return std::pow(std::max(0.f, 1.f - std::pow(std::abs(x), power)), 0.42f); };
        const auto height = [&](float s, float t) {
            return 0.5f * sack.thick * profile(s, sack.square) * profile(t, sack.square - 1.f) * (1.f + lumps * std::sin(3.1f * s + phase) * std::cos(2.3f * t - phase) + lean * s + roll * t);
        };
        // The sides draw in between the corners and are not quite straight.
        const auto place = [&](float s, float t) {
            return Vector2(s * 0.5f * sack.length * (1.f - 0.03f * (1.f - t * t) + ripple * std::sin(wave * t + phase)),
                           t * 0.5f * sack.width * (1.f - 0.045f * (1.f - s * s) + ripple * std::sin(wave * s - phase)));
        };
        // How far the cloth has gone at each line of the grid, from one seam to the other, of 1.
        const auto spent = [&](bool across) {
            std::array<float, fine.size()> gone{};
            const float half = 0.5f * (across ? sack.width : sack.length);
            for (std::size_t i = 1; i < gone.size(); ++i) {
                const float a = fine[i - 1], c = fine[i];
                const float ha = across ? height(0, a) : height(a, 0), hc = across ? height(0, c) : height(c, 0);
                gone[i] = gone[i - 1] + std::hypot((c - a) * half, hc - ha);
            }
            for (auto& x : gone) x /= gone.back();
            std::vector<float> out;
            for (std::size_t i = 0; const float x : grid) {
                while (fine[i] < x) ++i;
                out.push_back(fine[i] == x ? gone[i] : math::lerp(gone[i - 1], gone[i], (x - fine[i - 1]) / (fine[i] - fine[i - 1])));
            }
            return out;
        };
        const auto us = spent(false), vs = spent(true);
        const auto piece = Packaging::sack(sack.kind);
        for (const float up : {1.f, -1.f}) {
            constexpr auto none = static_cast<unsigned int>(-1);
            std::vector<unsigned int> ids(grid.size() * grid.size(), none);
            const auto corner = [&](int i, int j) {
                auto& made = ids[static_cast<std::size_t>(i * n + j)];
                if (made != none) return made;
                const float s = grid[static_cast<std::size_t>(i)], t = grid[static_cast<std::size_t>(j)];
                const auto p = place(s, t);
                Vector3 normal;
                if (i == 0 || i == n - 1 || j == 0 || j == n - 1) {
                    normal.set(i == 0 || i == n - 1 ? s : 0.f, 0.25f * up, j == 0 || j == n - 1 ? t : 0.f);
                } else {
                    constexpr float e = 0.01f;
                    normal.set(-(height(s + e, t) - height(s - e, t)) / (e * sack.length), 1.f, -(height(s, t + e) - height(s, t - e)) / (e * sack.width));
                    normal.y *= up;
                }
                normal.normalize();
                // The under side, of which only the edges show, has the unprinted edge of the picture along both.
                const float v = vs[static_cast<std::size_t>(j)];
                const auto uv = piece.at(us[static_cast<std::size_t>(i)], up > 0 ? 1.f - v : 1.f - std::min(v, 1.f - v));
                made = b.vertex({p.x, height(rise[static_cast<std::size_t>(i)], rise[static_cast<std::size_t>(j)]) * up, p.y}, normal, uv.x, uv.y);
                return made;
            };
            const auto shows = [&](float s, float t) {
                const auto p = place(s, t);
                return seen(p.x, p.y, up > 0);
            };
            b.colour = sack.colour;
            for (int i = 0; i + 1 < n; ++i) {
                for (int j = 0; j + 1 < n; ++j) {
                    const float s0 = grid[static_cast<std::size_t>(i)], s1 = grid[static_cast<std::size_t>(i + 1)];
                    const float t0 = grid[static_cast<std::size_t>(j)], t1 = grid[static_cast<std::size_t>(j + 1)];
                    // The large pieces from afar can show at one end only.
                    if (b.afar ? shows(s0, t0) || shows(s1, t0) || shows(s0, t1) || shows(s1, t1) : shows(0.5f * (s0 + s1), 0.5f * (t0 + t1))) {
                        b.quad(corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1));
                    }
                }
            }
        }
    }

}// namespace

Matrix4 build::placed(const Matrix4& base, float x, float y, float z, float yaw) {

    Matrix4 m, turn;
    m.makeTranslation(x, y, z);
    m.multiply(turn.makeRotationY(yaw));
    Matrix4 out;
    out.multiplyMatrices(base, m);
    return out;
}

void build::stand(Colliders& out, float x, float y, float z, const Vector3& size, float density) {

    out.push_back({{x, y + size.y * 0.5f, z}, size, Quaternion(), density});
}

int build::layersFor(math::Rng& rng, float maxHeight, float step, float least) {

    const int fit = static_cast<int>(maxHeight / step + 1e-3f);
    if (fit < 1) return 0;
    return std::clamp(static_cast<int>(std::lround(static_cast<float>(fit) * rng.nextFloat(least, 1.f))), 1, fit);
}

void build::addCartons(SolidBuilder& b, math::Rng& rng, float maxHeight, std::uint64_t seed, Colliders& solids, std::vector<LoadPiece>* pieces) {

    if (maxHeight < kLowest) return;

    struct Stack {
        int format = 0, layers = 0;
        float tall = 0.f;
        Look look;
    };
    const auto stack = [&](int format, int print) {
        const auto& f = kFormats[format];
        Stack s;
        s.format = format;
        s.tall = std::clamp(rng.nextFloat(f.low, f.high), kLowest, maxHeight);
        s.look.print = print;
        const bool white = print == 0 || (print == 5 && rng.nextFloat() < 0.6f);
        s.look.board = white ? Color(0xe2dfd6) : mixed(Color(0xc9a47c), Color(0xa27b53), rng.nextFloat());
        s.look.stapled = print == 1 && rng.nextFloat() < 0.5f;
        s.look.label = rng.nextFloat() < 0.8f ? rng.nextInt(0, Packaging::kLabels - 1) : -1;
        return s;
    };
    const int format = static_cast<int>(seed % 6), print = static_cast<int>((seed + 3 + seed / 64) % 6);
    std::vector<Stack> stacks{stack(format, print)};
    float room = maxHeight;
    if (maxHeight > 0.75f && rng.nextFloat() < 0.3f) {
        // Another kind on top.
        auto& first = stacks.front();
        first.layers = std::max(1, static_cast<int>(room * rng.nextFloat(0.35f, 0.6f) / first.tall));
        room -= static_cast<float>(first.layers) * first.tall;
        const int otherPrint = (print + rng.nextInt(1, 5)) % 6, otherFormat = (format + rng.nextInt(1, 5)) % 6;
        stacks.push_back(stack(otherFormat, otherPrint));
        stacks.back().tall = std::min(stacks.back().tall, room);
    }
    stacks.back().layers = layersFor(rng, room, stacks.back().tall, 0.55f);
    if (stacks.back().layers == 0) return;
    // Some of the top layer may be gone already.
    const int whole = static_cast<int>(spots(stacks.back().format, false).size());
    const int gone = rng.nextFloat() < 0.35f ? rng.nextInt(1, whole - 1) : 0;

    constexpr float gap = 0.004f;
    const Matrix4 base = b.frame;
    std::vector<std::pair<SolidBuilder, Vector3>> loose;// what draws each piece, and its size
    float y = 0.f;
    for (std::size_t k = 0; k < stacks.size(); ++k) {
        const auto& s = stacks[k];
        const auto& f = kFormats[s.format];
        const Vector3 size(f.length - gap, s.tall - 0.001f, f.width - gap);
        const int full = k + 1 == stacks.size() && gone ? s.layers - 1 : s.layers;
        if (full > 0) stand(solids, 0, y, 0, {kPalletLength, s.tall * static_cast<float>(full), kPalletWidth}, kCartons);
        for (int layer = 0; layer < s.layers; ++layer, y += s.tall) {
            const bool top = k + 1 == stacks.size() && layer == s.layers - 1, partly = top && gone;
            const bool under = k + 1 == stacks.size() && gone && layer == s.layers - 2;
            const bool below = gone && s.layers > 0 && stacks.back().layers == 1 && k + 2 == stacks.size() && layer == s.layers - 1;
            auto cartons = spots(s.format, layer % 2 == 1);
            // Taken from one end on.
            if (partly) cartons.erase(cartons.begin(), cartons.begin() + gone);
            for (const auto& c : cartons) {
                const float ex = 0.5f * (c.turned ? f.width : f.length), ez = 0.5f * (c.turned ? f.length : f.width);
                const float quarter = (c.turned ? 1.f : 0.f) + (rng.nextFloat() < 0.5f ? 2.f : 0.f);
                const float co = std::cos(quarter * math::PI * 0.5f), si = std::sin(quarter * math::PI * 0.5f);
                unsigned shown = top || under || below ? static_cast<unsigned>(SolidBuilder::Above) : 0u;
                for (const auto& [side, x, z] : {std::tuple(SolidBuilder::Right, 1.f, 0.f), std::tuple(SolidBuilder::Left, -1.f, 0.f), std::tuple(SolidBuilder::Front, 0.f, 1.f), std::tuple(SolidBuilder::Back, 0.f, -1.f)}) {
                    // Which way it looks on the pallet.
                    const float dx = x * co + z * si, dz = z * co - x * si;
                    const bool outer = dx > 0.5f ? c.x + ex > kHalfX - 0.02f : dx < -0.5f ? c.x - ex < -kHalfX + 0.02f : dz > 0.5f ? c.z + ez > kHalfZ - 0.02f : c.z - ez < -kHalfZ + 0.02f;
                    if (outer || partly) shown |= static_cast<unsigned>(side);
                }
                if (partly) stand(solids, c.x, y, c.z, {2 * ex - gap, size.y, 2 * ez - gap}, kCartons);
                // By a copy of rng: the load is the same with and without its pieces.
                const auto addTo = [&](std::vector<LoadPiece>& to, float px, float pz, float yaw) {
                    loose.emplace_back(addPiece(to, {px, y, pz}, yaw, c.x, c.z, quarter * math::PI * 0.5f, size, kCartons, [&, own = rng](SolidBuilder& o) mutable {
                        addCarton(o, own, size, ~0u, s.look);
                        addUnderside(o, size, s.look.board, Packaging::top(1));
                    }), size);
                };
                if (!shown) {
                    if (pieces) addTo(*pieces, c.x, c.z, quarter * math::PI * 0.5f);
                    continue;
                }
                const float askew = rng.nextFloatSpread(0.014f), offZ = rng.nextFloatSpread(0.005f), offX = rng.nextFloatSpread(0.005f);
                const float yaw = quarter * math::PI * 0.5f + askew;
                if (pieces) addTo(*pieces, c.x + offX, c.z + offZ, yaw);
                b.frame = placed(base, c.x + offX, y, c.z + offZ, yaw);
                addCarton(b, rng, size, shown, s.look);
            }
        }
    }
    b.frame = base;
    const float tall = y, closed = gone ? y - stacks.back().tall : y;
    if (closed > 0.03f) addCore(b, 0.025f, closed - 0.02f, Color(0x46331f), Color(0x8a6a48));

    if (!gone && rng.nextFloat() < 0.4f) {
        if (pieces) pieces->clear();
        const Color bands[] = {Color(0x2c2e30), Color(0xd9d7cf), Color(0x2f7a4c), Color(0xd9b32c)};
        const auto colour = bands[rng.nextInt(0, 3)];
        const float shift = rng.nextFloatSpread(0.05f);
        for (const float x : {-0.3f, 0.3f}) addStrap(b, x + shift, tall, false, colour);
        if (rng.nextFloat() < 0.4f) addStrap(b, rng.nextFloatSpread(0.1f), tall, true, colour);
    }
    if (tall > 0.3f && rng.nextFloat() < 0.7f) {
        const auto piece = Packaging::palletLabel(rng.nextInt(0, Packaging::kPalletLabels - 1));
        const float at = std::min(tall - 0.12f, rng.nextFloat(0.4f, 0.75f));
        const float s = rng.nextFloat() < 0.5f ? 1.f : -1.f;
        const auto one = sticker(rng, {s * (kHalfX + 0.006f), at, -s * 0.24f}, {0, 0, -s}, 0.21f, 0.15f, piece);
        const auto other = sticker(rng, {s * 0.42f, at + 0.02f, s * (kHalfZ + 0.006f)}, {s, 0, 0}, 0.21f, 0.15f, piece);
        for (const auto& label : {one, other}) {
            addSticker(b, label);
            for (std::size_t i = 0; pieces && i < pieces->size(); ++i) {
                auto& [carton, size] = loose[i];
                if (addTorn(carton, (*pieces)[i], size, gap, label)) (*pieces)[i].geometry = carton.build();
            }
        }
    }
}

void build::addCrates(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids, std::vector<LoadPiece>* pieces) {

    const Color colours[] = {Color(0x2158a6), Color(0x858d93), Color(0x2f7d4e), Color(0xb23a31)};
    const float tall = maxHeight >= 0.32f && rng.nextFloat() < 0.5f ? 0.32f : 0.22f;
    const int layers = layersFor(rng, maxHeight, tall, 0.65f);
    if (layers == 0) return;
    const int main = rng.nextInt(0, 3), other = rng.nextInt(0, 3);
    const float mix = rng.nextFloat() < 0.35f ? 0.3f : 0.f;
    const bool cards = rng.nextFloat() < 0.6f;
    std::array<int, 4> counts{};// x then z
    for (auto& c : counts) c = std::max(1, layers - (rng.nextFloat() < 0.3f ? 1 : 0));
    const Matrix4 base = b.frame;
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 2; ++k) {
            const float x = i ? 0.3f : -0.3f, z = k ? 0.2f : -0.2f;
            const int count = counts[static_cast<std::size_t>(2 * i + k)];
            stand(solids, x, 0, z, {0.596f, tall * static_cast<float>(count), 0.396f}, kCrates);
            for (int layer = 0; layer < count; ++layer) {
                Crate crate;
                crate.tall = tall;
                const float tone = rng.nextFloat(0.92f, 1.06f);
                crate.colour = shade(colours[rng.nextFloat() < mix ? other : main], tone);
                crate.shown = static_cast<unsigned>(i ? SolidBuilder::Right : SolidBuilder::Left) | static_cast<unsigned>(k ? SolidBuilder::Front : SolidBuilder::Back);
                // Over a lower stack beside it.
                if (layer >= counts[static_cast<std::size_t>(2 * (1 - i) + k)]) crate.shown |= static_cast<unsigned>(i ? SolidBuilder::Left : SolidBuilder::Right);
                if (layer >= counts[static_cast<std::size_t>(2 * i + 1 - k)]) crate.shown |= static_cast<unsigned>(k ? SolidBuilder::Back : SolidBuilder::Front);
                if (layer == count - 1) {
                    const float u = rng.nextFloat();
                    crate.top = u < 0.45f ? Crate::Lidded : u < 0.75f ? Crate::Filled : Crate::Open;
                }
                if (cards && rng.nextFloat() < 0.8f) crate.card = rng.nextInt(0, 1);
                const float askew = rng.nextFloatSpread(0.004f), offZ = rng.nextFloatSpread(0.003f), offX = rng.nextFloatSpread(0.003f);
                if (pieces) {
                    const Vector3 size(0.596f, tall, 0.396f);
                    addPiece(*pieces, {x + offX, static_cast<float>(layer) * tall, z + offZ}, askew, x, z, 0.f, size, kCrates, [&, own = rng](SolidBuilder& o) mutable {
                        auto alone = crate;
                        alone.shown = ~0u;
                        if (alone.top == Crate::Covered) alone.top = Crate::Filled;
                        addCrate(o, own, alone);
                        addUnderside(o, size, crate.colour, Packaging::plain());
                    });
                }
                b.frame = placed(base, x + offX, static_cast<float>(layer) * tall, z + offZ, askew);
                addCrate(b, rng, crate);
            }
        }
    }
    b.frame = base;
    if (pieces) std::stable_sort(pieces->begin(), pieces->end(), [](const auto& p, const auto& q) { return p.position.y < q.position.y; });
    // Nothing shows through where four stacks meet, or from below.
    const float shut = static_cast<float>(*std::min_element(counts.begin(), counts.end())) * tall;
    addCore(b, 0.03f, shut - 0.35f * tall > 0.05f ? shut - tall + 0.02f : 0.01f, Color(0x141618), shade(colours[main], 0.7f));
}

void build::addSacks(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids, std::vector<LoadPiece>* pieces) {

    constexpr float step = 0.112f;
    const int layers = std::min(layersFor(rng, maxHeight - 0.02f, step, 0.6f), 9);
    if (layers < 1) return;
    const float tall = step * static_cast<float>(layers) + 0.01f;
    stand(solids, 0, 0, 0, {kPalletLength, tall, kPalletWidth}, kSacks);

    const int kind = rng.nextInt(0, Packaging::kSacks - 1);
    const Color body = kind == 0 ? Color(0xcbae84) : kind == 1 ? Color(0xeeede7) : Color(0xe3ddc9);
    const Matrix4 base = b.frame;
    for (int layer = 0; layer < layers; ++layer) {
        const bool top = layer == layers - 1;
        const float way = layer % 2 ? -1.f : 1.f;// every other layer the other way round
        // Three across the pallet and two along it.
        for (int i = 0; i < 5; ++i) {
            const bool across = i < 3;
            const float x = across ? (static_cast<float>(i) - 1.f) * 0.395f : i == 3 ? -0.29f : 0.29f, z = across ? -0.15f : 0.238f;
            const float cx = way * x + rng.nextFloatSpread(0.018f), cz = way * z + rng.nextFloatSpread(0.012f);
            const float turned = (across ? 0.5f * math::PI : 0.f) + (rng.nextFloat() < 0.5f ? math::PI : 0.f), yaw = turned + rng.nextFloatSpread(0.05f);
            Sack sack;
            sack.kind = kind;
            sack.length = across ? 0.52f : 0.575f;
            sack.width = across ? 0.395f : 0.355f;
            sack.square = kind == 0 ? 7.f : 5.f;
            sack.colour = shade(body, rng.nextFloat(0.9f, 1.03f));
            const float under = 0.062f - 0.5f * step + static_cast<float>(layer) * step;
            if (pieces) {
                // Its rims lie on those beside it. The five weigh as much as their layer.
                const Vector3 size(sack.length - 0.06f, step, sack.width - 0.055f);
                const float density = kSacks * kPalletLength * kPalletWidth / (5.f * size.x * size.z);
                addPiece(*pieces, {cx, under, cz}, yaw, way * x, way * z, turned, size, density, [&, own = rng](SolidBuilder& o) mutable {
                    o.frame.makeTranslation(0.f, 0.5f * step, 0.f);
                    addSack(o, own, sack, [](float, float, bool) { return true; });
                });
            }
            b.frame = placed(base, cx, 0.062f + static_cast<float>(layer) * step, cz, yaw);
            const float co = std::cos(yaw), si = std::sin(yaw);
            addSack(b, rng, sack, [&](float px, float pz, bool up) {
                if (top && up) return true;
                // Only what is near the outside shows of the others.
                const float wx = cx + px * co + pz * si, wz = cz - px * si + pz * co;
                return std::min(kHalfX - std::abs(wx), kHalfZ - std::abs(wz)) < 0.085f;
            });
        }
    }
    b.frame = base;
    addCore(b, 0.07f, tall - 0.06f, Color(0x1f1a14), shade(body, 0.6f));
}
