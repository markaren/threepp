#include "threepp/extras/industrial/FactoryHall.hpp"

#include "HallFloor.hpp"
#include "SolidBuilder.hpp"

#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <string>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using namespace threepp::industrial::build;
    using Opening = FactoryHall::Opening;
    using Side = FactoryHall::Side;
    using Kind = Opening::Kind;

    // ------------------------------------------------------------------ sizes

    constexpr float kColumnDepth = 0.29f, kColumnWidth = 0.3f;
    constexpr float kPostDepth = 0.19f, kPostWidth = 0.2f;// of the posts in the gables
    constexpr float kGirt = 0.14f;                        // between the steel and the cladding
    constexpr float kChord = 0.12f, kWeb = 0.07f, kPurlin = 0.18f;
    constexpr float kWall = FactoryHall::wallThickness, kRoof = 0.2f;// over the cladding's outer faces
    constexpr float kRibDepth = 0.032f, kDeckDepth = 0.045f;
    constexpr float kPlinth = 0.4f, kFoundation = 0.3f;// over the floor, and under the ground
    // From the end frames to the gables' inner faces: half a truss, the posts and the girts.
    constexpr float kGable = kChord * 0.5f + 0.04f + kPostDepth + kGirt;
    static_assert(kGable - FactoryHall::gableDepth < 1e-6f && FactoryHall::gableDepth - kGable < 1e-6f);
    // The columns inside: square tubes, on plates that are narrow along the hall, where goods may stand beside them.
    constexpr float kInner = 0.25f, kInnerBaseX = 0.3f, kInnerBaseZ = 0.46f;
    constexpr float kOverhang = 0.28f;// of the roof past the walls
    constexpr float kGatePanel = 0.042f, kGateBack = 0.09f;// the gate's middle inside the wall's face
    constexpr float kTrackBend = 0.38f;
    constexpr float kLampLength = 1.2f, kLampWidth = 0.3f, kLampDrop = 0.15f;// under the trusses
    constexpr float kDiffuserLength = 1.08f, kDiffuserWidth = 0.1f;

    // Everything that follows from the parameters.
    struct Shape {
        const FactoryHall::Params& p;

        [[nodiscard]] float length() const { return static_cast<float>(p.bays) * p.bayLength; }
        [[nodiscard]] float halfX() const { return length() * 0.5f + kGable; }
        [[nodiscard]] float halfZ() const { return p.span * 0.5f; }
        [[nodiscard]] float frameX(int i) const { return -length() * 0.5f + static_cast<float>(i) * p.bayLength; }
        [[nodiscard]] float columnZ() const { return halfZ() - kGirt - kColumnDepth * 0.5f; }
        [[nodiscard]] float columnFace() const { return columnZ() - kColumnDepth * 0.5f; }
        [[nodiscard]] float slopeAngle() const { return std::atan(p.roofPitch); }
        // Middles of the chords, and the roof deck's lower face.
        [[nodiscard]] float bottomChord() const { return p.clearHeight + kChord * 0.5f; }
        [[nodiscard]] float topChord(float z) const {
            return bottomChord() + std::max(0.6f, 0.045f * freeSpan()) + p.roofPitch * (columnZ() - std::abs(z));
        }
        // The widest between two rows of columns.
        [[nodiscard]] float freeSpan() const {
            float from = -halfZ(), most = 0.f;
            for (const float z : p.innerColumns) {
                most = std::max(most, z - from);
                from = z;
            }
            return std::max(most, halfZ() - from);
        }
        [[nodiscard]] float deck(float z) const { return topChord(z) + (kChord * 0.5f + kPurlin) / std::cos(slopeAngle()); }
        // Panels in half a truss.
        [[nodiscard]] int panels() const { return std::max(2, static_cast<int>(std::lround(columnFace() / 1.65f))); }
        [[nodiscard]] float nodeZ(float i) const { return columnFace() * (1.f - i / static_cast<float>(panels())); }
        // Where two of a truss's diagonals meet on its lower chord: over a column inside, if one is near.
        [[nodiscard]] float lowerNode(float side, int i) const {
            const float z = side * nodeZ(static_cast<float>(i) + 0.5f), half = 0.5f * columnFace() / static_cast<float>(panels());
            for (const float c : p.innerColumns) {
                if (c > z - half && c <= z + half) return c;
            }
            return z;
        }
        // Half the roof over x, and one side of it: z of its eave, and its length up the slope.
        [[nodiscard]] float eaveX() const { return halfX() + kWall + kOverhang; }
        [[nodiscard]] float eaveZ() const { return halfZ() + kWall + kOverhang; }
        [[nodiscard]] float slope() const { return eaveZ() / std::cos(slopeAngle()); }
        [[nodiscard]] float columnHeight() const { return topChord(columnZ()) - kChord * 0.5f; }
        // Top of a gable's post.
        [[nodiscard]] float postHeight(float z) const { return topChord(z) + kChord * 0.5f - 0.02f; }
    };

    // What a hall can be built of.
    FactoryHall::Params bounded(FactoryHall::Params p) {

        p.bays = std::max(1, p.bays);
        p.bayLength = std::max(2.f, p.bayLength);
        p.span = std::max(6.f, p.span);
        p.clearHeight = std::max(3.f, p.clearHeight);
        p.roofPitch = std::clamp(p.roofPitch, 0.f, 0.5f);
        p.lampRows = std::max(0, p.lampRows);
        p.lampsPerBay = std::max(0, p.lampsPerBay);
        p.raised = std::max(0.f, p.raised);
        // Rows of columns at least a truss's panel apart, and as far from the walls.
        const float reach = 0.5f * p.span - 2.5f;
        std::sort(p.innerColumns.begin(), p.innerColumns.end());
        std::vector<float> rows;
        for (const float z : p.innerColumns) {
            if (std::abs(z) <= reach && (rows.empty() || z - rows.back() >= 2.5f)) rows.push_back(z);
        }
        p.innerColumns = std::move(rows);
        std::erase_if(p.pits, [](const FactoryHall::Area& a) { return !(a.x1 > a.x0 && a.z1 > a.z0); });
        return p;
    }

    bool isGable(Side side) { return side == Side::Left || side == Side::Right; }

    // ---------------------------------------------------------------- cladding

    // Trapezoidal sheet seen along its ribs: x across them, the outermost face at z = 0. A whole
    // number of ribs from x0 to x1.
    SheetPath ribs(float x0, float x1, float pitch, float depth, float crown, float flank, float bend) {

        const int count = std::max(1, static_cast<int>(std::lround((x1 - x0) / pitch)));
        const float step = (x1 - x0) / static_cast<float>(count), trough = (step - crown * step / pitch) * 0.5f;
        std::vector<Vector2> corners{{x0, -depth}};
        for (int i = 0; i < count; ++i) {
            const float a = x0 + step * static_cast<float>(i), b = a + step;
            corners.emplace_back(a + trough - flank, -depth);
            corners.emplace_back(a + trough, 0.f);
            corners.emplace_back(b - trough, 0.f);
            corners.emplace_back(b - trough + flank, -depth);
        }
        corners.emplace_back(x1, -depth);
        return roundedPath(corners, bend, 2);
    }

    struct Hole {
        float x0, x1, y0, y1;
    };

    // A sheet without ribs.
    SheetPath flat(float x0, float x1) { return roundedPath({Vector2(x0, 0.f), Vector2(x1, 0.f)}, 0.f); }

    // One face of cladding in the builder's frame: x across the ribs, y along them from y0 up to
    // top(x), z out of the face. `cuts` are places where top() bends.
    void clad(SolidBuilder& b, const SheetPath& sheet, float y0, const std::function<float(float)>& top, const std::vector<Hole>& holes,
              const std::vector<float>& cuts = {}, const std::function<float(float, float)>& shade = {}, const std::vector<float>& levels = {}) {

        std::vector<float> edges = cuts;
        for (const auto& h : holes) edges.insert(edges.end(), {h.x0, h.x1});
        std::sort(edges.begin(), edges.end());

        for (std::size_t i = 0; i + 1 < sheet.points.size(); ++i) {
            const auto &pa = sheet.points[i], &pb = sheet.points[i + 1];
            const auto &na = sheet.normals[i], &nb = sheet.normals[i + 1];
            if (pb.x - pa.x < 1e-6f && std::abs(pb.y - pa.y) < 1e-6f) continue;
            std::vector<float> stops{0.f};
            for (const float e : edges) {
                if (e > pa.x + 1e-4f && e < pb.x - 1e-4f) stops.push_back((e - pa.x) / (pb.x - pa.x));
            }
            stops.push_back(1.f);
            for (std::size_t k = 0; k + 1 < stops.size(); ++k) {
                const float s = stops[k], t = stops[k + 1];
                // The ends exactly, or rounding opens a crack to the next strip.
                const auto mix = [](const Vector2& u, const Vector2& v, float w) { return w >= 1.f ? v : Vector2(u.x + (v.x - u.x) * w, u.y + (v.y - u.y) * w); };
                const Vector2 a = mix(pa, pb, s), c = mix(pa, pb, t);
                // One normal for a strip of a bend: it is thinner than a pixel from a few metres away,
                // and multisampling reads varyings beside the strip, where theirs would be anything.
                const Vector2 an(na.x + nb.x, na.y + nb.y), cn = an;
                const float middle = (a.x + c.x) * 0.5f;

                // What the holes leave of this strip, from below.
                std::vector<const Hole*> over;
                for (const auto& h : holes) {
                    if (middle > h.x0 && middle < h.x1) over.push_back(&h);
                }
                std::sort(over.begin(), over.end(), [](const Hole* u, const Hole* v) { return u->y0 < v->y0; });

                const float topA = top(a.x), topC = top(c.x);
                const auto put = [&](const Vector2& p, const Vector2& n, float y) {
                    const float tone = shade ? shade(p.x, y) : 1.f;
                    b.colour.setRGB(tone, tone, tone);
                    const float len = std::hypot(n.x, n.y);
                    return b.vertex({p.x, y, p.y}, {n.x / len, 0, n.y / len}, y, p.x);
                };
                const auto strip = [&](float from, std::optional<float> to) {
                    float y = from;
                    for (const float level : levels) {
                        if (level <= y + 1e-3f || level >= to.value_or(std::min(topA, topC)) - 1e-3f) continue;
                        b.quad(put(a, an, y), put(c, cn, y), put(c, cn, level), put(a, an, level));
                        y = level;
                    }
                    b.quad(put(a, an, y), put(c, cn, y), put(c, cn, to.value_or(topC)), put(a, an, to.value_or(topA)));
                };
                float y = y0;
                for (const auto* h : over) {
                    if (h->y0 > y + 1e-3f) strip(y, h->y0);
                    y = std::max(y, h->y1);
                }
                if (y < std::min(topA, topC) - 1e-3f) strip(y, std::nullopt);
            }
        }
        b.colour.setRGB(1, 1, 1);
    }

    // ------------------------------------------------------------------ parts

    // The builders the hall's one-off parts are collected in, one for each material.
    struct Parts {
        SolidBuilder steel, zinc, liner, deck, outside, roof, core, trim, plinth, gate, dark, door, glass, opal, sky, sign, figure, hazard;

        void place(const Matrix4& m) {
            for (auto* b : {&steel, &zinc, &liner, &deck, &outside, &roof, &core, &trim, &plinth, &gate, &dark, &door, &glass, &opal, &sky, &sign, &figure, &hazard}) b->frame = m;
        }
    };

    Matrix4 basis(const Vector3& x, const Vector3& y, const Vector3& z, const Vector3& at) {

        Matrix4 m;
        m.makeBasis(x, y, z);
        m.setPosition(at);
        return m;
    }

    // Where a wall's openings are built: the origin on the floor under the opening's middle, in the
    // wall's inner face, z into the hall.
    Matrix4 openingFrame(const Shape& s, Side side, float at) {

        switch (side) {
            case Side::Front: return basis({-1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {at, 0, s.halfZ()});
            case Side::Back: return basis({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {at, 0, -s.halfZ()});
            case Side::Right: return basis({0, 0, 1}, {0, 1, 0}, {-1, 0, 0}, {s.halfX(), 0, at});
            default: return basis({0, 0, -1}, {0, 1, 0}, {1, 0, 0}, {-s.halfX(), 0, at});
        }
    }

    // A nut on a bolt's end, on a face at `at` whose normal is `out`.
    void bolt(SolidBuilder& b, const Vector3& at, const Vector3& out, float size = 0.015f) {

        const Matrix4 was = b.frame;
        const Vector3 other = std::abs(out.y) > 0.9f ? Vector3(1, 0, 0) : Vector3(0, 1, 0);
        Vector3 x, z;
        x.crossVectors(out, other).normalize();
        z.crossVectors(x, out);
        b.frame.multiply(basis(x, out, z, at));
        b.prism({0, 0, 0}, size * 1.25f, 0.003f, 14, true);
        b.prism({0, 0.003f, 0}, size, size * 0.85f, 6);
        b.prism({0, 0.003f + size * 0.85f, 0}, size * 0.55f, size * 0.5f, 10, true);
        b.frame = was;
    }

    // C-shaped cold-formed bar, its web on x = 0 and its flanges towards +x.
    void channel(SolidBuilder& b, float depth, float flange, const Vector3& from, const Vector3& to, const Vector3& side, float sheet = 0.0025f) {

        const float d = depth * 0.5f, lip = std::min(0.018f, flange * 0.4f);
        const auto path = roundedPath({{flange, -d + lip}, {flange, -d}, {0.f, -d}, {0.f, d}, {flange, d}, {flange, d - lip}}, 0.005f, 2);
        const Matrix4 was = b.frame;
        b.frame.multiply(framesAlong({from, to}, side).front());
        b.sheet(path, sheet, 0.f, from.distanceTo(to));
        b.frame = was;
    }

    std::shared_ptr<BufferGeometry> columnGeometry(const Shape& s) {

        SolidBuilder b;
        const float height = s.columnHeight();
        // Its flanges face the hall and the wall: the section's depth is along z.
        b.bar(beamSection(kColumnDepth, kColumnWidth, 0.0085f, 0.014f, 0.027f), {0, 0.055f, 0}, {0, height - 0.012f, 0}, {1, 0, 0});
        b.box({0, height - 0.006f, 0}, {kColumnWidth + 0.02f, 0.012f, kColumnDepth + 0.02f}, 0.002f);
        // Stiffeners where the truss's lower chord pushes.
        for (const float y : {s.bottomChord() - 0.07f, s.bottomChord() + 0.07f}) {
            for (const float x : {-1.f, 1.f}) b.box({x * 0.078f, y, 0}, {0.138f, 0.01f, kColumnDepth - 0.03f}, 0.001f);
        }
        return b.build();
    }

    // Base plate, grout and anchors, for the column and for the gable posts.
    std::shared_ptr<BufferGeometry> baseGeometry(float width, float depth) {

        SolidBuilder b;
        b.box({0, 0.0425f, 0}, {width, 0.025f, depth}, 0.002f);
        for (const float x : {-1.f, 1.f}) {
            for (const float z : {-1.f, 1.f}) bolt(b, {x * (width * 0.5f - 0.05f), 0.055f, z * (depth * 0.5f - 0.05f)}, {0, 1, 0}, 0.018f);
        }
        return b.build();
    }

    // Of a column inside the hall, between its foot and the truss's lower chord.
    std::shared_ptr<BufferGeometry> innerColumnGeometry(const Shape& s) {

        SolidBuilder b;
        const float top = s.p.clearHeight;
        b.bar(rectSection(kInner, kInner, 0.02f), {0, 0.055f, 0}, {0, top - 0.015f, 0}, {1, 0, 0});
        b.box({0, top - 0.0075f, 0}, {0.27f, 0.015f, 0.42f}, 0.002f);
        for (const float x : {-1.f, 1.f}) {
            for (const float z : {-1.f, 1.f}) bolt(b, {x * 0.09f, top - 0.015f, z * 0.17f}, {0, -1, 0}, 0.012f);
        }
        return b.build();
    }

    std::shared_ptr<BufferGeometry> groutGeometry(float width, float depth) {

        SolidBuilder b;
        b.uvScale = {0.5f, 0.5f};
        b.box({0, 0.015f, 0}, {width + 0.06f, 0.03f, depth + 0.06f}, 0.012f);
        return b.build();
    }

    // The square tubes of a truss, in the plane x = 0, y from the floor.
    struct Tube {
        Vector3 a, b;
        float width, corner;
    };

    std::vector<Tube> trussTubes(const Shape& s) {

        const float face = s.columnFace(), bottom = s.bottomChord();
        std::vector<Tube> out{{{0, bottom, -face + 0.02f}, {0, bottom, face - 0.02f}, kChord, 0.014f}};
        for (const float z : {-1.f, 1.f}) {
            const float end = s.halfZ() - kGirt;
            out.push_back({{0, s.topChord(end), z * end}, {0, s.topChord(0), 0}, kChord, 0.014f});
            for (int i = 0; i < s.panels(); ++i) {
                const float a = s.nodeZ(static_cast<float>(i)), m = s.lowerNode(z, i), c = s.nodeZ(static_cast<float>(i) + 1.f);
                out.push_back({{0, s.topChord(a), z * a}, {0, bottom, m}, i == 0 ? 0.09f : kWeb, i == 0 ? 0.011f : 0.009f});
                out.push_back({{0, bottom, m}, {0, s.topChord(c), z * c}, kWeb, 0.009f});
            }
        }
        return out;
    }

    std::shared_ptr<BufferGeometry> trussGeometry(const Shape& s) {

        SolidBuilder b;
        const float face = s.columnFace(), bottom = s.bottomChord();
        for (const auto& t : trussTubes(s)) b.bar(rectSection(t.width, t.width, t.corner), t.a, t.b, {1, 0, 0});
        for (const float z : {-1.f, 1.f}) {
            // The lower chord's end plate against the column.
            b.box({0, bottom, z * (face - 0.01f)}, {0.2f, 0.24f, 0.02f}, 0.002f);
            for (const float x : {-0.078f, 0.078f}) {
                for (const float y : {-0.09f, 0.09f}) bolt(b, {x, bottom + y, z * (face - 0.02f)}, {0, 0, -z});
            }
        }
        // Splices in the middle: flanges on the lower chord, unless a column carries it there, and a plate over the ridge.
        const bool carried = std::any_of(s.p.innerColumns.begin(), s.p.innerColumns.end(), [](float z) { return std::abs(z) < 0.35f; });
        for (const float z : {-1.f, 1.f}) {
            if (carried) continue;
            b.box({0, bottom, z * 0.0105f}, {0.23f, 0.23f, 0.02f}, 0.002f);
            for (const float x : {-0.088f, 0.088f}) {
                for (const float y : {-0.088f, 0.088f}) bolt(b, {x, bottom + y, z * 0.0205f}, {0, 0, z});
            }
        }
        for (const float x : {-1.f, 1.f}) b.box({x * (kChord * 0.5f + 0.005f), s.topChord(0) - 0.01f, 0}, {0.01f, 0.2f, 0.34f}, 0.001f);
        return b.build();
    }

    // Housing of a lamp that hangs from the trunking at y = 0, its long side along x.
    std::shared_ptr<BufferGeometry> lampGeometry() {

        SolidBuilder b;
        const float low = -kLampDrop, half = kLampWidth * 0.5f;
        const float x = kLampLength * 0.5f, dx = kDiffuserLength * 0.5f, dz = kDiffuserWidth * 0.5f;
        // Two trays with a gap for the air, joined by the driver's box over them.
        for (const float s : {-1.f, 1.f}) {
            const float z = s * 0.082f, top = low + 0.045f;
            b.box({0, low + 0.036f, z}, {kLampLength, 0.02f, 0.136f}, 0.003f);
            for (const float e : {-1.f, 1.f}) b.box({e * (dx + (x - dx) * 0.5f), low + 0.014f, z}, {x - dx, 0.028f, 0.136f}, 0.003f);
            for (const float e : {-1.f, 1.f}) b.box({0, low + 0.014f, z + e * (dz + 0.009f)}, {2 * dx, 0.028f, 0.018f}, 0.003f);
            for (int k = 0; k < 24; ++k) {
                b.box({-x + 0.05f + static_cast<float>(k) * (kLampLength - 0.1f) / 23.f, top + 0.012f, z}, {0.003f, 0.026f, 0.12f});
            }
        }
        b.box({0, low + 0.078f, 0}, {0.42f, 0.05f, 0.1f}, 0.006f);
        for (const float s : {-1.f, 1.f}) b.box({s * 0.48f, low + 0.034f, 0}, {0.03f, 0.012f, 2 * half - 0.02f}, 0.002f);
        for (const float s : {-1.f, 1.f}) b.box({s * 0.16f, -0.025f, 0}, {0.03f, 0.05f, 0.012f}, 0.001f);
        return b.build();
    }

    std::shared_ptr<BufferGeometry> diffuserGeometry() {

        SolidBuilder b;
        for (const float s : {-1.f, 1.f}) {
            b.patch({-kDiffuserLength * 0.5f, -kLampDrop + 0.008f, s * 0.082f - kDiffuserWidth * 0.5f}, {kDiffuserLength, 0, 0}, {0, 0, kDiffuserWidth}, {0, -1, 0});
        }
        return b.build();
    }

    // ---------------------------------------------------------------- openings

    // The boards that line a hole in the wall, with a flange on both faces that covers the cladding's
    // cut edge. `threshold` has a board at the bottom too.
    void reveal(SolidBuilder& b, float width, float y0, float y1, bool bottom, float flange = 0.075f) {

        constexpr float t = 0.02f, lip = 0.012f;
        const float w = width * 0.5f, depth = kWall + 2 * lip, z = -kWall * 0.5f;
        for (const float s : {-1.f, 1.f}) b.box({s * (w + t * 0.5f), (y0 + y1) * 0.5f, z}, {t, y1 - y0 + (bottom ? 2 * t : t), depth}, 0.002f, 1);
        b.box({0, y1 + t * 0.5f, z}, {width, t, depth}, 0.002f);
        if (bottom) b.box({0, y0 - t * 0.5f, z}, {width, t, depth}, 0.002f);
        for (const float face : {lip * 0.5f, -kWall - lip * 0.5f}) {
            for (const float s : {-1.f, 1.f}) {
                b.box({s * (w + flange * 0.5f + t * 0.5f), (y0 + y1) * 0.5f, face}, {flange, y1 - y0 + (bottom ? 2 * flange : flange), lip * 1.1f}, 0.003f, 1);
            }
            b.box({0, y1 + flange * 0.5f + t * 0.5f, face}, {width + 2 * flange, flange, lip * 1.1f}, 0.003f);
            if (bottom) b.box({0, y0 - flange * 0.5f - t * 0.5f, face}, {width + 2 * flange, flange, lip * 1.1f}, 0.003f);
        }
    }

    // Slanted yellow and black bands on an upright strip from its lower left corner at `at`, facing
    // along z the way `facing` says.
    void hazardStrip(SolidBuilder& b, const Vector3& at, float width, float height, float facing, const Color& paint, bool mirrored) {

        constexpr float pitch = 0.17f;
        const auto rise = [&](float x) { return mirrored ? width - x : x; };
        const int count = static_cast<int>((height + width) / pitch) + 1;
        for (int k = 0; k < count; ++k) {
            b.colour = k % 2 ? Color(0x141414) : paint;
            const float y0 = -width + pitch * static_cast<float>(k), y1 = y0 + pitch;
            const auto put = [&](float x, float y) { return b.vertex({at.x + x, at.y + std::clamp(y + rise(x), 0.f, height), at.z}, {0, 0, facing}, x, y); };
            // Split where the clamp bends the band's edges.
            std::vector<float> xs{0.f, width};
            for (const float edge : {-y0, -y1, height - y0, height - y1}) {
                const float x = mirrored ? width - edge : edge;
                if (x > 1e-4f && x < width - 1e-4f) xs.push_back(x);
            }
            std::sort(xs.begin(), xs.end());
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                b.quad(put(xs[i], y0), put(xs[i + 1], y0), put(xs[i + 1], y1), put(xs[i], y1));
            }
        }
        b.colour.setRGB(1, 1, 1);
    }

    // Where a gate's rollers run: up beside the opening, round a bend and in under the roof. Gives the
    // height and the distance from the wall's inner face at a length along it from the floor.
    Vector2 onTrack(float s, float height) {

        const float up = height + 0.12f, bend = kTrackBend * math::PI * 0.5f;
        if (s <= up) return {s, kGateBack};
        if (s <= up + bend) {
            const float a = (s - up) / kTrackBend;
            return {up + kTrackBend * std::sin(a), kGateBack + kTrackBend * (1.f - std::cos(a))};
        }
        const float in = s - up - bend;
        return {up + kTrackBend + in * 0.02f, kGateBack + kTrackBend + in};
    }

    // Outline of a gate's panel in the (x, z) of framesAlong(): x to the outside and z down it, with
    // the grooves its sheet is rolled with.
    Section panelSection(float height) {

        constexpr float t = kGatePanel * 0.5f, groove = 0.004f, w = 0.008f;
        const float h = height * 0.5f - 0.0015f;
        const std::vector<float> at{-height * 0.25f, 0.f, height * 0.25f};
        std::vector<Corner> c{{-t, h, 0.f}, {t, h, 0.f}};
        for (auto i = at.rbegin(); i != at.rend(); ++i) c.insert(c.end(), {{t, *i + w, 0.f}, {t - groove, *i, 0.f}, {t, *i - w, 0.f}});
        c.insert(c.end(), {{t, -h, 0.f}, {-t, -h, 0.f}});
        for (const float z : at) c.insert(c.end(), {{-t, z - w, 0.f}, {-t + groove, z, 0.f}, {-t, z + w, 0.f}});
        return section(c, 2);
    }

    // A gate's panels from the lowest up, in its openingFrame(): `out` is away from the hall while the
    // panel stands.
    struct GatePanel {
        Vector3 middle, up, out;
        float height;
    };

    float gateHalfWidth(const Opening& o) { return o.width * 0.5f + 0.045f; }

    std::vector<GatePanel> gatePanels(const Opening& o) {

        const float h = o.height, open = std::clamp(o.open, 0.f, 1.f) * (h - 0.05f);
        const int count = std::max(2, static_cast<int>(std::lround(h / 0.55f)));
        const float ph = h / static_cast<float>(count);
        std::vector<GatePanel> panels;
        for (int i = 0; i < count; ++i) {
            const float s0 = open + ph * static_cast<float>(i), s1 = s0 + ph;
            const auto lo = onTrack(s0 + 0.02f, h), hi = onTrack(s1 - 0.02f, h);
            GatePanel panel{{0, (lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f}, {0, hi.x - lo.x, hi.y - lo.y}, {}, ph};
            panel.up.normalize();
            panel.out.crossVectors({1, 0, 0}, panel.up).multiplyScalar(-1.f);
            panels.push_back(panel);
        }
        return panels;
    }

    // The far ends of a gate's tracks: y and z in its openingFrame().
    float trackReach(const Opening& o) { return o.height * 0.97f + 0.1f; }
    Vector2 trackEnd(const Opening& o) { return onTrack(o.height + 0.12f + kTrackBend * math::PI * 0.5f + trackReach(o), o.height); }

    // `ceiling` gives the roof deck's height at a distance from the wall's inner face and along it.
    void buildGate(Parts& p, const Opening& o, const Color& paint, const std::function<float(float, float)>& ceiling) {

        const auto panels = gatePanels(o);
        const int count = static_cast<int>(panels.size());
        const float w = o.width * 0.5f, h = o.height, ph = panels.front().height, wide = gateHalfWidth(o);
        const auto panel = panelSection(ph);
        const int glazed = std::min(count - 1, static_cast<int>(1.55f / ph));

        for (int i = 0; i < count; ++i) {
            const auto &[middle, up, out, height] = panels[static_cast<std::size_t>(i)];
            const auto on = [&](float x, float y, float z) {
                const auto& p = panels[static_cast<std::size_t>(i)];
                Vector3 v = p.middle;
                v.x += x;
                return v.addScaledVector(p.up, y).addScaledVector(p.out, z);
            };
            if (i != glazed) {
                // The outline's x is the panel's thickness and its z the panel's height.
                std::vector<Matrix4> ends;
                for (const float x : {-wide, wide}) ends.push_back(basis(out, {1, 0, 0}, up, on(x, 0, 0)));
                p.gate.sweep(panel, ends);
            } else {
                // Rails and mullions round panes of acrylic.
                const Matrix4 was = p.gate.frame;
                const Matrix4 m = basis({1, 0, 0}, up, out, middle);
                const float rail = 0.085f, clear = ph - 2 * rail;
                const int panes = std::max(2, static_cast<int>(std::lround(2 * wide / 0.72f)));
                const float step = 2 * wide / static_cast<float>(panes);
                p.gate.frame.multiply(m);
                for (const float s : {-1.f, 1.f}) p.gate.box({0, s * (ph - rail) * 0.5f, 0}, {2 * wide, rail - 0.003f, kGatePanel}, 0.003f);
                for (int k = 0; k <= panes; ++k) {
                    const bool edge = k == 0 || k == panes;
                    const float x = -wide + step * static_cast<float>(k) + (k == 0 ? 0.03f : k == panes ? -0.03f : 0.f);
                    p.gate.box({x, 0, 0}, {edge ? 0.06f : 0.07f, clear + 0.003f, kGatePanel}, 0.003f, 1);
                }
                p.gate.frame = was;
                const Matrix4 darkWas = p.dark.frame, glassWas = p.glass.frame;
                p.dark.frame.multiply(m);
                p.glass.frame.multiply(m);
                for (int k = 0; k < panes; ++k) {
                    const float x = -wide + step * (static_cast<float>(k) + 0.5f), half = step * 0.5f - 0.035f;
                    for (const float s : {-1.f, 1.f}) {
                        p.dark.box({x, s * (clear * 0.5f - 0.009f), 0}, {2 * half, 0.018f, kGatePanel + 0.012f}, 0.003f);
                        p.dark.box({x + s * (half - 0.009f), 0, 0}, {0.018f, clear, kGatePanel + 0.012f}, 0.003f, 1);
                    }
                    p.glass.patch({x - half, -clear * 0.5f, 0}, {2 * half, 0, 0}, {0, clear, 0}, {0, 0, 1});
                }
                p.dark.frame = darkWas;
                p.glass.frame = glassWas;
            }
            // Hinges at the joints and the rollers' brackets at the edges, on the side of the hall.
            const int hinges = std::max(2, static_cast<int>(std::lround(2 * w / 1.2f)));
            const Matrix4 was = p.zinc.frame, sealWas = p.dark.frame;
            p.zinc.frame.multiply(basis({1, 0, 0}, up, out, middle));
            // The seal in the joint to the next panel.
            if (i + 1 < count) {
                p.dark.frame.multiply(basis({1, 0, 0}, up, out, middle));
                p.dark.box({0, ph * 0.5f, 0}, {2 * wide - 0.002f, 0.02f, 0.016f});
                p.dark.frame = sealWas;
            }
            for (int k = 0; k <= hinges && i + 1 < count; ++k) {
                const float x = -w + 0.05f + (2 * w - 0.1f) * static_cast<float>(k) / static_cast<float>(hinges);
                p.zinc.box({x, ph * 0.5f, -kGatePanel * 0.5f - 0.003f}, {0.07f, 0.11f, 0.006f}, 0.002f);
            }
            for (const float s : {-1.f, 1.f}) p.zinc.box({s * (wide - 0.03f), -ph * 0.5f + 0.05f, -kGatePanel * 0.5f - 0.012f}, {0.06f, 0.09f, 0.024f}, 0.003f);
            p.zinc.frame = was;
            if (i == 0) {
                p.dark.bar(rectSection(0.05f, 0.04f, 0.012f), on(-wide, -ph * 0.5f - 0.012f, 0), on(wide, -ph * 0.5f - 0.012f, 0), {0, 0, 1});
            }
        }

        // Tracks: channels that open towards the gate, from the floor to the end of the level part.
        const float reach = trackReach(o);
        for (const float s : {-1.f, 1.f}) {
            const float x = s * (wide + 0.035f), up = h + 0.12f;
            const auto tip = trackEnd(o);
            const auto frames = framesAlong({{x, 0.02f, kGateBack}, {x, up + kTrackBend, kGateBack}, {x, tip.x, tip.y}}, {1, 0, 0}, kTrackBend, 10);
            // A U about the rollers, drawn as a closed section: its back away from the gate.
            constexpr float t = 0.003f, half = 0.028f, deep = 0.03f;
            std::vector<Corner> u{{deep, half, 0}, {deep, half - t, 0}, {t, half - t, 0}, {t, -half + t, 0}, {deep, -half + t, 0}, {deep, -half, 0}, {0, -half, 0}, {0, half, 0}};
            for (auto& c : u) c.x = (c.x - deep * 0.5f) * (s < 0 ? 1.f : -1.f);
            if (s > 0) std::reverse(u.begin(), u.end());
            p.zinc.sweep(section(u), frames);
            // Feet along the upright part and the hangers at the far end.
            for (float y = 0.25f; y < up; y += 0.75f) p.zinc.box({x + s * 0.03f, y, kGateBack * 0.5f}, {0.05f, 0.05f, kGateBack}, 0.003f);
            for (const float share : {0.45f, 0.97f}) {
                const auto on = onTrack(up + kTrackBend * math::PI * 0.5f + reach * share, h);
                const float hx = x + s * 0.02f;
                p.zinc.bar(rectSection(0.03f, 0.03f, 0.002f), {hx, on.x + 0.01f, on.y}, {hx, ceiling(on.y, hx) + 0.02f, on.y}, {1, 0, 0});
            }
        }
        {
            // A tie between the tracks' ends.
            const auto on = onTrack(h + 0.12f + kTrackBend * math::PI * 0.5f + reach * 0.97f, h);
            p.zinc.bar(rectSection(0.03f, 0.03f, 0.002f), {-wide - 0.055f, on.x + 0.05f, on.y}, {wide + 0.055f, on.x + 0.05f, on.y}, {0, 0, 1});
        }
        // The springs' shaft over the opening with its drums, and the motor at one end.
        const float y = h + 0.3f, z = 0.11f;
        p.zinc.bar(roundSection(0.0127f, 12), {-wide - 0.14f, y, z}, {wide + 0.14f, y, z}, {0, 1, 0});
        for (const float s : {-1.f, 1.f}) {
            p.zinc.bar(roundSection(0.07f, 24), {s * (wide - 0.02f), y, z}, {s * (wide + 0.06f), y, z}, {0, 1, 0});
            p.zinc.box({s * (wide + 0.1f), y, z * 0.5f}, {0.006f, 0.16f, z + 0.03f}, 0.001f);
            const float from = s * 0.12f, to = s * (0.12f + std::min(0.9f, w * 0.7f));
            std::vector<Matrix4> coil;
            const int turns = static_cast<int>(std::abs(to - from) / 0.011f);
            for (int k = 0; k <= turns * 2; ++k) {
                const float x = from + (to - from) * static_cast<float>(k) / static_cast<float>(turns * 2), r = k % 2 ? 0.048f : 0.042f;
                coil.push_back(basis({0, r, 0}, {s, 0, 0}, {0, 0, -s * r}, {x, y, z}));
            }
            p.dark.sweep(roundSection(1.f, 16), coil);
        }
        p.zinc.box({0, y, z * 0.5f}, {0.08f, 0.2f, z + 0.02f}, 0.003f);
        p.dark.box({wide + 0.27f, y - 0.05f, z + 0.02f}, {0.2f, 0.34f, 0.18f}, 0.015f);
        // Rubber along the opening's edge, posts that carry the tracks, and the warning bands.
        for (const float s : {-1.f, 1.f}) {
            p.dark.box({s * (w - 0.004f), h * 0.5f, 0.04f}, {0.03f, h, 0.05f}, 0.008f, 1);
            p.steel.bar(rectSection(0.12f, 0.1f, 0.01f), {s * (wide + 0.12f), 0, 0.055f}, {s * (wide + 0.12f), h + 0.62f, 0.055f}, {1, 0, 0});
            hazardStrip(p.hazard, {s * (wide + 0.12f) - 0.045f, 0.03f, 0.1065f}, 0.09f, 1.6f, 1.f, paint, s > 0);
        }
        p.steel.bar(rectSection(0.1f, 0.12f, 0.01f), {-wide - 0.06f, h + 0.56f, 0.055f}, {wide + 0.06f, h + 0.56f, 0.055f}, {0, 0, 1});
        reveal(p.trim, o.width, 0.f, h, false);
        for (const float s : {-1.f, 1.f}) hazardStrip(p.hazard, {s > 0 ? w + 0.012f : -w - 0.087f, 0.02f, -kWall - 0.0145f}, 0.075f, 1.6f, -1.f, paint, s > 0);
    }

    // Channels round an opening, for the girts that end beside it.
    void surround(Parts& p, float width, float y0, float y1, bool bottom) {

        const float x = width * 0.5f + 0.1f, z = kGirt * 0.5f, over = 0.1f;
        for (const float s : {-1.f, 1.f}) channel(p.zinc, kGirt, 0.055f, {s * x, bottom ? y0 - over : 0.02f, z}, {s * x, y1 + over, z}, {s, 0, 0});
        channel(p.zinc, kGirt, 0.055f, {-x - 0.055f, y1 + over, z}, {x + 0.055f, y1 + over, z}, {0, 1, 0});
        if (bottom) channel(p.zinc, kGirt, 0.055f, {-x - 0.055f, y0 - over, z}, {x + 0.055f, y0 - over, z}, {0, -1, 0});
    }

    // The sign over a door: a lit box with a figure on its way out, seen from the hall.
    void exitSign(Parts& p, float y, float z) {

        constexpr float w = 0.36f, h = 0.18f;
        p.trim.box({0, y, z}, {w + 0.02f, h + 0.02f, 0.04f}, 0.006f);
        const auto polygon = [&](const std::vector<Vector2>& ring, bool green, float lift) {
            auto& b = green ? p.sign : p.figure;
            for (std::size_t i = 1; i + 1 < ring.size(); ++i) {
                const auto put = [&](const Vector2& v) { return b.vertex({v.x, y + v.y, z + 0.0205f + lift}, {0, 0, 1}, v.x, v.y); };
                b.triangle(put(ring[0]), put(ring[i]), put(ring[i + 1]));
            }
        };
        const auto box = [&](float x0, float x1, float y0, float y1, bool green, float lift) { polygon({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, green, lift); };
        // A limb as a thick line.
        const auto limb = [&](Vector2 a, Vector2 c, float thick) {
            const float len = a.distanceTo(c), nx = -(c.y - a.y) / len * thick * 0.5f, ny = (c.x - a.x) / len * thick * 0.5f;
            polygon({{a.x + nx, a.y + ny}, {c.x + nx, c.y + ny}, {c.x - nx, c.y - ny}, {a.x - nx, a.y - ny}}, false, 0.001f);
        };
        box(-w * 0.5f, w * 0.5f, -h * 0.5f, h * 0.5f, true, 0.f);
        // The doorway, then the figure running to it from the left.
        box(0.075f, 0.145f, -0.065f, 0.068f, false, 0.0005f);
        std::vector<Vector2> head;
        for (int i = 0; i < 16; ++i) head.emplace_back(0.022f + 0.0125f * std::cos(math::TWO_PI * static_cast<float>(i) / 16.f), 0.053f + 0.0125f * std::sin(math::TWO_PI * static_cast<float>(i) / 16.f));
        polygon(head, false, 0.001f);
        limb({0.012f, 0.036f}, {-0.008f, -0.008f}, 0.024f);
        limb({0.01f, 0.032f}, {0.042f, 0.012f}, 0.01f);
        limb({0.006f, 0.034f}, {-0.032f, 0.018f}, 0.01f);
        limb({-0.03f, 0.02f}, {-0.036f, -0.004f}, 0.009f);
        limb({-0.006f, -0.004f}, {0.026f, -0.022f}, 0.012f);
        limb({0.025f, -0.02f}, {0.022f, -0.06f}, 0.011f);
        limb({-0.008f, -0.004f}, {-0.03f, -0.038f}, 0.012f);
        limb({-0.028f, -0.037f}, {-0.066f, -0.04f}, 0.01f);
        // An arrow to the door.
        limb({-0.15f, 0.f}, {-0.095f, 0.f}, 0.012f);
        polygon({{-0.1f, -0.02f}, {-0.075f, 0.f}, {-0.1f, 0.02f}}, false, 0.001f);
    }

    void buildDoor(Parts& p, const Opening& o) {

        const float w = o.width * 0.5f, h = o.height, z = -0.045f;
        reveal(p.trim, o.width, 0.f, h, false, 0.06f);
        surround(p, o.width, 0.f, h, false);
        // Frame, leaf with a pane, kick plate, hinges, closer and a push bar with its latch.
        for (const float s : {-1.f, 1.f}) p.door.box({s * (w - 0.022f), h * 0.5f, z}, {0.044f, h, 0.09f}, 0.003f, 1);
        p.door.box({0, h - 0.022f, z}, {o.width - 0.088f, 0.044f, 0.09f}, 0.003f);
        const float lw = o.width - 0.096f, lh = h - 0.058f, top = 0.01f + lh;
        const float px = lw * 0.18f, pw = 0.16f, py = 1.1f, ph = std::min(0.75f, top - 1.3f);
        const auto leaf = [&](float x0, float x1, float y0, float y1) {
            p.door.box({(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, z}, {x1 - x0, y1 - y0, 0.045f}, 0.f, 1);
        };
        leaf(-lw * 0.5f, lw * 0.5f, 0.01f, py);
        leaf(-lw * 0.5f, lw * 0.5f, py + ph, top);
        leaf(-lw * 0.5f, px, py, py + ph);
        leaf(px + pw, lw * 0.5f, py, py + ph);
        p.glass.patch({px, py, z}, {pw, 0, 0}, {0, ph, 0}, {0, 0, 1});
        for (const float s : {-1.f, 1.f}) {
            p.dark.box({px + pw * 0.5f + s * (pw * 0.5f - 0.006f), py + ph * 0.5f, z}, {0.018f, ph, 0.054f}, 0.003f, 1);
            p.dark.box({px + pw * 0.5f, py + ph * 0.5f + s * (ph * 0.5f - 0.006f), z}, {pw, 0.018f, 0.054f}, 0.003f);
        }
        const float face = z + 0.0225f;
        p.zinc.box({0, 0.16f, face + 0.001f}, {lw - 0.04f, 0.24f, 0.002f}, 0.0005f);
        for (const float y : {0.25f, 1.05f, h - 0.25f}) p.zinc.bar(roundSection(0.009f, 10), {-lw * 0.5f - 0.002f, y - 0.05f, face + 0.006f}, {-lw * 0.5f - 0.002f, y + 0.05f, face + 0.006f}, {1, 0, 0});
        p.zinc.box({-lw * 0.5f + 0.2f, top - 0.07f, face + 0.028f}, {0.24f, 0.055f, 0.05f}, 0.005f);
        p.zinc.bar(rectSection(0.02f, 0.008f, 0.002f), {-lw * 0.5f + 0.28f, top - 0.035f, face + 0.035f}, {-lw * 0.5f + 0.07f, h - 0.03f, 0.012f}, {1, 0, 0});
        const float bar = 0.98f;
        for (const float s : {-1.f, 1.f}) p.dark.box({s * (lw * 0.5f - 0.07f), bar, face + 0.03f}, {0.05f, 0.14f, 0.06f}, 0.008f);
        p.zinc.bar(roundSection(0.016f, 16), {-lw * 0.5f + 0.09f, bar, face + 0.062f}, {lw * 0.5f - 0.09f, bar, face + 0.062f}, {0, 1, 0});
        // A lever on the outside.
        const float back = z - 0.0225f, lx = lw * 0.5f - 0.07f;
        p.zinc.box({lx, bar, back - 0.004f}, {0.04f, 0.2f, 0.008f}, 0.002f);
        p.zinc.sweep(roundSection(0.01f, 12), framesAlong({{lx, bar + 0.02f, back - 0.004f}, {lx, bar + 0.02f, back - 0.055f}, {lx - 0.12f, bar + 0.02f, back - 0.055f}}, {0, 1, 0}, 0.012f, 5));
        p.plinth.box({0, 0.006f, -kWall * 0.5f}, {o.width, 0.012f, kWall + 0.02f}, 0.003f);
        exitSign(p, h + 0.27f, 0.032f);
    }

    void buildWindow(Parts& p, const Opening& o) {

        const float w = o.width * 0.5f, y0 = o.sill, y1 = o.sill + o.height, z = -kWall * 0.5f;
        reveal(p.trim, o.width, y0, y1, true);
        surround(p, o.width, y0, y1, true);
        constexpr float f = 0.05f, d = 0.07f;
        for (const float s : {-1.f, 1.f}) p.dark.box({s * (w - f * 0.5f), (y0 + y1) * 0.5f, z}, {f, o.height, d}, 0.004f, 1);
        for (const float y : {y0 + f * 0.5f, y1 - f * 0.5f}) p.dark.box({0, y, z}, {o.width - 2 * f, f, d}, 0.004f);
        const int panes = std::max(1, static_cast<int>(std::lround(o.width / 1.25f)));
        const float step = (o.width - f) / static_cast<float>(panes);
        for (int k = 1; k < panes; ++k) p.dark.box({-w + f * 0.5f + step * static_cast<float>(k), (y0 + y1) * 0.5f, z}, {f * 0.9f, o.height - 2 * f, d * 0.94f}, 0.004f, 1);
        p.glass.patch({-w + f, y0 + f, z}, {o.width - 2 * f, 0, 0}, {0, o.height - 2 * f, 0}, {0, 0, 1});
    }

    // --------------------------------------------------------------- materials

    std::shared_ptr<MeshStandardMaterial> plain(const char* name, const Color& colour, float roughness, float metalness = 0.f, bool tinted = false) {

        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->color = colour;
        m->roughness = roughness;
        m->metalness = metalness;
        m->vertexColors = tinted;
        return m;
    }

    std::shared_ptr<MeshStandardMaterial> glowing(const char* name, float radiance) {

        auto m = plain(name, Color(0.85f, 0.85f, 0.85f), 0.45f);
        m->emissive = Color(1.f, 0.985f, 0.95f);
        m->emissiveIntensity = radiance;
        return m;
    }

    void addMesh(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material, bool casts = true) {

        if (b.empty()) return;
        auto mesh = Mesh::create(b.build(), material);
        mesh->name = name;
        mesh->castShadow = casts;
        mesh->receiveShadow = true;
        to.add(mesh);
    }

    void addInstanced(Object3D& to, const char* name, const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material,
                      const std::vector<Matrix4>& where, bool casts = true) {

        if (where.empty()) return;
        auto mesh = InstancedMesh::create(geometry, material, where.size());
        mesh->name = name;
        for (std::size_t i = 0; i < where.size(); ++i) mesh->setMatrixAt(i, where[i]);
        mesh->instanceMatrix()->needsUpdate();
        mesh->computeBoundingSphere();
        mesh->castShadow = casts;
        mesh->receiveShadow = true;
        to.add(mesh);
    }

    Matrix4 at(float x, float y, float z, float yaw = 0.f) {

        Matrix4 m, turn;
        m.makeTranslation(x, y, z);
        return m.multiply(turn.makeRotationY(yaw));
    }

    // Middles of a gable's posts: one on each side of its gates, others so that none are over 5.5 m apart.
    std::vector<float> gablePosts(const Shape& s, Side side, const std::vector<Opening>& openings) {

        std::vector<float> fixed{-s.halfZ(), s.halfZ()};
        for (const auto& o : openings) {
            if (o.side != side || o.kind != Kind::Gate) continue;
            for (const float k : {-1.f, 1.f}) fixed.push_back(o.at + k * (o.width * 0.5f + 0.24f + kPostWidth * 0.5f));
        }
        std::sort(fixed.begin(), fixed.end());
        std::vector<float> out;
        for (std::size_t i = 0; i + 1 < fixed.size(); ++i) {
            const float a = fixed[i], b = fixed[i + 1];
            bool gate = false;
            for (const auto& o : openings) gate = gate || (o.side == side && o.kind == Kind::Gate && o.at > a && o.at < b);
            const int pieces = gate ? 1 : std::max(1, static_cast<int>(std::ceil((b - a) / 5.5f - 1e-3f)));
            for (int k = 1; k < pieces; ++k) out.push_back(a + (b - a) * static_cast<float>(k) / static_cast<float>(pieces));
            if (i + 2 < fixed.size()) out.push_back(b);
        }
        // Beside the columns that stand under the end frames, on the side that is free.
        constexpr float beside = 0.42f;
        for (float& z : out) {
            for (const float c : s.p.innerColumns) {
                if (std::abs(z - c) >= beside) continue;
                const auto free = [&](float at) {
                    return std::none_of(openings.begin(), openings.end(), [&](const Opening& o) {
                        return o.side == side && std::abs(o.at - at) < o.width * 0.5f + 0.1f + kPostWidth * 0.5f && o.kind != Kind::Window;
                    });
                };
                const float near = z < c ? c - beside : c + beside;
                z = free(near) ? near : 2.f * c - near;
            }
        }
        return out;
    }

    // The openings moved to where the steel leaves room for them.
    std::vector<Opening> fitted(const Shape& s, const std::vector<Opening>& wanted) {

        std::vector<Opening> out;
        const auto overlaps = [&](const Opening& o) {
            for (const auto& q : out) {
                if (q.side != o.side) continue;
                // A gate's shaft, tracks and header, and a door's sign, need room over the opening.
                const auto top = [](const Opening& a) { return a.sill + a.height + (a.kind == Kind::Gate ? 0.7f : a.kind == Kind::Door ? 0.4f : 0.1f); };
                const auto apart = [](const Opening& a) { return a.kind == Kind::Gate ? 0.4f : 0.12f; };
                if (std::abs(q.at - o.at) < (q.width + o.width) * 0.5f + std::max(apart(q), apart(o)) && o.sill < top(q) && q.sill < top(o)) return true;
            }
            return false;
        };
        // Gates first: the gables' posts stand beside them.
        for (const Kind kind : {Kind::Gate, Kind::Door, Kind::Window}) {
            for (Opening o : wanted) {
                if (o.kind != kind) continue;
                o.width = std::max(0.4f, o.width);
                if (o.kind != Kind::Window) o.sill = 0.f;
                else o.sill = std::max(kPlinth + 0.1f, o.sill);
                o.height = std::min(o.height, s.p.clearHeight - o.sill - (o.kind == Kind::Gate ? 0.75f : 0.2f));
                if (o.height < 0.3f) continue;

                const bool gable = isGable(o.side);
                std::vector<float> steel;
                float half = kColumnWidth * 0.5f;
                if (gable) {
                    half = (s.p.innerColumns.empty() ? kPostWidth : std::max(kPostWidth, kInner)) * 0.5f;
                    steel = {-s.columnZ(), s.columnZ()};
                    steel.insert(steel.end(), s.p.innerColumns.begin(), s.p.innerColumns.end());
                    if (kind != Kind::Gate) {
                        for (const float z : gablePosts(s, o.side, out)) steel.push_back(z);
                    }
                    std::sort(steel.begin(), steel.end());
                } else {
                    for (int i = 0; i <= s.p.bays; ++i) steel.push_back(s.frameX(i));
                }
                const float margin = half + (o.kind == Kind::Gate ? 0.26f : 0.1f) + o.width * 0.5f;
                std::optional<float> best;
                for (std::size_t i = 0; i + 1 < steel.size(); ++i) {
                    const float a = steel[i] + margin, b = steel[i + 1] - margin;
                    if (a > b + 1e-3f) continue;
                    Opening tried = o;
                    tried.at = a > b ? (a + b) * 0.5f : std::clamp(o.at, a, b);
                    if (overlaps(tried)) continue;
                    if (!best || std::abs(tried.at - o.at) < std::abs(*best - o.at)) best = tried.at;
                }
                if (!best) continue;
                o.at = *best;
                out.push_back(o);
            }
        }
        return out;
    }

    // Bars along a wall at the given heights, interrupted by the openings.
    template<class Put>
    void between(float from, float to, float y, const std::vector<Hole>& holes, const Put& put) {

        std::vector<std::pair<float, float>> gaps;
        for (const auto& h : holes) {
            if (y > h.y0 - 0.05f && y < h.y1 + 0.05f) gaps.emplace_back(h.x0, h.x1);
        }
        std::sort(gaps.begin(), gaps.end());
        float x = from;
        for (const auto& g : gaps) {
            if (g.first > x + 0.05f) put(x, g.first);
            x = std::max(x, g.second);
        }
        if (to > x + 0.05f) put(x, to);
    }

    std::vector<Hole> holesIn(const std::vector<Opening>& openings, Side side, float grow, bool toFloor) {

        std::vector<Hole> out;
        for (const auto& o : openings) {
            if (o.side != side) continue;
            out.push_back({o.at - o.width * 0.5f - grow, o.at + o.width * 0.5f + grow, toFloor && o.kind != Kind::Window ? -1.f : o.sill - grow, o.sill + o.height + grow});
        }
        return out;
    }

    struct Line {
        Vector3 a, b;
    };

    // The girts between the steel and a wall's lining.
    std::vector<Line> girts(const Shape& s, Side side, const std::vector<Opening>& openings) {

        const bool gable = isGable(side);
        const float sign = side == Side::Front || side == Side::Right ? 1.f : -1.f, Z = s.halfZ();
        const float off = sign * ((gable ? s.halfX() : Z) - kGirt * 0.5f), reach = (gable ? Z : s.halfX()) - 0.02f;
        const auto on = [&](float x, float y) { return gable ? Vector3(off, y, x) : Vector3(x, y, off); };
        const int rows = std::max(2, static_cast<int>(std::lround(s.deck(gable ? s.halfX() : Z) / 1.6f)));
        const auto clear = holesIn(openings, side, 0.1f, true);
        std::vector<Line> out;
        for (int k = 0; k < rows + (gable ? 2 : 0); ++k) {
            const float y = kPlinth + 0.1f + (s.deck(Z) - kPlinth - 0.35f) * static_cast<float>(k) / static_cast<float>(rows - 1);
            float limit = reach;
            if (gable && y > s.deck(Z) - 0.15f) limit = s.p.roofPitch > 0.f ? std::min(reach, Z - (y + 0.15f - s.deck(Z)) / s.p.roofPitch) : 0.f;
            if (limit < 0.3f) continue;
            between(-limit, limit, y, clear, [&](float a, float b) { out.push_back({on(a, y), on(b, y)}); });
        }
        return out;
    }

    // Rods crossed in the end bays, from a to b and from c to d, `apart` along that axis where they pass.
    struct Cross {
        Vector3 a, b, c, d, apart;
    };

    std::vector<Cross> bracing(const Shape& s, const std::vector<Opening>& openings) {

        std::vector<Cross> out;
        std::vector<int> bays{0};
        if (s.p.bays > 1) bays.push_back(s.p.bays - 1);
        for (const int bay : bays) {
            const float a = s.frameX(bay), b = s.frameX(bay + 1);
            for (const Side side : {Side::Back, Side::Front}) {
                const float sign = side == Side::Front ? 1.f : -1.f, z = sign * s.columnZ();
                // Not where a gate or a door is in the way.
                const bool blocked = std::any_of(openings.begin(), openings.end(), [&](const Opening& o) {
                    return o.side == side && o.kind != Kind::Window && o.at > a && o.at < b;
                });
                if (!blocked) {
                    const float low = 0.35f, high = s.topChord(s.columnZ()) - 0.45f;
                    out.push_back({{a, low, z}, {b, high, z}, {b, low, z}, {a, high, z}, {0, 0, 1}});
                }
                // The same under the roof, from panel point to panel point.
                for (int k = 0; k < s.panels(); k += 2) {
                    const float z0 = s.nodeZ(static_cast<float>(k)), z1 = s.nodeZ(static_cast<float>(std::min(k + 2, s.panels())));
                    const auto on = [&](float x, float zz) { return Vector3(x, s.topChord(zz) - 0.02f, sign * zz); };
                    out.push_back({on(a, z0), on(b, z1), on(b, z0), on(a, z1), {0, 1, 0}});
                }
            }
        }
        return out;
    }

    // Purlins on the trusses' panel points, and the way each one's web stands.
    struct Purlin {
        Vector3 a, b, up;
    };

    std::vector<Purlin> purlins(const Shape& s) {

        const float theta = s.slopeAngle(), lift = (kChord + kPurlin) * 0.5f + 0.001f;
        std::vector<float> where{s.columnZ(), 0.13f};
        for (int i = 1; i < s.panels(); ++i) where.push_back(s.nodeZ(static_cast<float>(i)));
        std::vector<Purlin> out;
        for (const float side : {-1.f, 1.f}) {
            for (const float z : where) {
                const Vector3 a(-s.halfX() + 0.01f, s.topChord(z) + lift * std::cos(theta), side * (z + lift * std::sin(theta))), b(s.halfX() - 0.01f, a.y, a.z);
                out.push_back({a, b, {0, std::sin(theta), -side * std::cos(theta)}});
            }
        }
        return out;
    }

    // Eaves beams between the columns, and ties between the trusses' lower chords.
    std::vector<Line> eavesBeams(const Shape& s) {

        const float y = s.topChord(s.columnZ()) - 0.3f;
        std::vector<Line> out;
        for (int i = 0; i < s.p.bays; ++i) {
            for (const float z : {-1.f, 1.f}) out.push_back({{s.frameX(i) + 0.005f, y, z * s.columnZ()}, {s.frameX(i + 1) - 0.005f, y, z * s.columnZ()}});
        }
        return out;
    }

    std::vector<Line> trussTies(const Shape& s) {

        const float node = s.nodeZ(static_cast<float>(s.panels() / 2) + 0.5f), in = kChord * 0.5f;
        std::vector<Line> out;
        for (int i = 0; i < s.p.bays; ++i) {
            for (const float z : {-1.f, 1.f}) out.push_back({{s.frameX(i) + in, s.bottomChord(), z * node}, {s.frameX(i + 1) - in, s.bottomChord(), z * node}});
        }
        return out;
    }

    // Middles of the trunkings, z, and where each lamp hangs from them.
    float trunkingY(const Shape& s) { return s.p.clearHeight - 0.03f; }

    std::vector<float> trunkings(const Shape& s) {

        std::vector<float> out;
        for (int r = 0; r < s.p.lampRows; ++r) {
            float z = -s.halfZ() + (static_cast<float>(r) + 0.5f) * s.p.span / static_cast<float>(s.p.lampRows);
            // Past the columns.
            for (const float c : s.p.innerColumns) {
                if (std::abs(z - c) < 0.35f) z = z < c ? c - 0.35f : c + 0.35f;
            }
            out.push_back(z);
        }
        return out;
    }

    std::vector<Vector3> lampHangers(const Shape& s) {

        std::vector<Vector3> out;
        for (const float z : trunkings(s)) {
            for (int i = 0; i < s.p.bays; ++i) {
                for (int k = 0; k < s.p.lampsPerBay; ++k) {
                    out.emplace_back(s.frameX(i) + (static_cast<float>(k) + 0.5f) * s.p.bayLength / static_cast<float>(s.p.lampsPerBay), trunkingY(s) - 0.028f, z);
                }
            }
        }
        return out;
    }

    // The rooflights in one side of the roof: x, and y up the slope from the eave.
    constexpr float kRooflightFrame = 0.03f;

    std::vector<Hole> rooflights(const Shape& s) {

        std::vector<Hole> out;
        if (!s.p.rooflights) return out;
        // In the middle of the bays, clear of eaves and ridge.
        for (int i = 0; i < s.p.bays; ++i) {
            const float x = s.frameX(i) + s.p.bayLength * 0.5f;
            out.push_back({x - 0.6f, x + 0.6f, s.slope() * 0.24f, s.slope() * 0.84f});
        }
        return out;
    }

    // Of the panes that shine, on both sides.
    float rooflightArea(const Shape& s) {

        float area = 0.f;
        for (const auto& h : rooflights(s)) area += 2.f * (h.x1 - h.x0 - 2 * kRooflightFrame) * (h.y1 - h.y0 - 2 * kRooflightFrame);
        return area;
    }

    // What is left of a piece of floor.
    std::vector<FactoryHall::Area> without(const FactoryHall::Area& all, const std::vector<FactoryHall::Area>& pits) {

        std::vector<float> zs{all.z0, all.z1};
        for (const auto& p : pits) {
            for (const float z : {p.z0, p.z1}) {
                if (z > all.z0 && z < all.z1) zs.push_back(z);
            }
        }
        std::sort(zs.begin(), zs.end());
        std::vector<FactoryHall::Area> out;
        for (std::size_t i = 0; i + 1 < zs.size(); ++i) {
            const float from = zs[i], to = zs[i + 1], middle = (from + to) * 0.5f;
            if (to - from < 1e-4f) continue;
            std::vector<std::pair<float, float>> gaps;
            for (const auto& p : pits) {
                if (middle > p.z0 && middle < p.z1) gaps.emplace_back(p.x0, p.x1);
            }
            std::sort(gaps.begin(), gaps.end());
            float x = all.x0;
            for (const auto& [a, b] : gaps) {
                if (a > x + 1e-4f) out.push_back({x, std::min(a, all.x1), from, to});
                x = std::max(x, b);
            }
            if (x < all.x1 - 1e-4f) out.push_back({x, all.x1, from, to});
        }
        return out;
    }

    // The foundation under a gate or a door of a raised hall: along the wall, and up to where.
    struct Sill {
        float from, to, top;
    };

    std::vector<Sill> sills(const Shape& s, const Opening& o) {

        const float a = o.at - o.width * 0.5f, b = o.at + o.width * 0.5f;
        std::vector<Sill> out;
        float x = a;
        auto pits = s.p.pits;
        std::sort(pits.begin(), pits.end(), [](const FactoryHall::Area& p, const FactoryHall::Area& q) { return p.x0 < q.x0; });
        for (const auto& p : pits) {
            const bool crosses = (o.side == Side::Back && p.z0 < -s.halfZ() && p.z1 > -s.halfZ()) || (o.side == Side::Front && p.z1 > s.halfZ() && p.z0 < s.halfZ());
            if (!crosses || p.x1 <= x || p.x0 >= b) continue;
            if (p.x0 > x) out.push_back({x, p.x0, 0.f});
            out.push_back({std::max(x, p.x0), std::min(b, p.x1), -FactoryHall::pitDepth});
            x = std::min(b, p.x1);
        }
        if (x < b - 1e-4f) out.push_back({x, b, 0.f});
        return out;
    }

    // -------------------------------------------------------------- colliders

    struct Colliders {
        std::vector<ColliderBox> boxes;

        // In a frame of three axes at right angles.
        void box(const Matrix4& frame, const Vector3& centre, const Vector3& size) {

            Quaternion turn;
            turn.setFromRotationMatrix(frame);
            boxes.push_back({Vector3(centre).applyMatrix4(frame), size, turn, 0.f});
        }

        void box(const Vector3& low, const Vector3& high) {

            boxes.push_back({{(low.x + high.x) * 0.5f, (low.y + high.y) * 0.5f, (low.z + high.z) * 0.5f}, {high.x - low.x, high.y - low.y, high.z - low.z}, Quaternion(), 0.f});
        }

        // A bar from a to b, `width` along `side` and `depth` across it.
        void bar(const Vector3& a, const Vector3& b, float width, float depth, const Vector3& side) {

            Vector3 along = b, x = side, z;
            along.sub(a).normalize();
            x.addScaledVector(along, -x.dot(along)).normalize();
            z.crossVectors(x, along);
            box(basis(x, along, z, {(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f}), {}, {width, a.distanceTo(b), depth});
        }
    };

    // From a wall's inner face outwards: x along the wall.
    void wallColliders(Colliders& c, const Shape& s, Side side, const std::vector<Opening>& openings) {

        const bool gable = isGable(side);
        const float sign = side == Side::Front || side == Side::Right ? 1.f : -1.f;
        const float off = gable ? s.halfX() : s.halfZ(), top = s.deck(s.halfZ()), low = -kFoundation - s.p.raised;
        const float half = gable ? s.halfZ() : s.halfX() + kWall;
        const auto slab = [&](float x0, float x1, float y0, float y1, float in, float out) {
            const float a = sign * (off + in), b = sign * (off + out), d0 = std::min(a, b), d1 = std::max(a, b);
            if (gable) c.box({d0, y0, x0}, {d1, y1, x1});
            else c.box({x0, y0, d0}, {x1, y1, d1});
        };

        // Whole pieces between the gates and doors, and what is over these. Windows are part of the wall.
        auto holes = openings;
        std::erase_if(holes, [&](const Opening& o) { return o.side != side || o.kind == Kind::Window; });
        std::sort(holes.begin(), holes.end(), [](const Opening& a, const Opening& b) { return a.at < b.at; });
        float x = -half;
        for (const auto& o : holes) {
            const float a = o.at - o.width * 0.5f, b = o.at + o.width * 0.5f;
            slab(x, a, low, top, 0.f, kWall);
            slab(a, b, o.height, top, 0.f, kWall);
            if (o.kind == Kind::Door) slab(a, b, 0.f, o.height, 0.0225f, kWall);
            if (s.p.raised > 0.f) {
                for (const auto& l : sills(s, o)) slab(l.from, l.to, low, std::min(l.top, -kFoundation), 0.f, kWall);
            }
            x = b;
        }
        slab(x, half, low, top, 0.f, kWall);
        between(-half, half, 0.1f, holesIn(openings, side, 0.02f, true), [&](float a, float b) { slab(a, b, low, kPlinth, -0.02f, kWall + 0.02f); });
        for (const auto& g : girts(s, side, openings)) c.bar(g.a, g.b, kGirt, 0.055f, gable ? Vector3(1, 0, 0) : Vector3(0, 0, 1));
        if (!gable || s.p.roofPitch <= 0.f) return;

        // The triangle under the roof: a board along each slope, and steps below them.
        const float theta = s.slopeAngle(), rise = s.halfZ() * s.p.roofPitch, deep = 0.7f, x0 = sign * (off + kWall * 0.5f);
        for (const float k : {-1.f, 1.f}) {
            const Vector3 up(0, std::sin(theta), -k * std::cos(theta)), normal(0, std::cos(theta), k * std::sin(theta));
            const float length = s.halfZ() / std::cos(theta);
            Vector3 middle(x0, top, k * s.halfZ());
            middle.addScaledVector(up, length * 0.5f).addScaledVector(normal, -deep * 0.5f);
            c.box(basis({k, 0, 0}, up, normal, middle), {}, {kWall, length, deep});
        }
        const float step = deep / std::cos(theta);
        for (float y = step; y < rise; y += step) {
            const float reach = (rise - y) / s.p.roofPitch;
            slab(-reach, reach, top + y - step, top + y, 0.f, kWall);
        }
    }

    void gateColliders(Colliders& c, const Shape& s, const Opening& o) {

        const Matrix4 frame = openingFrame(s, o.side, o.at);
        const auto to = [&](const Vector3& v) { return Vector3(v).applyMatrix4(frame); };
        const auto turned = [&](const Vector3& v) { return Vector3(v).transformDirection(frame); };
        const float wide = gateHalfWidth(o), h = o.height;
        for (const auto& p : gatePanels(o)) {
            Vector3 low = p.middle, high = p.middle;
            low.addScaledVector(p.up, -p.height * 0.5f);
            high.addScaledVector(p.up, p.height * 0.5f);
            c.bar(to(low), to(high), 2 * wide, kGatePanel, turned({1, 0, 0}));
        }
        const auto end = trackEnd(o);
        for (const float k : {-1.f, 1.f}) {
            // The post and the track beside it, and the track's level part.
            c.box(frame, {k * (wide + 0.12f), (h + 0.62f) * 0.5f, 0.055f}, {0.12f, h + 0.62f, 0.1f});
            const float x = k * (wide + 0.035f), up = h + 0.12f;
            c.bar(to({x, 0.02f, kGateBack}), to({x, up, kGateBack}), 0.03f, 0.056f, turned({1, 0, 0}));
            c.bar(to({x, up + kTrackBend, kGateBack + kTrackBend}), to({x, end.x, end.y}), 0.03f, 0.056f, turned({1, 0, 0}));
        }
        c.box(frame, {0, h + 0.56f, 0.055f}, {2 * wide + 0.12f, 0.12f, 0.1f});
    }

}// namespace

std::vector<FactoryHall::Opening> FactoryHall::openings(const Params& params) {

    const auto p = bounded(params);
    return fitted(Shape{p}, p.standard ? standardOpenings(p) : p.openings);
}

std::vector<ColliderBox> FactoryHall::colliders() const { return colliders(params_); }

std::vector<ColliderBox> FactoryHall::colliders(const Params& params) {

    const auto p = bounded(params);
    const Shape s{p};
    const auto openings = FactoryHall::openings(p);
    const float X = s.halfX(), Z = s.halfZ(), theta = s.slopeAngle();
    Colliders c;

    const float under = p.pits.empty() ? kFoundation : pitDepth;// the pits' sides are the floor's
    for (const auto& a : without({-X - kWall, X + kWall, -Z - kWall, Z + kWall}, p.pits)) c.box({a.x0, -under, a.z0}, {a.x1, 0.f, a.z1});
    for (const auto& a : p.pits) c.box({a.x0, -pitDepth - 0.2f, a.z0}, {a.x1, -pitDepth, a.z1});
    for (const Side side : {Side::Front, Side::Back, Side::Right, Side::Left}) wallColliders(c, s, side, openings);
    for (const auto& o : openings) {
        if (o.kind == Kind::Gate) gateColliders(c, s, o);
    }
    for (const float side : {-1.f, 1.f}) {
        // Each side of the roof reaches past the ridge by what closes the notch between the two.
        const Vector3 up(0, std::sin(theta), -side * std::cos(theta)), normal(0, std::cos(theta), side * std::sin(theta));
        const float length = s.slope() + kRoof * p.roofPitch;
        Vector3 middle(0, s.deck(s.eaveZ()), side * s.eaveZ());
        middle.addScaledVector(up, length * 0.5f).addScaledVector(normal, kRoof * 0.5f);
        c.box(basis({side, 0, 0}, up, normal, middle), {}, {2 * s.eaveX(), length, kRoof});
    }

    const auto standing = [&](float x, float z, float width, float depth, float height, float baseX, float baseZ) {
        c.box({x - width * 0.5f, 0.f, z - depth * 0.5f}, {x + width * 0.5f, height, z + depth * 0.5f});
        c.box({x - baseX * 0.5f, 0.f, z - baseZ * 0.5f}, {x + baseX * 0.5f, 0.055f, z + baseZ * 0.5f});
    };
    for (const auto& v : innerColumns(p)) standing(v.x, v.z, kInner, kInner, p.clearHeight, kInnerBaseX, kInnerBaseZ);
    for (int i = 0; i <= p.bays; ++i) {
        for (const float z : {-1.f, 1.f}) standing(s.frameX(i), z * s.columnZ(), kColumnWidth, kColumnDepth, s.columnHeight(), 0.42f, 0.42f);
        for (const auto& t : trussTubes(s)) {
            const Vector3 at(s.frameX(i), 0, 0);
            c.bar(Vector3(t.a).add(at), Vector3(t.b).add(at), t.width, t.width, {1, 0, 0});
        }
    }
    for (const Side side : {Side::Left, Side::Right}) {
        const float x = (side == Side::Right ? 1.f : -1.f) * (X - kGirt - kPostDepth * 0.5f);
        for (const float z : gablePosts(s, side, openings)) standing(x, z, kPostDepth, kPostWidth, s.postHeight(z), 0.32f, 0.32f);
    }
    for (const auto& l : eavesBeams(s)) c.bar(l.a, l.b, 0.1f, 0.14f, {0, 0, 1});
    for (const auto& l : trussTies(s)) c.bar(l.a, l.b, 0.06f, 0.06f, {0, 0, 1});
    for (const auto& l : purlins(s)) c.bar(l.a, l.b, kPurlin, 0.065f, l.up);
    for (const auto& r : bracing(s, openings)) {
        c.bar(r.a, r.b, 0.024f, 0.024f, r.apart);
        c.bar(r.c, r.d, 0.024f, 0.024f, r.apart);
    }
    for (const float z : trunkings(s)) {
        const float y = trunkingY(s) - 0.006f;
        c.box({-s.length() * 0.5f, y - 0.0225f, z - 0.03f}, {s.length() * 0.5f, y + 0.0225f, z + 0.03f});
    }
    for (const auto& h : lampHangers(s)) {
        c.box({h.x - kLampLength * 0.5f, h.y - kLampDrop, h.z - kLampWidth * 0.5f}, {h.x + kLampLength * 0.5f, h.y - kLampDrop + 0.1f, h.z + kLampWidth * 0.5f});
    }
    return std::move(c.boxes);
}

std::vector<Vector3> FactoryHall::innerColumns(const Params& params) {

    const auto p = bounded(params);
    const Shape s{p};
    std::vector<Vector3> out;
    for (int i = 0; i <= p.bays; ++i) {
        for (const float z : p.innerColumns) out.emplace_back(s.frameX(i), 0.f, z);
    }
    return out;
}

std::shared_ptr<FactoryHall> FactoryHall::create() {

    return create(Params{});
}

std::shared_ptr<FactoryHall> FactoryHall::create(const Params& params) {

    return std::shared_ptr<FactoryHall>(new FactoryHall(params));
}

float FactoryHall::innerLength() const { return Shape{params_}.halfX() * 2.f; }
float FactoryHall::outerLength() const { return innerLength() + 2.f * kWall; }
float FactoryHall::outerWidth() const { return innerWidth() + 2.f * kWall; }
float FactoryHall::ridgeHeight() const {

    const Shape s{params_};
    return s.deck(0) + kRoof / std::cos(s.slopeAngle());
}

void FactoryHall::setLampIntensity(float radiance) {

    params_.lampIntensity = radiance;
    lampMaterial_->emissiveIntensity = radiance;
}

void FactoryHall::setDaylight(float radiance) {

    params_.daylight = radiance;
    rooflightMaterial_->emissiveIntensity = radiance;
}

std::vector<FactoryHall::Opening> FactoryHall::standardOpenings(const Params& p) {

    const Shape s{p};
    std::vector<Opening> out;
    if (p.gateWidth > 0.f) {
        for (const Side side : {Side::Left, Side::Right}) out.push_back({Kind::Gate, side, 0.f, p.gateWidth, p.gateHeight, 0.f, p.gateOpen});
    }
    const auto bayMiddle = [&](int i) { return s.frameX(std::clamp(i, 0, p.bays - 1)) + p.bayLength * 0.5f; };
    for (int k = 0; k < p.docks; ++k) {
        const int bay = static_cast<int>((static_cast<float>(k) + 0.5f) * static_cast<float>(p.bays) / static_cast<float>(p.docks));
        out.push_back({Kind::Gate, Side::Back, bayMiddle(bay), 3.f, 3.2f, 0.f, 0.f});
    }
    out.push_back({Kind::Door, Side::Front, bayMiddle(1) - p.bayLength * 0.25f, 1.f, 2.1f, 0.f, 0.f});
    out.push_back({Kind::Door, Side::Right, s.halfZ() - 2.2f, 1.f, 2.1f, 0.f, 0.f});
    if (p.windows) {
        const float height = 1.15f, sill = p.clearHeight - height - 0.35f;
        for (const Side side : {Side::Front, Side::Back}) {
            for (int i = 0; i < p.bays; ++i) out.push_back({Kind::Window, side, bayMiddle(i), p.bayLength - 1.1f, height, sill, 0.f});
        }
    }
    return out;
}

std::shared_ptr<Group> FactoryHall::createLights(bool direct) const { return createLights(params_, direct); }

std::shared_ptr<Group> FactoryHall::createLights(const Params& params, bool direct) {

    const auto p = bounded(params);
    const Shape s{p};
    const auto rows = trunkings(s);
    const auto lamps = lampHangers(s);
    const float panes = rooflightArea(s);
    auto out = Group::create();
    out->name = "FactoryHallLights";
    const auto add = [&](float radiance, float length, float width, const Vector3& where) {
        auto light = RectAreaLight::create(Color(1.f, 0.985f, 0.95f), radiance, length, width);
        light->mesh()->visible = false;
        light->position.copy(where);
        light->rotation.x = -math::PI / 2.f;// its -z faces down
        out->add(light);
    };
    if (direct && !lamps.empty()) {
        const float length = s.length(), width = 2.f * kDiffuserWidth;
        const float share = static_cast<float>(p.lampsPerBay * p.bays) * kDiffuserLength / length;
        for (const float z : rows) add(p.lampIntensity * share, length, width, {0, lamps.front().y - kLampDrop + 0.008f, z});
    }
    if (direct && panes > 0.f) {
        const float length = s.length(), width = s.halfZ() * 1.4f;
        add(p.daylight * panes / (length * width), length, width, {0, s.deck(s.halfZ() * 0.5f), 0});
    }
    // What the floor and the pale walls throw up at the roof, and what comes down again from there.
    const float lampArea = static_cast<float>(lamps.size()) * 2.f * kDiffuserLength * kDiffuserWidth;
    const float down = 0.8f * math::PI * (p.lampIntensity * lampArea + p.daylight * panes) / (4.f * s.halfX() * s.halfZ());
    const Color back(1.f, 0.98f, 0.94f);
    auto bounced = HemisphereLight::create(Color(back).multiplyScalar(0.15f), Color(back).multiplyScalar(0.32f), down);
    out->add(bounced);
    return out;
}

FactoryHall::FactoryHall(const Params& params)
    : params_(bounded(params)), openings_(openings(params_)) {

    name = "FactoryHall";

    const Shape s{params_};

    Parts parts;
    const float X = s.halfX(), Z = s.halfZ(), theta = s.slopeAngle();
    const Vector3 ex(1, 0, 0), ey(0, 1, 0), ez(0, 0, 1);

    // ------------------------------------------------ frames
    const auto steel = plain("steel paint", params_.steelColor, 0.48f);
    const auto zinc = plain("galvanised steel", Color(0xb4b9bd), 0.45f, 0.4f);
    const auto concrete = makeConcrete(params_.paintColor, params_.seed);

    std::vector<Matrix4> columns, trusses, posts;
    for (int i = 0; i <= params_.bays; ++i) {
        for (const float z : {-1.f, 1.f}) columns.push_back(at(s.frameX(i), 0, z * s.columnZ(), z > 0 ? 0.f : math::PI));
        trusses.push_back(at(s.frameX(i), 0, 0));
    }
    addInstanced(*this, "columns", columnGeometry(s), steel, columns);
    addInstanced(*this, "column bases", baseGeometry(0.42f, 0.42f), steel, columns);
    addInstanced(*this, "trusses", trussGeometry(s), steel, trusses);
    const auto postSection = beamSection(kPostDepth, kPostWidth, 0.0065f, 0.01f, 0.018f);
    for (const Side side : {Side::Left, Side::Right}) {
        const float sign = side == Side::Right ? 1.f : -1.f, x = sign * (X - kGirt - kPostDepth * 0.5f);
        for (const float z : gablePosts(s, side, openings_)) {
            posts.push_back(at(x, 0, z, math::PI * 0.5f));
            parts.steel.bar(postSection, {x, 0.055f, z}, {x, s.postHeight(z), z}, ez);
        }
    }
    addInstanced(*this, "post bases", baseGeometry(0.32f, 0.32f), steel, posts);
    addInstanced(*this, "column grout", groutGeometry(0.42f, 0.42f), concrete.cast, columns);
    std::vector<Matrix4> inner;
    for (const auto& v : innerColumns(params_)) inner.push_back(at(v.x, 0, v.z));
    if (!inner.empty()) {
        addInstanced(*this, "inner columns", innerColumnGeometry(s), steel, inner);
        addInstanced(*this, "inner column bases", baseGeometry(kInnerBaseX, kInnerBaseZ), steel, inner);
        addInstanced(*this, "inner column grout", groutGeometry(kInnerBaseX, kInnerBaseZ), concrete.cast, inner);
    }
    addInstanced(*this, "post grout", groutGeometry(0.32f, 0.32f), concrete.cast, posts);

    for (const auto& l : eavesBeams(s)) parts.steel.bar(rectSection(0.1f, 0.14f, 0.01f), l.a, l.b, ez);
    for (const auto& l : trussTies(s)) parts.steel.bar(rectSection(0.06f, 0.06f, 0.008f), l.a, l.b, ez);

    // Crossed rods, each with its turnbuckle.
    const auto rod = roundSection(0.012f, 12);
    for (const auto& r : bracing(s, openings_)) {
        const auto one = [&](Vector3 from, Vector3 to, float shift) {
            from.addScaledVector(r.apart, shift);
            to.addScaledVector(r.apart, shift);
            Vector3 along = to, across;
            along.sub(from).normalize();
            across.crossVectors(along, r.apart).normalize();
            parts.zinc.bar(rod, from, to, across);
            Vector3 m = from, n = from;
            const float length = from.distanceTo(to);
            m.addScaledVector(along, length * 0.3f);
            n.addScaledVector(along, length * 0.3f + 0.22f);
            parts.zinc.bar(roundSection(0.021f, 6), m, n, across);
        };
        one(r.a, r.b, 0.014f);
        one(r.c, r.d, -0.014f);
    }

    // ------------------------------------------------ walls
    const auto tones = static_cast<unsigned int>(params_.seed * 53u);
    const auto toneAt = [tones](float x, float y, float dirt) {
        const auto sheet = static_cast<unsigned int>(static_cast<int>(std::floor(x + 1000.f)));
        const unsigned int h = (sheet * 2654435761u) ^ (tones * 40503u + 77u);
        const float cast = 0.985f + 0.015f * (static_cast<float>((h >> 13) & 1023u) / 511.5f - 1.f);
        return cast * (1.f - dirt * std::exp(-std::max(0.f, y - kPlinth) / 0.45f));
    };
    const std::vector<float> levels{kPlinth + 0.25f, kPlinth + 0.7f, kPlinth + 1.6f};
    const auto wall = [&](Side side) {
        const bool gable = isGable(side);
        const float sign = side == Side::Front || side == Side::Right ? 1.f : -1.f;
        const Vector3 along = gable ? ez : ex, out = gable ? Vector3(sign, 0, 0) : Vector3(0, 0, sign);
        const float half = gable ? Z : X, off = gable ? X : Z;
        const auto holes = holesIn(openings_, side, 0.015f, true);
        const auto top = [&](float over) { return [&s, gable, off, over](float x) { return s.deck(gable ? x : off) + over; }; };
        const std::vector<float> ridge = gable ? std::vector<float>{0.f} : std::vector<float>{};

        // The liner's innermost face is the wall's inner face.
        Vector3 origin = out, in = out;
        in.multiplyScalar(-1.f);
        origin.multiplyScalar(off);
        parts.liner.frame = basis(along, ey, in, origin);
        clad(parts.liner, ribs(-half, half, 0.2f, kRibDepth, 0.09f, 0.028f, 0.006f), kPlinth, top(0.f), holes, ridge,
             [&](float x, float y) { return toneAt(x, y, 0.16f); }, levels);
        origin = out;
        origin.multiplyScalar(off + kWall);
        parts.outside.frame = basis(along, ey, out, origin);
        clad(parts.outside, ribs(-half - kWall, half + kWall, 0.25f, kRibDepth, 0.1f, 0.03f, 0.006f), kPlinth, top(0.02f), holes, ridge,
             [&](float x, float y) { return toneAt(x + 500.f, y, 0.25f); }, levels);
        origin = out;
        origin.multiplyScalar(off + kWall * 0.5f);
        parts.core.frame = basis(along, ey, out, origin);
        clad(parts.core, flat(-half - kWall * 0.5f, half + kWall * 0.5f), kPlinth - 0.05f, top(kRoof * 0.45f), holes, ridge);

        // Plinth and the drip over it, up to the gates and doors.
        const auto frameOf = [&](const Vector3& shift) { return basis(along, ey, out, shift); };
        origin = out;
        origin.multiplyScalar(off + kWall * 0.5f);
        parts.plinth.frame = frameOf(origin);
        parts.trim.frame = frameOf(origin);
        parts.plinth.uvScale = {0.5f, 0.5f};
        const float end = gable ? half : half + kWall + 0.02f;
        between(-end, end, 0.1f, holesIn(openings_, side, 0.02f, true), [&](float a, float b) {
            const float under = kFoundation + params_.raised;
            parts.plinth.box({(a + b) * 0.5f, kPlinth * 0.5f - under * 0.5f, 0}, {b - a, kPlinth + under, kWall + 0.04f}, 0.012f);
            parts.trim.box({(a + b) * 0.5f, kPlinth + 0.012f, kWall * 0.5f + 0.012f}, {b - a, 0.024f, 0.05f}, 0.004f);
            parts.trim.box({(a + b) * 0.5f, kPlinth + 0.012f, -kWall * 0.5f - 0.002f}, {b - a, 0.024f, 0.04f}, 0.004f);
        });

        if (params_.raised > 0.f) {
            const float low = -kFoundation - params_.raised;
            for (const auto& o : openings_) {
                if (o.side != side || o.kind == Kind::Window) continue;
                const auto pieces = sills(s, o);
                for (const auto& l : pieces) {
                    // Its ends in the plinth's beside it, its top a little under the floor that lies on it.
                    const float a = l.from - (&l == &pieces.front() ? 0.03f : 0.f), b = l.to + (&l == &pieces.back() ? 0.03f : 0.f), top = l.top - 0.003f;
                    parts.plinth.box({(a + b) * 0.5f, (low + top) * 0.5f, 0}, {b - a, top - low, kWall + 0.036f}, 0.004f);
                }
            }
        }

        parts.zinc.frame = Matrix4();
        for (const auto& l : girts(s, side, openings_)) channel(parts.zinc, kGirt, 0.055f, l.a, l.b, ey);
    };
    for (const Side side : {Side::Front, Side::Back, Side::Right, Side::Left}) wall(side);

    // Angles over the corners, outside and inside.
    parts.place(Matrix4());
    for (const float x : {-1.f, 1.f}) {
        for (const float z : {-1.f, 1.f}) {
            const float cx = x * (X + kWall + 0.004f), cz = z * (Z + kWall + 0.004f), h = s.deck(Z) + 0.02f - kPlinth;
            parts.trim.box({cx - x * 0.075f, kPlinth + h * 0.5f, cz}, {0.158f, h, 0.008f}, 0.002f, 1);
            parts.trim.box({cx, kPlinth + h * 0.5f, cz - z * 0.075f}, {0.008f, h, 0.158f}, 0.002f, 1);
            parts.trim.box({x * (X - 0.03f), kPlinth + h * 0.5f, z * (Z - 0.004f)}, {0.066f, h, 0.008f}, 0.002f, 1);
            parts.trim.box({x * (X - 0.004f), kPlinth + h * 0.5f, z * (Z - 0.03f)}, {0.008f, h, 0.066f}, 0.002f, 1);
        }
    }

    // ------------------------------------------------ openings
    for (const auto& o : openings_) {
        parts.place(openingFrame(s, o.side, o.at));
        switch (o.kind) {
            case Kind::Gate:
                buildGate(parts, o, params_.paintColor, [&](float in, float along) {
                    Vector3 v(along, 0, in);
                    v.applyMatrix4(openingFrame(s, o.side, o.at));
                    return s.deck(v.z);
                });
                break;
            case Kind::Door: buildDoor(parts, o); break;
            case Kind::Window: buildWindow(parts, o); break;
        }
    }
    parts.place(Matrix4());

    // ------------------------------------------------ roof
    const float eaveX = s.eaveX(), eaveZ = s.eaveZ(), slope = s.slope();
    const auto lights = rooflights(s);
    for (const float side : {-1.f, 1.f}) {
        const Vector3 up(0, std::sin(theta), -side * std::cos(theta)), normal(0, std::cos(theta), side * std::sin(theta));
        Vector3 down = normal;
        down.multiplyScalar(-1.f);
        const Vector3 eave(0, s.deck(eaveZ), side * eaveZ);
        Vector3 over = eave;
        over.addScaledVector(normal, kRoof);

        const auto toRidge = [slope](float) { return slope; };
        parts.deck.frame = basis(ex, up, down, eave);
        clad(parts.deck, ribs(-eaveX, eaveX, 0.25f, kDeckDepth, 0.11f, 0.03f, 0.007f), 0.f, toRidge, lights);
        parts.roof.frame = basis(ex, up, normal, over);
        clad(parts.roof, ribs(-eaveX, eaveX, 0.3f, kDeckDepth, 0.09f, 0.035f, 0.007f), 0.f, toRidge, lights);
        Vector3 between = eave;
        between.addScaledVector(normal, kRoof * 0.5f);
        parts.core.frame = basis(ex, up, normal, between);
        clad(parts.core, flat(-eaveX + 0.02f, eaveX - 0.02f), 0.02f, [&](float) { return slope + kRoof * 0.5f * params_.roofPitch; }, lights);

        // The rooflights' upstands, glazing bars and opal panes, in the outer skin's frame.
        for (auto* b : {&parts.trim, &parts.sky, &parts.opal}) b->frame = basis(ex, up, normal, over);
        for (const auto& h : lights) {
            constexpr float t = kRooflightFrame, high = 0.12f;
            const float low = -kRoof - 0.012f, my = (h.y0 + h.y1) * 0.5f, mx = (h.x0 + h.x1) * 0.5f, w = h.x1 - h.x0, l = h.y1 - h.y0;
            const float mz = (low + high) * 0.5f, dz = high - low;
            for (const float k : {-1.f, 1.f}) {
                parts.trim.box({mx + k * (w * 0.5f - t * 0.5f), my, mz}, {t, l, dz}, 0.002f, 1);
                parts.trim.box({mx, my + k * (l * 0.5f - t * 0.5f), mz}, {w - 2 * t, t, dz}, 0.002f);
                // The flange that covers the deck's cut ribs from below.
                parts.trim.box({mx + k * (w * 0.5f + 0.02f), my, low + 0.004f}, {0.1f, l + 0.14f, 0.008f}, 0.002f, 1);
                parts.trim.box({mx, my + k * (l * 0.5f + 0.02f), low + 0.004f}, {w - 0.06f, 0.1f, 0.008f}, 0.002f);
            }
            const int panes = std::max(1, static_cast<int>(std::lround(l / 1.2f)));
            const float step = (l - 2 * t) / static_cast<float>(panes);
            for (int k = 1; k < panes; ++k) parts.trim.box({mx, h.y0 + t + step * static_cast<float>(k), high - 0.03f}, {w - 2 * t, 0.045f, 0.06f}, 0.003f);
            parts.sky.patch({h.x0 + t, h.y0 + t, high - 0.02f}, {w - 2 * t, 0, 0}, {0, l - 2 * t, 0}, {0, 0, -1});
            parts.opal.box({mx, my, high - 0.004f}, {w + 0.05f, l + 0.05f, 0.012f}, 0.004f, 1);
        }

        // Boards that close the roof's edge, the gutter and its downpipes.
        parts.trim.frame = basis(ex, up, normal, eave);
        parts.trim.box({0, -0.012f, kRoof * 0.5f}, {2 * eaveX + 0.05f, 0.024f, kRoof + 0.05f}, 0.004f);
        // Boards along the gables, cut upright where they meet at the ridge.
        const float z0 = -0.035f, z1 = kRoof + 0.055f, cut = std::tan(theta);
        const auto board = section({{-z1, slope + z1 * cut, 0.003f}, {-z0, slope + z0 * cut, 0.003f}, {-z0, -0.01f, 0.003f}, {-z1, -0.01f, 0.003f}}, 1);
        for (const float x : {-1.f, 1.f}) {
            const auto at = [&](float along) { return basis({0, 0, -1}, {1, 0, 0}, {0, 1, 0}, {x * (eaveX + 0.012f) + along, 0, 0}); };
            parts.trim.sweep(board, {at(-0.012f), at(0.012f)});
        }
        parts.trim.frame = Matrix4();
        const float gy = s.deck(eaveZ) + 0.12f, gz = side * (eaveZ + 0.105f);
        {
            std::vector<Vector2> round{{-0.082f, 0.004f}};
            for (int k = 0; k <= 12; ++k) {
                const float a = math::PI + math::PI * static_cast<float>(k) / 12.f;
                round.emplace_back(0.078f * std::cos(a), 0.078f * std::sin(a));
            }
            round.emplace_back(0.082f, 0.004f);
            std::reverse(round.begin(), round.end());
            SheetPath gutter = roundedPath(round, 0.0005f, 1);
            parts.trim.frame = basis(ez, ex, ey, {-eaveX - 0.02f, gy, gz});
            parts.trim.sheet(gutter, 0.002f, 0.f, 2 * eaveX + 0.04f);
            parts.trim.frame = Matrix4();
        }
        const auto pipe = roundSection(0.045f, 20);
        const float wallZ = side * (Z + kWall + 0.075f);
        for (int i = 0; i <= params_.bays; i += 2) {
            const float x = s.frameX(i) + (i == 0 ? -0.3f : i == params_.bays ? 0.3f : 0.f);
            bool blocked = false;
            for (const auto& o : openings_) blocked = blocked || (o.side == (side > 0 ? Side::Front : Side::Back) && std::abs(o.at - x) < o.width * 0.5f + 0.15f);
            if (blocked) continue;
            const float foot = 0.1f - params_.raised;
            parts.trim.sweep(pipe, framesAlong({{x, gy - 0.07f, gz}, {x, gy - 0.24f, gz}, {x, gy - 0.55f, wallZ}, {x, foot + 0.12f, wallZ}, {x, foot, wallZ + side * 0.14f}}, ex, 0.07f, 6));
            for (float y = 0.8f - params_.raised; y < gy - 0.7f; y += 1.7f) parts.trim.bar(roundSection(0.052f, 20), {x, y, wallZ}, {x, y + 0.03f, wallZ}, ex);
        }
    }
    {
        // A folded sheet over the ridge.
        const float run = 0.3f, fall = run * params_.roofPitch, top = ridgeHeight();
        parts.trim.frame = basis(ez, ex, ey, {-eaveX - 0.02f, top + 0.006f, 0});
        parts.trim.sheet(roundedPath({{-run, -fall}, {0, 0}, {run, -fall}}, 0.01f, 2), 0.002f, 0.f, 2 * eaveX + 0.04f);
        parts.trim.frame = Matrix4();
    }

    for (const auto& l : purlins(s)) channel(parts.zinc, kPurlin, 0.065f, l.a, l.b, l.up);

    // ------------------------------------------------ lamps
    std::vector<Matrix4> lampPlaces;
    for (const auto& h : lampHangers(s)) {
        lampPlaces.push_back(at(h.x, h.y, h.z));
        lamps_.emplace_back(h.x, h.y - kLampDrop + 0.008f, h.z);
    }
    for (const float z : trunkings(s)) {
        // The trunking they hang from, clamped to every truss.
        const float y = trunkingY(s);
        parts.zinc.box({0, y - 0.006f, z}, {s.length(), 0.045f, 0.06f}, 0.004f);
        for (int i = 0; i <= params_.bays; ++i) {
            for (const float x : {-1.f, 1.f}) parts.zinc.box({s.frameX(i) + x * (kChord * 0.5f + 0.02f), y + 0.015f, z}, {0.03f, 0.008f, 0.14f}, 0.001f);
        }
    }
    lampMaterial_ = glowing("lamp", params_.lampIntensity);
    rooflightMaterial_ = glowing("rooflight", params_.daylight);
    rooflightMaterial_->emissive = Color(0.93f, 0.97f, 1.f);
    const auto white = plain("lamp housing", Color(0xe6e8e8), 0.5f);
    addInstanced(*this, "lamp housings", lampGeometry(), white, lampPlaces);
    addInstanced(*this, "lamps", diffuserGeometry(), lampMaterial_, lampPlaces, false);

    // ------------------------------------------------ floor
    FloorLayout floor;
    floor.area = {-X, X, -Z, Z};
    floor.seed = params_.seed;
    for (int i = 1; i < params_.bays; ++i) floor.cutsX.push_back(s.frameX(i));
    const int strips = std::max(1, static_cast<int>(std::lround(params_.span / 6.f)));
    for (int i = 1; i < strips; ++i) floor.cutsZ.push_back(-Z + params_.span * static_cast<float>(i) / static_cast<float>(strips));
    constexpr float line = 0.1f;
    if (params_.aisleWidth > 0.f && params_.aisleWidth < params_.span - 2.f) {
        const float half = params_.aisleWidth * 0.5f;
        for (const float z : {-half - line, half}) floor.paint.push_back({-X + 0.6f, X - 0.6f, z, z + line});
    }
    for (const auto& m : params_.markings) floor.paint.push_back({m.x0, m.x1, m.z0, m.z1});
    parts.plinth.frame = Matrix4();
    for (const auto& h : params_.pits) {
        floor.holes.push_back({h.x0, h.x1, h.z0, h.z1});
        const float w = h.x1 - h.x0, d = h.z1 - h.z0, y = -pitDepth;
        parts.plinth.patch({h.x0, y, h.z0}, {w, 0, 0}, {0, 0, d}, {0, 1, 0});
        parts.plinth.patch({h.x0, y, h.z0}, {0, 0, d}, {0, pitDepth, 0}, {1, 0, 0});
        parts.plinth.patch({h.x1, y, h.z0}, {0, 0, d}, {0, pitDepth, 0}, {-1, 0, 0});
        if (h.z0 > -Z - kWall + 1e-3f) parts.plinth.patch({h.x0, y, h.z0}, {w, 0, 0}, {0, pitDepth, 0}, {0, 0, 1});
        if (h.z1 < Z + kWall - 1e-3f) parts.plinth.patch({h.x0, y, h.z1}, {w, 0, 0}, {0, pitDepth, 0}, {0, 0, -1});
    }
    const auto frame = [&](float x0, float x1, float z0, float z1) {
        floor.paint.insert(floor.paint.end(), {{x0, x1, z0, z0 + line}, {x0, x1, z1 - line, z1}, {x0, x0 + line, z0 + line, z1 - line}, {x1 - line, x1, z0 + line, z1 - line}});
    };
    for (const auto& o : openings_) {
        if (o.kind == Kind::Window) continue;
        const float w = o.width * 0.5f;
        switch (o.side) {
            case Side::Front: floor.outside.push_back({o.at - w, o.at + w, Z, Z + kWall}); break;
            case Side::Back: floor.outside.push_back({o.at - w, o.at + w, -Z - kWall, -Z}); break;
            case Side::Right: floor.outside.push_back({X, X + kWall, o.at - w, o.at + w}); break;
            case Side::Left: floor.outside.push_back({-X - kWall, -X, o.at - w, o.at + w}); break;
        }
        // Room to keep clear inside the loading gates.
        if (o.kind == Kind::Gate && !isGable(o.side)) {
            const float z0 = o.side == Side::Front ? Z - 3.2f : -Z + 0.6f, z1 = o.side == Side::Front ? Z - 0.6f : -Z + 3.2f;
            const bool pit = std::any_of(params_.pits.begin(), params_.pits.end(), [&](const Area& p) { return p.x0 < o.at + w && p.x1 > o.at - w && p.z0 < z1 && p.z1 > z0; });
            if (!pit) frame(o.at - w - 0.2f, o.at + w + 0.2f, z0, z1);
        }
    }
    const auto ground = makeHallFloor(floor);
    const auto addFloor = [&](const char* name, const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material) {
        if (!geometry) return;
        auto mesh = Mesh::create(geometry, material);
        mesh->name = name;
        mesh->receiveShadow = true;
        add(mesh);
    };
    addFloor("floor", ground.concrete, concrete.slab);
    addFloor("floor markings", ground.paint, concrete.paint);

    // ------------------------------------------------ the rest
    auto glass = MeshPhysicalMaterial::create();
    glass->name = "glass";
    glass->color = Color(0.93f, 0.97f, 0.95f);
    glass->roughness = 0.02f;
    glass->metalness = 0.f;
    glass->transmission = 1.f;
    glass->ior = 1.5f;
    glass->side = threepp::Side::Double;
    auto sign = plain("exit sign", Color(0.f, 0.3f, 0.11f), 0.4f);
    sign->emissive = Color(0.f, 0.34f, 0.12f);
    auto figure = plain("exit sign's figure", Color(0.8f, 0.8f, 0.8f), 0.4f);
    figure->emissive = Color(0.9f, 1.f, 0.94f);

    // What casts the shell's shadow in a shadow map, unseen between its sheets. The inner sheet touches
    // the frame, which light would reach past it, and the outer one would shadow itself.
    auto core = plain("insulation", Color(0xc8b978), 0.95f);
    core->shadowSide = threepp::Side::Double;
    addMesh(*this, "insulation", parts.core, core);
    addMesh(*this, "secondary steel", parts.steel, steel);
    addMesh(*this, "galvanised steel", parts.zinc, zinc);
    addMesh(*this, "wall lining", parts.liner, plain("wall lining", params_.wallColor, 0.5f, 0.f, true));
    addMesh(*this, "roof deck", parts.deck, plain("roof deck", Color(0xdfe2e1), 0.55f));
    addMesh(*this, "wall cladding", parts.outside, plain("wall cladding", params_.outsideColor, 0.45f, 0.f, true));
    addMesh(*this, "roof sheeting", parts.roof, plain("roof sheeting", Color(0x4a5055), 0.5f));
    addMesh(*this, "trim", parts.trim, plain("trim", params_.wallColor, 0.48f));
    addMesh(*this, "plinth", parts.plinth, concrete.cast);
    addMesh(*this, "gates", parts.gate, plain("gate", params_.gateColor, 0.42f));
    addMesh(*this, "doors", parts.door, plain("door", params_.doorColor, 0.45f));
    addMesh(*this, "dark parts", parts.dark, plain("dark plastic", Color(0x24272a), 0.6f));
    addMesh(*this, "glass", parts.glass, glass, false);
    addMesh(*this, "rooflight covers", parts.opal, plain("opal cover", Color(0xe9ecee), 0.35f));
    addMesh(*this, "rooflights", parts.sky, rooflightMaterial_, false);
    addMesh(*this, "exit signs", parts.sign, sign, false);
    addMesh(*this, "exit signs' figures", parts.figure, figure, false);
    addMesh(*this, "hazard bands", parts.hazard, plain("hazard bands", Color(1.f, 1.f, 1.f), 0.5f, 0.f, true), false);
}
