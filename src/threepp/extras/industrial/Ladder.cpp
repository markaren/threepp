#include "threepp/extras/industrial/Ladder.hpp"

#include "SolidBuilder.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using industrial::build::SheetPath;
    using industrial::build::SolidBuilder;
    using Kind = Ladder::Kind;
    using Params = Ladder::Params;

    // A stile's section: across the ladder and from front to back; and the rungs.
    struct Section {
        float thick, deep, rung;
    };

    Section sectionOf(Kind kind) {

        switch (kind) {
            case Kind::Aluminium: return {0.026f, 0.072f, 0.0155f};
            case Kind::Timber: return {0.032f, 0.075f, 0.0165f};
            default: return {0.01f, 0.065f, 0.0125f};
        }
    }

    // Vectors on the ladder: x across, the second along its stiles, z out of its front.
    struct Frame {
        Vector3 up, out;

        explicit Frame(float degrees) {
            const float a = degrees * math::DEG2RAD;
            up.set(0.f, std::cos(a), -std::sin(a));
            out.set(0.f, std::sin(a), std::cos(a));
        }
        [[nodiscard]] Vector3 at(float x, float along, float front) const {
            return Vector3(x, 0, 0) + up * along + out * front;
        }
        [[nodiscard]] Matrix4 matrix() const {
            Matrix4 m;
            m.makeBasis({1, 0, 0}, up, out);
            return m;
        }
    };

    float stileMiddle(const Params& p) { return 0.5f * p.width + 0.5f * sectionOf(p.kind).thick; }

    // The stiles' length. With handrails they end a little above the top rung.
    float stileLength(const Params& p) {

        const float along = p.height / Frame(p.lean).up.y;
        return p.rails ? along + 0.05f : along;
    }

    // ------------------------------------------------------------------ handrails

    constexpr float kLapped = 0.3f;    // of the handrail on the stile below the landing
    constexpr float kRailBend = 0.16f; // radius of the bends at its top

    // From its lap on the stile up, out to its width over the landing, over the top and down behind.
    std::vector<Vector3> railPath(const Params& p, float side) {

        const Frame f(p.lean);
        const float x0 = 0.5f * p.width + sectionOf(p.kind).thick + Ladder::railRadius, x1 = std::max(Ladder::railOffset, x0);
        const float length = p.height / f.up.y;
        const Vector3 top = f.at(0, length, 0);
        const float high = p.height + Ladder::railHeight, back = top.z - std::max(p.standoff, 0.1f) - 0.42f;
        std::vector<Vector3> out{f.at(side * x0, length - kLapped, 0)};
        // out to the side in an S, over the last of the lap
        constexpr int bend = 10;
        const Vector3 a = f.at(side * x0, length - 0.17f, 0), b(side * x1, p.height + 0.10f, top.z);
        for (int i = 0; i <= bend; ++i) {
            const float t = static_cast<float>(i) / bend, s = t * t * (3.f - 2.f * t);
            out.emplace_back(a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
        }
        constexpr int arc = 8;
        for (const bool second : {false, true}) {
            const float z = second ? back + kRailBend : top.z - kRailBend;
            for (int i = 0; i <= arc; ++i) {
                const float w = math::PI * 0.5f * (static_cast<float>(i) / arc + (second ? 1.f : 0.f));
                out.emplace_back(side * x1, high - kRailBend + kRailBend * std::sin(w), z + kRailBend * std::cos(w));
            }
        }
        out.emplace_back(side * x1, p.height + 0.006f, back);
        return out;
    }

    // ---------------------------------------------------------------------- cage

    constexpr float kCageFrom = 2.3f, kCageDeep = 0.7f, kCageRadius = 0.36f;
    constexpr float kHoopWide = 0.05f, kHoopThick = 0.006f, kStrapWide = 0.04f, kStrapThick = 0.005f;

    // Heights along the stiles of the hoops' middles.
    std::vector<float> hoops(const Params& p) {

        std::vector<float> out;
        if (!p.cage) return out;
        const float last = p.height / Frame(p.lean).up.y + (p.rails ? Ladder::railHeight - 0.03f : -0.1f);
        if (last < kCageFrom + 0.3f) return out;
        const int count = std::max(1, static_cast<int>(std::ceil((last - kCageFrom) / 0.9f)));
        for (int i = 0; i <= count; ++i) out.push_back(kCageFrom + (last - kCageFrom) * static_cast<float>(i) / static_cast<float>(count));
        return out;
    }

    // A hoop seen from above, (across, out of the front), from where it is fixed on one side to the
    // other: out from `half`, round the climber's back.
    SheetPath hoopPath(float half, float grow = 0.f) {

        SheetPath out;
        const float r = kCageRadius + grow, middle = kCageDeep - kCageRadius;
        const auto put = [&](float x, float y, float nx, float ny) {
            out.points.emplace_back(x, y);
            out.normals.emplace_back(nx, ny);
        };
        out.straight.push_back(0);
        // from the stile obliquely out to the bow's side
        const Vector2 way(r - half, middle);
        const float l = std::max(way.length(), 1e-6f);
        put(half + grow, 0.f, way.y / l, -way.x / l);
        constexpr int steps = 28;
        for (int i = 0; i <= steps; ++i) {
            const float a = math::PI * static_cast<float>(i) / steps;
            put(r * std::cos(a), middle + r * std::sin(a), std::cos(a), std::sin(a));
        }
        put(-half - grow, 0.f, -way.y / l, -way.x / l);
        return out;
    }

    constexpr float kStraps[] = {0.10f, 0.3f, 0.5f, 0.7f, 0.90f};// round the bow, as shares of the half circle

    // ------------------------------------------------------------------- surface

    // Hot-dip zinc: crystals a centimetre across, each a shade of its own.
    std::shared_ptr<DataTexture> zincTexture() {

        static std::mutex mutex;
        static std::weak_ptr<DataTexture> made;
        const std::lock_guard lock(mutex);
        if (auto t = made.lock()) return t;

        constexpr int size = 256, cells = 20;
        math::Rng rng(5);
        std::vector<Vector3> seeds;// place in the cell, and shade
        for (int i = 0; i < cells * cells; ++i) {
            const float x = rng.nextFloat(), y = rng.nextFloat();
            seeds.emplace_back(x, y, rng.nextFloat());
        }
        const auto cloud = texgen::noiseLattice(rng, 5);
        std::vector<unsigned char> px(static_cast<std::size_t>(size) * size * 4);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / size, v = (static_cast<float>(y) + 0.5f) / size;
                const float fu = u * cells, fv = v * cells;
                const int iu = static_cast<int>(fu), iv = static_cast<int>(fv);
                float nearest = 1e9f, shade = 0.f;
                for (int j = -1; j <= 1; ++j) {
                    for (int i = -1; i <= 1; ++i) {
                        const auto& s = seeds[static_cast<std::size_t>((iv + j + cells) % cells) * cells + (iu + i + cells) % cells];
                        const float dx = static_cast<float>(iu + i) + s.x - fu, dy = static_cast<float>(iv + j) + s.y - fv;
                        const float d = dx * dx + dy * dy;
                        if (d < nearest) {
                            nearest = d;
                            shade = s.z;
                        }
                    }
                }
                const float value = 0.86f + 0.09f * shade + 0.05f * texgen::sampleLattice(cloud, 5, u, v);
                auto* p = &px[(static_cast<std::size_t>(y) * size + x) * 4];
                p[0] = p[1] = p[2] = noise::toByte(value);
                p[3] = 255;
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, size, size);
        texgen::finishTexture(t, true, true, 4);
        made = t;
        return t;
    }

    std::shared_ptr<MeshStandardMaterial> metal(const Params& p) {

        auto m = MeshStandardMaterial::create();
        m->vertexColors = true;
        m->color = p.color;
        if (p.painted) {
            m->name = "ladder paint";
            m->roughness = 0.42f;
            m->metalness = 0.f;
        } else if (p.kind == Kind::Aluminium) {
            m->name = "aluminium";
            m->roughness = 0.38f;
            m->metalness = 0.45f;
        } else {
            m->name = "galvanised steel";
            m->map = zincTexture();
            m->roughness = 0.5f;
            m->metalness = 0.35f;
        }
        return m;
    }

    std::shared_ptr<MeshStandardMaterial> plain(const char* name, const Color& colour, float roughness) {

        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->color = colour;
        m->roughness = roughness;
        m->metalness = 0.f;
        return m;
    }

    void addPart(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material) {

        if (b.empty()) return;
        auto mesh = Mesh::create(b.build(), material);
        mesh->name = name;
        mesh->castShadow = mesh->receiveShadow = true;
        to.add(mesh);
    }

    // -------------------------------------------------------------------- pieces

    // Shades of a rung from end to end: rubbed brighter by boots where they stand.
    void rung(SolidBuilder& b, const Vector3& middle, float half, float radius, int sides, float rubbed, float belly = 0.f) {

        std::vector<Vector3> path;
        std::vector<float> wide, tone;
        constexpr int parts = 8;
        for (int i = 0; i <= parts; ++i) {
            const float t = 2.f * static_cast<float>(i) / parts - 1.f, worn = std::max(0.f, 1.f - 1.6f * t * t);
            path.emplace_back(middle.x + t * half, middle.y, middle.z);
            wide.push_back(radius + belly * (1.f - t * t));
            tone.push_back(1.f + rubbed * worn);
        }
        b.tube(path, wide, sides, tone);
    }

    // A bolt head on a face whose normal is z in the builder's frame.
    void bolt(SolidBuilder& b, const Matrix4& face, float x, float y) {

        const Matrix4 base = b.frame;
        Matrix4 m, turn;
        m.makeTranslation(x, y, 0);
        m.multiply(turn.makeRotationX(math::PI * 0.5f));
        b.frame.multiplyMatrices(face, m);
        b.prism({0, 0, 0}, 0.0125f, 0.002f, 14, true);
        b.prism({0, 0.002f, 0}, 0.0105f, 0.0085f, 6);
        b.frame = base;
    }

    void steelBrackets(SolidBuilder& b, const Params& p, const Frame& f) {

        if (p.standoff < 0.06f) return;
        const auto s = sectionOf(p.kind);
        const float length = p.height / f.up.y, low = std::min(0.45f, 0.3f * length), high = length - 0.42f;
        const int count = high - low < 0.4f ? 1 : 1 + static_cast<int>(std::ceil((high - low) / 1.8f));
        const float wall = -p.standoff;// at the foot; the wall is plumb
        for (int i = 0; i < count; ++i) {
            const float along = count == 1 ? 0.5f * (low + high) : low + (high - low) * static_cast<float>(i) / static_cast<float>(count - 1);
            const Vector3 on = f.at(0, along, 0);
            const float back = f.at(0, length, 0).z + wall;
            for (const float side : {-1.f, 1.f}) {
                const float x = side * (0.5f * p.width + s.thick + 0.004f);
                const float from = on.z + 0.5f * s.deep - 0.012f, to = back + 0.008f;
                b.box({x, on.y, 0.5f * (from + to)}, {0.008f, 0.05f, from - to}, 0.0015f, 2);
                const float px = x + side * 0.031f;
                b.box({px, on.y, back + 0.004f}, {0.07f, 0.12f, 0.008f}, 0.0015f, 1);
                Matrix4 face;
                face.makeTranslation(px, on.y, back + 0.008f);
                for (const float dy : {-0.038f, 0.038f}) bolt(b, face, side * 0.008f, dy);
                // through the stile
                Matrix4 cheek, turn;
                cheek.makeTranslation(x + side * 0.004f, on.y, on.z);
                cheek.multiply(turn.makeRotationY(side * math::PI * 0.5f));
                bolt(b, cheek, 0, 0);
            }
        }
    }

    // Everything of a steel ladder that shares its surface.
    void buildSteel(SolidBuilder& b, const Params& p, const std::vector<Vector3>& rungs, math::Rng& rng) {

        const Frame f(p.lean);
        const auto s = sectionOf(p.kind);
        const float length = stileLength(p), x = stileMiddle(p);
        const auto shaded = [&] { b.colour.setScalar(rng.nextFloat(0.95f, 1.04f)); };
        b.uvScale.set(4.f, 4.f);

        b.frame = f.matrix();
        for (const float side : {-1.f, 1.f}) {
            shaded();
            b.uvOffset.set(rng.nextFloat(), rng.nextFloat());
            b.box({side * x, 0.5f * length + 0.004f, 0}, {s.thick, length - 0.008f, s.deep}, 0.0015f, 1);
        }
        b.frame.identity();
        for (const float side : {-1.f, 1.f}) {// its feet
            shaded();
            b.box({side * (x + 0.026f), 0.004f, 0}, {0.076f, 0.008f, 0.085f}, 0.0015f);
            Matrix4 face, turn;
            face.makeTranslation(side * (x + 0.036f), 0.008f, 0);
            face.multiply(turn.makeRotationX(-math::PI * 0.5f));
            bolt(b, face, 0, 0);
        }
        for (const auto& r : rungs) {
            shaded();
            b.uvOffset.set(rng.nextFloat(), rng.nextFloat());
            rung(b, r, 0.5f * p.width + s.thick + 0.003f, s.rung, 18, p.painted ? 0.f : 0.10f);
            for (const float side : {-1.f, 1.f}) {// the weld
                const float w = side * 0.5f * p.width;
                b.tube({{w, r.y, r.z}, {w - side * 0.0035f, r.y, r.z}, {w - side * 0.006f, r.y, r.z}}, {s.rung + 0.0055f, s.rung + 0.0035f, s.rung}, 14);
            }
        }
        shaded();
        steelBrackets(b, p, f);
        if (p.rails) {
            for (const float side : {-1.f, 1.f}) {
                shaded();
                const auto path = railPath(p, side);
                b.tube(path, {Ladder::railRadius}, 18);
                // a flange where it stands on the landing, and a rail at half height
                const Vector3 foot = path.back();
                b.prism({foot.x, p.height, foot.z}, 0.05f, 0.007f, 24, true);
                for (const float dx : {-0.034f, 0.034f}) b.prism({foot.x + dx, p.height + 0.007f, foot.z}, 0.008f, 0.007f, 6);
                const float half = p.height + 0.52f * Ladder::railHeight, front = f.at(0, p.height / f.up.y, 0).z;
                b.tube({{foot.x, half, front}, {foot.x, half, foot.z}}, {0.0145f}, 14);
            }
        }

        const auto rings = hoops(p);
        if (rings.empty()) return;
        b.frame = f.matrix();
        const auto stile = hoopPath(0.5f * p.width + s.thick + kHoopThick), wide = hoopPath(Ladder::railOffset + Ladder::railRadius + kHoopThick);
        const float landing = p.height / f.up.y;
        for (const float y : rings) {
            shaded();
            b.sheet(y > landing && p.rails ? wide : stile, kHoopThick, y - 0.5f * kHoopWide, y + 0.5f * kHoopWide);
        }
        for (const float share : kStraps) {// inside the hoops
            shaded();
            const float a = math::PI * share, r = kCageRadius - kHoopThick;
            const float c = std::cos(a), q = std::sin(a), middle = kCageDeep - kCageRadius;
            SheetPath strap;
            const Vector2 at(r * c, middle + r * q);
            strap.points = {{at.x + q * 0.5f * kStrapWide, at.y - c * 0.5f * kStrapWide}, {at.x - q * 0.5f * kStrapWide, at.y + c * 0.5f * kStrapWide}};
            strap.normals = {{c, q}, {c, q}};
            strap.straight = {0};
            b.sheet(strap, kStrapThick, rings.front() - 0.5f * kHoopWide - 0.02f, rings.back() + 0.5f * kHoopWide + 0.02f);
        }
        b.frame.identity();
    }

    // Box sections with a groove down each face, ribbed rungs flared where they go through.
    void buildAluminium(SolidBuilder& b, SolidBuilder& rubber, const Params& p, const std::vector<Vector3>& rungs, math::Rng& rng) {

        const Frame f(p.lean);
        const auto s = sectionOf(p.kind);
        const float length = stileLength(p), x = stileMiddle(p);
        b.frame = f.matrix();
        for (const float side : {-1.f, 1.f}) {
            const float y0 = 0.035f, y1 = length - 0.012f, y = 0.5f * (y0 + y1);
            b.colour.setScalar(0.98f);
            b.box({side * x, y, 0}, {s.thick - 0.003f, y1 - y0, s.deep}, 0.0025f, 1);
            // the flanges stand proud of the web between them
            for (const float z : {-1.f, 1.f}) b.box({side * x, y, z * (0.5f * s.deep - 0.0115f)}, {s.thick, y1 - y0, 0.021f}, 0.0025f, 1);
            rubber.frame = b.frame;
            rubber.box({side * x, 0.02f, 0}, {s.thick + 0.010f, 0.05f, s.deep + 0.010f}, 0.004f, 1);
            rubber.box({side * x, length - 0.008f, 0}, {s.thick + 0.003f, 0.022f, s.deep + 0.003f}, 0.003f, 1);
        }
        for (const auto& r : rungs) {
            const float half = 0.5f * p.width + s.thick;
            Matrix4 to;
            to.makeTranslation(r.x, r.y, r.z);
            b.frame.multiplyMatrices(to, Matrix4().makeBasis({1, 0, 0}, f.up, f.out));
            b.colour.setScalar(rng.nextFloat(0.97f, 1.03f));
            // a tube with ribs along it
            const float core = s.rung - 0.0016f;
            b.tube({{-half - 0.002f, 0, 0}, {half + 0.002f, 0, 0}}, {core}, 20);
            constexpr int ribs = 12;
            for (int k = 0; k < ribs; ++k) {
                const float a = math::TWO_PI * (static_cast<float>(k) + 0.5f) / ribs;
                const Matrix4 base = b.frame;
                b.frame.multiply(Matrix4().makeRotationX(a));
                b.box({0, core + 0.0004f, 0}, {p.width, 0.0024f, 0.0034f}, 0.0007f, 0);
                b.frame = base;
            }
            for (const float side : {-1.f, 1.f}) {
                const float w = side * 0.5f * p.width, o = side * half;
                b.tube({{w, 0, 0}, {w - side * 0.004f, 0, 0}}, {s.rung + 0.005f, s.rung + 0.001f}, 20);
                b.tube({{o, 0, 0}, {o + side * 0.003f, 0, 0}}, {s.rung + 0.005f, s.rung + 0.002f}, 20);
            }
        }
        b.frame.identity();
    }

    void buildTimber(SolidBuilder& wood, SolidBuilder& iron, const Params& p, const std::vector<Vector3>& rungs, math::Rng& rng) {

        const Frame f(p.lean);
        const auto s = sectionOf(p.kind);
        const float length = stileLength(p), x = stileMiddle(p);
        // the pallet wood's texture: one repeat is 0.8 m along the grain and 0.2 m across it
        wood.uvScale.set(1.f / 0.8f, 1.f / 0.2f);
        const Color ash(0.93f, 0.78f, 0.56f);
        const auto shaded = [&](float by) {
            const float t = by * rng.nextFloat(0.92f, 1.05f);
            wood.colour.setRGB(ash.r * t, ash.g * t, ash.b * t);
            wood.uvOffset.set(rng.nextFloat(), rng.nextFloat());
        };
        wood.frame = iron.frame = f.matrix();
        for (const float side : {-1.f, 1.f}) {
            shaded(1.f);
            wood.box({side * x, 0.5f * length, 0}, {s.thick, length, s.deep}, 0.006f, 1);
        }
        const float half = 0.5f * p.width + s.thick;
        wood.frame.identity();
        for (std::size_t i = 0; i < rungs.size(); ++i) {
            shaded(1.02f);
            rung(wood, rungs[i], half + 0.0025f, s.rung - 0.0025f, 16, -0.10f, 0.0025f);
            // every fourth has an iron rod under it that holds the stiles together
            if (i % 4 != 1 && i + 1 != rungs.size()) continue;
            const Vector3 at = rungs[i] - f.up * 0.032f;
            iron.frame.identity();
            iron.tube({{-half - 0.006f, at.y, at.z}, {half + 0.006f, at.y, at.z}}, {0.004f}, 8);
            for (const float side : {-1.f, 1.f}) {
                iron.tube({{side * half, at.y, at.z}, {side * (half + 0.0025f), at.y, at.z}}, {0.011f}, 14);
                iron.tube({{side * (half + 0.0025f), at.y, at.z}, {side * (half + 0.008f), at.y, at.z}}, {0.0068f}, 6);
            }
        }
    }

}// namespace

Params Params::leaning(float height, Kind kind) {

    Params p;
    p.kind = kind;
    p.height = height;
    p.lean = 15.f;
    p.standoff = 0.f;
    p.rails = false;
    if (kind == Kind::Aluminium) p.color = Color(0xc6cacc);
    return p;
}

std::shared_ptr<Ladder> Ladder::create() { return create(Params{}); }

std::shared_ptr<Ladder> Ladder::create(const Params& params) { return std::shared_ptr<Ladder>(new Ladder(params)); }

float Ladder::rungRadius() const { return sectionOf(params_.kind).rung; }

Ladder::Ladder(const Params& params): params_(params) {

    params_.height = std::max(params_.height, 0.6f);
    params_.width = std::clamp(params_.width, 0.25f, 0.6f);
    params_.pitch = std::clamp(params_.pitch, 0.15f, 0.45f);
    params_.lean = std::clamp(params_.lean, 0.f, 30.f);
    name = "Ladder";

    const Frame f(params_.lean);
    const float length = params_.height / f.up.y, radius = rungRadius();
    const int count = std::max(2, static_cast<int>(std::lround(length / params_.pitch)));
    spacing_ = length / static_cast<float>(count);
    // With handrails the top of the last rung is level with the landing.
    for (int k = 1; k <= (params_.rails ? count : count - 1); ++k) {
        Vector3 at = f.up * (spacing_ * static_cast<float>(k));
        at.y -= radius;
        rungs_.push_back(at);
    }

    math::Rng rng(params_.seed);
    SolidBuilder body, other;
    if (params_.kind == Kind::Steel) {
        buildSteel(body, params_, rungs_, rng);
        addPart(*this, "ladder", body, metal(params_));
        return;
    }
    if (params_.kind == Kind::Aluminium) {
        buildAluminium(body, other, params_, rungs_, rng);
        addPart(*this, "ladder", body, metal(params_));
        addPart(*this, "rubber", other, plain("rubber", Color(0x1b1c1d), 0.8f));
    } else {
        buildTimber(body, other, params_, rungs_, rng);
        auto wood = std::dynamic_pointer_cast<MeshStandardMaterial>(makePalletMaterial());
        wood->name = "ladder wood";
        wood->roughness = 0.62f;
        if (params_.painted) wood->color = params_.color;
        addPart(*this, "ladder", body, wood);
        addPart(*this, "iron", other, plain("ladder iron", Color(0x55575a), 0.55f));
    }
    // Handrails and brackets are of steel, whatever the ladder is of.
    if (params_.rails || params_.standoff >= 0.06f) {
        Params fittings = params_;
        SolidBuilder steel;
        steel.uvScale.set(4.f, 4.f);
        steelBrackets(steel, fittings, f);
        if (params_.rails) {
            for (const float side : {-1.f, 1.f}) {
                const auto path = railPath(fittings, side);
                steel.tube(path, {railRadius}, 18);
                steel.prism({path.back().x, params_.height, path.back().z}, 0.05f, 0.007f, 24, true);
            }
        }
        fittings.kind = Kind::Steel;
        fittings.painted = false;
        fittings.color = Params{}.color;
        addPart(*this, "fittings", steel, metal(fittings));
    }
}

std::vector<ColliderBox> Ladder::colliders() const {

    const Frame f(params_.lean);
    const auto s = sectionOf(params_.kind);
    Quaternion tilt;
    tilt.setFromAxisAngle({1, 0, 0}, -params_.lean * math::DEG2RAD);
    std::vector<ColliderBox> out;
    const float length = stileLength(params_), x = stileMiddle(params_), r = rungRadius();
    for (const float side : {-1.f, 1.f}) out.push_back({f.at(side * x, 0.5f * length, 0), {s.thick, length, s.deep}, tilt});
    for (const auto& at : rungs_) out.push_back({at, {params_.width, 2 * r, 2 * r}, tilt});
    if (params_.rails) {
        const float front = f.at(0, params_.height / f.up.y, 0).z, back = railPath(params_, 1.f).back().z;
        constexpr float d = 2 * railRadius, high = railHeight + railRadius;
        for (const float side : {-1.f, 1.f}) {
            const float rx = railPath(params_, side).back().x;
            for (const float z : {front, back}) out.push_back({{rx, params_.height + 0.5f * high, z}, {d, high, d}});
            for (const float y : {railHeight, 0.52f * railHeight}) {
                out.push_back({{rx, params_.height + y, 0.5f * (front + back)}, {d, d, front - back}});
            }
        }
    }
    if (const auto rings = hoops(params_); !rings.empty() && params_.kind == Kind::Steel) {
        // The cage as the straps and, between them, the hoops' chords.
        const float middle = kCageDeep - kCageRadius, tall = rings.back() - rings.front() + kHoopWide;
        const auto on = [&](float share, float y) {
            const float a = math::PI * share;
            return f.at(kCageRadius * std::cos(a), y, middle + kCageRadius * std::sin(a));
        };
        for (const float share : kStraps) {
            Quaternion turn;
            turn.setFromAxisAngle({0, 1, 0}, math::PI * (0.5f - share));
            out.push_back({on(share, 0.5f * (rings.front() + rings.back())), {kStrapWide, tall, kHoopThick}, Quaternion(tilt).multiply(turn)});
        }
        for (const float y : rings) {
            float was = 0.f;
            for (const float share : {0.10f, 0.3f, 0.5f, 0.7f, 0.90f, 1.f}) {
                const Vector3 a = on(was, y), b = on(share, y);
                const float turned = math::PI * (0.5f - 0.5f * (was + share));
                Quaternion turn;
                turn.setFromAxisAngle({0, 1, 0}, turned);
                out.push_back({(a + b) * 0.5f, {a.distanceTo(b), kHoopWide, kHoopThick}, Quaternion(tilt).multiply(turn)});
                was = share;
            }
        }
    }
    return out;
}
