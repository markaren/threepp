#include "threepp/extras/industrial/SafetyFence.hpp"

#include "Steelwork.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"

#include <map>
#include <mutex>
#include <utility>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using industrial::build::rectSection;
    using industrial::build::rounded;
    using industrial::build::Leg;
    using industrial::build::SolidBuilder;
    using Infill = SafetyFence::Infill;
    using Opening = SafetyFence::Opening;
    using Kind = SafetyFence::Opening::Kind;
    using Params = SafetyFence::Params;

    constexpr float kPost = 0.06f, kFoot = 0.008f;
    constexpr float kGap = 0.012f;                      // between a post and a panel or a door
    constexpr float kRaised = 0.12f;                    // from the floor to the panels
    constexpr float kFrameWide = 0.025f, kFrameDeep = 0.02f;// of a panel
    constexpr float kLeafFrame = 0.03f;                 // of a door
    constexpr float kWire = 0.0016f;                    // radius
    constexpr float kAcross = 0.03f, kUp = 0.05f;       // from wire to wire
    constexpr float kLeast = 0.25f;                     // the narrowest bay

    // Farther off than this the wires are finer than a pixel. Drawn as they are they flicker and make
    // moire, so there the mesh is a picture of them, which its mipmaps turn into a haze.
    constexpr float kWiresTo = 6.5f;

    Matrix4 moved(float x, float y, float z) {

        Matrix4 m;
        m.makeTranslation(x, y, z);
        return m;
    }

    Matrix4 operator*(const Matrix4& a, const Matrix4& b) {

        Matrix4 m;
        m.multiplyMatrices(a, b);
        return m;
    }

    // A round wire along x or y, without ends: they are in the frame.
    void wire(SolidBuilder& b, const Vector3& from, const Vector3& to, bool upright) {

        constexpr int sides = 6;
        unsigned int first[2]{}, last[2]{};
        for (int k = 0; k < sides; ++k) {
            const float a = math::TWO_PI * (static_cast<float>(k) + 0.5f) / sides, c = std::cos(a), s = std::sin(a);
            const Vector3 n = upright ? Vector3(c, 0, s) : Vector3(0, c, s);
            const unsigned int now[2]{b.vertex(from + n * kWire, n, 0, 0), b.vertex(to + n * kWire, n, 1, 0)};
            if (k == 0) std::copy_n(now, 2, first);
            else b.quad(last[0], now[0], now[1], last[1]);
            std::copy_n(now, 2, last);
        }
        b.quad(last[0], first[0], first[1], last[1]);
    }

    // A piece of wire mesh w x h, by where its middle is.
    struct Netting {
        Matrix4 at;
        float w, h;
    };

    // The mesh, the pane or the sheet of a frame whose clear opening is w x h, its middle at (0, y).
    // `plate` takes the pane or the sheet.
    void fill(SolidBuilder& metal, SolidBuilder& plate, std::vector<Netting>& nets, Infill infill, float y, float w, float h) {

        constexpr float lap = 0.006f;
        if (infill == Infill::Clear) {
            plate.patch({-0.5f * w - lap, y - 0.5f * h - lap, 0}, {w + 2 * lap, 0, 0}, {0, h + 2 * lap, 0}, {0, 0, 1});
            // the seal round it
            for (const float s : {-1.f, 1.f}) {
                metal.box({0, y + s * (0.5f * h - 0.002f), 0}, {w, 0.008f, 0.012f}, 0.001f);
                metal.box({s * (0.5f * w - 0.002f), y, 0}, {0.008f, h, 0.012f}, 0.001f, 1);
            }
            return;
        }
        if (infill == Infill::Sheet) {
            // Pressed ribs, upright, as deep as the frame hides.
            constexpr float pitch = 0.15f, rib = 0.03f, slope = 0.008f, deep = 0.007f;
            const int n = std::max(1, static_cast<int>(w / pitch));
            const float x0 = -0.5f * w - 0.5f * lap, step = w / static_cast<float>(n);
            std::vector<Vector2> line{Vector2(x0, 0.f)};
            for (int i = 0; i < n; ++i) {
                const float mid = -0.5f * w + step * (static_cast<float>(i) + 0.5f);
                if (step < 2 * rib) break;
                line.emplace_back(mid - 0.5f * rib - slope, 0.f);
                line.emplace_back(mid - 0.5f * rib, deep);
                line.emplace_back(mid + 0.5f * rib, deep);
                line.emplace_back(mid + 0.5f * rib + slope, 0.f);
            }
            line.emplace_back(-x0, 0.f);
            plate.sheet(industrial::build::roundedPath(line, 0.004f), 0.0015f, y - 0.5f * (h + lap), y + 0.5f * (h + lap));
            return;
        }
        nets.push_back({metal.frame * moved(0, y, 0), w, h});
    }

    // One cell of the mesh, its wires along the edges: white, and as opaque as the wires cover it.
    std::shared_ptr<Texture> cellTexture() {

        static std::mutex mutex;
        static std::weak_ptr<DataTexture> made;
        const std::lock_guard lock(mutex);
        if (auto t = made.lock()) return t;

        constexpr unsigned int n = 64;
        std::vector<unsigned char> pixels(n * n * 4, 255);
        const auto covered = [](unsigned int i, float cell) {// of a pixel, by a wire about 0 and 1
            const float half = kWire / cell * static_cast<float>(n), at = static_cast<float>(i);
            return std::clamp(half - at, 0.f, 1.f) + std::clamp(at + 1.f - (static_cast<float>(n) - half), 0.f, 1.f);
        };
        for (unsigned int y = 0; y < n; ++y) {
            for (unsigned int x = 0; x < n; ++x) {
                const float open = (1.f - covered(x, kAcross)) * (1.f - covered(y, kUp));
                pixels[(y * n + x) * 4 + 3] = static_cast<unsigned char>(std::lround(255.f * (1.f - open)));
            }
        }
        auto t = DataTexture::create(pixels, n, n);
        texgen::finishTexture(t, true, true, 8);
        made = t;
        return t;
    }

    void addNetting(Object3D& to, const std::vector<Netting>& nets, const std::shared_ptr<Material>& paint, const Color& colour) {

        if (nets.empty()) return;
        auto film = MeshStandardMaterial::create();
        film->name = "mesh from afar";
        film->color = colour;
        film->roughness = 0.6f;
        film->map = cellTexture();
        film->transparent = true;
        film->depthWrite = false;
        film->side = threepp::Side::Double;

        std::map<std::pair<int, int>, std::pair<std::shared_ptr<BufferGeometry>, std::shared_ptr<BufferGeometry>>> made;
        for (const auto& net : nets) {
            constexpr float lap = 0.006f;
            const float w = net.w, h = net.h;
            auto& [near, far] = made[{static_cast<int>(std::lround(w * 1e4f)), static_cast<int>(std::lround(h * 1e4f))}];
            if (!near) {
                SolidBuilder wires;
                const int n = std::max(1, static_cast<int>(std::lround(w / kAcross))), m = std::max(1, static_cast<int>(std::lround(h / kUp)));
                for (int i = 1; i < n; ++i) {
                    const float x = -0.5f * w + w * static_cast<float>(i) / static_cast<float>(n);
                    wire(wires, {x, -0.5f * h - lap, kWire}, {x, 0.5f * h + lap, kWire}, true);
                }
                for (int j = 1; j < m; ++j) {
                    const float y = -0.5f * h + h * static_cast<float>(j) / static_cast<float>(m);
                    wire(wires, {-0.5f * w - lap, y, -kWire}, {0.5f * w + lap, y, -kWire}, false);
                }
                near = wires.build();
                far = PlaneGeometry::create(w, h);
                auto& uv = *far->getAttribute<float>("uv");
                for (unsigned int i = 0; i < uv.count(); ++i) {
                    uv.setXY(i, uv.getX(i) * static_cast<float>(n), uv.getY(i) * static_cast<float>(m));
                }
            }
            auto wires = Mesh::create(near, paint);
            wires->name = "wires";
            wires->castShadow = wires->receiveShadow = true;
            auto sheet = Mesh::create(far, film);
            sheet->name = "wires from afar";
            sheet->receiveShadow = true;
            auto lod = LOD::create();
            lod->name = "mesh";
            lod->addLevel(wires, 0.f).addLevel(sheet, kWiresTo, 0.08f);
            // Its place without the mirroring of a flipped door: a net is the same both ways round.
            const auto& e = net.at.elements;
            lod->position.set(e[12], e[13], e[14]);
            lod->rotation.y = std::atan2(e[8], e[10]);
            to.add(lod);
        }
    }

    // A frame w x h over y = 0 about x = 0.
    void frame(SolidBuilder& b, float w, float h, float wide, float deep) {

        for (const float s : {-1.f, 1.f}) {
            b.box({s * 0.5f * (w - wide), 0.5f * h, 0}, {wide, h, deep}, 0.003f, 1);
            b.box({0, 0.5f * h + s * 0.5f * (h - wide), 0}, {w - 2 * wide, wide, deep}, 0.003f);
        }
    }

    // Everything but the posts and the panels, which are instanced.
    struct Parts {
        SolidBuilder yellow, dark, plate, zinc, box;
        std::vector<Netting> nets;

        template<class F>
        void in(const Matrix4& m, F&& build) {
            for (auto* b : {&yellow, &dark, &plate, &zinc, &box}) b->frame = m;
            build();
        }
    };

    // A door's leaf over y = 0 with its left edge at x = 0: a frame with a rail across at hand height.
    void leaf(Parts& p, Infill infill, float w, float h) {

        const Matrix4 was = p.yellow.frame;
        p.in(was * moved(0.5f * w, 0, 0), [&] {
            constexpr float t = kLeafFrame;
            const float rail = std::min(1.f, 0.5f * h);
            frame(p.yellow, w, h, t, t);
            p.yellow.box({0, rail, 0}, {w - 2 * t, t, t}, 0.003f);
            const float low = rail - 1.5f * t, high = h - rail - 1.5f * t;
            fill(p.dark, p.plate, p.nets, infill, t + 0.5f * low, w - 2 * t, low);
            fill(p.dark, p.plate, p.nets, infill, rail + 0.5f * t + 0.5f * high, w - 2 * t, high);
        });
        p.in(was, [] {});
    }

    // An upright grip on a leaf's front, z = 0.
    void grip(Parts& p, float x, float y) {

        const auto path = rounded({{x, y - 0.11f, 0}, {x, y - 0.11f, 0.05f}, {x, y + 0.11f, 0.05f}, {x, y + 0.11f, 0}}, 0.018f, 6);
        p.zinc.tube(path, {0.008f}, 14);
        for (const float s : {-1.f, 1.f}) p.zinc.box({x, y + s * 0.11f, 0.002f}, {0.028f, 0.045f, 0.004f}, 0.0015f, 1);
    }

    // The switch that knows whether the door is shut, on the face of a post at (x, y, z), and the tongue
    // on the leaf that goes into it from the left.
    void lock(Parts& p, float x, float y, float z) {

        const Color dark(0.055f, 0.06f, 0.065f), signal(0.86f, 0.55f, 0.f), red(0.6f, 0.03f, 0.02f);
        p.box.colour = dark;
        p.box.box({x + 0.004f, y, z + 0.021f}, {0.04f, 0.19f, 0.042f}, 0.004f, 1);
        p.box.colour = signal;
        p.box.box({x + 0.004f, y + 0.062f, z + 0.0225f}, {0.042f, 0.052f, 0.045f}, 0.004f, 1);
        p.box.colour = red;
        p.box.box({x + 0.004f, y - 0.03f, z + 0.0424f}, {0.022f, 0.05f, 0.002f}, 0.0005f, 1);
        // its cable gland and conduit, down to the floor
        p.box.colour = dark;
        p.box.tube(rounded({{x + 0.004f, y - 0.09f, z + 0.02f}, {x + 0.004f, y - 0.16f, z + 0.02f}, {x + 0.012f, y - 0.22f, z + 0.008f}, {x + 0.012f, 0.03f, z + 0.008f}}, 0.05f, 5),
                   {0.0065f}, 12);
        for (float at = 0.25f; at < y - 0.3f; at += 0.35f) p.zinc.box({x + 0.012f, at, z + 0.008f}, {0.022f, 0.012f, 0.018f}, 0.002f);
    }

    // An emergency stop over a blue reset button, in a yellow box on a post's face.
    void buttons(Parts& p, float x, float y, float z) {

        const Color signal(0.86f, 0.55f, 0.f), red(0.62f, 0.02f, 0.015f), blue(0.02f, 0.12f, 0.55f), grey(0.3f, 0.31f, 0.32f);
        p.box.colour = signal;
        p.box.box({x, y, z + 0.028f}, {0.07f, 0.145f, 0.056f}, 0.006f, 1);
        const Matrix4 was = p.box.frame;
        const auto button = [&](float at, float radius, float high, float stem, const Color& colour) {
            Matrix4 turn;
            p.box.frame = was * moved(x, at, z + 0.056f) * turn.makeRotationX(math::PI * 0.5f);
            p.box.colour = grey;
            p.box.prism({0, 0, 0}, radius * 1.05f, 0.003f, 28, true);
            p.box.prism({0, 0.003f, 0}, radius * 0.62f, stem, 24, true);
            p.box.colour = colour;
            const float y0 = 0.003f + stem;
            p.box.tube({{0, y0, 0}, {0, y0 + 0.15f * high, 0}, {0, y0 + 0.65f * high, 0}, {0, y0 + 0.9f * high, 0}, {0, y0 + high, 0}},
                       {radius * 0.9f, radius, radius, radius * 0.9f, radius * 0.7f}, 28);
        };
        button(y + 0.03f, 0.02f, 0.015f, 0.011f, red);
        button(y - 0.036f, 0.0135f, 0.007f, 0.001f, blue);
        p.box.frame = was;
    }

    constexpr float kPin = 0.5f * kPost + 0.012f, kPinOut = 0.004f;// the hinges' axis: z, and x from the post's face

    // From a hinge post's face to the foot of its leaf's left edge.
    Matrix4 swung(float open) {

        Matrix4 turn;
        turn.makeRotationY(-std::clamp(open, 0.f, 1.f) * 100.f * math::DEG2RAD);
        return moved(kPinOut, kRaised, kPin) * turn * moved(kGap - kPinOut, 0, -kPin);
    }

    // Where a sliding door goes, in the frame of its opening: the leaf in front of the posts, on a rail
    // that goes on over the side it slides to.
    struct Slide {
        static constexpr float z = 0.5f * kPost + 0.034f;
        float left, wide, top, high;// the leaf's left edge and size, and the rail's middle
        float from, to;             // the rail's ends

        Slide(float w, float height, float open)
            : left(-0.5f * w - 0.05f - std::clamp(open, 0.f, 1.f) * w), wide(w + 0.045f),
              top(height - 0.045f), high(top - 0.075f - kRaised), from(-1.5f * w - 0.16f), to(0.5f * w + 0.06f) {}
    };

    // One leaf on hinges, in the frame of its opening: x from the hinge post's face, z = 0 the posts'
    // middle.
    void hinged(Parts& p, Infill infill, float w, float h, float open, bool last) {

        constexpr float pin = kPin, out = kPinOut;
        constexpr float back = pin - 0.5f * kLeafFrame;// from the axis to the leaf's front
        const Matrix4 was = p.yellow.frame;
        for (const float y : {0.32f, 0.5f * h, h - 0.32f}) {
            const float at = kRaised + y;
            p.zinc.tube({{out, at - 0.045f, pin}, {out, at + 0.045f, pin}}, {0.0085f}, 16);
            p.zinc.box({out - 0.026f, at - 0.022f, 0.5f * kPost + 0.0035f}, {0.044f, 0.04f, 0.007f}, 0.0015f);
            p.zinc.box({out - 0.004f, at - 0.022f, 0.5f * (0.5f * kPost + pin)}, {0.008f, 0.04f, pin - 0.5f * kPost + 0.006f}, 0.0015f);
        }
        const Matrix4 foot = was * swung(open);
        p.in(foot * moved(out - kGap, 0, pin), [&] {
            for (const float y : {0.32f, 0.5f * h, h - 0.32f}) p.zinc.box({0.024f, y + 0.022f, -0.5f * back + 0.002f}, {0.04f, 0.04f, back + 0.004f}, 0.0015f);
        });
        p.in(foot, [&] { leaf(p, infill, w, h); });
        if (last) p.in(foot * moved(0, 0, pin - back), [&] { grip(p, w - 0.5f * kLeafFrame, 1.f); });
        p.in(was, [] {});
    }

    void sliding(Parts& p, Infill infill, float w, float height, float open) {

        const Slide slide(w, height, open);
        constexpr float z = Slide::z;
        const float wide = slide.wide, top = slide.top, h = slide.high, from = slide.from, to = slide.to;
        const auto channel = industrial::build::section({{-0.024f, -0.024f, 0.003f}, {-0.024f, 0.024f, 0.004f}, {0.024f, 0.024f, 0.004f}, {0.024f, -0.024f, 0.003f},
                                                         {0.010f, -0.024f, 0.f}, {0.010f, -0.020f, 0.f}, {0.020f, -0.020f, 0.f}, {0.020f, 0.020f, 0.f},
                                                         {-0.020f, 0.020f, 0.f}, {-0.020f, -0.020f, 0.f}, {-0.010f, -0.020f, 0.f}, {-0.010f, -0.024f, 0.f}});
        // the section's x is the wall's z, its z is up
        Matrix4 a, b;
        a.makeBasis({0, 0, 1}, {1, 0, 0}, {0, 1, 0});
        b = a;
        a.setPosition(from, top, z);
        b.setPosition(to, top, z);
        p.zinc.sweep(channel, {a, b});
        for (const float x : {from + 0.01f, to - 0.01f}) p.dark.box({x, top, z}, {0.02f, 0.05f, 0.05f}, 0.003f);
        for (const float x : {-0.5f * (w + kPost), 0.5f * (w + kPost), from + 0.12f}) {
            p.zinc.box({x, top + 0.012f, 0.5f * kPost + 0.005f}, {0.05f, 0.05f, 0.01f}, 0.002f);
        }
        const Matrix4 was = p.yellow.frame;
        p.in(was * moved(slide.left, kRaised, z), [&] {
            leaf(p, infill, wide, h);
            for (const float x : {0.16f, wide - 0.16f}) {// what it hangs from
                p.zinc.box({x, h + 0.028f, 0}, {0.07f, 0.056f, 0.006f}, 0.0015f);
                p.zinc.box({x, h + 0.004f, 0}, {0.09f, 0.008f, 0.03f}, 0.0015f);
            }
            p.in(p.yellow.frame * moved(0, 0, 0.5f * kLeafFrame), [&] { grip(p, wide - 0.5f * kLeafFrame, 1.f); });
        });
        // the guide at its foot, on the post it slides past
        p.in(was, [&] {
            for (const float s : {-1.f, 1.f}) p.dark.prism({-0.5f * (w + kPost), 0.06f, z + s * 0.029f}, 0.012f, 0.11f, 18, true);
            p.zinc.box({-0.5f * (w + kPost), 0.056f, 0.5f * (z + 0.045f + 0.5f * kPost)}, {0.045f, 0.008f, z + 0.045f - 0.5f * kPost}, 0.0015f);
        });
    }

    // An opening's frame: x along the side, or against it if it is flipped, and z to the front.
    Matrix4 frameOf(const Leg& side, const Opening& o) {

        Matrix4 mirror;
        if (o.flipped) mirror.makeScale(-1.f, 1.f, 1.f);
        return side.frame(o.at) * mirror;
    }

    // The frames of a hinged door's leaves, at the faces of the posts they hang on, and how wide and high
    // each of them is.
    struct Leaves {
        std::vector<Matrix4> from;
        float w = 0.f, h = 0.f;
    };
    Leaves leavesOf(const Leg& side, const Opening& o, float height) {

        Leaves out;
        const Matrix4 here = frameOf(side, o);
        out.h = height - 0.01f - kRaised;
        out.w = o.kind == Kind::Door ? o.width - 2 * kGap : 0.5f * o.width - 1.5f * kGap;
        out.from.push_back(here * moved(-0.5f * o.width, 0, 0));
        if (o.kind == Kind::DoubleDoor) out.from.push_back(here * moved(0.5f * o.width, 0, 0) * Matrix4().makeScale(-1.f, 1.f, 1.f));
        return out;
    }

    void door(Parts& p, const Leg& side, const Opening& o, const Params& params) {

        const float w = o.width, edge = 0.5f * (w + kPost), face = 0.5f * kPost;
        const Matrix4 here = frameOf(side, o);
        if (o.kind == Kind::Door || o.kind == Kind::DoubleDoor) {
            const auto leaves = leavesOf(side, o, params.height);
            for (const auto& from : leaves.from) {
                p.in(from, [&] { hinged(p, params.infill, leaves.w, leaves.h, o.open, &from == &leaves.from.front()); });
            }
        } else {
            p.in(here, [&] { sliding(p, params.infill, w, params.height, o.open); });
        }
        p.in(here, [&] {
            const float x = edge;
            lock(p, x, 1.18f, face);
            buttons(p, x, 1.43f, face);
        });
        p.in(Matrix4(), [] {});
    }

    std::shared_ptr<Material> clearSheet() {

        auto m = MeshPhysicalMaterial::create();
        m->name = "polycarbonate";
        m->color = Color(0.95f, 0.97f, 0.97f);
        m->roughness = 0.03f;
        m->metalness = 0.f;
        m->transmission = 1.f;
        m->ior = 1.58f;
        m->side = threepp::Side::Double;
        return m;
    }

    Params bounded(Params p) {

        p.path = industrial::build::tidied(p.path, p.closed);
        if (p.path.size() < 2) p.path = {{0.f, 0.f}, {1.f, 0.f}};
        if (p.path.size() < 3) p.closed = false;
        p.height = std::clamp(p.height, 1.f, 4.f);
        p.panelWidth = std::clamp(p.panelWidth, 0.4f, 3.f);
        for (auto& o : p.openings) {
            o.open = std::clamp(o.open, 0.f, 1.f);
            if (o.kind != Kind::Gap || o.height > p.height - 0.3f) o.height = 0.f;
            else if (o.height > 0.f) o.height = std::max(o.height, 0.3f);
        }
        p.openings = industrial::build::placed(p.openings, industrial::build::sidesOf(p.path, p.closed), kPost, kLeast);
        return p;
    }

    struct Panel {
        Matrix4 at;// its lower edge's middle
        float w, h;
    };

    // Where the posts and the panels go.
    struct Layout {
        std::vector<Matrix4> posts;
        std::vector<Panel> panels;
    };

    Layout layoutOf(const Params& params) {

        Layout out;
        const auto sides = industrial::build::sidesOf(params.path, params.closed);
        const float half = 0.5f * kPost, top = params.height - 0.01f;
        const auto panel = [&](const Leg& side, float x0, float x1, float y0) {
            if (x1 - x0 < 0.09f || top - y0 < 0.09f) return;
            out.panels.push_back({side.frame(0.5f * (x0 + x1), y0), x1 - x0, top - y0});
        };
        for (std::size_t i = 0; i < sides.size(); ++i) {
            const auto& side = sides[i];
            const auto bays = industrial::build::baysOf(sides, i, params.openings, kPost, params.panelWidth);
            std::vector<float> at{0.f};
            for (const auto& b : bays) at.insert(at.end(), {b.from, b.to});
            for (const auto& o : params.openings) {
                if (o.side == static_cast<int>(i)) at.insert(at.end(), {o.at - 0.5f * (o.width + kPost), o.at + 0.5f * (o.width + kPost)});
            }
            at.push_back(side.length);
            std::sort(at.begin(), at.end());
            const bool last = !params.closed && i + 1 == sides.size();
            float before = -1.f;
            for (const float s : at) {
                if (s < before + 1e-3f || (!last && s > side.length - 1e-3f)) continue;
                out.posts.push_back(side.frame(s));
                before = s;
            }
            // The post at the far corner is square to the next side.
            const auto& next = sides[(i + 1) % sides.size()];
            const float end = last ? half : industrial::build::reach(half, next.way, side.way);
            const auto stops = [&](float to) { return to - (to > side.length - 1e-3f ? end : half) - kGap; };
            for (const auto& b : bays) panel(side, b.from + half + kGap, stops(b.to), kRaised);
            for (const auto& o : params.openings) {
                if (o.side != static_cast<int>(i) || o.kind != Kind::Gap || o.height <= 0.f) continue;
                panel(side, o.at - 0.5f * o.width + kGap, stops(o.at + 0.5f * (o.width + kPost)), o.height);
            }
        }
        return out;
    }

}// namespace

Params Params::cell(float length, float width) {

    Params p;
    const float x = 0.5f * length, z = 0.5f * width;
    p.path = {{-x, z}, {x, z}, {x, -z}, {-x, -z}};
    p.closed = true;
    return p;
}

std::shared_ptr<SafetyFence> SafetyFence::create() { return create(Params{}); }

std::shared_ptr<SafetyFence> SafetyFence::create(const Params& params) { return std::shared_ptr<SafetyFence>(new SafetyFence(params)); }

std::vector<Opening> SafetyFence::openings(const Params& params) { return bounded(params).openings; }

SafetyFence::SafetyFence(const Params& params): params_(bounded(params)) {

    name = "SafetyFence";
    const float height = params_.height, half = 0.5f * kPost;

    // ------------------------------------------------ where everything goes
    const auto layout = layoutOf(params_);
    const auto& posts = layout.posts;
    for (const auto& m : posts) posts_.emplace_back(m.elements[12], m.elements[14]);
    std::map<std::pair<int, int>, std::vector<Matrix4>> panels;// by width and height in tenths of a millimetre
    std::vector<Matrix4> clamps;
    for (const auto& p : layout.panels) {
        panels[{static_cast<int>(std::lround(p.w * 1e4f)), static_cast<int>(std::lround(p.h * 1e4f))}].push_back(p.at);
        const float in = std::min(0.22f, 0.25f * p.h);
        for (const float y : {in, p.h - in}) {
            clamps.push_back(p.at * moved(-0.5f * p.w, y, 0));
            clamps.push_back(p.at * moved(0.5f * p.w, y, 0) * Matrix4().makeRotationZ(math::PI));
        }
    }

    // -------------------------------------------------------------- materials
    const auto yellow = industrial::build::finish("post paint", params_.postColor, 0.42f);
    const auto dark = industrial::build::finish("panel paint", params_.panelColor, 0.48f);
    const auto zinc = industrial::build::galvanised();
    const auto plastic = industrial::build::finish("black plastic", Color(0x1a1b1c), 0.6f);
    const auto plate = params_.infill == Infill::Clear   ? clearSheet()
                       : params_.infill == Infill::Sheet ? industrial::build::finish("sheet", params_.sheetColor, 0.5f)
                                                         : nullptr;

    // ------------------------------------------------------------------ posts
    SolidBuilder post, cap, bolts;
    post.bar(rectSection(kPost, kPost, 0.006f, 4), {0, kFoot, 0}, {0, height, 0}, {1, 0, 0});
    post.box({0, 0.5f * kFoot, 0}, {0.1f, kFoot, 0.17f}, 0.0015f);
    // the weld round its foot
    for (const float s : {-1.f, 1.f}) {
        post.box({0, kFoot, s * half}, {kPost, 0.007f, 0.007f}, 0.003f);
        post.box({s * half, kFoot, 0}, {0.007f, 0.007f, kPost}, 0.003f, 2);
    }
    cap.box({0, height + 0.002f, 0}, {kPost - 0.001f, 0.007f, kPost - 0.001f}, 0.003f);
    bolts.uvScale.set(4.f, 4.f);
    for (const float z : {-0.061f, 0.061f}) industrial::build::anchor(bolts, {0, kFoot, z}, 0.0135f);
    industrial::build::addMany(*this, "posts", post, yellow, posts);
    industrial::build::addMany(*this, "caps", cap, plastic, posts);
    industrial::build::addMany(*this, "anchors", bolts, zinc, posts);

    // ----------------------------------------------------------------- panels
    Parts parts;
    for (const auto& [size, where] : panels) {
        const float w = static_cast<float>(size.first) * 1e-4f, h = static_cast<float>(size.second) * 1e-4f;
        SolidBuilder steel, sheet;
        std::vector<Netting> one;
        frame(steel, w, h, kFrameWide, kFrameDeep);
        fill(steel, sheet, one, params_.infill, 0.5f * h, w - 2 * kFrameWide, h - 2 * kFrameWide);
        for (const auto& net : one) {
            for (const auto& m : where) parts.nets.push_back({m * net.at, net.w, net.h});
        }
        industrial::build::addMany(*this, "panels", steel, dark, where);
        industrial::build::addMany(*this, "panes", sheet, plate, where);
    }
    SolidBuilder clamp;// from the post over the panel's frame, which begins at x = 0
    clamp.box({0.002f, 0, 0}, {0.028f, 0.04f, kFrameDeep + 0.012f}, 0.003f, 1);
    industrial::build::addMany(*this, "clamps", clamp, plastic, clamps);
    SolidBuilder screw;
    industrial::build::hexBolt(screw, {0.004f, 0, 0.5f * kFrameDeep + 0.006f}, 0.0075f);
    industrial::build::addMany(*this, "screws", screw, zinc, clamps);

    // ------------------------------------------------------------------ doors
    const auto sides = industrial::build::sidesOf(params_.path, params_.closed);
    for (const auto& o : params_.openings) {
        if (o.kind != Kind::Gap) door(parts, sides[static_cast<std::size_t>(o.side)], o, params_);
    }
    industrial::build::addSolid(*this, "doors", parts.yellow, yellow);
    industrial::build::addSolid(*this, "door panels", parts.dark, dark);
    industrial::build::addSolid(*this, "door panes", parts.plate, plate);
    industrial::build::addSolid(*this, "door fittings", parts.zinc, zinc);
    industrial::build::addSolid(*this, "door switches", parts.box, industrial::build::finish("switches", Color(1.f, 1.f, 1.f), 0.45f));
    addNetting(*this, parts.nets, dark, params_.panelColor);
}

std::vector<ColliderBox> SafetyFence::colliders(const Params& params) {

    const Params p = bounded(params);
    const auto sides = industrial::build::sidesOf(p.path, p.closed);
    const auto layout = layoutOf(p);
    using industrial::build::solidAt;

    std::vector<ColliderBox> out;
    for (const auto& m : layout.posts) out.push_back(solidAt(m, {0, 0.5f * p.height, 0}, {kPost, p.height, kPost}));
    for (const auto& panel : layout.panels) out.push_back(solidAt(panel.at, {0, 0.5f * panel.h, 0}, {panel.w, panel.h, kFrameDeep}));
    for (const auto& o : p.openings) {
        const auto& side = sides[static_cast<std::size_t>(o.side)];
        if (o.kind == Kind::Gap) continue;
        if (o.kind == Kind::SlidingDoor) {
            const Slide s(o.width, p.height, o.open);
            const Matrix4 here = frameOf(side, o);
            out.push_back(solidAt(here, {s.left + 0.5f * s.wide, kRaised + 0.5f * s.high, Slide::z}, {s.wide, s.high, kLeafFrame}));
            out.push_back(solidAt(here, {0.5f * (s.from + s.to), s.top, Slide::z}, {s.to - s.from, 0.048f, 0.048f}));
            continue;
        }
        const auto leaves = leavesOf(side, o, p.height);
        for (const auto& from : leaves.from) {
            out.push_back(solidAt(from * swung(o.open), {0.5f * leaves.w, 0.5f * leaves.h, 0}, {leaves.w, leaves.h, kLeafFrame}));
        }
    }
    return out;
}
