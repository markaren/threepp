
#include "threepp/extras/industrial/PalletRack.hpp"

#include "Goods.hpp"
#include "PalletStock.hpp"
#include "SolidBuilder.hpp"
#include "Steelwork.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"

#include <cmath>
#include <iterator>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using industrial::build::addInstances;
    using industrial::build::roundedPath;
    using industrial::build::SolidBuilder;

    // The upright's section: 100 mm to the aisle, 70 mm deep.
    constexpr float kUprightWidth = 0.1f, kUprightDepth = 0.07f, kUprightSheet = 0.0025f;
    constexpr float kFootPlate = 0.006f;
    constexpr float kBeamHeight = 0.11f, kBeamDepth = 0.05f, kConnectorSheet = 0.004f;

    Matrix4 at(float x, float y, float z, float yaw = 0.f) {

        Matrix4 m, turn;
        m.makeTranslation(x, y, z);
        return m.multiply(turn.makeRotationY(yaw));
    }

    std::shared_ptr<MeshStandardMaterial> steel(const char* name, const Color& colour, float roughness, float metalness) {

        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->color = colour;
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    // A part as `make` builds it, close to and from afar.
    template<class F>
    industrial::build::Form both(F&& make, float from = industrial::build::Form{}.from) {

        return {make(false), make(true), from};
    }

    // ------------------------------------------------------------------ frames

    // Its slotted face to +z, its section's middle on the y axis, standing on y = 0. The groove down its face is not seen from afar.
    std::shared_ptr<BufferGeometry> uprightGeometry(float height, bool afar) {

        constexpr float w = kUprightWidth * 0.5f, d = kUprightDepth * 0.5f;
        const auto path = afar ? roundedPath({{-0.03f, -d}, {-0.03f, -0.01f}, {-w, 0.004f}, {-w, d}, {-0.016f, d}, {0.016f, d}, {w, d}, {w, 0.004f},
                                              {0.03f, -0.01f}, {0.03f, -d}},
                                             0.f)
                               : roundedPath({{-0.03f, -d}, {-0.03f, -0.01f}, {-w, 0.004f}, {-w, d}, {-0.016f, d}, {-0.009f, d - 0.008f},
                                              {0.009f, d - 0.008f}, {0.016f, d}, {w, d}, {w, 0.004f}, {0.03f, -0.01f}, {0.03f, -d}},
                                             0.004f);
        industrial::build::Slots front{3};
        front.first = 0.01f;
        front.oneWay = true;
        industrial::build::Slots other = front;
        other.straight = afar ? 5 : 7;
        SolidBuilder b;
        b.afar = afar;
        b.uvScale = industrial::build::paintScale();
        // In pieces, each a half of the paint's picture: the lowest has the most wear and those over it have little.
        constexpr float piece = 0.5f * industrial::build::kPaintLong;
        const int pieces = std::max(1, static_cast<int>(std::ceil(height / piece - 0.1f)));
        for (int i = 0; i < pieces; ++i) {
            const bool top = i + 1 == pieces;
            b.uvOffset.x = i > 0 ? 0.5f - 0.5f * static_cast<float>(i) : 0.f;
            b.sheet(path, kUprightSheet, piece * static_cast<float>(i), top ? height : piece * static_cast<float>(i + 1), {front, other},
                    (i > 0 ? SolidBuilder::Below : 0u) | (top ? 0u : SolidBuilder::Above));
        }
        return b.build();
    }

    // Foot plate, anchors and nuts of one upright.
    std::shared_ptr<BufferGeometry> footGeometry() {

        SolidBuilder b;
        b.box({0, kFootPlate * 0.5f, 0}, {0.164f, kFootPlate, 0.12f}, 0.001f);
        for (const float x : {-0.066f, 0.066f}) {
            const float z = x < 0 ? -0.032f : 0.032f;
            b.prism({x, kFootPlate, z}, 0.0125f, 0.002f, 16, true);
            b.prism({x, kFootPlate + 0.002f, z}, 0.0105f, 0.01f, 6);
            b.prism({x, kFootPlate + 0.012f, z}, 0.006f, 0.014f, 10, true);
        }
        return b.build();
    }

    constexpr float kBraceWidth = 0.042f, kBraceDepth = 0.026f, kBracePast = 0.016f;// past the bolts

    // A channel between a frame's two uprights, from bolt to bolt in the frame's plane x = 0.
    struct Brace {
        float y0, z0, y1, z1;

        [[nodiscard]] float length() const { return std::hypot(y1 - y0, z1 - z0); }
        // Its middle, with y along it.
        [[nodiscard]] Matrix4 frame() const {
            const Vector3 x(1, 0, 0), along(0, (y1 - y0) / length(), (z1 - z0) / length());
            Vector3 out;
            out.crossVectors(x, along);
            Matrix4 m;
            m.makeBasis(x, along, out);
            m.setPosition(0, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f);
            return m;
        }
    };

    // A level one at the foot, one at the top, and a zigzag between them.
    std::vector<Brace> braces(float depth, float height) {

        const float reach = depth * 0.5f - kUprightDepth + 0.0125f;// to the bolts, in the uprights' lips
        const float low = 0.14f, high = height - 0.09f;
        std::vector<Brace> out{{low, -reach, low, reach}, {high, -reach, high, reach}};
        const float from = low + 0.05f, to = high - 0.05f;
        const int count = std::max(1, static_cast<int>(std::lround((to - from) / 0.62f)));
        const float pitch = (to - from) / static_cast<float>(count);
        for (int i = 0; i < count; ++i) {
            const float s = i % 2 ? 1.f : -1.f, y = from + pitch * static_cast<float>(i);
            out.push_back({y + (i ? 0.024f : 0.f), s * reach, y + pitch - (i + 1 < count ? 0.024f : 0.f), -s * reach});
        }
        return out;
    }

    // One frame's channels and the bolts that hold them, whose heads are squares from afar.
    std::shared_ptr<BufferGeometry> bracingGeometry(float depth, float height, bool afar) {

        SolidBuilder b;
        b.afar = afar;
        constexpr float w = kBraceWidth * 0.5f, d = kBraceDepth * 0.5f;
        const auto section = roundedPath({{-w, -d}, {-w, d}, {w, d}, {w, -d}}, afar ? 0.f : 0.003f);
        const auto bolt = [&](float y, float z) {
            for (const float s : {-1.f, 1.f}) {
                Matrix4 turn;
                if (afar) {
                    constexpr float side = 0.016f;
                    b.frame.identity();
                    b.patch({s * 0.0365f, y - 0.5f * side, z - 0.5f * side}, {0, side, 0}, {0, 0, side}, {s, 0, 0});
                    continue;
                }
                b.frame.makeTranslation(s * 0.03f, y, z);
                b.frame.multiply(turn.makeRotationZ(-s * math::PI * 0.5f));
                b.prism({0, 0, 0}, 0.0095f, 0.0065f, 6);
            }
        };
        for (const auto& brace : braces(depth, height)) {
            const float half = brace.length() * 0.5f + kBracePast;
            b.frame = brace.frame();
            b.sheet(section, 0.0018f, -half, half);
            bolt(brace.y0, brace.z0);
            bolt(brace.y1, brace.z1);
        }
        return b.build();
    }

    constexpr float kGuardHeight = 0.4f, kGuardWidth = 0.18f, kGuardBack = -0.045f, kGuardFront = 0.08f;

    // A bent plate round the aisle side of an upright, whose middle is on the y axis.
    std::shared_ptr<BufferGeometry> guardGeometry(bool afar) {

        SolidBuilder b;
        b.afar = afar;
        b.uvScale = industrial::build::paintScale();
        constexpr float w = kGuardWidth * 0.5f;
        b.sheet(roundedPath({{-w, kGuardBack}, {-w, 0.052f}, {-0.06f, kGuardFront}, {0.06f, kGuardFront}, {w, 0.052f}, {w, kGuardBack}}, afar ? 0.f : 0.014f, 4),
                0.005f, 0.f, kGuardHeight);
        return b.build();
    }

    // ------------------------------------------------------------------- beams

    // The beam's top is y = 0, the uprights' faces are z = 0, its middle is x = 0.
    std::shared_ptr<BufferGeometry> beamGeometry(float clear, bool afar) {

        SolidBuilder b;
        b.afar = afar;
        b.uvScale = industrial::build::paintScale();
        b.uvOffset.y = 0.53f * b.uvScale.y;// where the paint is worn alike all along
        const float end = clear * 0.5f, t = kConnectorSheet;
        b.box({0, -kBeamHeight * 0.5f, t - kBeamDepth * 0.5f}, {clear - 2 * t, kBeamHeight, kBeamDepth}, 0.004f);
        const float bend = afar ? 0.f : 0.006f;
        const auto right = roundedPath({{end - t, -0.054f}, {end - t, t}, {end + 0.047f, t}}, bend);
        const auto left = roundedPath({{-end - 0.047f, t}, {-end + t, t}, {-end + t, -0.054f}}, bend);
        b.sheet(right, t, -0.17f, 0.02f);
        b.sheet(left, t, -0.17f, 0.02f);
        if (afar) return b.build();
        // The hooks pressed out of the connectors.
        for (const float s : {-1.f, 1.f}) {
            for (int k = 0; k < 4; ++k) {
                b.box({s * (end + 0.0175f), 0.001f - 0.05f * static_cast<float>(k), t + 0.0006f}, {0.01f, 0.026f, 0.003f}, 0.0012f);
            }
        }
        return b.build();
    }

    // A location label, its middle at the origin, facing +z: bars above, white below. The bars are one grey from afar.
    std::shared_ptr<BufferGeometry> labelGeometry(bool afar) {

        SolidBuilder b;
        constexpr float w = 0.11f, h = 0.062f, margin = 0.01f, split = -0.012f;
        const Color black(0x101010), white(0xf1f1ec);
        const auto cell = [&](float x0, float x1, float y0, float y1, const Color& colour) {
            b.colour = colour;
            b.patch({x0, y0, 0}, {x1 - x0, 0, 0}, {0, y1 - y0, 0}, {0, 0, 1});
        };
        const float top = h * 0.5f - 0.007f;
        cell(-w * 0.5f, w * 0.5f, -h * 0.5f, split, white);
        cell(-w * 0.5f, w * 0.5f, top, h * 0.5f, white);
        cell(-w * 0.5f, -w * 0.5f + margin, split, top, white);
        cell(w * 0.5f - margin, w * 0.5f, split, top, white);
        constexpr int widths[] = {2, 1, 1, 2, 3, 1, 1, 1, 2, 2, 1, 3, 1, 1, 2, 1, 3, 2, 1, 1, 2, 1, 1, 2, 3, 1, 1, 2, 2};
        int total = 0, blacks = 0;
        for (std::size_t i = 0; i < std::size(widths); ++i) {
            total += widths[i];
            if (i % 2 == 0) blacks += widths[i];
        }
        const float unit = (w - 2 * margin) / static_cast<float>(total);
        float x = -w * 0.5f + margin;
        if (afar) {
            cell(x, -x, split, top, industrial::build::mixed(white, black, static_cast<float>(blacks) / static_cast<float>(total)));
            return b.build();
        }
        bool dark = true;
        for (const int n : widths) {
            const float next = x + unit * static_cast<float>(n);
            cell(x, next, split, top, dark ? black : white);
            x = next;
            dark = !dark;
        }
        return b.build();
    }

}// namespace

int PalletRack::palletsPerBay(float bayWidth) {

    return std::max(0, static_cast<int>((bayWidth - 0.05f) / (kPalletWidth + 0.065f)));
}

float PalletRack::lengthOf(const Run& run) const {

    return static_cast<float>(run.bays) * (params_.bayWidth + kUprightWidth) + kUprightWidth;
}

float PalletRack::height() const {

    return static_cast<float>(params_.levels) * params_.levelHeight + params_.headroom;
}

std::shared_ptr<PalletRack> PalletRack::create() {

    return create(Params{});
}

std::shared_ptr<PalletRack> PalletRack::create(const Params& params) {

    return std::shared_ptr<PalletRack>(new PalletRack(params));
}

std::vector<ColliderBox> PalletRack::colliders() const {

    std::vector<ColliderBox> out;
    const float top = height(), z = (params_.depth - kUprightDepth) * 0.5f;
    const auto channels = braces(params_.depth, top);
    for (const auto& run : runs_) {
        const std::size_t first = out.size();
        for (int i = 0; i <= run.bays; ++i) {
            const float x = frameX(run, i);
            for (const float s : {-1.f, 1.f}) out.push_back({{x, top * 0.5f, s * z}, {kUprightWidth, top, kUprightDepth}});
            for (const auto& brace : channels) {
                const auto frame = brace.frame();
                Quaternion turn;
                turn.setFromRotationMatrix(frame);
                out.push_back({{x, frame[13], frame[14]}, {kBraceWidth, brace.length() + 2 * kBracePast, kBraceDepth}, turn});
            }
            if (params_.guards) {
                out.push_back({{x, kGuardHeight * 0.5f, z + (kGuardBack + kGuardFront) * 0.5f}, {kGuardWidth, kGuardHeight, kGuardFront - kGuardBack}});
            }
        }
        for (int bay = 0; bay < run.bays; ++bay) {
            for (int level = 1; level <= params_.levels; ++level) {
                const float y = static_cast<float>(level) * params_.levelHeight - kBeamHeight * 0.5f;
                const float off = params_.depth * 0.5f + kConnectorSheet - kBeamDepth * 0.5f;
                for (const float s : {-1.f, 1.f}) out.push_back({{bayX(run, bay), y, s * off}, {params_.bayWidth, kBeamHeight, kBeamDepth}});
            }
        }
        const auto stand = at(run.x, 0, run.z, run.yaw);
        Quaternion turn;
        turn.setFromAxisAngle({0, 1, 0}, run.yaw);
        for (std::size_t i = first; i < out.size(); ++i) {
            out[i].center.applyMatrix4(stand);
            out[i].rotation.premultiply(turn);
        }
    }
    return out;
}

float PalletRack::frameX(const Run& run, int frame) const {

    return (kUprightWidth - lengthOf(run)) * 0.5f + static_cast<float>(frame) * (params_.bayWidth + kUprightWidth);
}

float PalletRack::bayX(const Run& run, int bay) const {

    return (static_cast<float>(bay) - 0.5f * static_cast<float>(run.bays - 1)) * (params_.bayWidth + kUprightWidth);
}

PalletRack::PalletRack(const Params& params)
    : params_(params) {

    params_.bays = std::max(1, params_.bays);
    params_.levels = std::max(1, params_.levels);
    params_.bayWidth = std::max(0.5f, params_.bayWidth);
    params_.depth = std::max(0.4f, params_.depth);
    params_.levelHeight = std::max(0.4f, params_.levelHeight);
    params_.headroom = std::max(0.05f, params_.headroom);
    params_.clearance = std::max(0.f, params_.clearance);
    for (auto& run : params_.runs) run.bays = std::max(1, run.bays);
    runs_ = params_.runs;
    if (runs_.empty()) runs_.push_back({0.f, 0.f, 0.f, params_.bays});

    name = "PalletRack";
    buildFrames();
    buildBeams();
    buildPallets();
}

void PalletRack::buildFrames() {

    const float top = height(), z = (params_.depth - kUprightDepth) * 0.5f;
    // Zinc spangle is matte, and a full metal is black in a scene without an environment.
    const auto galvanised = steel("galvanised steel", Color(0xb4b9bd), 0.5f, 0.35f), paint = build::wornPaint("upright paint", params_.uprightColor, 0.45f),
               guarding = build::wornPaint("guard paint", params_.guardColor, 0.5f);
    // A bright wall shines through the slots, and that is seen from farther off than anything else that is left out.
    const auto upright = both([&](bool afar) { return uprightGeometry(top - kFootPlate, afar); }, 20.f);
    const auto bracing = both([&](bool afar) { return bracingGeometry(params_.depth, top, afar); });
    const auto guard = both(guardGeometry);
    const build::Form foot{footGeometry(), nullptr};
    // No two came out of the paint shop quite alike.
    math::Rng rng = math::Rng(params_.seed).fork(2);
    for (const auto& run : runs_) {
        const auto stand = at(run.x, 0, run.z, run.yaw);
        const auto on = [&stand](const Matrix4& m) {
            Matrix4 out;
            return out.multiplyMatrices(stand, m);
        };
        std::vector<float> tones;
        std::vector<Matrix4> uprights, feet, frames, guards;
        for (int i = 0; i <= run.bays; ++i) {
            const float x = frameX(run, i);
            uprights.push_back(on(at(x, kFootPlate, z)));
            uprights.push_back(on(at(x, kFootPlate, -z, math::PI)));
            for (int k = 0; k < 2; ++k) tones.push_back(rng.nextFloat(0.88f, 1.f));
            feet.push_back(on(at(x, 0, z)));
            feet.push_back(on(at(x, 0, -z, math::PI)));
            frames.push_back(on(at(x, 0, 0)));
            guards.push_back(on(at(x, 0, z)));
        }
        addInstances(*this, "uprights", upright, paint, uprights, tones);
        addInstances(*this, "feet", foot, galvanised, feet);
        addInstances(*this, "bracing", bracing, galvanised, frames);
        if (params_.guards) addInstances(*this, "guards", guard, guarding, guards);
    }
}

void PalletRack::buildBeams() {

    const int columns = palletsPerBay(params_.bayWidth);
    const float gap = (params_.bayWidth - kPalletWidth * static_cast<float>(columns)) / static_cast<float>(columns + 1);
    const float z = params_.depth * 0.5f;
    const auto beam = both([&](bool afar) { return beamGeometry(params_.bayWidth, afar); }), label = both(labelGeometry);
    const auto paint = build::wornPaint("beam paint", params_.beamColor, 0.42f), paper = steel("label", Color(1.f, 1.f, 1.f), 0.6f, 0.f);
    paper->vertexColors = true;
    math::Rng rng = math::Rng(params_.seed).fork(3);
    for (const auto& run : runs_) {
        const auto stand = at(run.x, 0, run.z, run.yaw);
        const auto on = [&stand](const Matrix4& m) {
            Matrix4 out;
            return out.multiplyMatrices(stand, m);
        };
        std::vector<float> tones;
        std::vector<Matrix4> beams, labels;
        for (int bay = 0; bay < run.bays; ++bay) {
            const float x = bayX(run, bay);
            for (int level = 1; level <= params_.levels; ++level) {
                const float y = static_cast<float>(level) * params_.levelHeight;
                beams.push_back(on(at(x, y, z)));
                beams.push_back(on(at(x, y, -z, math::PI)));
                for (int k = 0; k < 2; ++k) tones.push_back(rng.nextFloat(0.86f, 1.f));
                for (int c = 0; c < columns; ++c) {
                    const float px = x - params_.bayWidth * 0.5f + gap + kPalletWidth * 0.5f + static_cast<float>(c) * (kPalletWidth + gap);
                    labels.push_back(on(at(px, y - kBeamHeight * 0.5f, z + kConnectorSheet + 0.001f)));
                }
            }
        }
        addInstances(*this, "beams", beam, paint, beams, tones);
        if (params_.labels) addInstances(*this, "labels", label, paper, labels);
    }
}

void PalletRack::buildPallets() {

    const int columns = palletsPerBay(params_.bayWidth);
    const float gap = (params_.bayWidth - kPalletWidth * static_cast<float>(columns)) / static_cast<float>(columns + 1);
    // Under the next beam.
    build::PalletStock stock(params_.seed, std::min(params_.levelHeight - kBeamHeight - kPalletHeight - params_.clearance, 1.6f));

    const math::Rng seeds(params_.seed);
    std::uint64_t index = 0;
    for (std::size_t r = 0; r < runs_.size(); ++r) {
        const auto& run = runs_[r];
        const auto stand = at(run.x, 0, run.z, run.yaw);
        for (int level = params_.floorPallets ? 0 : 1; level <= params_.levels; ++level) {
            for (int bay = 0; bay < run.bays; ++bay) {
                const float x = bayX(run, bay);
                for (int c = 0; c < columns; ++c) {
                    math::Rng rng = seeds.fork(1000 + index++);
                    Place place;
                    place.run = static_cast<int>(r);
                    place.bay = bay;
                    place.level = level;
                    place.column = c;
                    const float offZ = rng.nextFloatSpread(0.04f), offX = rng.nextFloatSpread(0.03f);
                    place.position.set(x - params_.bayWidth * 0.5f + gap + kPalletWidth * 0.5f + static_cast<float>(c) * (kPalletWidth + gap) + offX,
                                       static_cast<float>(level) * params_.levelHeight, offZ);
                    place.position.applyMatrix4(stand);
                    place.yaw = run.yaw + math::PI * (rng.nextFloat() < 0.5f ? 0.5f : -0.5f);
                    place.yaw += rng.nextFloatSpread(0.02f);
                    place.occupied = rng.nextFloat() < params_.fill;
                    if (place.occupied) {
                        auto laid = stock.lay(rng, at(place.position.x, place.position.y, place.position.z, place.yaw), places_.size());
                        place.load = laid.load;
                        place.loadHeight = laid.height;
                        place.loadRoom = laid.room;
                        place.loadSeed = laid.seed;
                        place.colliders = std::move(laid.colliders);
                    }
                    places_.push_back(std::move(place));
                }
            }
        }
        stock.addTo(*this, &stock_);
    }
}
