
#include "threepp/extras/industrial/PalletRack.hpp"

#include "SolidBuilder.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <array>
#include <cmath>
#include <map>
#include <optional>

using namespace threepp;
using namespace threepp::industrial;

namespace {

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

    void addInstanced(Object3D& to, const char* name, const std::shared_ptr<BufferGeometry>& geometry,
                      const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where,
                      const std::vector<float>& tones = {}) {

        if (where.empty()) return;
        auto mesh = InstancedMesh::create(geometry, material, where.size());
        mesh->name = name;
        for (std::size_t i = 0; i < where.size(); ++i) {
            mesh->setMatrixAt(i, where[i]);
            if (!tones.empty()) mesh->setColorAt(i, Color(tones[i], tones[i], tones[i]));
        }
        mesh->instanceMatrix()->needsUpdate();
        if (!tones.empty()) mesh->instanceColor()->needsUpdate();
        mesh->computeBoundingSphere();
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        to.add(mesh);
    }

    // ------------------------------------------------------------------ frames

    // Its slotted face to +z, its section's middle on the y axis, standing on y = 0.
    std::shared_ptr<BufferGeometry> uprightGeometry(float height) {

        constexpr float w = kUprightWidth * 0.5f, d = kUprightDepth * 0.5f;
        const auto path = roundedPath({{-0.03f, -d}, {-0.03f, -0.01f}, {-w, 0.004f}, {-w, d}, {-0.016f, d}, {-0.009f, d - 0.008f},
                                       {0.009f, d - 0.008f}, {0.016f, d}, {w, d}, {w, 0.004f}, {0.03f, -0.01f}, {0.03f, -d}},
                                      0.004f);
        industrial::build::Slots front{3};
        industrial::build::Slots other = front;
        other.straight = 7;
        SolidBuilder b;
        b.sheet(path, kUprightSheet, 0, height, {front, other});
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

    // One frame's channels and the bolts that hold them.
    std::shared_ptr<BufferGeometry> bracingGeometry(float depth, float height) {

        SolidBuilder b;
        constexpr float w = kBraceWidth * 0.5f, d = kBraceDepth * 0.5f;
        const auto section = roundedPath({{-w, -d}, {-w, d}, {w, d}, {w, -d}}, 0.003f);
        const auto bolt = [&](float y, float z) {
            for (const float s : {-1.f, 1.f}) {
                Matrix4 turn;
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
    std::shared_ptr<BufferGeometry> guardGeometry() {

        SolidBuilder b;
        constexpr float w = kGuardWidth * 0.5f;
        b.sheet(roundedPath({{-w, kGuardBack}, {-w, 0.052f}, {-0.06f, kGuardFront}, {0.06f, kGuardFront}, {w, 0.052f}, {w, kGuardBack}}, 0.014f, 4),
                0.005f, 0.f, kGuardHeight);
        return b.build();
    }

    // ------------------------------------------------------------------- beams

    // The beam's top is y = 0, the uprights' faces are z = 0, its middle is x = 0.
    std::shared_ptr<BufferGeometry> beamGeometry(float clear) {

        SolidBuilder b;
        const float end = clear * 0.5f, t = kConnectorSheet;
        b.box({0, -kBeamHeight * 0.5f, t - kBeamDepth * 0.5f}, {clear - 2 * t, kBeamHeight, kBeamDepth}, 0.004f);
        const auto right = roundedPath({{end - t, -0.054f}, {end - t, t}, {end + 0.047f, t}}, 0.006f);
        const auto left = roundedPath({{-end - 0.047f, t}, {-end + t, t}, {-end + t, -0.054f}}, 0.006f);
        b.sheet(right, t, -0.17f, 0.02f);
        b.sheet(left, t, -0.17f, 0.02f);
        // The hooks pressed out of the connectors.
        for (const float s : {-1.f, 1.f}) {
            for (int k = 0; k < 4; ++k) {
                b.box({s * (end + 0.0175f), 0.001f - 0.05f * static_cast<float>(k), t + 0.0006f}, {0.01f, 0.026f, 0.003f}, 0.0012f);
            }
        }
        return b.build();
    }

    // A location label, its middle at the origin, facing +z: bars above, white below.
    std::shared_ptr<BufferGeometry> labelGeometry() {

        SolidBuilder b;
        constexpr float w = 0.11f, h = 0.062f, margin = 0.01f, split = -0.012f;
        const auto cell = [&](float x0, float x1, float y0, float y1, bool dark) {
            b.colour = dark ? Color(0x101010) : Color(0xf1f1ec);
            b.patch({x0, y0, 0}, {x1 - x0, 0, 0}, {0, y1 - y0, 0}, {0, 0, 1});
        };
        const float top = h * 0.5f - 0.007f;
        cell(-w * 0.5f, w * 0.5f, -h * 0.5f, split, false);
        cell(-w * 0.5f, w * 0.5f, top, h * 0.5f, false);
        cell(-w * 0.5f, -w * 0.5f + margin, split, top, false);
        cell(w * 0.5f - margin, w * 0.5f, split, top, false);
        constexpr int widths[] = {2, 1, 1, 2, 3, 1, 1, 1, 2, 2, 1, 3, 1, 1, 2, 1, 3, 2, 1, 1, 2, 1, 1, 2, 3, 1, 1, 2, 2};
        int total = 0;
        for (const int n : widths) total += n;
        const float unit = (w - 2 * margin) / static_cast<float>(total);
        float x = -w * 0.5f + margin;
        bool dark = true;
        for (const int n : widths) {
            const float next = x + unit * static_cast<float>(n);
            cell(x, next, split, top, dark);
            x = next;
            dark = !dark;
        }
        return b.build();
    }

}// namespace

int PalletRack::palletsPerBay(float bayWidth) {

    return std::max(0, static_cast<int>((bayWidth - 0.05f) / (kPalletWidth + 0.065f)));
}

float PalletRack::length() const {

    return static_cast<float>(params_.bays) * (params_.bayWidth + kUprightWidth) + kUprightWidth;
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
    for (int i = 0; i <= params_.bays; ++i) {
        const float x = frameX(i);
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
    for (int bay = 0; bay < params_.bays; ++bay) {
        for (int level = 1; level <= params_.levels; ++level) {
            const float y = static_cast<float>(level) * params_.levelHeight - kBeamHeight * 0.5f;
            const float off = params_.depth * 0.5f + kConnectorSheet - kBeamDepth * 0.5f;
            for (const float s : {-1.f, 1.f}) out.push_back({{bayX(bay), y, s * off}, {params_.bayWidth, kBeamHeight, kBeamDepth}});
        }
    }
    return out;
}

float PalletRack::frameX(int frame) const {

    return (kUprightWidth - length()) * 0.5f + static_cast<float>(frame) * (params_.bayWidth + kUprightWidth);
}

float PalletRack::bayX(int bay) const {

    return (static_cast<float>(bay) - 0.5f * static_cast<float>(params_.bays - 1)) * (params_.bayWidth + kUprightWidth);
}

PalletRack::PalletRack(const Params& params)
    : params_(params) {

    params_.bays = std::max(1, params_.bays);
    params_.levels = std::max(1, params_.levels);
    params_.bayWidth = std::max(0.5f, params_.bayWidth);
    params_.depth = std::max(0.4f, params_.depth);
    params_.levelHeight = std::max(0.4f, params_.levelHeight);
    params_.headroom = std::max(0.05f, params_.headroom);

    name = "PalletRack";
    buildFrames();
    buildBeams();
    buildPallets();
}

void PalletRack::buildFrames() {

    const float top = height(), z = (params_.depth - kUprightDepth) * 0.5f;
    std::vector<Matrix4> uprights, feet, frames, guards;
    for (int i = 0; i <= params_.bays; ++i) {
        const float x = frameX(i);
        uprights.push_back(at(x, kFootPlate, z));
        uprights.push_back(at(x, kFootPlate, -z, math::PI));
        feet.push_back(at(x, 0, z));
        feet.push_back(at(x, 0, -z, math::PI));
        frames.push_back(at(x, 0, 0));
        guards.push_back(at(x, 0, z));
    }
    // Zinc spangle is matte, and a full metal is black in a scene without an environment.
    const auto galvanised = steel("galvanised steel", Color(0xb4b9bd), 0.5f, 0.35f);
    addInstanced(*this, "uprights", uprightGeometry(top - kFootPlate), steel("upright paint", params_.uprightColor, 0.45f, 0.f), uprights);
    addInstanced(*this, "feet", footGeometry(), galvanised, feet);
    addInstanced(*this, "bracing", bracingGeometry(params_.depth, top), galvanised, frames);
    if (params_.guards) addInstanced(*this, "guards", guardGeometry(), steel("guard paint", params_.guardColor, 0.5f, 0.f), guards);
}

void PalletRack::buildBeams() {

    const int columns = palletsPerBay(params_.bayWidth);
    const float gap = (params_.bayWidth - kPalletWidth * static_cast<float>(columns)) / static_cast<float>(columns + 1);
    const float z = params_.depth * 0.5f;
    std::vector<Matrix4> beams, labels;
    for (int bay = 0; bay < params_.bays; ++bay) {
        const float x = bayX(bay);
        for (int level = 1; level <= params_.levels; ++level) {
            const float y = static_cast<float>(level) * params_.levelHeight;
            beams.push_back(at(x, y, z));
            beams.push_back(at(x, y, -z, math::PI));
            for (int c = 0; c < columns; ++c) {
                const float px = x - params_.bayWidth * 0.5f + gap + kPalletWidth * 0.5f + static_cast<float>(c) * (kPalletWidth + gap);
                labels.push_back(at(px, y - kBeamHeight * 0.5f, z + kConnectorSheet + 0.001f));
            }
        }
    }
    addInstanced(*this, "beams", beamGeometry(params_.bayWidth), steel("beam paint", params_.beamColor, 0.42f, 0.f), beams);
    auto paper = steel("label", Color(1.f, 1.f, 1.f), 0.6f, 0.f);
    paper->vertexColors = true;
    addInstanced(*this, "labels", labelGeometry(), paper, labels);
}

void PalletRack::buildPallets() {

    const int columns = palletsPerBay(params_.bayWidth);
    const float gap = (params_.bayWidth - kPalletWidth * static_cast<float>(columns)) / static_cast<float>(columns + 1);
    // Under the next beam, 80 mm to spare.
    const float room = std::min(params_.levelHeight - kBeamHeight - kPalletHeight - 0.08f, 1.6f);

    constexpr int palletKinds = 3;
    struct Goods {
        LoadKind kind;
        float share;
        int variants;
    };
    constexpr Goods goods[] = {
            {LoadKind::Cartons, 0.58f, 6},
            {LoadKind::Crates, 0.2f, 3},
            {LoadKind::Sacks, 0.14f, 2},
            {LoadKind::EmptyPallets, 0.08f, 2}};

    struct Batch {
        std::shared_ptr<BufferGeometry> geometry;
        std::vector<ColliderBox> colliders;
        std::vector<Matrix4> where;
        std::vector<float> tones;
        std::vector<std::size_t> places;
    };
    std::array<Batch, palletKinds> pallets;
    std::map<std::pair<int, int>, Batch> loads;// by index into goods and variant
    const auto wooden = palletColliders();

    const math::Rng seeds(params_.seed);
    std::optional<std::pair<int, int>> before;// what the last place held: neighbours often hold the same
    std::uint64_t index = 0;
    for (int level = params_.floorPallets ? 0 : 1; level <= params_.levels; ++level) {
        for (int bay = 0; bay < params_.bays; ++bay) {
            const float x = bayX(bay);
            for (int c = 0; c < columns; ++c) {
                math::Rng rng = seeds.fork(1000 + index++);
                Place place;
                place.bay = bay;
                place.level = level;
                place.column = c;
                place.position.set(x - params_.bayWidth * 0.5f + gap + kPalletWidth * 0.5f + static_cast<float>(c) * (kPalletWidth + gap) +
                                           rng.nextFloatSpread(0.03f),
                                   static_cast<float>(level) * params_.levelHeight, rng.nextFloatSpread(0.04f));
                place.yaw = math::PI * (rng.nextFloat() < 0.5f ? 0.5f : -0.5f) + rng.nextFloatSpread(0.02f);
                place.occupied = rng.nextFloat() < params_.fill;
                if (!place.occupied) {
                    places_.push_back(place);
                    continue;
                }

                auto& pallet = pallets[static_cast<std::size_t>(rng.nextInt(0, palletKinds - 1))];
                pallet.where.push_back(at(place.position.x, place.position.y, place.position.z, place.yaw));
                pallet.tones.push_back(rng.nextFloat(0.86f, 1.06f));
                pallet.places.push_back(places_.size());
                place.colliders = wooden;

                std::pair<int, int> pick;
                if (before && rng.nextFloat() < 0.4f) {
                    pick = *before;
                } else {
                    float u = rng.nextFloat();
                    int k = 0;
                    while (k < 3 && u >= goods[k].share) u -= goods[k++].share;
                    pick = {k, rng.nextInt(0, goods[k].variants - 1)};
                }
                before = pick;

                auto& load = loads[pick];
                const auto kind = goods[pick.first].kind;
                if (!load.geometry) {
                    load.geometry = makeLoadGeometry(kind, room, params_.seed * 64 + static_cast<std::uint64_t>(pick.second), &load.colliders);
                    if (load.geometry) load.geometry->translate(0, kPalletHeight, 0);
                    for (auto& box : load.colliders) box.center.y += kPalletHeight;
                }
                if (load.geometry) {
                    place.load = kind;
                    place.loadHeight = load.geometry->boundingBox->max().y - kPalletHeight;
                    load.where.push_back(pallet.where.back());
                    load.tones.push_back(rng.nextFloat(0.92f, 1.05f));
                    load.places.push_back(places_.size());
                    place.colliders.insert(place.colliders.end(), load.colliders.begin(), load.colliders.end());
                }
                places_.push_back(place);
            }
        }
    }

    const auto put = [this](const char* what, const std::shared_ptr<BufferGeometry>& geometry,
                            const std::shared_ptr<Material>& material, Batch& batch) {
        if (batch.where.empty()) return;
        stock_.push_back({children.size(), std::move(batch.places)});
        addInstanced(*this, what, geometry, material, batch.where, batch.tones);
    };
    const auto wood = makePalletMaterial();
    for (int i = 0; i < palletKinds; ++i) {
        put("pallets", makePalletGeometry(params_.seed * 64 + static_cast<std::uint64_t>(i)), wood, pallets[static_cast<std::size_t>(i)]);
    }
    std::map<int, std::shared_ptr<Material>> materials{{3, wood}};
    for (auto& [what, load] : loads) {
        if (!load.geometry) continue;
        auto& material = materials[what.first];
        if (!material) material = makeLoadMaterial(goods[what.first].kind);
        put("loads", load.geometry, material, load);
    }
}
