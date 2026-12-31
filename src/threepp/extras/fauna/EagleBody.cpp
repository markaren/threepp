#include "threepp/extras/fauna/Eagle.hpp"

#include "eagle/Feathers.hpp"
#include "eagle/Loft.hpp"
#include "eagle/Shape.hpp"
#include "eagle/Skins.hpp"
#include "eagle/Turn.hpp"
#include "eagle/Wings.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/SkinWeights.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <map>
#include <optional>
#include <span>

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::eagle;

// The bones rest in the flying bird. Every vertex has a place in the perched one as well, paired feather by feather, and the skins
// are bent into both. It is kept as a morph target in the frame of the resting bones, such that with the bones folded it is exactly
// the perched bird; it opens out as the wings do.

namespace {

    using Rig = EagleRig;
    using Region = EagleBody::Region;
    constexpr auto kBones = static_cast<std::size_t>(Rig::count);

    constexpr float kElbow = 0.290f, kWrist = 0.505f;
    std::array<Vector3, kBones> restOf() {
        std::array<Vector3, kBones> rest;
        rest[Rig::Root] = {0.f, 0.f, 0.02f}, rest[Rig::Head] = {0.f, 0.008f, 0.240f}, rest[Rig::Tail] = {0.f, 0.015f, -0.215f};
        for (const float side : {1.f, -1.f}) {
            const auto wing = static_cast<std::size_t>(side > 0.f ? Rig::ShoulderLeft : Rig::ShoulderRight), leg = static_cast<std::size_t>(side > 0.f ? Rig::ThighLeft : Rig::ThighRight);
            rest[wing] = {0.075f * side, 0.035f, 0.095f}, rest[wing + 1] = {kElbow * side, 0.035f, 0.045f};
            rest[wing + 2] = {kWrist * side, 0.030f, 0.120f}, rest[wing + 3] = {0.665f * side, 0.026f, 0.080f};
            rest[leg] = {0.037f * side, -0.030f, -0.070f}, rest[leg + 1] = {0.036f * side, -0.044f, -0.112f};
        }
        return rest;
    }

    // A piece in both shapes: how it is painted follows the perched one.
    struct Pair {
        std::vector<Vector3> flying, flyingFacing, perched, perchedFacing, colour;
        std::vector<Vector2> uv;
        std::vector<unsigned int> index;
    };
    // The bones that hold a vertex.
    struct Hold {
        int one = 0, other = 0;
        float share = 0.f;// of the other
    };

    // With so many rows along it.
    Sheet regrown(const Sheet& s, int rows) {
        if (rows == s.rows) return s;
        Sheet out;
        out.rows = rows, out.columns = s.columns, out.turned = s.turned, out.tract = s.tract, out.number = s.number;
        for (int i = 0; i < rows; ++i) {
            const float a = static_cast<float>(i) * static_cast<float>(s.rows - 1) / static_cast<float>(rows - 1);
            const int k = std::min(static_cast<int>(a), s.rows - 2);
            const float t = a - static_cast<float>(k);
            for (int j = 0; j < s.columns; ++j) {
                const auto p = static_cast<std::size_t>(k * s.columns + j), q = p + static_cast<std::size_t>(s.columns);
                out.at.push_back(mix(s.at[p], s.at[q], t)), out.facing.push_back(unit(mix(s.facing[p], s.facing[q], t))), out.colour.push_back(mix(s.colour[p], s.colour[q], t));
                out.uv.push_back(s.uv[p] + (s.uv[q] - s.uv[p]) * t);
            }
        }
        return out;
    }
    // The same one on a coarser grid.
    Sheet lighter(const Sheet& s, int rows, int columns) {
        if (rows >= s.rows) return s;
        Sheet out;
        out.rows = rows, out.columns = columns, out.turned = s.turned, out.tract = s.tract, out.number = s.number;
        for (int i = 0; i < rows; ++i) {
            const int r = static_cast<int>(std::lround(static_cast<float>(i * (s.rows - 1)) / static_cast<float>(rows - 1)));
            for (int j = 0; j < columns; ++j) {
                const auto k = static_cast<std::size_t>(r * s.columns + static_cast<int>(std::lround(static_cast<float>(j * (s.columns - 1)) / static_cast<float>(columns - 1))));
                out.at.push_back(s.at[k]), out.facing.push_back(s.facing[k]), out.colour.push_back(s.colour[k]), out.uv.push_back(s.uv[k]);
            }
        }
        return out;
    }

    struct Grid {
        int rows, columns;
    };
    // What bends, or shows its outline, gets more.
    Grid gridOf(Tract tract) {
        switch (tract) {
            case Tract::Primaries: return {13, 5};
            case Tract::Secondaries: return {8, 5};
            case Tract::Tertials: return {7, 5};
            case Tract::Greater: return {6, 3};
            case Tract::Lesser:
            case Tract::Leading:
            case Tract::Flank: return {4, 3};
            default: return {5, 3};
        }
    }

    // `copies`: of the one and the other that are there already, which lie on top of each other.
    Pair paired(const Sheet& flying, const Sheet& perched, const Grid& grid, int flyingCopies = 0, int perchedCopies = 0) {
        const Sheet f = lighter(flying, grid.rows, grid.columns), p = lighter(regrown(perched, flying.rows), grid.rows, grid.columns);
        Pair out{f.at, f.facing, p.at, p.facing, p.colour, p.uv, f.triangles()};
        for (std::size_t i = 0; i < out.flying.size(); ++i) {
            out.flying[i] += f.facing[i] * (0.0007f * static_cast<float>(flyingCopies));
            out.perched[i] += p.facing[i] * (0.0007f * static_cast<float>(perchedCopies));
        }
        return out;
    }

    // Two rows of feathers, each used at least once.
    void match(std::vector<const Sheet*> flying, std::vector<const Sheet*> perched, const std::function<void(Pair)>& add, const std::optional<Grid>& grid = {}) {
        const std::size_t n = std::max(flying.size(), perched.size());
        std::vector<int> f(flying.size(), -1), p(perched.size(), -1);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t a = i * flying.size() / n, b = i * perched.size() / n;
            ++f[a], ++p[b];
            add(paired(*flying[a], *perched[b], grid ? *grid : gridOf(flying[a]->tract), f[a], p[b]));
        }
    }

    // A baked skin in both shapes. On the right side it is the mirror image of the left one.
    Pair pairOf(const Skin& skin, std::vector<Vector3> flying, std::vector<Vector3> perched, float side = 1.f) {
        Pair out;
        out.flyingFacing = skin.facing(flying), out.perchedFacing = skin.facing(perched);
        if (side < 0.f) {
            for (auto* f : {&out.flyingFacing, &out.perchedFacing})
                for (auto& n : *f) n = n * -1.f;
        }
        out.flying = std::move(flying), out.perched = std::move(perched);
        out.uv = skin.uv, out.index = skin.index;
        if (side < 0.f)
            for (std::size_t i = 0; i + 2 < out.index.size(); i += 3) std::swap(out.index[i], out.index[i + 2]);
        return out;
    }

    template<class F>
    std::vector<Vector3> each(const std::vector<Vector3>& places, const F& f) {
        std::vector<Vector3> out(places.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(places.size()), [&](int i) { out[static_cast<std::size_t>(i)] = f(places[static_cast<std::size_t>(i)]); }, 256);
        return out;
    }

    Vector3 middleOf(const std::vector<Vector3>& places) {
        Vector3 sum;
        for (const auto& p : places) sum += p;
        return sum * (1.f / static_cast<float>(places.size()));
    }

    // ---------------------------------------------------------------- eyes

    std::vector<Sheet> eyes(const Loft& loft) {
        std::vector<Sheet> out;
        constexpr int rows = 16, around = 36;
        for (const float side : {1.f, -1.f}) {
            const Vector3 gaze = onSide(kGaze, side), e1 = unit(cross({0.f, 1.f, 0.f}, gaze)), e2 = cross(gaze, e1);
            std::vector<Vector3> at, outward;
            std::vector<Vector2> uv;
            for (int i = 0; i < rows; ++i) {
                const float b = mix(1e-3f, radians(80.f), static_cast<float>(i) / (rows - 1)), s = std::sin(b) / std::sin(radians(55.f));
                const float bulge = 1.f + 0.045f * ramp(radians(48.f), radians(20.f), b);
                for (int j = 0; j <= around; ++j) {
                    const float f = 2.f * PI * static_cast<float>(j) / around;
                    const Vector3 d = gaze * std::cos(b) + (e1 * std::cos(f) + e2 * std::sin(f)) * std::sin(b);
                    const auto& head = loft.headFrame();
                    at.push_back(loft.fromHead((onSide(kEye, side) + d * (kEyeRadius * bulge)) * (1.f / kMetre)));
                    outward.push_back(head.side * d.x + head.up * d.y + head.ahead * d.z);
                    uv.emplace_back(0.5f + 0.5f * s * std::cos(f), 0.5f + 0.5f * s * std::sin(f));
                }
            }
            out.push_back(sheetOf(rows, around + 1, std::move(at), std::move(uv), outward, {1.f, 1.f, 1.f}));
            for (int i = 0; i < rows; ++i) {// closed all round
                auto &a = out.back().facing[static_cast<std::size_t>(i * (around + 1))], &b = out.back().facing[static_cast<std::size_t>(i * (around + 1) + around)];
                a = b = unit(a + b);
            }
        }
        return out;
    }

    std::shared_ptr<DataTexture> irisPicture() {
        constexpr int size = 512;
        constexpr float iris = 0.86f, pupil = 0.39f;
        std::vector<unsigned char> pixels(static_cast<std::size_t>(size) * size * 4, 255);
        ThreadPool::shared().parallelFor(0, size, [&](int row) {
            const auto over = [](Vector3& c, const Vector3& what, float share) { c = mix(c, what, share); };
            for (int column = 0; column < size; ++column) {
                const float x = (static_cast<float>(column) + 0.5f) / size * 2.f - 1.f, y = (static_cast<float>(row) + 0.5f) / size * 2.f - 1.f, r = std::hypot(x, y);
                const Vector3 round(x / r, y / r, 0.12f * r);
                Vector3 c = rgb(208, 164, 68);
                over(c, rgb(228, 198, 112), ramp(0.66f, 0.42f, r));
                over(c, rgb(152, 108, 42), ramp(0.64f, 0.84f, r));
                c *= 1.f + 0.30f * sdf::fbm(round * (1.f / 0.09f), 3, 21) + 0.20f * sdf::fbm(Vector3(x, y, r) * (1.f / 0.05f), 3, 33);
                over(c, rgb(84, 52, 14), 0.9f * std::exp(-square((r - iris) / 0.035f)));
                over(c, rgb(120, 78, 20), 0.7f * std::exp(-square((r - pupil - 0.012f) / 0.018f)));
                c = mix(rgb(60, 42, 24), c, ramp(iris + 0.012f, iris - 0.012f, r));
                over(c, rgb(5, 4, 4), ramp(pupil + 0.012f, pupil - 0.012f, r + 0.006f * sdf::fbm(round * 5.f, 2, 5)));
                c *= 1.f - 0.42f * ramp(0.12f, 0.78f, y);// the upper lid's shade
                for (unsigned int k = 0; k < 3; ++k) {
                    const float v = saturate(c[k]), e = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
                    pixels[4 * static_cast<std::size_t>(row * size + column) + k] = static_cast<unsigned char>(e * 255.f + 0.5f);
                }
            }
        });
        auto t = DataTexture::create(ImageData(std::move(pixels)), size, size);
        t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear, t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->needsUpdate();
        return t;
    }

    // ---------------------------------------------------------------- legs

    // The straight thigh laid along a line of places, the left leg's, from the hip down.
    class Bent {
    public:
        Bent(const std::vector<Vector3>& line, float slim): line_(line), slim_(slim / kMetre) {
            for (int i = 0; i + 1 < 40; ++i) length_ += (line_.at(static_cast<float>(i + 1) / 39.f) - line_.at(static_cast<float>(i) / 39.f)).length();
        }
        [[nodiscard]] Vector3 operator()(const Vector3& p) const {
            const float a = -p.y / kThigh, in = saturate(a);
            const Vector3 t = unit(line_.at(in + 0.02f) - line_.at(in - 0.02f)), out = unit(Vector3(1.f, 0.f, 0.f) - t * t.x);
            return line_.at(in) + t * ((a - in) * length_) + out * (p.x * slim_) + cross(t, out) * (p.z * slim_);
        }
        [[nodiscard]] Vector3 way(const Vector3& p, const Vector3& n) const { return unit((*this)(p + n * 0.5f) - (*this)(p - n * 0.5f)); }

    private:
        Way3 line_;
        float slim_, length_ = 0.f;
    };

    // The loose feathers of a thigh, where it was sculpted.
    std::vector<Sheet> thighFeathers(std::uint64_t seed) {
        Dice dice(seed);
        std::vector<Sheet> out;
        struct Ring {
            float down, length;
            int n;
        };
        for (const auto& [down, length, n] : {Ring{14.f, 58.f, 12}, Ring{34.f, 52.f, 15}, Ring{54.f, 44.f, 16}, Ring{72.f, 36.f, 15}, Ring{88.f, 28.f, 14}, Ring{99.f, 22.f, 13}}) {
            for (int i = 0; i < n; ++i) {
                const float a = 2.f * PI * (static_cast<float>(i) + dice.in(-0.35f, 0.35f)) / static_cast<float>(n), at = down + dice.in(-6.f, 6.f);
                const float r = between(at, {0.f, 22.f, 48.f, 76.f, 98.f, 114.f}, {30.f, 36.f, 32.f, 24.f, 17.5f, 13.5f}), slope = between(at, {10.f, 40.f, 90.f}, {-0.02f, -0.17f, -0.27f});
                const Vector3 radial(std::cos(a) / 1.12f, 0.f, std::sin(a)), root = radial * (r - 0.8f) + Vector3(0.f, -at, 0.f);
                const Vector3 way = unit(Vector3(dice.normal(0.06f), dice.normal(0.06f) - 1.f, dice.normal(0.06f) - 0.06f) + radial * (slope + 0.12f));
                const float l = length * dice.in(0.8f, 1.2f);
                std::vector<Vector3> spine;
                for (int k = 0; k < 5; ++k) {
                    const float u = static_cast<float>(k) / 4.f;
                    spine.push_back(root + way * (u * l) - radial * (0.10f * l * u * u));
                }
                const Feather kind = dice.chance(0.65f) ? Feather::Contour : Feather::Fluff;
                out.push_back(card(spine, std::vector<Vector3>(5, radial), std::vector<float>(5, 0.17f * l), kind, rgb(76, 56, 40) * dice.in(0.7f, 1.35f), {.camber = 0.3f, .columns = 3, .roll = dice.normal(0.12f)}));
            }
        }
        return out;
    }

    // The foot with its toes drawn together, as it is carried in flight (mm).
    std::vector<Vector3> curled(const Skin& foot, const Shape& shape) {
        constexpr float kBend[4][3]{{34.f, 30.f, 26.f}, {34.f, 30.f, 26.f}, {34.f, 30.f, 26.f}, {30.f, 34.f, 0.f}};// at each joint, in degrees
        constexpr std::array<float, 4> kClose{0.f, 24.f, -24.f, 0.f};// how far the outer toes swing in to the middle one
        struct Joint {
            Vector3 at;
            int parent;
            Turn turn;
            Vector3 now;
        };
        std::vector<Joint> joints{{shape.shank().back(), -1, {}, shape.shank().back()}, {{0.f, 6.f, 0.f}, 0, {}, {0.f, 6.f, 0.f}}};
        SkinOptions options;
        for (int i = 0; i < 4; ++i) {
            const auto& toe = shape.toes()[static_cast<std::size_t>(i)];
            const Vector3 across = cross({0.f, 1.f, 0.f}, toe.ahead);
            int parent = 1;
            for (std::size_t k = 0; k + 1 < toe.joints.size(); ++k) {
                const Vector3 at = k == 0 ? toe.joints[0] + toe.ahead * 7.f + Vector3(0.f, -2.5f, 0.f) : toe.joints[k];
                const auto& up = joints[static_cast<std::size_t>(parent)];
                Turn bend = about(across, kBend[i][k]);
                if (k == 0) bend = aboutY(kClose[static_cast<std::size_t>(i)]) * bend;
                const Joint next{at, parent, up.turn * bend, up.now + up.turn * (at - up.at)};
                parent = static_cast<int>(joints.size());
                joints.push_back(next);
            }
            options.ends[parent] = shape.talonLine(i).back();
        }
        std::vector<std::shared_ptr<Bone>> bones;
        std::vector<Matrix4> inverses;
        for (const auto& j : joints) {
            auto bone = Bone::create();
            const Vector3 at = j.parent < 0 ? j.at : j.at - joints[static_cast<std::size_t>(j.parent)].at;
            bone->position.copy(at);
            if (j.parent >= 0) bones[static_cast<std::size_t>(j.parent)]->add(bone);
            bones.push_back(bone);
            inverses.push_back(Matrix4().makeTranslation(-j.at.x, -j.at.y, -j.at.z));
        }
        bones.front()->updateMatrixWorld(true);
        auto g = BufferGeometry::create();
        std::vector<float> places, uv;
        for (const auto& p : foot.at) places.insert(places.end(), {p.x, p.y, p.z});
        for (const auto& t : foot.uv) uv.insert(uv.end(), {t.x, t.y});
        g->setAttribute("position", FloatBufferAttribute::create(places, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setIndex(foot.index);
        g->computeVertexNormals();
        const auto weights = skinWeights(*g, *Skeleton::create(bones, inverses), options);
        std::vector<Vector3> out;
        for (std::size_t v = 0; v < foot.at.size(); ++v) {
            Vector3 p;
            const auto w = weights.of(v);
            for (std::size_t j = 0; j < joints.size(); ++j)
                if (w[j] > 1e-5f) p += (joints[j].turn * (foot.at[v] - joints[j].at) + joints[j].now) * w[j];
            out.push_back(p);
        }
        return out;
    }

    // ---------------------------------------------------------------- one mesh

    struct Piece {
        Pair pair;
        std::vector<Hold> holds;
    };

    std::shared_ptr<BufferGeometry> joined(const std::vector<Piece>& pieces, const Rig& rig, bool coloured) {
        std::size_t count = 0;
        for (const auto& p : pieces) count += p.pair.flying.size();
        std::vector<float> at, facing, colour, uv, move, turn;
        for (auto* v : {&at, &facing, &move, &turn}) v->reserve(3 * count);
        std::vector<unsigned int> index;
        SkinWeights weights{static_cast<int>(kBones), std::vector<float>(count * kBones, 0.f)};

        // What the folded bones do to a place, as a matrix and a shift.
        std::array<std::array<Vector3, 3>, kBones> axes;
        std::array<Vector3, kBones> shift;
        for (std::size_t j = 0; j < kBones; ++j) {
            const Turn t(rig.perchedTurn[j]);
            axes[j] = {t * Vector3(1.f, 0.f, 0.f), t * Vector3(0.f, 1.f, 0.f), t * Vector3(0.f, 0.f, 1.f)};
            shift[j] = rig.perchedAt[j] - t * rig.rest[j];
        }
        const auto put = [](std::vector<float>& to, const Vector3& v) { to.insert(to.end(), {v.x, v.y, v.z}); };
        std::size_t v = 0;
        for (const auto& [pair, holds] : pieces) {
            for (const unsigned int i : pair.index) index.push_back(static_cast<unsigned int>(v) + i);
            for (std::size_t i = 0; i < pair.flying.size(); ++i, ++v) {
                const Hold& h = holds.size() == 1 ? holds[0] : holds[i];
                const auto a = static_cast<std::size_t>(h.one), b = static_cast<std::size_t>(h.other);
                weights.of(v)[a] += 1.f - h.share, weights.of(v)[b] += h.share;
                // Undone, so that they do it again.
                const Vector3 x = mix(axes[a][0], axes[b][0], h.share), y = mix(axes[a][1], axes[b][1], h.share), z = mix(axes[a][2], axes[b][2], h.share), s = mix(shift[a], shift[b], h.share);
                const float volume = 1.f / x.dot(cross(y, z));
                const auto undone = [&](const Vector3& p) { return Vector3(p.dot(cross(y, z)), p.dot(cross(z, x)), p.dot(cross(x, y))) * volume; };
                put(at, pair.flying[i]), put(facing, pair.flyingFacing[i]);
                put(move, undone(pair.perched[i] - s) - pair.flying[i]), put(turn, unit(undone(pair.perchedFacing[i])) - pair.flyingFacing[i]);
                uv.insert(uv.end(), {pair.uv[i].x, pair.uv[i].y});
                if (coloured) put(colour, pair.colour[i]);
            }
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(at, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(facing, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        if (coloured) g->setAttribute("color", FloatBufferAttribute::create(colour, 3));
        g->setIndex(index);
        setSkinWeights(*g, weights);
        g->morphTargetsRelative = true;
        g->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(move, 3));
        g->getOrCreateMorphAttribute("normal")->push_back(FloatBufferAttribute::create(turn, 3));
        return g;
    }

}// namespace

EagleBody threepp::fauna::makeEagle(const EagleParams& params) {

    enum Kind {
        Plumage,
        Eyes,
        HeadSkin,
        TrunkSkin,
        ThighSkin,
        ArmSkin,
        FootSkin
    };
    const std::uint64_t seed = params.seed * 1000u;
    const auto shape = std::make_shared<const Shape>();
    const Pictures pictures(seed + 1);
    const Loft perched(shape, Loft::Pose::Perched), flying(shape, Loft::Pose::Flying);
    const Tint tint(perched);
    const CoatPlan plan(perched);
    const Bare bare;
    const Skins skins = makeSkins(*shape, pictures, perched, tint, plan, bare, params.texture, seed + 20);

    EagleBody body;
    body.params = params;
    Rig& rig = body.rig;
    rig.rest = restOf();
    std::array<Turn, kBones> turns;
    const auto fold = [&](std::size_t joint, const Turn& turn, const Vector3& at) {
        turns[joint] = turn, rig.perchedTurn[joint].copy(turn.quaternion()), rig.perchedAt[joint] = at;
    };
    std::map<std::pair<Kind, Region>, std::vector<Piece>> pieces;
    const auto add = [&](Kind kind, Region region, Pair pair, std::vector<Hold> holds) { pieces[{kind, region}].push_back({std::move(pair), std::move(holds)}); };
    const auto by = [](int joint) { return std::vector<Hold>{{joint, joint, 0.f}}; };

    // The head goes from the one to the other as one piece, and the trunk as near to that as it can.
    const auto axesOf = [](const Loft& loft) { return toAxes(loft.headFrame().side, loft.headFrame().up, loft.headFrame().ahead); };
    const Turn headTurn = axesOf(perched) * back(axesOf(flying));
    const Vector3 headShift = perched.headAt() - headTurn * flying.headAt();
    std::array<std::vector<Vector3>, 2> spines;
    for (std::size_t w = 0; w < 2; ++w) {
        const Loft& loft = w == 0 ? flying : perched;
        for (std::size_t k = 5; k < 10; ++k) {
            for (int i = 0; i < 6; ++i) {
                const float s = mix(loft.keys()[k], loft.keys()[k + 1], static_cast<float>(i) / 5.f);
                spines[w].push_back(loft.centre(s));
                spines[w].push_back(loft.centre(s) + loft.frame(s).up * 0.06f);
            }
        }
    }
    const Vector3 middleFlying = middleOf(spines[0]), middlePerched = middleOf(spines[1]);
    const Turn trunkTurn = bestTurn(spines[0], middleFlying, spines[1], middlePerched);
    const Vector3 trunkShift = middlePerched - trunkTurn * middleFlying;
    for (std::size_t j = 0; j < kBones; ++j) fold(j, trunkTurn, trunkTurn * rig.rest[j] + trunkShift);
    fold(Rig::Head, headTurn, headTurn * rig.rest[Rig::Head] + headShift);

    // ---- trunk, head and the feathers that stand off them
    const auto neck = [](float z) { return Hold{Rig::Root, Rig::Head, ramp(0.205f, 0.305f, z)}; };
    for (const auto& [skin, kind] : {std::pair{&skins.trunk, TrunkSkin}, std::pair{&skins.head, HeadSkin}}) {
        Pair pair = pairOf(*skin, each(skin->at, [&](const Vector3& p) { return flying.place(p); }), each(skin->at, [&](const Vector3& p) { return perched.place(p); }));
        std::vector<Hold> holds;
        for (const auto& p : pair.flying) holds.push_back(neck(p.z));
        add(kind, Region::Body, std::move(pair), std::move(holds));
    }
    for (const auto& f : standing(perched, flying, tint, plan, bare, seed + 11)) {
        const Hold hold = neck(f.flying.root().z);
        add(Plumage, Region::Body, paired(f.flying, f.perched, {f.flying.rows, f.flying.columns}), {hold});
    }
    for (const auto& [kind, sheets] : {std::pair{Eyes, eyes(perched)}, std::pair{Plumage, bristles(perched, bare, seed + 3)}}) {
        for (const auto& s : sheets) {
            Sheet f = s;
            for (auto& p : f.at) p = back(headTurn) * (p - headShift);
            for (auto& n : f.facing) n = back(headTurn) * n;
            add(kind, Region::Body, paired(f, s, {s.rows, s.columns}), by(Rig::Head));
        }
    }

    // ---- wings
    // The folded bones: a Z lying flat against the flank.
    const std::array<Vector3, 3> ways{{{0.12f, -0.55f, -0.83f}, {0.f, 0.42f, 0.91f}, {-0.18f, -0.72f, -0.67f}}};
    const auto basis = [](const Vector3& along, const Vector3& normal) {
        const Vector3 a = unit(along), n = unit(normal - a * a.dot(normal));
        return toAxes(a, n, cross(a, n));
    };
    const auto boneAt = [](float x, float side) {
        const float ax = std::abs(x);
        return ax < 0.085f ? static_cast<int>(Rig::Root) : (side > 0.f ? Rig::ShoulderLeft : Rig::ShoulderRight) + (ax < 0.29f ? 0 : ax < kWrist ? 1 : 2);
    };
    const Flank flank(perched);
    for (const float side : {1.f, -1.f}) {
        const auto first = static_cast<std::size_t>(side > 0.f ? Rig::ShoulderLeft : Rig::ShoulderRight);
        Vector3 joint = rig.perchedAt[first];
        for (std::size_t k = 0; k < 3; ++k) {
            const Vector3 bone = rig.rest[first + k + 1] - rig.rest[first + k];
            fold(first + k, basis(onSide(ways[k], side), {side, 0.15f, 0.f}) * back(basis(bone, {0.f, 1.f, 0.f})), joint);
            joint += turns[first + k] * bone;
        }
        fold(first + 3, turns[first + 2], joint);

        const std::uint64_t its = seed + (side > 0.f ? 5 : 6);
        const SpreadWing spread = spreadWing(side, its);
        const std::vector<Sheet> folded = foldedWing(flank, side, its);
        const auto tractOf = [](const std::vector<Sheet>& sheets, Tract tract) {
            std::vector<const Sheet*> out;
            for (const auto& s : sheets)
                if (s.tract == tract) out.push_back(&s);
            return out;
        };
        for (const Tract tract : {Tract::Secondaries, Tract::Tertials, Tract::Greater, Tract::Median, Tract::Lesser, Tract::Leading, Tract::Scapulars}) {
            auto open = tractOf(spread.feathers, tract), shut = tractOf(folded, tract);
            // The wrist's, or the foremost, first on both.
            std::stable_sort(open.begin(), open.end(), [&](const Sheet* a, const Sheet* b) { return tract == Tract::Scapulars ? a->root().z > b->root().z : std::abs(a->root().x) > std::abs(b->root().x); });
            std::stable_sort(shut.begin(), shut.end(), [](const Sheet* a, const Sheet* b) { return a->root().z > b->root().z; });
            match(open, shut, [&](Pair pair) {
                Vector3 root;
                const auto columns = static_cast<std::size_t>(gridOf(tract).columns);
                for (std::size_t i = 0; i < columns; ++i) root += pair.flying[i];
                const int bone = boneAt(root.x / static_cast<float>(columns), side);
                add(Plumage, Region::Wing, std::move(pair), by(bone));
            });
        }
        constexpr std::array<int, 10> kPartner{0, 1, 2, 8, 3, 9, 6, 7, 5, 4};
        for (const auto& s : spread.primaries) {
            const auto shut = tractOf(folded, Tract::Primaries);
            const auto other = std::find_if(shut.begin(), shut.end(), [&](const Sheet* p) { return p->number == kPartner[static_cast<std::size_t>(s.number)]; });
            Pair pair = paired(s, **other, gridOf(Tract::Primaries));
            std::vector<Hold> holds;
            for (const auto& uv : pair.uv) holds.push_back({static_cast<int>(first) + 2, static_cast<int>(first) + 3, ramp(0.30f, 0.85f, uv.y) * flexOf(s.number)});
            add(Plumage, Region::Hand, std::move(pair), std::move(holds));
        }
        // Those that are seen in one shape alone hide inside the body in the other.
        for (const auto& s : spread.feathers) {
            if (s.tract != Tract::Hand && s.tract != Tract::Under) continue;
            const int bone = boneAt(s.root().x, side);
            const auto b = static_cast<std::size_t>(bone);
            Sheet in = s;
            for (auto& p : in.at) p = turns[b] * (p - rig.rest[b]) + rig.perchedAt[b];
            const Vector3 middle = middleOf(in.at), to = mix(rig.perchedAt[Rig::Root], middle, 0.35f);
            for (auto& p : in.at) p = to + (p - middle) * 0.04f;
            for (auto& n : in.facing) n = turns[b] * n;
            add(Plumage, Region::Wing, paired(s, in, gridOf(s.tract)), by(bone));
        }
        for (const Sheet* s : tractOf(folded, Tract::Flank)) {
            Sheet in = *s;
            for (auto& p : in.at) p = back(trunkTurn) * (p - trunkShift), p.x *= 0.55f, p.y *= 0.55f;
            for (auto& n : in.facing) n = back(trunkTurn) * n;
            add(Plumage, Region::Wing, paired(in, *s, gridOf(Tract::Flank)), by(Rig::Root));
        }

        // The arm under the feathers lies against the dark sheet of the folded wing.
        const Sheet& sheet = *tractOf(folded, Tract::Sheet).front();
        std::vector<Vector3> open, shut, out;
        std::vector<Hold> holds;
        for (const auto& mm : skins.arm.at) {
            const Vector3 p = mm * (1.f / kMetre);
            const float ax = std::clamp(p.x, 0.02f, 0.735f), across = 17.f * saturate((wing::lead(ax) - p.z) / wing::chord(ax));
            const float along = 39.f * between(p.x, {0.025f, 0.29f, 0.505f, 0.725f}, {0.2f, 0.6f, 0.02f, 0.7f});
            const int i = std::clamp(static_cast<int>(along), 0, 38), j = std::clamp(static_cast<int>(across), 0, 16);
            const auto sample = [&](const std::vector<Vector3>& of) {
                const auto k = static_cast<std::size_t>(i * 18 + j);
                return mix(mix(of[k], of[k + 18], along - static_cast<float>(i)), mix(of[k + 1], of[k + 19], along - static_cast<float>(i)), across - static_cast<float>(j));
            };
            out.push_back(unit(sample(sheet.facing)));
            const bool upper = p.y > 0.5f * (wing::top(ax, p.z) + wing::under(ax, p.z));
            open.push_back(onSide(p, side)), shut.push_back(sample(sheet.at) + out.back() * (upper ? 0.001f : -0.001f));
            const int bone = boneAt(p.x, side);
            holds.push_back({bone, bone, 0.f});
        }
        Pair pair = pairOf(skins.arm, std::move(open), std::move(shut), side);
        pair.perchedFacing = std::move(out);
        add(ArmSkin, Region::Wing, std::move(pair), std::move(holds));
    }

    // ---- tail
    {
        const TailFeathers open = fannedTail(seed + 21), shut = closedTail(seed + 21);
        std::vector<Pair> fan;
        std::vector<Vector3> from, to;
        for (std::size_t i = 0; i < open.fan.size(); ++i) {
            fan.push_back(paired(open.fan[i], shut.fan[i], {9, 5}));
            from.insert(from.end(), fan.back().flying.begin(), fan.back().flying.end()), to.insert(to.end(), fan.back().perched.begin(), fan.back().perched.end());
        }
        const Vector3 at = rig.perchedAt[Rig::Tail];
        fold(Rig::Tail, bestTurn(from, rig.rest[Rig::Tail], to, at), at);
        for (auto& p : fan) add(Plumage, Region::Tail, std::move(p), by(Rig::Tail));
        const auto across = [](const std::vector<Sheet>& sheets) {
            std::vector<const Sheet*> out;
            for (const auto& s : sheets) out.push_back(&s);
            std::stable_sort(out.begin(), out.end(), [](const Sheet* a, const Sheet* b) { return a->root().x < b->root().x; });
            return out;
        };
        const auto cover = [&](Pair p) { add(Plumage, Region::Tail, std::move(p), by(Rig::Root)); };
        match(across(open.over), across(shut.over), cover, Grid{5, 3});
        match(across(open.under), across(shut.under), cover, Grid{5, 3});
    }

    // ---- legs
    {
        const Bent standing({{0.0440f, 0.165f, -0.014f}, {0.0440f, 0.130f, -0.020f}, {0.0440f, 0.094f, -0.021f}, {0.0445f, 0.049f, -0.009f}}, 1.f);
        const Bent tucked({{0.0370f, -0.034f, -0.066f}, {0.0365f, -0.046f, -0.108f}, {0.0370f, -0.066f, -0.148f}, {0.0385f, -0.089f, -0.186f}}, 0.84f);
        const auto loose = thighFeathers(seed + 31);
        const auto drawn = curled(skins.foot, *shape);
        const Vector3 ankle = shape->shank().back();
        // How the one shape of a piece is turned and moved into the other, as nearly as a bone can.
        const auto follow = [&](std::size_t joint, const std::vector<Vector3>& from, const std::vector<Vector3>& to) {
            const Vector3 a = middleOf(from), b = middleOf(to);
            const Turn turn = bestTurn(from, a, to, b);
            fold(joint, turn, turn * (rig.rest[joint] - a) + b);
        };
        for (const float side : {1.f, -1.f}) {
            const int thigh = side > 0.f ? Rig::ThighLeft : Rig::ThighRight, foot = thigh + 1;
            // In flight it is swung back about the ankle, under the tail.
            Pair pair = pairOf(skins.foot, each(drawn, [&](const Vector3& p) { return onSide(aboutX(76.f) * ((p - ankle) * (1.f / kMetre)) + Vector3(0.036f, -0.044f, -0.112f), side); }),
                               each(skins.foot.at, [&](const Vector3& p) { return onSide(p * (1.f / kMetre) + Vector3(0.0470f, 0.0268f, 0.0020f), side); }), side);
            std::vector<Vector3> from, to;
            for (std::size_t i = 0; i < pair.flying.size(); ++i)
                if (skins.foot.at[i].y > 30.f) from.push_back(pair.flying[i]), to.push_back(pair.perched[i]);
            follow(static_cast<std::size_t>(foot), from, to);
            add(FootSkin, Region::Legs, std::move(pair), by(foot));

            pair = pairOf(skins.thigh, each(skins.thigh.at, [&](const Vector3& p) { return onSide(tucked(p), side); }), each(skins.thigh.at, [&](const Vector3& p) { return onSide(standing(p), side); }), side);
            follow(static_cast<std::size_t>(thigh), pair.flying, pair.perched);
            add(ThighSkin, Region::Legs, std::move(pair), by(thigh));
            for (const auto& s : loose) {
                Sheet a = s, b = s;
                a.turned = side > 0.f ? s.turned : !s.turned;
                for (std::size_t i = 0; i < s.at.size(); ++i) {
                    a.at[i] = onSide(tucked(s.at[i]), side), a.facing[i] = onSide(tucked.way(s.at[i], s.facing[i]), side);
                    b.at[i] = onSide(standing(s.at[i]), side), b.facing[i] = onSide(standing.way(s.at[i], s.facing[i]), side);
                }
                add(Plumage, Region::Legs, paired(a, b, {s.rows, s.columns}), by(thigh));
            }
        }
    }

    // ---- what they are made of
    std::map<Kind, std::shared_ptr<MeshPhysicalMaterial>> materials;
    const auto made = [&](Kind kind) {
        auto m = MeshPhysicalMaterial::create();
        m->metalness = 0.f;
        m->morphTargets = m->morphNormals = true;
        materials[kind] = m;
        return m;
    };
    {
        const auto plumage = made(Plumage);
        plumage->map = pictures.colour(), plumage->normalMap = pictures.normals();
        plumage->normalScale = {0.7f, 0.7f};
        plumage->roughness = 0.66f, plumage->specularIntensity = 0.26f;
        plumage->alphaTest = 0.45f;
        plumage->side = Side::Double;
        plumage->vertexColors = true;
        const auto iris = made(Eyes);
        iris->map = irisPicture();
        iris->roughness = 0.30f, iris->clearcoat = 1.f, iris->clearcoatRoughness = 0.07f;
        for (const auto& [kind, skin, shine] : {std::tuple{HeadSkin, &skins.head, 0.42f}, std::tuple{TrunkSkin, &skins.trunk, 0.26f}, std::tuple{ThighSkin, &skins.thigh, 0.26f}, std::tuple{ArmSkin, &skins.arm, 0.26f}, std::tuple{FootSkin, &skins.foot, 0.45f}}) {
            const auto m = made(kind);
            m->map = skin->colour, m->normalMap = skin->normals;
            m->aoMap = m->roughnessMap = skin->shade;
            m->roughness = 1.f, m->specularIntensity = shine;
        }
    }
    for (const auto& [which, its] : pieces) body.parts.push_back({which.second, joined(its, rig, which.first == Plumage), materials.at(which.first)});
    return body;
}
