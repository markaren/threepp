// What is seen of a stream besides its water: a bed of pebbles and sand, thinning out into the banks, and the stones that
// lie in it. Where it is steep they lie across it, and the water falls over them; and they hold the banks by a culvert's
// mouths and a bridge's abutments.

#include "CorridorSurface.hpp"
#include "CorridorsImpl.hpp"
#include "GroundPicture.hpp"
#include "RockRelief.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <map>
#include <mutex>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    using Colour = GroundPicture::Colour;

    // The bed repeats both ways; the fringe goes from 0.2 m outside the water to where nothing more lies.
    constexpr float kWide = 2.4f, kLong = 4.8f, kFringeFrom = 0.2f, kFringe = kStreamStrip - kFringeFrom;
    constexpr int kTexels = 1024, kFringeTexels = 320;

    // What water has carried there: sand, and pebbles of all sizes in each other's gaps. `isOver`: how much there is.
    struct Gravel: GroundPicture {

        Gravel(int across, float wide, bool isFringe): GroundPicture(across, 2 * kTexels, wide, kLong, !isFringe) {

            const RepeatingNoise broad(21, isFringe ? kLong : wide, kLong, 0.5f, 0.7f, 4), sand(22, kLong, kLong, 0.012f, 0.012f, 2), edge(23, kLong, kLong, 0.25f, 0.25f, 5);
            const auto thins = [&](float x, float y) { return isFringe ? x / wide - 0.13f * edge(x, y) : 0.f; };// 0 at the bed, 1 at the end
            ThreadPool::shared().parallelFor(0, along, [&](int j) {
                const float y = (static_cast<float>(j) + 0.5f) * texelY;
                for (int i = 0; i < across; ++i) {
                    const float x = (static_cast<float>(i) + 0.5f) * texelX, light = std::clamp(1.f + 0.09f * broad(x, y) + 0.09f * sand(x, y), 0.5f, 1.5f);
                    const std::size_t k = static_cast<std::size_t>(j) * across + i;
                    for (int c = 0; c < 3; ++c) colour[k][c] = light * Colour{0.375f, 0.335f, 0.270f}[c];
                    height[k] = 0.003f * broad(x, y) + 0.0008f * sand(x, y);
                    there[k] = std::clamp((0.42f - thins(x, y)) / 0.02f + 0.5f, 0.f, 1.f);
                }
            });

            math::Rng rng(isFringe ? 512 : 511);
            const auto tries = static_cast<int>(3200.f * wide * kLong);
            std::vector<float> sizes(static_cast<std::size_t>(tries));
            for (auto& s : sizes) s = std::clamp(0.0095f * std::exp(0.75f * rng.nextGaussian()), 0.004f, 0.062f);
            std::ranges::sort(sizes, std::greater<>());// the small ones where there is room between the large ones
            std::vector<char> taken(height.size(), 0);
            const auto cell = [&](float x, float y) {
                const int i = static_cast<int>(std::floor(x / texelX)), j = static_cast<int>(std::floor(y / texelY));
                if (!isRepeated && (i < 0 || i >= across)) return -1;
                return ((j % along + along) % along) * across + (i % across + across) % across;
            };
            for (const float size : sizes) {
                const float x = rng.nextFloat() * wide, y = rng.nextFloat() * kLong, way = rng.nextFloat(0.f, math::PI), flat = rng.nextFloat(0.55f, 0.95f);
                const float a1 = rng.nextFloat(0.f, math::TWO_PI), a2 = rng.nextFloat(0.f, math::TWO_PI), tone = rng.nextFloat(), light = rng.nextFloat(0.82f, 1.14f), lone = rng.nextFloat();
                const float far = thins(x, y);
                if (far > 0.3f && lone < smooth(0.3f, 0.95f, far)) continue;
                bool isFree = true;
                for (const float r : {0.f, 0.75f}) {
                    for (int k = 0; k < (r > 0.f ? 6 : 1); ++k) {
                        const int at = cell(x + r * size * std::cos(1.047f * static_cast<float>(k)), y + r * size * std::sin(1.047f * static_cast<float>(k)));
                        isFree &= at < 0 || !taken[at];
                    }
                }
                if (!isFree) continue;
                // Gneiss in greys for the most part, some of it rusty, and a few of quartz and of darker stone.
                const Colour stone = tone < 0.34f ? Colour{0.47f, 0.46f, 0.44f} : tone < 0.62f ? Colour{0.385f, 0.380f, 0.375f} : tone < 0.80f ? Colour{0.46f, 0.41f, 0.345f}
                                   : tone < 0.93f ? Colour{0.29f, 0.295f, 0.30f} : Colour{0.62f, 0.605f, 0.57f};
                const float ux = std::cos(way), uy = std::sin(way);
                lay(x, y, 1.2f * size, [&](float dx, float dy) {
                    const float a = dx * ux + dy * uy, b = (dy * ux - dx * uy) / flat, turn = std::atan2(b, a);
                    const float r = std::hypot(a, b) / (size * (1.f + 0.08f * std::sin(2.f * turn + a1) + 0.05f * std::sin(3.f * turn + a2)));
                    if (r >= 1.f) return Bit{};
                    const float dome = std::pow(1.f - r * r * r, 0.55f), shade = light * (0.62f + 0.42f * smooth(0.f, 0.7f, dome)) * (1.f + 0.05f * std::sin(38.f * b / size * 0.12f + a2));
                    if (const int at = cell(x + dx, y + dy); at >= 0) taken[at] = 1;
                    return Bit{smooth(0.f, 0.25f, dome), 0.5f * size * dome, {stone[0] * shade, stone[1] * shade, stone[2] * shade}};
                });
            }
        }
    };

    struct Materials {
        std::shared_ptr<Material> bed, fringe;
    };
    Materials materials() {
        static std::mutex mutex;
        static std::array<std::weak_ptr<Texture>, 4> kept;
        const std::lock_guard lock(mutex);
        std::array<GroundPicture::Maps, 2> maps;
        for (const int k : {0, 1}) {
            maps[k] = {kept[2 * k].lock(), kept[2 * k + 1].lock()};
            if (maps[k].colour && maps[k].relief) continue;
            maps[k] = Gravel(k == 0 ? kTexels : kFringeTexels, k == 0 ? kWide : kFringe, k == 1).maps();
            kept[2 * k] = maps[k].colour;
            kept[2 * k + 1] = maps[k].relief;
        }
        const auto of = [&](int k) {
            auto m = MeshStandardMaterial::create();
            m->map = maps[k].colour;
            m->normalMap = maps[k].relief;
            m->roughness = 0.9f;
            m->vertexColors = true;
            if (k == 1) m->alphaTest = 0.5f;
            return m;
        };
        return {of(0), of(1)};
    }

    constexpr int kBoulders = 3, kCobbles = 4;

}// namespace

struct Corridors::Impl::StoneKinds {
    struct Kind {
        Rock rock;
        float size = 1;
    };
    std::vector<Kind> kinds;// the boulders, and then the cobbles
};

const Corridors::Impl::StoneKinds& Corridors::Impl::stoneKinds() const {

    static std::mutex mutex;
    static std::weak_ptr<const StoneKinds> shared;
    const std::lock_guard lock(mutex);
    if (!keptStones) keptStones = shared.lock();
    if (!keptStones) {
        auto made = std::make_shared<StoneKinds>();
        made->kinds.resize(kBoulders + kCobbles);
        ThreadPool::shared().parallelFor(0, kBoulders + kCobbles, [&](int k) {
            const bool isCobble = k >= kBoulders;
            RockParams p;
            p.shape = isCobble ? RockShape::Cobble : RockShape::Boulder;
            p.stone = k == kBoulders + 1 ? Stone::Granite : k == kBoulders + 3 ? Stone::Basalt : Stone::Gneiss;
            p.seed = 300 + static_cast<std::uint64_t>(k);
            p.size = isCobble ? 0.2f : 0.7f;
            p.wear = isCobble ? 1.f : 0.8f;
            p.moss = isCobble ? 0.f : 0.12f;
            p.lichen = isCobble ? 0.f : 0.2f;
            p.textureSize = isCobble ? 256 : 512;
            auto& kind = made->kinds[k];
            kind.rock = makeRock(p);
            kind.size = p.size;
        }, 1);
        keptStones = made;
        shared = keptStones;
    }
    return *keptStones;
}

std::vector<Corridors::Impl::StreamStone> Corridors::Impl::stonesOf(int number) const {

    const Stream& st = streams[number];
    const auto& o = st.options;
    std::vector<StreamStone> out;
    if (o.stones <= 0.f) return out;
    const float step = st.line.step;
    const int n = static_cast<int>(st.bed.size());
    math::Rng rng(static_cast<std::uint64_t>(std::llround(std::abs(st.points[0].x) * 53.f + std::abs(st.points[0].z) * 97.f)) + 7919u * static_cast<std::uint64_t>(number));

    const auto put = [&](float x, float z, float size, float deep, bool isWedged = false) {
        const bool isBoulder = size > 0.27f;
        const float turn = rng.nextFloat(0.f, math::TWO_PI);
        const int kind = isBoulder ? rng.nextInt(0, kBoulders - 1) : kBoulders + rng.nextInt(0, kCobbles - 1);
        float level;
        if (!bridgeOver(x, z, level) && roadDistance(x, z) < 0.35f + 0.5f * size) return;
        if (wallAway(x, z) < 0.12f + 0.5f * size || trailDistance(x, z) < 0.15f + 0.5f * size || !land.covers(x, z)) return;
        const Channel c = channelAt(x, z);
        if (c.stream != number) return;
        if (isBoulder) {
            for (std::size_t k = out.size(), seen = 0; k-- > 0 && seen < 160; ++seen) {
                if (out[k].size > 0.27f && std::hypot(out[k].at.x - x, out[k].at.z - z) < (isWedged ? 0.26f : 0.42f) * (out[k].size + size)) return;
            }
        }
        Vector3 up = facingAt(x, z, sideOf(x, z), std::max(0.4f * size, 0.08f));
        if (up.y < 0.6f) {// it would not lie there, but held by others
            if (!isWedged) return;
            up = Vector3(up.x, 1.f, up.z).normalize();
        }
        out.push_back({{x, withoutTrails(x, z, {}, Streambed::Bare) - deep * size, z}, up, size, turn, c.out, kind});
    };
    const auto place = [&](float s, float l, float size, float deep, bool isWedged = false) {
        for (const auto& c : culverts) {
            if (c.stream == number && s > c.ends[0].at - 0.2f && s < c.ends[1].at + 0.2f) return;
        }
        const Frame f = st.line.frame(s);
        put(f.x - f.tz * l, f.z + f.tx * l, size, deep, isWedged);
    };

    // By the mouths of a pipe and before the abutments of a bridge, as large as a man can lift with a bar.
    for (const auto& c : culverts) {
        if (c.stream != number) continue;
        for (const auto& end : c.ends) {
            for (int k = 0; k < static_cast<int>(26.f * std::min(o.stones, 1.f)); ++k) {
                const float u = (rng.nextFloat() < 0.5f ? -1.f : 1.f) * rng.nextFloat(c.radius + 0.1f, c.radius + 1.7f), v = rng.nextFloat(0.2f, 1.9f);
                put(end.middle.x + end.along.x * u + end.out.x * v, end.middle.z + end.along.z * u + end.out.z * v, rng.nextFloat(0.28f, 0.5f), 0.14f);
            }
        }
    }
    for (const auto& road : roads) {
        for (const auto& over : road.overs) {
            if (!over.isBridge || over.stream != number) continue;
            const float half = road.deckHalf();
            for (const int side : {0, 1}) {
                for (int k = 0; k < static_cast<int>(7.f * half * std::min(o.stones, 1.f)); ++k) {
                    const float in = rng.nextFloat(0.25f, std::min(2.6f, 0.4f * over.length));
                    const Frame f = road.frame(road.wrap(side == 0 ? over.s0 + in : over.s0 + over.length - in));
                    const float l = rng.nextFloat(-half - 0.8f, half + 0.8f);
                    put(f.x - f.tz * l, f.z + f.tx * l, rng.nextFloat(0.3f, 0.65f), 0.14f);
                }
            }
        }
    }

    const auto fallAt = [&](int i, int around) {
        const int a = std::max(i - around, 0), b = std::min(i + around, n - 1);
        return (st.bed[a] - st.bed[b]) / (static_cast<float>(b - a) * step);
    };
    for (const float lip : st.lips) {// where it falls, wedged against each other, with gaps for the water
        const int from = std::min(static_cast<int>(lip / step), n - 1);
        const float half = st.half[from], common = std::clamp(0.26f * o.width * rng.nextFloat(0.6f, 1.3f), 0.2f, 0.7f);
        const float low = rng.nextFloat(-0.7f, 0.7f) * half, gap = rng.nextFloat(0.12f, 0.3f) * o.width;
        const float drop = st.bed[from] - st.bed[std::min(from + static_cast<int>(0.8f / step), n - 1)];
        for (float l = -half - 0.2f; l < half + 0.25f;) {
            const float own = std::clamp(common * std::exp(0.4f * rng.nextGaussian()), 0.14f, 0.9f);
            l += 0.36f * own;
            if (std::abs(l - low) > gap) {
                const float s = st.under(lip, l);
                if (rng.nextFloat() < 0.8f * o.stones) place(s + rng.nextFloat(-0.35f, 0.1f), l, own, rng.nextFloat(0.2f, 0.42f), true);
                // A high one is built of them, down to its foot.
                for (float down = 0.3f; down < drop + 0.1f; down += 0.3f) {
                    const float below = std::clamp(own * rng.nextFloat(0.7f, 1.3f), 0.2f, 0.9f);
                    if (rng.nextFloat() < 0.9f * o.stones) place(s + 0.12f + 0.45f * down + rng.nextFloat(0.f, 0.15f), l + rng.nextFloat(-0.15f, 0.15f), below, rng.nextFloat(0.3f, 0.45f), true);
                }
            }
            l += 0.36f * own;
        }
    }
    for (float s = 0.5f; s < st.line.length; s += 1.f) {// and here and there
        const int i = std::min(static_cast<int>(s / step), n - 1);
        const float half = st.half[i], fall = fallAt(i, static_cast<int>(1.5f * o.width / step) + 2), steep = smooth(0.02f, 0.08f, fall), wild = smooth(0.06f, 0.16f, fall);
        const auto many = [&](float mean) { return static_cast<int>(o.stones * mean + rng.nextFloat()); };
        for (int k = many((0.35f + 0.8f * steep + 1.5f * wild) * std::sqrt(0.4f * o.width)); k > 0; --k) {
            const bool isIn = rng.nextFloat() < mix(0.4f, 0.65f, wild);
            const float side = rng.nextFloat() < 0.5f ? -1.f : 1.f, r = rng.nextFloat();
            const float size = std::min(0.28f + 0.6f * r * r, isIn ? std::max(0.3f * o.width, 0.28f) : 0.9f);
            place(s + rng.nextFloat(), side * half * (isIn ? rng.nextFloat(0.f, 0.8f) : 1.f) + (isIn ? 0.f : side * rng.nextFloat(-0.2f, 0.7f)), size, rng.nextFloat(0.12f, 0.3f));
        }
        for (int k = many(4.5f + 2.2f * o.width); k > 0; --k) {
            const float r = rng.nextFloat(-1.f, 1.f);
            place(s + rng.nextFloat(), r * (half + 0.45f), 0.06f + 0.18f * rng.nextFloat() * rng.nextFloat(), rng.nextFloat(0.05f, 0.25f));
        }
    }
    return out;
}

namespace {

    Matrix4 placed(const Vector3& at, const Vector3& up, float turn, float scale) {
        Quaternion lean, spin;
        lean.setFromUnitVectors({0, 1, 0}, Vector3(0, 1, 0).lerp(up, 0.6f).normalize());
        spin.setFromAxisAngle({0, 1, 0}, turn);
        Matrix4 m;
        m.compose(at, lean.multiply(spin), {scale, scale, scale});
        return m;
    }

}// namespace

std::shared_ptr<Group> Corridors::Impl::stonesInWater(int number) const {

    std::map<int, std::vector<Matrix4>> places;
    for (const auto& stone : stonesOf(number)) {
        if (stone.size < 0.2f || stone.out > 0.3f) continue;
        places[stone.kind].push_back(placed(stone.at, stone.up, stone.turn, stone.size / stoneKinds().kinds[stone.kind].size));
    }
    if (places.empty()) return nullptr;
    auto out = Group::create();
    for (const auto& [kind, all] : places) {
        const auto& rock = stoneKinds().kinds[kind].rock;
        auto mesh = InstancedMesh::create(rock.levels.back(), rock.material, all.size());
        for (std::size_t i = 0; i < all.size(); ++i) mesh->setMatrixAt(i, all[i]);
        out->add(mesh);
    }
    return out;
}

// Those of all streams, each drawn by how far off it is. The ones of a kind within some metres of each other are a patch, which
// changes level as one, by the distance to its middle and the largest stone in it. The patches whose largest are about as large
// are one stand, which goes by the upper end of that: no stone is drawn coarser than its own patch would have it.
std::shared_ptr<Group> Corridors::Impl::layStones() const {

    constexpr float kPatch = 7.f, kCasts = 0.12f, kApart = 1.25f;
    struct Patch {
        std::vector<StreamStone> stones;
        float largest = 0;
    };
    std::map<std::array<int, 3>, Patch> patches;
    for (int number = 0; number < static_cast<int>(streams.size()); ++number) {
        for (const auto& stone : stonesOf(number)) {
            auto& patch = patches[{stone.kind, static_cast<int>(std::floor(stone.at.x / kPatch)), static_cast<int>(std::floor(stone.at.z / kPatch))}];
            patch.stones.push_back(stone);
            patch.largest = std::max(patch.largest, stone.size);
        }
    }
    if (patches.empty()) return nullptr;

    struct Pile {
        std::vector<Matrix4> places;
        std::vector<Color> colours;
    };
    std::map<std::array<int, 2>, Pile> piles;// by kind, and size in steps of kApart up from kCasts
    for (const auto& [key, patch] : patches) {
        const int size = static_cast<int>(std::ceil(std::log(patch.largest / kCasts) / std::log(kApart)));
        auto& pile = piles[{key[0], size}];
        for (const auto& stone : patch.stones) {
            pile.places.push_back(placed(stone.at, stone.up, stone.turn, stone.size / stoneKinds().kinds[stone.kind].size));
            const float light = mix(0.62f, 1.f, smooth(-0.15f, 0.35f, stone.out));// wet
            pile.colours.emplace_back(light, light, light);
        }
    }

    auto out = Group::create();
    out->name = "stones";
    for (const auto& [key, pile] : piles) {
        const auto& rock = stoneKinds().kinds[key[0]].rock;
        const float largest = kCasts * std::pow(kApart, static_cast<float>(key[1]));
        // These hold on to all the kinds, which are there still when something more is laid.
        const std::shared_ptr<MeshStandardMaterial> material(keptStones, rock.material.get());
        std::vector<vegetation::TreeLevel> levels;
        float distance = 0.f;
        int quads = 6 << (rock.levels.size() - 1);// a side of the next one's grid, which is 12 in the last (Rock.hpp)
        for (const auto& level : rock.levels) {
            levels.push_back({std::shared_ptr<BufferGeometry>(keptStones, level.get()), nullptr, material, nullptr, distance});
            // The next takes over where its quads are 3 pixels across, as createRock() has it.
            distance = 1160.f * 2.f * largest / static_cast<float>(quads) / 3.f + 0.5f * kPatch;
            quads /= 2;
        }
        levels.push_back({nullptr, nullptr, nullptr, nullptr, 1160.f * largest / 2.f + kPatch});// two pixels
        const auto stand = vegetation::makeStand(levels, pile.places, kPatch, {}, pile.colours);
        stand->traverseType<InstancedMesh>([&](InstancedMesh& mesh) { mesh.castShadow = key[1] > 0; });
        out->add(stand);
    }
    return out;
}

std::shared_ptr<Group> Corridors::Impl::buildStreams() const {

    if (streams.empty()) return nullptr;
    auto out = Group::create();
    out->name = "streams";
    const Materials made = materials();

    for (int number = 0; number < static_cast<int>(streams.size()); ++number) {
        const Stream& st = streams[number];
        const Road& line = st.line;
        const int rows = static_cast<int>(st.half.size());
        auto here = Group::create();
        here->name = "stream " + std::to_string(number);

        // How much of the way out it goes on each side: not up a steep bank, where pebbles don't lie.
        std::array<std::vector<float>, 2> goes;
        for (const int side : {0, 1}) {
            std::vector<float> own(rows);
            ThreadPool::shared().parallelFor(0, rows, [&](int i) {
                const float s = static_cast<float>(i) * line.step, sign = side == 0 ? -1.f : 1.f;
                float off = 0.05f;
                for (; off < kStreamStrip; off += 0.05f) {
                    const float l = sign * (st.half[i] + off), there = st.under(s, l);
                    const Frame p = line.frame(there);
                    if (withoutTrails(p.x - p.tz * l, p.z + p.tx * l, {}, Streambed::Bare) - st.topAt(there, l) > 0.2f) break;
                }
                own[i] = std::min(off / kStreamStrip, 1.f);
            });
            std::vector<float> least(rows);
            for (int i = 0; i < rows; ++i) least[i] = *std::min_element(own.begin() + std::max(i - 3, 0), own.begin() + std::min(i + 4, rows));
            auto& to = goes[side] = least;
            for (int i = 0; i < rows; ++i) {
                float sum = 0;
                for (int k = -3; k <= 3; ++k) sum += least[std::clamp(i + k, 0, rows - 1)];
                to[i] = sum / 7.f;
            }
        }

        const auto strip = [&](const std::vector<std::array<float, 2>>& columns, bool isFringe, const std::shared_ptr<Material>& material, const char* name) {
            struct Point {
                Vector3 at, facing;
                float light = 1;
                bool isGone = false;
            };
            const int wide = static_cast<int>(columns.size());// each a share of the water's half width, and so far outside it
            std::vector<Point> points(static_cast<std::size_t>(rows) * wide);
            ThreadPool::shared().parallelFor(0, rows, [&](int i) {
                const float s = static_cast<float>(i) * line.step;
                PortalSide side;
                const Culvert::End* end = nullptr;// the wall that it ends at, or comes out of
                for (std::size_t c = 0; c < culverts.size(); ++c) {
                    if (culverts[c].stream != number) continue;
                    const auto& ends = culverts[c].ends;
                    const int e = s < 0.5f * (ends[0].at + ends[1].at) ? 0 : 1;
                    if (s > ends[0].at - 5.f && s < ends[1].at + 5.f) {
                        side = {-1, Zone::Open, static_cast<int>(2 * c) + e, true};
                        end = &ends[e];
                    }
                }
                for (int c = 0; c < wide; ++c) {
                    // Its rows lie as the falls do.
                    const float beyond = columns[c][1] * goes[columns[c][0] < 0.f ? 0 : 1][i], about = columns[c][0] * st.half[i] + beyond, there = st.under(s, about);
                    const auto k = std::min(static_cast<std::size_t>(there / line.step), st.half.size() - 1);
                    const float l = columns[c][0] * st.half[k] + beyond;
                    Point& to = points[static_cast<std::size_t>(i) * wide + c];
                    const Frame p = line.frame(there);
                    const float x = p.x - p.tz * l, z = p.z + p.tx * l;
                    const bool isBehind = end && (x - end->middle.x) * end->out.x + (z - end->middle.z) * end->out.z < 0.f;
                    const PortalSide own = isBehind ? side : wallSide(x, z).wall >= 0 ? side : PortalSide{};
                    const float ground = withoutTrails(x, z, own), bed = withoutTrails(x, z, own, Streambed::Bare);
                    const bool isEdge = isFringe && c == (columns[0][1] < 0.f ? 0 : wide - 1);
                    to.at.set(x, isEdge ? ground - 0.01f : std::max(bed + (isFringe ? 0.008f : 0.f), ground + 0.01f), z);
                    if (!isFringe && (c == 0 || c == wide - 1)) to.at.y -= 0.03f;
                    to.facing = facingAt(x, z, own.wall >= 0 ? own : sideOf(x, z), 0.15f);
                    // Dark where it is wet.
                    const float above = to.at.y - st.topAt(there, l) - 0.06f * (noise::hash2(i, c, 88u) - 0.5f);
                    to.light = mix(0.56f, 1.f, smooth(0.f, 0.16f, above));
                    float level;
                    to.isGone = (end && (x - end->middle.x) * end->out.x + (z - end->middle.z) * end->out.z < -0.25f) || !land.covers(x, z) ||
                                (roadDistance(x, z) <= 0.f && !bridgeOver(x, z, level));
                }
            });
            Surface surface;
            std::vector<float> colours;
            float run = 0;// along the ground, down the falls too, as `out` goes up the banks
            std::vector<float> out(wide);
            for (int i = 0; i < rows; ++i) {
                const Point* row = &points[static_cast<std::size_t>(i) * wide];
                const int middle = wide / 2;
                if (i > 0) run += (row[middle].at - row[middle - wide].at).length();
                out[middle] = 0;
                for (int c = middle + 1; c < wide; ++c) out[c] = out[c - 1] + (row[c].at - row[c - 1].at).length();
                for (int c = middle - 1; c >= 0; --c) out[c] = out[c + 1] - (row[c].at - row[c + 1].at).length();
                for (int c = 0; c < wide; ++c) {
                    const Point& p = row[c];
                    surface.add(p.at, p.facing, isFringe ? 1.f - (kStreamStrip - std::abs(columns[c][1])) / kFringe * goes[columns[c][0] < 0.f ? 0 : 1][i] : out[c] / kWide, run / kLong);
                    colours.insert(colours.end(), {p.light, p.light * mix(0.97f, 1.f, p.light), p.light * mix(0.90f, 1.f, p.light)});
                }
            }
            for (int i = 0; i + 1 < rows; ++i) {
                for (int c = 0; c + 1 < wide; ++c) {
                    const auto a = static_cast<unsigned int>(i * wide + c), w = static_cast<unsigned int>(wide);
                    if (points[a].isGone && points[a + 1].isGone && points[a + w].isGone && points[a + w + 1].isGone) continue;
                    surface.quad(a, a + 1, a + 1 + w, a + w);
                }
            }
            if (surface.index.empty()) return;
            auto mesh = surface.mesh(material, name);
            mesh->geometry()->setAttribute("color", FloatBufferAttribute::create(colours, 3));
            here->add(mesh);
        };
        std::vector<std::array<float, 2>> bed{{-1.f, -0.34f}, {-1.f, -0.2f}, {-1.f, -0.1f}};
        const int inside = std::clamp(static_cast<int>(std::ceil(st.options.width / 0.16f)), 6, 60);
        for (int c = 0; c <= inside; ++c) bed.push_back({2.f * static_cast<float>(c) / static_cast<float>(inside) - 1.f, 0.f});
        for (const float l : {0.1f, 0.2f, 0.34f}) bed.push_back({1.f, l});
        strip(bed, false, made.bed, "stream bed");
        for (const float side : {-1.f, 1.f}) {
            std::vector<std::array<float, 2>> fringe;
            for (int c = 0; c <= 6; ++c) fringe.push_back({side, side * (kFringeFrom + kFringe * static_cast<float>(side < 0.f ? 6 - c : c) / 6.f)});
            strip(fringe, true, made.fringe, "stream edge");
        }

        // On through the pipes.
        for (const auto& c : culverts) {
            if (c.stream != number) continue;
            const Vector3 a = c.ends[0].middle - c.ends[0].out * 0.2f, b = c.ends[1].middle - c.ends[1].out * 0.2f;
            const float up = (1.f - 2.f * kPipeStones) * c.radius, half = std::sqrt(c.radius * c.radius - up * up), length = std::hypot(b.x - a.x, b.z - a.z);
            const int n = std::max(1, static_cast<int>(length / 0.5f));
            Surface floor;
            std::vector<float> colours;
            for (int i = 0; i <= n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n), light = 0.6f * lightInPipe(std::min(t, 1.f - t) * length, c.radius);
                const Vector3 across = (c.ends[0].along * (1.f - t) - c.ends[1].along * t).normalize();
                for (const float side : {-1.f, 1.f}) {
                    floor.add(a + (b - a) * t + across * (side * half), {0, 1, 0}, side * half / kWide, t * length / kLong);
                    colours.insert(colours.end(), {light, light, 0.95f * light});
                }
            }
            for (unsigned int i = 0; i < static_cast<unsigned int>(n); ++i) floor.quad(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2);
            auto mesh = floor.mesh(made.bed, "stones in the pipe");
            mesh->geometry()->setAttribute("color", FloatBufferAttribute::create(colours, 3));
            here->add(mesh);
        }
        out->add(here);
    }
    if (const auto stones = layStones()) out->add(stones);
    return out;
}
