// What is seen of a trail: a strip of trodden earth with needles, leaves and stones in it, ragged along its edges, and the
// roots of the trees beside it.

#include "CorridorSurface.hpp"
#include "CorridorsImpl.hpp"
#include "RockRelief.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <mutex>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    // The picture is of a trail worn 0.8 m wide, with kTrailFringe on either side, and so long before it repeats.
    constexpr int kAcross = 512, kAlong = 4096;
    constexpr float kWorn = 0.8f, kWide = kWorn + 2 * kTrailFringe, kLong = 14.f;
    constexpr float kTexelX = kWide / kAcross, kTexelY = kLong / kAlong;

    using Colour = std::array<float, 3>;

    std::shared_ptr<DataTexture> textureOf(std::vector<unsigned char> px, int w, int h, bool isColour) {
        auto t = DataTexture::create(ImageData{std::move(px)}, w, h);
        if (isColour) t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->anisotropy = 16;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        return t;
    }

    // The earth as a picture, from below what lies on it to the topmost needle.
    struct Earth {

        std::vector<float> height = std::vector<float>(static_cast<std::size_t>(kAcross) * kAlong);// metres
        std::vector<Colour> colour = std::vector<Colour>(height.size());
        std::vector<float> there = std::vector<float>(height.size());// 1 where there is any

        // How far from the middle, and how much it is walked on.
        static float aside(float x) { return std::abs(x - 0.5f * kWide); }
        static float walked(float x) { return 1.f - smooth(0.12f, 0.46f, aside(x)); }

        // Lays something over the texels about a place: `at(dx, dy)`, in metres from it, says how much of it is there and
        // how high it is.
        struct Bit {
            float cover, up;
            Colour colour;
        };
        template<class Fn>
        void lay(float x, float y, float reach, Fn&& at) {
            const int i0 = std::max(static_cast<int>((x - reach) / kTexelX), 0), i1 = std::min(static_cast<int>((x + reach) / kTexelX) + 1, kAcross - 1);
            const int j0 = static_cast<int>(std::floor((y - reach) / kTexelY)), j1 = static_cast<int>(std::ceil((y + reach) / kTexelY));
            for (int j = j0; j <= j1; ++j) {
                const std::size_t row = static_cast<std::size_t>(((j % kAlong) + kAlong) % kAlong) * kAcross;
                for (int i = i0; i <= i1; ++i) {
                    const Bit bit = at((static_cast<float>(i) + 0.5f) * kTexelX - x, (static_cast<float>(j) + 0.5f) * kTexelY - y);
                    if (bit.cover <= 0.f) continue;
                    const std::size_t k = row + i;
                    for (int c = 0; c < 3; ++c) colour[k][c] = mix(colour[k][c], bit.colour[c], bit.cover);
                    height[k] += bit.up * bit.cover;
                    there[k] = std::max(there[k], bit.cover);
                }
            }
        }

        // A straight piece of something thin, in a texel or more.
        void stroke(float x, float y, float way, float length, float half, float up, const Colour& c, float cover) {
            const float ux = std::cos(way), uy = std::sin(way), soft = 0.6f * kTexelX;
            lay(x, y, 0.5f * length + half + kTexelX, [&](float dx, float dy) {
                const float along = std::abs(dx * ux + dy * uy) - 0.5f * length, across = std::abs(dy * ux - dx * uy);
                const float in = std::clamp((half - std::hypot(std::max(along, 0.f), across)) / soft + 0.5f, 0.f, 1.f);
                return Bit{cover * in, up, c};
            });
        }

        Earth() {
            soil();
            math::Rng rng(2008);
            const RepeatingNoise heaps(4, kWide, kLong, 0.3f, 0.3f, 2);
            const auto place = [&](float& x, float& y) {
                x = rng.nextFloat() * kWide;
                y = rng.nextFloat() * kLong;
            };
            stones(rng);
            for (int i = 0; i < 52000; ++i) {// needles
                float x, y;
                place(x, y);
                if (rng.nextFloat() > (1.f - 0.80f * walked(x)) * std::clamp(0.50f + 0.40f * heaps(x, y), 0.06f, 1.f) * (1.f - smooth(0.55f, 0.80f, aside(x)))) continue;
                const float pick = rng.nextFloat(), light = rng.nextFloat(0.75f, 1.15f);
                const Colour c = pick < 0.6f ? Colour{0.44f, 0.29f, 0.165f} : pick < 0.88f ? Colour{0.33f, 0.235f, 0.15f} : Colour{0.55f, 0.46f, 0.30f};
                stroke(x, y, rng.nextFloat(0.f, math::PI), rng.nextFloat(0.010f, 0.026f), 0.0011f, 0.0010f, {c[0] * light, c[1] * light, c[2] * light}, 0.8f);
            }
            for (int i = 0; i < 190; ++i) {// leaves of birch and rowan
                float x, y;
                place(x, y);
                if (rng.nextFloat() < 0.8f * walked(x) || aside(x) > 0.78f) continue;
                const float way = rng.nextFloat(0.f, math::TWO_PI), size = rng.nextFloat(0.011f, 0.019f), light = rng.nextFloat(0.7f, 1.1f), pick = rng.nextFloat();
                const Colour c = pick < 0.35f ? Colour{0.60f, 0.47f, 0.20f} : pick < 0.8f ? Colour{0.43f, 0.31f, 0.18f} : Colour{0.30f, 0.22f, 0.15f};
                const float ux = std::cos(way), uy = std::sin(way);
                lay(x, y, 1.4f * size, [&](float dx, float dy) {
                    const float a = (dx * ux + dy * uy) / (1.3f * size), b = (dy * ux - dx * uy) / size;// pointed ahead
                    if (std::abs(a) >= 1.f) return Bit{};
                    const float edge = 0.86f * std::sqrt(1.f - a * a) * (1.f - 0.45f * a);
                    const float in = std::clamp((edge - std::abs(b)) * size / kTexelX + 0.5f, 0.f, 1.f), rib = std::abs(b) < 0.07f ? 0.82f : 1.f;
                    return Bit{in, 0.0016f + 0.0012f * std::abs(b), {c[0] * light * rib, c[1] * light * rib, c[2] * light * rib}};
                });
            }
            for (int i = 0; i < 110; ++i) {// twigs
                float x, y;
                place(x, y);
                if (rng.nextFloat() < 0.85f * walked(x) || aside(x) > 0.74f) continue;
                const float light = rng.nextFloat(0.8f, 1.2f);
                float way = rng.nextFloat(0.f, math::TWO_PI);
                const int pieces = rng.nextInt(2, 5);
                for (int k = 0; k < pieces; ++k) {
                    constexpr float kPiece = 0.035f;
                    stroke(x, y, way, kPiece, 0.0022f, 0.0035f, {0.36f * light, 0.30f * light, 0.25f * light}, 1.f);
                    way += rng.nextFloat(-0.35f, 0.35f);
                    x += 0.9f * kPiece * std::cos(way);
                    y += 0.9f * kPiece * std::sin(way);
                }
            }
        }

        void soil() {
            const RepeatingNoise broad(1, kWide, kLong, 0.34f, 0.6f, 4), crumbs(2, kWide, kLong, 0.022f, 0.022f, 2), grit(3, kWide, kLong, 0.008f, 0.008f);
            const RepeatingNoise edge(5, kWide, kLong, 0.30f, 0.30f, 5), frayed(7, kWide, kLong, 0.035f, 0.035f, 2), damp(6, kWide, kLong, 0.5f, 1.4f, 2);
            ThreadPool::shared().parallelFor(0, kAlong, [&](int j) {
                const float y = (static_cast<float>(j) + 0.5f) * kTexelY;
                const auto row = [&](const RepeatingNoise& of) { return of.row(y, 0.5f * kTexelX, kTexelX, kAcross); };
                const auto uneven = row(broad), lumps = row(crumbs), fine = row(grit), ragged = row(edge), torn = row(frayed), wet = row(damp);
                for (int i = 0; i < kAcross; ++i) {
                    const float x = (static_cast<float>(i) + 0.5f) * kTexelX, t = std::clamp(walked(x) + 0.16f * uneven[i], 0.f, 1.f);
                    // Humus where nobody treads, and it is trodden down to the lighter earth in the middle.
                    const float crumb = lumps[i] * mix(1.f, 0.45f, t);
                    const float light = std::clamp(1.f + 0.07f * uneven[i] + 0.10f * crumb + 0.07f * fine[i] - 0.10f * std::max(wet[i], 0.f), 0.4f, 1.6f);
                    const std::size_t k = static_cast<std::size_t>(j) * kAcross + i;
                    for (int c = 0; c < 3; ++c) colour[k][c] = light * mix(Colour{0.262f, 0.200f, 0.142f}[c], Colour{0.405f, 0.338f, 0.255f}[c], t);
                    height[k] = 0.004f * uneven[i] + 0.0022f * crumb + 0.0006f * fine[i];
                    there[k] = std::clamp((0.53f - aside(x) + 0.060f * ragged[i] + 0.028f * torn[i]) / 0.010f + 0.5f, 0.f, 1.f);
                }
            });
        }

        // Worn out of the soil, the most of them where it is walked on.
        void stones(math::Rng& rng) {
            for (int i = 0; i < 1500; ++i) {
                const float x = rng.nextFloat() * kWide, y = rng.nextFloat() * kLong;
                if (rng.nextFloat() > 0.25f + 0.75f * walked(x) || aside(x) > 0.6f) continue;
                const float size = std::min(0.0055f * std::exp(0.62f * rng.nextGaussian()), 0.032f), way = rng.nextFloat(0.f, math::PI), flat = rng.nextFloat(0.6f, 0.95f);
                const float light = rng.nextFloat(0.33f, 0.52f), warm = rng.nextFloat(0.01f, 0.09f), ux = std::cos(way), uy = std::sin(way);
                const float a1 = rng.nextFloat(0.f, math::TWO_PI), a2 = rng.nextFloat(0.f, math::TWO_PI);
                lay(x, y, 1.3f * size, [&](float dx, float dy) {
                    const float a = dx * ux + dy * uy, b = (dy * ux - dx * uy) / flat, turn = std::atan2(b, a);
                    const float r = std::hypot(a, b) / (size * (1.f + 0.10f * std::sin(3.f * turn + a1) + 0.06f * std::sin(5.f * turn + a2)));
                    if (r >= 1.f) return Bit{};
                    const float dome = std::sqrt(1.f - r * r), tone = light * (0.72f + 0.33f * dome);
                    return Bit{smooth(0.f, 0.45f, dome), 0.42f * size * dome, {tone * (1.f + warm), tone, tone * (1.f - 1.4f * warm)}};
                });
            }
        }
    };

    struct Maps {
        std::shared_ptr<Texture> colour, relief;
    };

    Maps bakeEarth() {
        const Earth earth;
        std::vector<unsigned char> colour(earth.height.size() * 4), relief(colour.size(), 255);
        ThreadPool::shared().parallelFor(0, kAlong, [&](int j) {
            const auto h = [&](int i, int row) { return earth.height[static_cast<std::size_t>((row + kAlong) % kAlong) * kAcross + std::clamp(i, 0, kAcross - 1)]; };
            for (int i = 0; i < kAcross; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * kAcross + i;
                for (int c = 0; c < 3; ++c) colour[4 * k + c] = noise::toByte(earth.colour[k][c]);
                colour[4 * k + 3] = noise::toByte(earth.there[k]);
                const Vector3 n = Vector3((h(i - 1, j) - h(i + 1, j)) / (2 * kTexelX), (h(i, j - 1) - h(i, j + 1)) / (2 * kTexelY), 1.f).normalize();
                for (int c = 0; c < 3; ++c) relief[4 * k + c] = noise::toByte(0.5f + 0.5f * n[c]);
            }
        });
        return {textureOf(std::move(colour), kAcross, kAlong, true), textureOf(std::move(relief), kAcross, kAlong, false)};
    }

    // Bark that boots have polished, its grain along v.
    std::shared_ptr<Texture> bakeRoot() {
        constexpr int w = 64, h = 512;
        std::vector<unsigned char> px(static_cast<std::size_t>(w) * h * 4, 255);
        const RepeatingNoise streaks(11, 1.f, 1.f, 0.05f, 0.4f, 3), clouds(12, 1.f, 1.f, 0.5f, 0.2f, 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / w, v = (static_cast<float>(y) + 0.5f) / h;
                const float light = std::clamp(1.f + 0.13f * streaks(u, v) + 0.10f * clouds(u, v), 0.5f, 1.5f);
                const Colour c{0.40f, 0.315f, 0.24f};
                for (int k = 0; k < 3; ++k) px[(static_cast<std::size_t>(y) * w + x) * 4 + k] = noise::toByte(c[k] * light);
            }
        }
        return textureOf(std::move(px), w, h, true);
    }

    // One of each for all the trails there are.
    struct Materials {
        std::shared_ptr<Material> earth, root;
    };
    Materials materials() {
        static std::mutex mutex;
        static std::weak_ptr<Texture> keptColour, keptRelief, keptRoot;
        const std::lock_guard lock(mutex);
        Maps maps{keptColour.lock(), keptRelief.lock()};
        if (!maps.colour || !maps.relief) {
            maps = bakeEarth();
            keptColour = maps.colour;
            keptRelief = maps.relief;
        }
        auto bark = keptRoot.lock();
        if (!bark) keptRoot = bark = bakeRoot();

        auto earth = MeshStandardMaterial::create();
        earth->map = maps.colour;
        earth->normalMap = maps.relief;
        earth->alphaTest = 0.5f;
        earth->roughness = 1.f;
        addGrain(*earth, Grain::Turf);
        auto root = MeshStandardMaterial::create();
        root->map = bark;
        root->roughness = 0.85f;
        return {earth, root};
    }

    // Across the strip: what is worn as shares of its half width, and then so many metres outside it.
    struct Column {
        float share, out;
    };
    constexpr std::array<Column, 15> kColumns{{{-1, -0.5f}, {-1, -0.36f}, {-1, -0.24f}, {-1, -0.12f}, {-1, 0}, {-0.67f, 0}, {-0.33f, 0}, {0, 0},
                                               {0.33f, 0}, {0.67f, 0}, {1, 0}, {1, 0.12f}, {1, 0.24f}, {1, 0.36f}, {1, 0.5f}}};

    // A root goes from the tree under the trail or over it, now more in the ground and now less.
    void root(const auto& land, const MapPoint& tree, float way, float length, float thick, math::Rng& rng, Surface& to) {

        constexpr float kPiece = 0.09f;
        constexpr int kSides = 9;
        const int n = std::max(6, static_cast<int>(length / kPiece));
        const float phase = rng.nextFloat(0.f, math::TWO_PI), period = rng.nextFloat(0.5f, 0.9f);
        auto x = static_cast<float>(tree.x) + 0.12f * std::cos(way), z = static_cast<float>(tree.z) + 0.12f * std::sin(way);
        float turn = 0;
        std::vector<Vector3> middle;
        std::vector<float> radius;
        for (int i = 0; i <= n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(n);
            const float r = thick * (1.f - 0.62f * t) * (1.f + 0.12f * std::sin(7.1f * t * length + phase));
            const float over = std::sin(phase + math::TWO_PI * t * length / period / 1.3f);// from -1 under to 1 over
            const float worn = 1.f - smooth(-0.1f, 0.35f, land.wornAt(x, z).out);
            const float up = mix(-0.35f, 0.25f, worn) + 0.40f * over - 1.7f * smooth(0.8f, 1.f, t);
            middle.emplace_back(x, land.trailSurface(x, z) + r * up, z);
            radius.push_back(r);
            turn = 0.75f * turn + 0.16f * rng.nextGaussian();
            way += turn * 0.8f;
            x += kPiece * std::cos(way);
            z += kPiece * std::sin(way);
        }
        if (std::ranges::any_of(middle, [&](const Vector3& p) { return land.roadDistance(p.x, p.z) < 0.5f; })) return;
        const auto first = static_cast<unsigned int>(to.position.size() / 3);
        for (int i = 0; i <= n; ++i) {
            const Vector3 ahead = (middle[std::min(i + 1, n)] - middle[std::max(i - 1, 0)]).normalize();
            Vector3 side = Vector3(ahead).cross({0, 1, 0});
            side.normalize();
            const Vector3 up = Vector3(side).cross(ahead);
            for (int k = 0; k <= kSides; ++k) {
                const float a = math::TWO_PI * static_cast<float>(k) / kSides;
                const Vector3 out = side * std::cos(a) + up * std::sin(a);
                to.add(middle[i] + out * radius[i], out, static_cast<float>(k) / kSides, static_cast<float>(i) * kPiece);
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < kSides; ++k) {
                const unsigned int a = first + i * (kSides + 1) + k, b = a + kSides + 1;
                to.face(a, a + 1, b);
                to.face(a + 1, b + 1, b);
            }
        }
    }

}// namespace

std::shared_ptr<Group> Corridors::Impl::buildTrails() const {

    if (trails.empty()) return nullptr;
    auto out = Group::create();
    out->name = "trails";
    const Materials made = materials();
    constexpr int kWideAs = static_cast<int>(kColumns.size());

    for (std::size_t number = 0; number < trails.size(); ++number) {
        const Trail& trail = trails[number];
        const Road& line = trail.line;
        const int rows = 2 * static_cast<int>(line.stations.size() - 1);
        struct Point {
            Vector3 at, facing;
            bool isOnRoad = false;
        };
        std::vector<std::array<Point, kColumns.size()>> points(rows + 1);
        ThreadPool::shared().parallelFor(0, rows + 1, [&](int i) {
            const float s = 0.5f * line.step * static_cast<float>(i);
            const Frame f = line.frame(s);
            const int a = i / 2, b = std::min(a + i % 2, static_cast<int>(line.stations.size()) - 1);
            const float half = 0.5f * (trail.half[a] + trail.half[b]), share = 0.5f * (trail.share[a] + trail.share[b]);
            // Where two meet, the later one goes under the earlier.
            bool isUnder = false;
            for (std::size_t other = 0; other < number && !isUnder; ++other) {
                Foot foot;
                isUnder = footOn(trails[other].line, f.x, f.z, foot, 2.f) && distance(foot) < 2.f;
            }
            for (int c = 0; c < kWideAs; ++c) {
                const float l = kColumns[c].share * half + kColumns[c].out * share;
                Point& p = points[i][c];
                p.at.set(f.x - f.tz * l, 0.f, f.z + f.tx * l);
                const float ground = heightAt(p.at.x, p.at.z);
                const bool isEdge = c == 0 || c == kWideAs - 1;
                const float toRoad = roadDistance(p.at.x, p.at.z), uneven = noise::hash2(static_cast<int>(number) + c / 2, i, 81u);
                p.at.y = isEdge ? ground - 0.015f : std::max(trailSurface(p.at.x, p.at.z) - (isUnder ? 0.008f : 0.f), ground + 0.012f);
                p.at.y -= 0.05f * (1.f - smooth(0.f, 0.4f, toRoad + 0.25f * (uneven - 0.5f)));// in under the road's gravel
                p.facing = facingAt(p.at.x, p.at.z, sideOf(p.at.x, p.at.z), 0.15f);
                p.isOnRoad = toRoad <= 0.f;
            }
        });

        Surface strip;
        for (int i = 0; i <= rows; ++i) {
            const float s = 0.5f * line.step * static_cast<float>(i);
            for (int c = 0; c < kWideAs; ++c) {
                const float across = 0.5f * kWide + 0.5f * kWorn * kColumns[c].share + kColumns[c].out;
                strip.add(points[i][c].at, points[i][c].facing, across / kWide, s / kLong);
            }
        }
        for (int i = 0; i < rows; ++i) {
            for (int c = 0; c + 1 < kWideAs; ++c) {
                if (points[i][c].isOnRoad && points[i][c + 1].isOnRoad && points[i + 1][c].isOnRoad && points[i + 1][c + 1].isOnRoad) continue;
                const auto a = static_cast<unsigned int>(i * kWideAs + c);
                strip.quad(a, a + 1, a + 1 + kWideAs, a + kWideAs);
            }
        }

        auto here = Group::create();
        here->name = "trail " + std::to_string(number);
        here->add(strip.mesh(made.earth, "trail surface"));

        Surface roots;
        for (const auto& tree : trail.options.trees) {
            Foot foot;
            if (!footOn(line, tree.x, tree.z, foot, 3.f) || distance(foot) > 3.f || blocks(tree.x, tree.z, 10.f)) continue;
            math::Rng rng(static_cast<std::uint64_t>(std::llround(tree.x * 73.f)) * 9176u + static_cast<std::uint64_t>(std::llround(tree.z * 41.f)));
            const Frame f = line.frame(foot.s);
            const float to = std::atan2(f.z - tree.z, f.x - tree.x), away = distance(foot);
            const int count = rng.nextInt(2, 4);
            for (int k = 0; k < count; ++k) {
                const float way = to + (static_cast<float>(k) - 0.5f * static_cast<float>(count - 1)) * rng.nextFloat(0.45f, 0.75f) + rng.nextFloat(-0.25f, 0.25f);
                root(*this, {tree.x, tree.z}, way, away + rng.nextFloat(0.2f, 1.2f), rng.nextFloat(0.032f, 0.062f), rng, roots);
            }
        }
        if (!roots.index.empty()) {
            auto mesh = roots.mesh(made.root, "trail roots");
            mesh->castShadow = true;
            here->add(mesh);
        }
        out->add(here);
    }
    return out;
}
