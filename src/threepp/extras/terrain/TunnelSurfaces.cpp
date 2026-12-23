#include "TunnelSurfaces.hpp"

#include "RockRelief.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <tuple>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    using Rgb = std::array<float, 3>;

    // From 0 at a to 1 at b, whichever of them is the larger.
    float smooth(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    float mix(float a, float b, float t) { return a + (b - a) * t; }

    void toward(Rgb& c, const Rgb& other, float k) {
        for (int i = 0; i < 3; ++i) c[i] += (other[i] - c[i]) * k;
    }

    void times(Rgb& c, float k) {
        for (auto& v : c) v *= k;
    }

    unsigned char coded(float linear) {
        const float v = std::clamp(linear, 0.f, 1.f);
        return noise::toByte(v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
    }

    void run(int n, const std::function<void(int)>& row, int grain = 4) { ThreadPool::shared().parallelFor(0, n, row, grain); }

    // Texels, nx to a row. The rows are closed to rings where it repeats.
    struct Sheet {
        int nx, ny;
        bool isRing;
        std::vector<float> v;

        Sheet(int x, int y, bool ring): nx(x), ny(y), isRing(ring), v(static_cast<std::size_t>(x) * y, 0.f) {}

        [[nodiscard]] float* row(int j) { return &v[static_cast<std::size_t>(j) * nx]; }
        [[nodiscard]] const float* row(int j) const { return &v[static_cast<std::size_t>(j) * nx]; }
        [[nodiscard]] int column(int i) const { return isRing ? ((i % nx) + nx) % nx : std::clamp(i, 0, nx - 1); }
        [[nodiscard]] int line(int j) const { return std::clamp(j, 0, ny - 1); }
        [[nodiscard]] float at(int i, int j) const { return row(line(j))[column(i)]; }
    };

    // The deviations are in texels. `room` is for the way there, as large as the others.
    void blur(const Sheet& from, Sheet& to, Sheet& room, float alongX, float alongY) {
        const auto kernel = [](float deviation) {
            const int reach = std::max(1, static_cast<int>(std::ceil(2.5f * deviation)));
            std::vector<float> k(static_cast<std::size_t>(2 * reach + 1));
            float sum = 0;
            for (int i = -reach; i <= reach; ++i) sum += k[i + reach] = std::exp(-0.5f * static_cast<float>(i * i) / (deviation * deviation));
            for (auto& w : k) w /= sum;
            return k;
        };
        const auto kx = kernel(alongX), ky = kernel(alongY);
        const int rx = static_cast<int>(kx.size()) / 2, ry = static_cast<int>(ky.size()) / 2;
        run(from.ny, [&](int j) {
            std::vector<float> wide(static_cast<std::size_t>(from.nx) + 2 * rx);
            for (int i = 0; i < static_cast<int>(wide.size()); ++i) wide[i] = from.row(j)[from.column(i - rx)];
            float* into = room.row(j);
            std::fill_n(into, from.nx, 0.f);
            for (int k = 0; k <= 2 * rx; ++k) {
                const float w = kx[k];
                const float* f = &wide[k];
                for (int i = 0; i < from.nx; ++i) into[i] += w * f[i];
            }
        });
        run(from.ny, [&](int j) {
            float* into = to.row(j);
            std::fill_n(into, from.nx, 0.f);
            for (int k = -ry; k <= ry; ++k) {
                const float w = ky[k + ry];
                const float* f = room.row(room.line(j + k));
                for (int i = 0; i < from.nx; ++i) into[i] += w * f[i];
            }
        });
    }

    // No steeper than `most` anywhere, half by cutting off and half by filling in.
    void ease(Sheet& s, float texelX, float texelY, float most) {
        const float dx = most * texelX, dy = most * texelY, slant = std::hypot(dx, dy);
        constexpr int kBlock = 256, kReach = 48;// columns at a time, and those beside them that may still count
        std::vector<std::vector<float>> made(static_cast<std::size_t>((s.nx + kBlock - 1) / kBlock));
        run(static_cast<int>(made.size()), [&](int block) {
            const int first = block * kBlock, own = std::min(kBlock, s.nx - first), n = own + 2 * kReach;
            made[block].assign(static_cast<std::size_t>(own) * s.ny, 0.f);
            std::vector<float> v(static_cast<std::size_t>(n) * s.ny);
            for (const float sign : {1.f, -1.f}) {
                for (int j = 0; j < s.ny; ++j) {
                    for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(j) * n + i] = sign * s.row(j)[s.column(first + i - kReach)];
                }
                const auto lower = [&](int from, int to, int step) {
                    for (int j = from; j != to; j += step) {
                        float* row = &v[static_cast<std::size_t>(j) * n];
                        if (j != from) {
                            const float* last = row - step * n;
                            for (int i = 1; i + 1 < n; ++i) row[i] = std::min({row[i], last[i] + dy, last[i - 1] + slant, last[i + 1] + slant});
                        }
                        for (int i = 1; i < n; ++i) row[i] = std::min(row[i], row[i - 1] + dx);
                        for (int i = n - 1; i > 0; --i) row[i - 1] = std::min(row[i - 1], row[i] + dx);
                    }
                };
                lower(0, s.ny, 1);
                lower(s.ny - 1, -1, -1);
                const float share = sign > 0.f ? 0.55f : -0.45f;
                for (int j = 0; j < s.ny; ++j) {
                    for (int i = 0; i < own; ++i) made[block][static_cast<std::size_t>(j) * own + i] += share * v[static_cast<std::size_t>(j) * n + kReach + i];
                }
            }
        }, 1);
        run(s.ny, [&](int j) {
            for (std::size_t block = 0; block < made.size(); ++block) {
                const std::size_t own = made[block].size() / static_cast<std::size_t>(s.ny);
                std::copy_n(&made[block][static_cast<std::size_t>(j) * own], own, s.row(j) + block * kBlock);
            }
        });
    }

    // Something that has run down from a place: a stripe of so many metres, wandering, wider and fainter as it goes.
    struct Stripe {
        float x, y, length, width, strength, wander;
        int way = 1;// along the rows' numbers, or against them
    };
    void draw(Sheet& to, const Stripe& s, float texelX, float texelY, math::Rng& rng) {
        const int steps = std::max(2, static_cast<int>(s.length / texelY));
        const float drift = 0.06f * rng.nextGaussian(), phase = rng.nextFloat(0.f, math::TWO_PI);
        float x = s.x;
        const float stagger = 0.12f * s.wander * std::sqrt(0.05f * texelY);
        for (int k = 0; k < steps; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(steps - 1);
            x += stagger * rng.nextGaussian() + drift * texelY;
            const int j = static_cast<int>((s.y + static_cast<float>(s.way * k) * texelY) / texelY);
            if (j < 0 || j >= to.ny) continue;
            const float half = 0.5f * s.width * (1.f + 0.5f * t) / texelX, at = x / texelX;
            const float strength = s.strength * (1.f - 0.55f * t * t) * (0.88f + 0.12f * std::sin(static_cast<float>(k) * texelY * 5.f + phase)) * smooth(0.f, 0.04f, t);
            for (int i = static_cast<int>(std::floor(at - half)) - 1; i <= static_cast<int>(std::ceil(at + half)) + 1; ++i) {
                if (!to.isRing && (i < 0 || i >= to.nx)) continue;
                const float cover = std::clamp(half + 0.5f - std::abs(static_cast<float>(i) + 0.5f - at), 0.f, 1.f);
                float& v = to.row(j)[to.column(i)];
                v = std::max(v, strength * cover);
            }
        }
    }

    std::shared_ptr<Texture> texture(std::vector<unsigned char> px, int nx, int ny, bool srgb, bool ring) {
        auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(nx), static_cast<unsigned int>(ny));
        texgen::finishTexture(t, srgb, false, 8);
        if (!srgb) t->colorSpace = ColorSpace::Linear;
        if (ring) t->wrapS = TextureWrapping::Repeat;
        return t;
    }

    // Which way a surface faces that stands `out` metres from where it is drawn, toward the eye.
    std::shared_ptr<Texture> facing(const Sheet& out, float texelX, float texelY) {
        std::vector<unsigned char> px(out.v.size() * 4, 255);
        run(out.ny, [&](int j) {
            const float *up = out.row(out.line(j + 1)), *down = out.row(out.line(j - 1)), *own = out.row(j);
            for (int i = 0; i < out.nx; ++i) {
                const float dx = 0.5f * (own[out.column(i - 1)] - own[out.column(i + 1)]) / texelX, dy = 0.5f * (down[i] - up[i]) / texelY;
                const float l = 1.f / std::sqrt(dx * dx + dy * dy + 1.f);
                unsigned char* p = &px[4 * (static_cast<std::size_t>(j) * out.nx + i)];
                p[0] = noise::toByte(0.5f + 0.5f * dx * l);
                p[1] = noise::toByte(0.5f + 0.5f * dy * l);
                p[2] = noise::toByte(0.5f + 0.5f * l);
            }
        });
        return texture(std::move(px), out.nx, out.ny, false, out.isRing);
    }

    // Several of them along one y, for all texels of a row.
    template<class... Noise>
    auto along(const Sheet& s, float texel, float y, const Noise&... of) { return std::tuple{of.row(y, 0.5f * texel, texel, s.nx)...}; }

    float line(float off, float wide) { return std::exp(-off * off / (wide * wide)); }

    // The boards of a form, one over the other, their lengths along x.
    class Boards {

        struct Course {
            float from, high;
            std::vector<float> joints, tones, stands;
        };

    public:
        struct At {
            float joint;// how much of the picture's point is one between two boards
            float tone, stand;
        };
        // One height of them. The places are asked for from the left to the right.
        class Row {

        public:
            Row(const Boards& of, float y) {
                std::size_t i = 0;
                while (i + 1 < of.courses_.size() && of.courses_[i + 1].from <= y) ++i;
                course_ = &of.courses_[i];
                seam_ = line(std::min(y - course_->from, course_->from + course_->high - y), 0.007f);
            }
            At operator()(float x) {
                const auto& j = course_->joints;
                while (board_ + 1 < j.size() && j[board_ + 1] <= x) ++board_;
                const float butt = std::min(x - j[board_], (board_ + 1 < j.size() ? j[board_ + 1] : 1e3f) - x);
                return {std::max(seam_, 0.8f * line(butt, 0.007f)), course_->tones[board_], course_->stands[board_]};
            }

        private:
            const Course* course_;
            float seam_;
            std::size_t board_ = 0;
        };

        Boards(math::Rng& rng, float width, float height) {

            for (float at = 0.f; at < height;) {
                Course c{at, rng.nextFloat(0.115f, 0.15f), {}, {}, {}};
                for (float s = rng.nextFloat(-3.f, 0.f); s < width; s += rng.nextFloat(2.2f, 4.6f)) {
                    c.joints.push_back(s);
                    c.tones.push_back(rng.nextGaussian());
                    c.stands.push_back(rng.nextGaussian());
                }
                at += c.high;
                courses_.push_back(std::move(c));
            }
        }

    private:
        std::vector<Course> courses_;
    };

    // Between the texels of what is nx round and ny high.
    float read(const std::vector<float>& of, int nx, int ny, float u, float v) {
        u = u * static_cast<float>(nx) - 0.5f;
        v = std::clamp(v * static_cast<float>(ny) - 0.5f, 0.f, static_cast<float>(ny) - 1.001f);
        const float fu = std::floor(u), fv = std::floor(v), a = u - fu, b = v - fv;
        const auto column = [&](int i) { return ((i % nx) + nx) % nx; };
        const int i0 = column(static_cast<int>(fu)), i1 = column(static_cast<int>(fu) + 1);
        const float *p = &of[static_cast<std::size_t>(fv) * nx], *q = p + nx;
        return (p[i0] * (1.f - a) + p[i1] * a) * (1.f - b) + (q[i0] * (1.f - a) + q[i1] * a) * b;
    }

    constexpr Rgb kDirt{0.040f, 0.040f, 0.036f}, kLime{0.44f, 0.425f, 0.38f}, kMud{0.082f, 0.072f, 0.058f};

}// namespace

float RockSheet::at(const std::vector<float>& of, float x, float y) const { return read(of, along, round, x / length, y / girth); }


RockSheet terrain::makeRock(float length, float girth, const TunnelShape& shape, const TunnelOptions& options) {

    RockSheet out;
    out.length = length;
    out.girth = girth;
    out.round = 768;
    out.along = std::clamp(4 * static_cast<int>(std::ceil(length / 0.027f / 4.f)), 256, 4096);
    const int nx = out.along, ny = out.round;
    const float tx = length / static_cast<float>(nx), ty = girth / static_cast<float>(ny), mid = 0.5f * girth;

    math::Rng rng(options.seed * 7919u + 17u);
    const auto noise = [&](float alongX, float alongY, int octaves = 1) { return RepeatingNoise(rng.nextUint(), length, girth, alongX, alongY, octaves); };
    const auto facets = [&](const Facets::Look& look) { return Facets(rng.nextUint(), length, girth, look); };
    const auto x = [&](int i) { return (static_cast<float>(i) + 0.5f) * tx; };
    const auto y = [&](int j) { return (static_cast<float>(j) + 0.5f) * ty; };
    const auto toCrown = [&](float at) { return 1.f - std::abs(at - mid) / mid; };// 0 at the feet
    const auto overRoad = [&](float at) { return shape.centre + shape.radius * std::cos((at - mid) / shape.radius); };

    // The rock's layers climb along the tunnel, and come out where they went in.
    const float climb = std::max(1.f, std::round(length * 0.42f / girth)) * girth / length, lay = std::atan(climb);

    // ── how it broke ────────────────────────────────────────────────────────
    // Round by round: the holes of each are drilled a little outwards, so the next one begins with a step back in.
    std::vector<float> cuts{0.f}, wide;
    while (cuts.back() < length) cuts.push_back(cuts.back() + rng.nextFloat(2.9f, 4.3f));
    for (const float k = length / cuts.back(); auto& c : cuts) c *= k;
    for (std::size_t i = 0; i + 1 < cuts.size(); ++i) wide.push_back(rng.nextFloat(0.12f, 0.34f));

    Sheet rock(nx, ny, true), joint = rock, tone = rock, room = rock;
    {
        const auto wanders = noise(40.f, 1.6f, 3), bentX = noise(0.7f, 0.7f, 3), bentY = noise(0.7f, 0.7f, 3);
        const auto larges = noise(7.5f, 7.5f, 2), middles = noise(2.8f, 2.8f, 2), smalls = noise(0.30f, 0.30f, 2);
        const auto hollows = facets({2.3f, 0.17f, 0.05f, 1.5f, lay}), slabs = facets({1.25f, 0.30f, 0.05f, 1.7f, lay}), blocks = facets({0.46f, 0.34f, 0.022f, 1.6f, lay + 0.2f}), chips = facets({0.17f, 0.30f, 0.007f, 1.5f, lay - 0.3f});
        run(ny, [&](int j) {
            const float py = y(j);
            const auto [wander, wx, wy, large, middle, small] = along(rock, tx, py, wanders, bentX, bentY, larges, middles, smalls);
            Facets::Reader hollow(hollows), slab(slabs), block(blocks), chip(chips);
            for (int i = 0; i < nx; ++i) {
                const float px = x(i), dx = 0.05f * wx[i], dy = 0.05f * wy[i];
                const float s = std::fmod(px + 0.3f * wander[i] + length, length);
                const auto next = std::upper_bound(cuts.begin(), cuts.end(), s) - cuts.begin();
                const auto k = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(next - 1, 0, static_cast<std::ptrdiff_t>(wide.size()) - 1));
                const float into = std::clamp((s - cuts[k]) / (cuts[k + 1] - cuts[k]), 0.f, 1.f);
                const auto h = hollow(px + dx, py + dy), a = slab(px + dx, py + dy), b = block(px + 0.6f * dx, py + 0.6f * dy), c = chip(px + 0.3f * dx, py + 0.3f * dy);
                // Sharp edges, and now and then a hollow one.
                rock.row(j)[i] = wide[k] * (std::pow(into, 0.8f) - 0.45f) + 0.12f * large[i] + 0.05f * middle[i] + 0.005f * small[i] - h.height + a.height + b.height + c.height;
                joint.row(j)[i] = std::exp(-h.edge * h.edge / (0.012f * 0.012f));
                tone.row(j)[i] = 0.55f * a.tone + 0.45f * b.tone;
            }
        });
        double middleOf = 0;
        for (const float v : rock.v) middleOf += v;
        const auto off = static_cast<float>(middleOf / static_cast<double>(rock.v.size()));
        for (float& v : rock.v) v -= off;
    }

    // Halves of the outermost drill holes are left where it broke cleanly along them.
    {
        Sheet pipe(nx, ny, true), clean(nx, ny, true);
        for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
            for (float at = 0.5f; at < girth - 0.4f; at += 0.72f) {
                if (rng.nextFloat() > 0.36f) continue;
                const float middle = at + 0.10f * rng.nextGaussian(), long_ = cuts[k + 1] - cuts[k], from = rng.nextFloat(0.f, 0.55f), to = std::min(from + rng.nextFloat(0.25f, 0.95f), 1.f);
                const int i0 = static_cast<int>((cuts[k] + from * long_) / tx), i1 = static_cast<int>((cuts[k] + to * long_) / tx);
                const int j0 = std::max(static_cast<int>((middle - 0.18f) / ty), 0), j1 = std::min(static_cast<int>((middle + 0.18f) / ty), ny - 1);
                for (int j = j0; j <= j1; ++j) {
                    const float d = y(j) - middle, deep = 0.034f * std::sqrt(std::max(1.f - d * d / (0.036f * 0.036f), 0.f)), near = std::exp(-d * d / (0.085f * 0.085f));
                    for (int i = i0; i < i1; ++i) {
                        const float end = std::min(smooth(0.f, 0.4f, static_cast<float>(i - i0) * tx), smooth(0.f, 0.2f, static_cast<float>(i1 - i) * tx));
                        float &p = pipe.row(j)[pipe.column(i)], &q = clean.row(j)[clean.column(i)];
                        p = std::max(p, deep * end);
                        q = std::max(q, near * end);
                    }
                }
            }
        }
        Sheet soft(nx, ny, true);
        blur(rock, soft, room, 0.10f / tx, 0.10f / ty);
        for (std::size_t i = 0; i < rock.v.size(); ++i) rock.v[i] += (soft.v[i] - rock.v[i]) * 0.8f * clean.v[i] + pipe.v[i];
    }

    // ── sprayed concrete ────────────────────────────────────────────────────
    // Over the crown, and down the walls where the rock was loose.
    Sheet over(nx, ny, true), sprayed = over, stand = over;
    {
        const auto loose = noise(17.f, 1000.f).row(0.f, 0.5f * tx, tx, nx);
        const auto patches = noise(5.5f, 3.2f, 3), torn = noise(0.35f, 0.35f, 2), lumpy = noise(0.42f, 0.42f, 2), wavy = noise(1.6f, 1.6f);
        run(ny, [&](int j) {
            const auto [patch, ragged] = along(over, tx, y(j), patches, torn);
            for (int i = 0; i < nx; ++i) over.row(j)[i] = 0.62f * loose[i] + 1.15f * (toCrown(y(j)) - 0.52f) + 0.34f * patch[i] + 0.05f * ragged[i];
        });
        std::vector<float> some;
        for (std::size_t i = 0; i < over.v.size(); i += 97) some.push_back(over.v[i]);
        const float share = std::clamp(options.concrete, 0.f, 1.f);
        const auto place = some.begin() + static_cast<std::ptrdiff_t>((1.f - share) * static_cast<float>(some.size() - 1));
        std::nth_element(some.begin(), place, some.end());
        const float least = share <= 0.f ? 1e3f : share >= 1.f ? -1e3f : *place;
        Sheet soft(nx, ny, true);
        blur(rock, soft, room, 0.20f / tx, 0.20f / ty);
        run(ny, [&](int j) {
            const auto [lumps, waves] = along(over, tx, y(j), lumpy, wavy);
            for (int i = 0; i < nx; ++i) {
                float &o = over.row(j)[i], &on = sprayed.row(j)[i];
                o -= least;
                on = smooth(-0.045f, 0.045f, o);
                const float skin = 0.8f * soft.row(j)[i] - 0.035f - 0.045f * smooth(-0.02f, 0.55f, o) + 0.013f * lumps[i] + 0.030f * waves[i];
                // Out of the free profile, and no further into the hill than it had to be.
                float back = 0.33f + mix(rock.row(j)[i], skin, on);
                if (back < 0.14f) back = 0.14f * std::exp((back - 0.14f) / 0.14f);
                if (back > 0.55f) back = 0.55f + 0.20f * std::tanh((back - 0.55f) / 0.20f);
                stand.row(j)[i] = back;
            }
        });
        ease(stand, tx, ty, 1.3f);
    }
    Sheet meshed(nx, ny, true);
    blur(stand, meshed, room, 0.11f / tx, 0.11f / ty);

    // ── where water comes, and what it leaves ───────────────────────────────
    Sheet flow(nx, ny, true), lime = flow, black = flow, rust = flow;
    {
        const float wet = std::clamp(options.wet, 0.f, 1.f);
        const auto stripe = [&](Sheet& on, Stripe s) {// its length is a share of the way down
            s.length *= mid - std::abs(s.y - mid);
            s.way = s.y < mid ? -1 : 1;
            draw(on, s, tx, ty, rng);
        };
        const auto side = [&]() { return rng.nextFloat() < 0.5f ? -1.f : 1.f; };
        for (int k = 0, n = static_cast<int>(length * 0.65f * wet); k < n; ++k) {// a stretch of wall that weeps, with threads beside it
            const float s = rng.nextFloat(0.f, length), way = side(), w = mid + way * rng.nextFloat(0.2f, 0.62f * mid), broad = std::exp(-0.35f + 0.55f * rng.nextGaussian()), share = rng.nextFloat(0.85f, 1.05f);
            const auto beside = [&](float spread, float up) { return std::pair{s + spread * broad * rng.nextGaussian(), w + up * rng.nextGaussian()}; };
            for (int i = 0, m = static_cast<int>(6.f + 16.f * broad); i < m; ++i) {
                const auto [a, b] = beside(0.5f, 0.25f);
                stripe(flow, {a, b, share * rng.nextFloat(0.6f, 1.05f), rng.nextFloat(0.03f, 0.17f), rng.nextFloat(0.6f, 1.f), 1.f});
            }
            for (int i = 0, m = rng.nextInt(0, 8); i < m; ++i) {
                const auto [a, b] = beside(0.6f, 0.2f);
                stripe(lime, {a, b, share * rng.nextFloat(0.15f, 0.95f), rng.nextFloat(0.022f, 0.075f), rng.nextFloat(0.45f, 1.f), 0.7f});
            }
            for (int i = 0, m = rng.nextInt(1, 6); i < m; ++i) {
                const auto [a, b] = beside(0.7f, 0.2f);
                stripe(black, {a, b, share * rng.nextFloat(0.5f, 1.05f), rng.nextFloat(0.05f, 0.22f), rng.nextFloat(0.4f, 0.95f), 0.9f});
            }
            if (rng.nextFloat() > 0.35f) continue;
            for (int i = 0, m = rng.nextInt(2, 5); i < m; ++i) {
                const auto [a, b] = beside(0.4f, 0.2f);
                stripe(rust, {a, b, share * rng.nextFloat(0.3f, 0.9f), rng.nextFloat(0.03f, 0.10f), rng.nextFloat(0.4f, 0.9f), 0.7f});
            }
        }
        for (int k = 0, n = static_cast<int>(length * 3.7f * wet); k < n; ++k) {// single threads
            const int what = rng.nextInt(0, 3);
            const float s = rng.nextFloat(0.f, length), way = side(), w = mid + way * rng.nextFloat(0.1f, 0.7f * mid);
            stripe(what == 0 ? flow : what == 1 ? lime : black, {s, w, rng.nextFloat(0.2f, 1.f), rng.nextFloat(0.02f, 0.06f), rng.nextFloat(0.3f, 0.9f), 1.f});
        }
        for (Sheet* of : {&flow, &lime, &black, &rust}) blur(*of, *of, room, 0.9f, 1.6f);
        const auto threads = noise(0.11f, 2.6f, 2), damps = noise(1.2f, 0.3f, 2);
        const auto where = noise(6.f, 1000.f).row(0.f, 0.5f * tx, tx, nx);
        run(ny, [&](int j) {
            const auto [torn, damp] = along(flow, tx, y(j), threads, damps);
            for (int i = 0; i < nx; ++i) {
                const float t = 0.5f + 0.5f * std::tanh(1.6f * torn[i]);
                float &f = flow.row(j)[i], &l = lime.row(j)[i], &b = black.row(j)[i], &r = rust.row(j)[i];
                f = smooth(0.10f, 0.62f, f * (0.55f + 0.6f * t) + (f > 0.f ? 1.3f * (meshed.row(j)[i] - stand.row(j)[i]) : 0.f));
                l = smooth(0.16f, 0.70f, l * (0.40f + 0.85f * t)) * (1.f - 0.55f * f);
                b *= 0.35f + 0.65f * t;
                r *= 0.4f + 0.6f * t;
                // The foot of the walls stands wet in places.
                const float foot = smooth(0.55f, 0.05f, overRoad(y(j)) + 0.10f * damp[i]);
                f = std::max(f, 0.85f * foot * smooth(1.f - 2.5f * wet, 2.2f - 2.5f * wet, where[i]));
            }
        });
    }

    // ── its colours ─────────────────────────────────────────────────────────
    {
        Sheet far(nx / 4, ny / 4, true), way = far;
        run(far.ny, [&](int j) {
            for (int i = 0; i < far.nx; ++i) far.row(j)[i] = meshed.row(4 * j + 2)[4 * i + 2];
        });
        blur(far, far, way, 0.385f / (4.f * tx), 0.385f / (4.f * ty));
        const auto streak = noise(9.f, 0.9f, 3), bends = noise(3.f, 3.f, 2), clouds = noise(2.1f, 2.1f, 3), warmth = noise(9.f, 5.f), veinsBent = noise(2.6f, 2.6f, 3), veinsHere = noise(2.4f, 2.4f), gaping = noise(2.6f, 2.6f, 3);
        const auto pales = noise(2.6f, 2.6f, 3), mottles = noise(0.5f, 0.5f, 2), broads = noise(3.3f, 6.f), smokes = noise(12.f, 4.f), dusts = noise(0.7f, 0.7f, 2), muds = noise(0.4f, 0.4f, 2), feet = noise(2.f, 0.5f, 3), waxes = noise(0.15f, 1.2f, 2);
        const float layers = std::round(girth * 5.3f / math::TWO_PI) * math::TWO_PI / girth, veins = std::max(1.f, std::round(girth / 3.4f)) / girth;
        std::vector<unsigned char> colour(static_cast<std::size_t>(nx) * ny * 4, 255);
        run(ny, [&](int j) {
            const float py = y(j), up = toCrown(py), high = overRoad(py);
            const auto [bent, cloud, warm, veinBent, veinHere, gape] = along(stand, tx, py, bends, clouds, warmth, veinsBent, veinsHere, gaping);
            std::vector<float> streaks(static_cast<std::size_t>(nx / 4) + 1);// they change slowly this way
            for (int k = 0; k <= nx / 4; ++k) streaks[k] = streak(x(4 * k), py - climb * x(4 * k));
            const auto [pale, mottle, broad, smoke, dusty, muddy, foot, wax] = along(stand, tx, py, pales, mottles, broads, smokes, dusts, muds, feet, waxes);
            for (int i = 0; i < nx; ++i) {
                const float px = x(i), across = py - climb * px, on = sprayed.row(j)[i], own = stand.row(j)[i];
                const float t = tone.row(j)[i];
                const float band = std::tanh(0.75f * mix(streaks[i / 4], streaks[i / 4 + 1], 0.25f * static_cast<float>(i % 4)) + 1.2f * std::sin(layers * across + 1.6f * bent[i]));
                Rgb c{0.172f, 0.163f, 0.150f};
                times(c, std::clamp(1.f + 0.20f * band + 0.17f * t + 0.16f * cloud[i], 0.35f, 2.2f));
                Rgb red{0.205f, 0.168f, 0.143f};
                times(red, std::clamp(1.f + 0.22f * t, 0.5f, 1.8f));
                toward(c, red, 0.55f * smooth(0.5f, 1.6f, warm[i] + 0.5f * band));
                const float v = across * veins + 0.18f * veinBent[i], off = (v - std::round(v)) / veins;
                toward(c, {0.36f, 0.34f, 0.31f}, 0.75f * std::exp(-off * off / (0.028f * 0.028f)) * smooth(0.2f, 0.9f, veinHere[i]));
                times(c, 1.f - 0.6f * joint.row(j)[i] * smooth(-0.2f, 0.8f, gape[i]));// open here and there

                Rgb grey{0.300f, 0.290f, 0.268f};
                times(grey, std::clamp(1.f + 0.13f * pale[i] + 0.10f * mottle[i] + 0.10f * std::tanh(2.f * broad[i]), 0.4f, 1.8f) * (1.f - 0.45f * std::exp(-over.row(j)[i] * over.row(j)[i] / (0.035f * 0.035f))));
                toward(c, grey, on);

                // Hollows are dark. `own` is how far back it stands, so what stands out is nearer than its surroundings.
                const float hollow = own - meshed.row(j)[i], wider = own - read(far.v, far.nx, far.ny, px / length, py / girth);
                times(c, std::clamp(1.f - 2.4f * std::clamp(hollow, -0.05f, 0.3f) - 0.85f * std::clamp(wider, -0.25f, 0.5f), 0.30f, 1.22f));
                times(c, 1.f - 0.55f * (0.62f * smooth(0.70f, 0.98f, up) + 0.30f * smooth(0.2f, 0.8f, up) * (0.5f + 0.5f * std::tanh(smoke[i]))));
                const float wet = flow.row(j)[i], l = lime.row(j)[i];
                // Dust lies on what faces up.
                const float ledge = 0.5f * (stand.at(i, j + 1) - stand.at(i, j - 1)) / ty * (py < mid ? 1.f : -1.f);
                toward(c, {0.150f, 0.134f, 0.112f}, 0.45f * smooth(0.12f, 0.75f, 0.8f * ledge + 0.15f + 0.25f * dusty[i]) * (1.f - wet) * smooth(0.95f, 0.3f, up));
                Rgb mud{0.098f, 0.083f, 0.066f};
                times(mud, 1.f + 0.2f * muddy[i]);
                toward(c, mud, 0.72f * smooth(1.15f, 0.05f, high + 0.20f * foot[i]));
                toward(c, {0.022f, 0.021f, 0.020f}, 0.78f * std::min(black.row(j)[i], 1.f));
                toward(c, {0.155f, 0.066f, 0.024f}, 0.75f * std::min(rust.row(j)[i], 1.f));
                const float k = 1.f + 0.10f * wax[i];
                toward(c, {0.47f * k, 0.445f * k, 0.385f * k}, 0.88f * l);
                times(c, 1.f - 0.58f * wet * (1.f - 0.4f * l));
                unsigned char* to = &colour[4 * (static_cast<std::size_t>(j) * nx + i)];
                for (int n = 0; n < 3; ++n) to[n] = coded(std::clamp(c[n], 0.008f, 0.62f));
            }
        });
        out.colour = texture(std::move(colour), nx, ny, true, true);
    }

    // Half as fine: how much there is of each, and how rough that is.
    {
        const int mx = nx / 2, my = ny / 2;
        std::vector<unsigned char> shares(static_cast<std::size_t>(mx) * my * 4), gloss(shares.size(), 255);
        run(my, [&](int j) {
            for (int i = 0; i < mx; ++i) {
                const auto mean = [&](const Sheet& s) { return 0.25f * (s.at(2 * i, 2 * j) + s.at(2 * i + 1, 2 * j) + s.at(2 * i, 2 * j + 1) + s.at(2 * i + 1, 2 * j + 1)); };
                // A little is left of the dry, by which GLRenderer knows what is under the water.
                const float on = mean(sprayed), wet = 0.9f * std::min(mean(flow) + 0.35f * mean(lime), 1.f);
                const std::size_t at = 4 * (static_cast<std::size_t>(j) * mx + i);
                shares[at] = noise::toByte((1.f - on) * (1.f - wet));
                shares[at + 1] = noise::toByte(on * (1.f - wet));
                shares[at + 2] = noise::toByte((1.f - on) * wet);
                shares[at + 3] = noise::toByte(on * wet);
                gloss[at] = gloss[at + 1] = gloss[at + 2] = noise::toByte(1.f - 0.7f * wet);
            }
        });
        out.shares = texture(std::move(shares), mx, my, false, true);
        out.gloss = texture(std::move(gloss), mx, my, false, true);
    }

    // What the mesh leaves out.
    Sheet rest(nx, ny, true);
    for (std::size_t i = 0; i < rest.v.size(); ++i) rest.v[i] = meshed.v[i] - stand.v[i];
    out.relief = facing(rest, tx, ty);
    out.back = meshed.v;
    out.sprayed = sprayed.v;
    return out;
}

CastFace terrain::makeRim(float width, float girth, const TunnelShape& shape, const TunnelOptions& options) {

    constexpr int nx = 96, ny = 2048;
    const float tx = width / nx, ty = girth / ny, mid = 0.5f * girth;
    math::Rng rng(options.seed * 104729u + 5u);
    const auto noise = [&](float alongX, float alongY, int octaves = 1) { return RepeatingNoise(rng.nextUint(), width, girth, alongX, alongY, octaves); };
    const float part = girth / (2.f * std::round(0.5f * girth / 1.3f) + 1.f);// of its form, one of them over the road

    Sheet dark(nx, ny, false), lime = dark, out = dark;
    for (int k = 0, n = static_cast<int>(girth * (2.f + 5.f * std::clamp(options.wet, 0.f, 1.f))); k < n; ++k) {
        const float side = rng.nextFloat() < 0.5f ? -1.f : 1.f, w = mid + side * rng.nextFloat(0.02f, 0.9f) * mid;
        const bool isPale = rng.nextFloat() < 0.3f;
        draw(isPale ? lime : dark, {rng.nextFloat(0.f, width), w, std::exp(-0.4f + 0.7f * rng.nextGaussian()), rng.nextFloat(0.015f, isPale ? 0.05f : 0.09f), rng.nextFloat(0.3f, 0.9f), 0.25f, side < 0.f ? -1 : 1}, tx, ty, rng);
    }
    blur(dark, dark, out, 1.f, 2.f);
    blur(lime, lime, out, 0.9f, 2.f);

    const auto clouds = noise(1.2f, 1.7f, 3), mottles = noise(0.12f, 0.12f, 3), threads = noise(0.05f, 0.9f, 2), greens = noise(0.06f, 0.07f, 3), greenPlaces = noise(0.6f, 1.1f, 2);
    std::vector<float> tones(static_cast<std::size_t>(std::lround(girth / part)) + 1);
    for (float& v : tones) v = rng.nextGaussian();
    std::vector<unsigned char> colour(static_cast<std::size_t>(nx) * ny * 4, 255), gloss(colour.size(), 255);
    run(ny, [&](int j) {
        const float py = (static_cast<float>(j) + 0.5f) * ty, joint = py - part * std::round(py / part), high = shape.centre + shape.radius * std::cos((py - mid) / shape.radius);
        const float tone = tones[static_cast<std::size_t>(py / part)];
        const auto [cloud, mottle, torn, green, greenHere] = along(out, tx, py, clouds, mottles, threads, greens, greenPlaces);
        for (int i = 0; i < nx; ++i) {
            const float m = mottle[i], t = 0.5f + 0.5f * std::tanh(1.5f * torn[i]);
            Rgb k{0.395f, 0.385f, 0.352f};
            times(k, (1.f + 0.035f * tone + 0.07f * cloud[i] + 0.045f * m) * (1.f - 0.5f * line(joint, 0.008f)));
            const float d = dark.row(j)[i] * (0.4f + 0.6f * t), l = smooth(0.12f, 0.75f, lime.row(j)[i] * (0.55f + 0.6f * t));
            toward(k, {0.105f, 0.103f, 0.092f}, 0.55f * std::min(d, 1.f));
            toward(k, {0.60f, 0.585f, 0.54f}, 0.5f * l);
            // Darker where grass and splashes reach.
            const float low = smooth(1.0f, 0.05f, high + 0.12f * m), moss = smooth(0.8f, 2.1f, green[i] + 0.6f * greenHere[i] + 1.1f * low) * 0.7f;
            toward(k, kMud, 0.42f * low);
            toward(k, {0.075f, 0.082f, 0.040f}, 0.7f * moss);
            const std::size_t at = 4 * (static_cast<std::size_t>(j) * nx + i);
            for (int n = 0; n < 3; ++n) colour[at + n] = coded(std::clamp(k[n], 0.01f, 0.65f));
            gloss[at] = gloss[at + 1] = gloss[at + 2] = noise::toByte(std::clamp(1.f - 0.25f * d, 0.f, 1.f));
            out.row(j)[i] = 0.0012f * tone + 0.0007f * m - 0.005f * line(joint, 0.007f) + 0.006f * moss;
        }
    });
    CastFace made;
    made.colour = texture(std::move(colour), nx, ny, true, false);
    made.gloss = texture(std::move(gloss), nx, ny, false, false);
    made.relief = facing(out, tx, ty);
    return made;
}

CastFace terrain::makeBarrel(float length, float girth, const TunnelShape& shape, const TunnelOptions& options) {

    const int nx = std::clamp(4 * static_cast<int>(std::ceil(length / 0.012f / 4.f)), 64, 1024), ny = 1536;
    const float tx = length / static_cast<float>(nx), ty = girth / static_cast<float>(ny), mid = 0.5f * girth;
    math::Rng rng(options.seed * 7841u + 3u);
    const auto noise = [&](float alongX, float alongY, int octaves = 1) { return RepeatingNoise(rng.nextUint(), length, girth, alongX, alongY, octaves); };
    const Boards boards(rng, length, girth);
    constexpr float kRing = 2.4f;// from one setting of the form to the next

    // Down both sides, out of the joints and here and there between them.
    Sheet dark(nx, ny, false), lime = dark, out = dark;
    const float wet = std::clamp(options.wet, 0.f, 1.f);
    for (int k = 0, n = static_cast<int>(length * (5.f + 22.f * wet)); k < n; ++k) {
        const bool isPale = rng.nextFloat() < 0.38f, isJoint = rng.nextFloat() < 0.6f;
        const float joint = kRing * std::max(1.f, std::round(rng.nextFloat(0.5f, length / kRing - 0.5f)));
        const float s = isJoint ? joint + 0.05f * rng.nextGaussian() : rng.nextFloat(0.f, length), side = rng.nextFloat() < 0.5f ? -1.f : 1.f;
        const float w = mid + side * rng.nextFloat(0.03f, 0.75f) * mid, down = (mid - std::abs(w - mid)) * std::min(std::exp(-0.9f + 0.6f * rng.nextGaussian()), 1.f);
        draw(isPale ? lime : dark, {s, w, down, isPale ? rng.nextFloat(0.02f, 0.07f) : rng.nextFloat(0.03f, 0.16f), rng.nextFloat(0.3f, 1.f), 0.3f, side < 0.f ? -1 : 1}, tx, ty, rng);
    }
    blur(dark, dark, out, 1.f, 2.f);
    blur(lime, lime, out, 0.9f, 2.f);

    const auto clouds = noise(2.6f, 1.6f, 3), mottles = noise(0.45f, 0.35f, 3), grains = noise(0.6f, 0.012f), threads = noise(0.06f, 2.4f, 2), smokes = noise(1.6f, 0.9f, 3), splashes = noise(0.8f, 0.4f, 3);
    std::vector<unsigned char> colour(static_cast<std::size_t>(nx) * ny * 4, 255), gloss(colour.size(), 255);
    run(ny, [&](int j) {
        const float py = (static_cast<float>(j) + 0.5f) * ty, high = shape.centre + shape.radius * std::cos((py - mid) / shape.radius);
        Boards::Row board(boards, py);
        const auto [cloud, mottle, grain, torn, smoke, splash] = along(out, tx, py, clouds, mottles, grains, threads, smokes, splashes);
        for (int i = 0; i < nx; ++i) {
            const float px = (static_cast<float>(i) + 0.5f) * tx, ring = px - kRing * std::max(1.f, std::round(px / kRing)), t = 0.5f + 0.5f * std::tanh(1.5f * torn[i]);
            const auto b = board(px);
            Rgb k{0.205f, 0.200f, 0.186f};
            times(k, (1.f + 0.055f * b.tone + 0.07f * cloud[i] + 0.05f * mottle[i] + 0.025f * grain[i]) * (1.f - 0.26f * b.joint) * (1.f - 0.55f * line(ring, 0.011f)));
            const float d = dark.row(j)[i] * (0.5f + 0.5f * t), l = smooth(0.12f, 0.75f, lime.row(j)[i] * (0.55f + 0.6f * t));
            toward(k, kDirt, 0.72f * std::min(d, 1.f));
            toward(k, kLime, 0.66f * l);
            // Smoke in the roof, and what the wheels throw up at the feet.
            times(k, 1.f - 0.42f * smooth(0.45f * shape.crown, shape.crown, high + 0.35f * smoke[i]));
            toward(k, kMud, 0.66f * smooth(1.05f, 0.1f, high + 0.18f * splash[i]));
            const std::size_t at = 4 * (static_cast<std::size_t>(j) * nx + i);
            for (int n = 0; n < 3; ++n) colour[at + n] = coded(std::clamp(k[n], 0.01f, 0.6f));
            gloss[at] = gloss[at + 1] = gloss[at + 2] = noise::toByte(std::clamp(1.f - 0.36f * d, 0.f, 1.f));
            out.row(j)[i] = 0.0011f * b.stand + 0.0016f * b.joint + 0.0009f * mottle[i] + 0.00035f * grain[i] - 0.006f * line(ring, 0.009f);
        }
    });
    CastFace made;
    made.colour = texture(std::move(colour), nx, ny, true, false);
    made.gloss = texture(std::move(gloss), nx, ny, false, false);
    made.relief = facing(out, tx, ty);
    return made;
}
