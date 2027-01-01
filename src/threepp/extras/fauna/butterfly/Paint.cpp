
#include "Art.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

using namespace threepp::fauna::butterfly;

namespace {

    constexpr float kPi = 3.14159265358979f;
    constexpr float kPad = 0.04f;// of a wing's box, round it in the picture

    struct Box {
        P low{std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        P high{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};

        void add(const P& p, float reach = 0.f) {
            low = {std::min(low.x, p.x - reach), std::min(low.y, p.y - reach)};
            high = {std::max(high.x, p.x + reach), std::max(high.y, p.y + reach)};
        }
    };

    Box boxOf(const Wing& wing) {
        Box box;
        for (const P& p : wing.outline) box.add(p);
        const float w = (box.high.x - box.low.x) * kPad, h = (box.high.y - box.low.y) * kPad;
        box.low = {box.low.x - w, box.low.y - h};
        box.high = {box.high.x + w, box.high.y + h};
        return box;
    }

    float hash(int x, int y, int seed) {
        auto h = static_cast<std::uint32_t>(x) * 0x8da6b343u ^ static_cast<std::uint32_t>(y) * 0xd8163841u ^ static_cast<std::uint32_t>(seed) * 0xcb1ab31fu;
        h ^= h >> 13;
        h *= 0x5bd1e995u;
        h ^= h >> 15;
        return static_cast<float>(h & 0xffffffu) / 16777215.f;
    }

    float noise(float x, float y, int seed) {
        const float fx = std::floor(x), fy = std::floor(y);
        const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
        float u = x - fx, v = y - fy;
        u = u * u * (3.f - 2.f * u);
        v = v * v * (3.f - 2.f * v);
        const float a = hash(ix, iy, seed), b = hash(ix + 1, iy, seed), c = hash(ix, iy + 1, seed), d = hash(ix + 1, iy + 1, seed);
        return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
    }

    float smooth(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    std::array<float, 3> rgb(std::uint32_t hex) {
        return {static_cast<float>(hex >> 16 & 0xff) / 255.f, static_cast<float>(hex >> 8 & 0xff) / 255.f, static_cast<float>(hex & 0xff) / 255.f};
    }

    // The distance to the run of points, and how far along it the nearest place is.
    std::pair<float, float> toLine(const std::vector<P>& pts, const P& p) {
        float best = std::numeric_limits<float>::max(), along = 0.f, run = 0.f;
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            const P a = pts[i], b = pts[i + 1];
            const float dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
            const float t = len2 > 0.f ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.f, 1.f) : 0.f;
            const float ex = p.x - a.x - t * dx, ey = p.y - a.y - t * dy, d2 = ex * ex + ey * ey, len = std::sqrt(len2);
            if (d2 < best) best = d2, along = run + t * len;
            run += len;
        }
        return {std::sqrt(best), along};
    }

    // Negative outside, positive inside, the distance to the edge.
    float inside(const std::vector<P>& pts, const P& p) {
        bool in = false;
        float best = std::numeric_limits<float>::max();
        for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
            const P a = pts[i], b = pts[j];
            if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
            const float dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
            const float t = len2 > 0.f ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.f, 1.f) : 0.f;
            const float ex = p.x - a.x - t * dx, ey = p.y - a.y - t * dy;
            best = std::min(best, ex * ex + ey * ey);
        }
        return in ? std::sqrt(best) : -std::sqrt(best);
    }

    // The outline from the point nearest to `from` on to the one nearest to `to`.
    std::vector<P> stretch(const std::vector<P>& outline, const P& from, const P& to) {
        const auto nearest = [&](const P& p) {
            size_t best = 0;
            float d = std::numeric_limits<float>::max();
            for (size_t i = 0; i < outline.size(); ++i) {
                const float e = (outline[i].x - p.x) * (outline[i].x - p.x) + (outline[i].y - p.y) * (outline[i].y - p.y);
                if (e < d) d = e, best = i;
            }
            return best;
        };
        const size_t a = nearest(from), b = nearest(to);
        std::vector<P> out{outline[a]};
        for (size_t i = a; i != b;) {
            i = (i + 1) % outline.size();
            out.push_back(outline[i]);
        }
        return out;
    }

    // A saw-toothed line a way in from the run, towards the wing's middle.
    std::vector<P> teeth(const std::vector<P>& run, const P& heart, float in, float deep, float period) {
        std::vector<P> out;
        float walked = 0.f;
        const float step = std::max(period * 0.5f, 2.f);
        for (size_t i = 0; i + 1 < run.size(); ++i) {
            const P a = run[i], b = run[i + 1];
            const float dx = b.x - a.x, dy = b.y - a.y, len = std::sqrt(dx * dx + dy * dy);
            if (len <= 0.f) continue;
            float nx = -dy / len, ny = dx / len;
            if (nx * (heart.x - a.x) + ny * (heart.y - a.y) < 0.f) nx = -nx, ny = -ny;
            for (; walked < len; walked += step) {
                const float t = walked / len;
                const float off = in + (out.size() % 2 ? deep : 0.f);
                out.push_back({a.x + dx * t + nx * off, a.y + dy * t + ny * off});
            }
            walked -= len;
        }
        return out;
    }

    struct Tile {
        int size;
        Box box;
        std::vector<std::array<float, 3>> colour;
        std::vector<P> place, warp;// of each texel: where it is, and which way rough edges pull it

        Tile(const Wing& wing, int size): size(size), box(boxOf(wing)), colour(static_cast<size_t>(size) * size, {0.5f, 0.5f, 0.5f}), place(colour.size()), warp(colour.size()) {
            for (int j = 0; j < size; ++j) {
                for (int i = 0; i < size; ++i) {
                    const size_t k = static_cast<size_t>(j) * size + i;
                    const P p{box.low.x + (static_cast<float>(i) + 0.5f) / static_cast<float>(size) * (box.high.x - box.low.x),
                              box.low.y + (static_cast<float>(j) + 0.5f) / static_cast<float>(size) * (box.high.y - box.low.y)};
                    place[k] = p;
                    warp[k] = {noise(p.x / 5.f, p.y / 5.f, 11) + 0.5f * noise(p.x / 2.f, p.y / 2.f, 12) - 0.75f,
                               noise(p.x / 5.f, p.y / 5.f, 21) + 0.5f * noise(p.x / 2.f, p.y / 2.f, 22) - 0.75f};
                }
            }
        }

        // Paints the texels within `reach` of the box, as much as `cover` says of each.
        template<class Cover>
        void over(const Box& reach, const Op& op, std::uint32_t hex, Cover&& cover) {
            const auto c = rgb(hex);
            const auto texel = [&](float v, float low, float high) { return std::clamp(static_cast<int>((v - low) / (high - low) * static_cast<float>(size)), 0, size - 1); };
            const float slack = 2.f * op.rough + op.soft + 2.f;
            const int i0 = texel(reach.low.x - slack, box.low.x, box.high.x), i1 = texel(reach.high.x + slack, box.low.x, box.high.x);
            const int j0 = texel(reach.low.y - slack, box.low.y, box.high.y), j1 = texel(reach.high.y + slack, box.low.y, box.high.y);
            for (int j = j0; j <= j1; ++j) {
                for (int i = i0; i <= i1; ++i) {
                    const size_t k = static_cast<size_t>(j) * size + i;
                    const P p{place[k].x + warp[k].x * op.rough, place[k].y + warp[k].y * op.rough};
                    const float a = op.alpha * cover(p, i, j);
                    if (a <= 0.f) continue;
                    for (int n = 0; n < 3; ++n) colour[k][n] += (c[n] - colour[k][n]) * std::min(a, 1.f);
                }
            }
        }

        void paint(const Wing& wing, const Op& op, int seed) {
            Box all = box;
            switch (op.kind) {
                case Op::Fill: over(all, op, op.colour, [](const P&, int, int) { return 1.f; }); break;
                case Op::Poly: {
                    Box reach;
                    for (const P& p : op.pts) reach.add(p);
                    over(reach, op, op.colour, [&](const P& p, int, int) { return smooth(-op.soft, op.soft, inside(op.pts, p)); });
                    break;
                }
                case Op::Oval: {
                    Box reach;
                    reach.add(op.at, std::max(op.rx, op.ry));
                    const float c = std::cos(op.angle * kPi / 180.f), s = std::sin(op.angle * kPi / 180.f), least = std::min(op.rx, op.ry);
                    over(reach, op, op.colour, [&](const P& p, int, int) {
                        const float dx = p.x - op.at.x, dy = p.y - op.at.y;
                        const float u = (dx * c + dy * s) / op.rx, v = (-dx * s + dy * c) / op.ry;
                        return smooth(-op.soft, op.soft, (1.f - std::sqrt(u * u + v * v)) * least);
                    });
                    break;
                }
                case Op::Line: {
                    Box reach;
                    for (const P& p : op.pts) reach.add(p, op.width);
                    over(reach, op, op.colour, [&](const P& p, int, int) { return smooth(-op.soft, op.soft, 0.5f * op.width - toLine(op.pts, p).first); });
                    break;
                }
                case Op::Band:
                case Op::Fringe: {
                    const auto run = stretch(wing.outline, op.pts[0], op.pts[1]);
                    Box reach;
                    for (const P& p : run) reach.add(p, op.d1);
                    const auto band = [&](const P& p, bool second) {
                        const auto [d, along] = toLine(run, p);
                        if (op.kind == Op::Fringe && (std::fmod(along, op.period) >= 0.5f * op.period) != second) return 0.f;
                        const float from = op.d0 <= 0.f ? 1.f : smooth(op.d0 - op.soft, op.d0 + op.soft, d);
                        return from * smooth(-op.soft, op.soft, op.d1 - d);
                    };
                    over(reach, op, op.colour, [&](const P& p, int, int) { return band(p, false); });
                    if (op.kind == Op::Fringe) over(reach, op, op.other, [&](const P& p, int, int) { return band(p, true); });
                    break;
                }
                case Op::Zigzag: {
                    P heart{0.f, 0.f};
                    for (const P& p : wing.outline) heart.x += p.x, heart.y += p.y;
                    heart = {heart.x / static_cast<float>(wing.outline.size()), heart.y / static_cast<float>(wing.outline.size())};
                    const auto line = teeth(stretch(wing.outline, op.pts[0], op.pts[1]), heart, op.d0, op.d1, op.period);
                    if (line.size() < 2) break;
                    Box reach;
                    for (const P& p : line) reach.add(p, op.width);
                    over(reach, op, op.colour, [&](const P& p, int, int) { return smooth(-op.soft, op.soft, 0.5f * op.width - toLine(line, p).first); });
                    break;
                }
                case Op::Dust: {
                    Box reach;
                    reach.add(op.at, std::max(op.rx, op.ry));
                    over(reach, op, op.colour, [&](const P& p, int i, int j) {
                        const float u = (p.x - op.at.x) / op.rx, v = (p.y - op.at.y) / op.ry;
                        const float r = std::sqrt(u * u + v * v);
                        return hash(i, j, seed) < op.density * smooth(1.f, 0.4f, r) ? 1.f : 0.f;
                    });
                    break;
                }
                case Op::Streaks: {
                    const float c = std::cos(op.angle * kPi / 180.f), s = std::sin(op.angle * kPi / 180.f);
                    const auto grain = [&](const P& p) {
                        const float u = p.x * c + p.y * s, v = -p.x * s + p.y * c;
                        return 0.65f * noise(u / op.period, v / (0.18f * op.period), 31) + 0.35f * noise(u / (0.4f * op.period), v / (0.1f * op.period), 32);
                    };
                    over(all, op, op.colour, [&](const P& p, int, int) { return smooth(0.56f, 0.72f, grain(p)); });
                    over(all, op, op.other, [&](const P& p, int, int) { return smooth(0.44f, 0.28f, grain(p)); });
                    break;
                }
                case Op::Mottle:
                    over(all, op, op.colour, [&](const P& p, int, int) {
                        const float n = 0.65f * noise(p.x / op.period, p.y / op.period, seed) + 0.35f * noise(2.3f * p.x / op.period, 2.3f * p.y / op.period, seed + 1);
                        return smooth(op.density - 0.06f, op.density + 0.06f, n);
                    });
                    break;
            }
        }

        // The scales: no patch of a wing is one colour.
        void grain() {
            for (int j = 0; j < size; ++j) {
                for (int i = 0; i < size; ++i) {
                    const size_t k = static_cast<size_t>(j) * size + i;
                    const float g = 1.f + 0.20f * (hash(i, j, 5) - 0.5f) + 0.12f * (noise(place[k].x / 9.f, place[k].y / 9.f, 6) - 0.5f);
                    for (float& v : colour[k]) v = std::clamp(v * g, 0.f, 1.f);
                }
            }
        }
    };

}// namespace

P threepp::fauna::butterfly::atlas(const Art& art, bool hind, bool under, const P& p) {

    const Box box = boxOf(hind ? art.hind : art.fore);
    const float u = (p.x - box.low.x) / (box.high.x - box.low.x), v = (p.y - box.low.y) / (box.high.y - box.low.y);
    return {0.5f * (u + (under ? 1.f : 0.f)), 0.5f * (v + (hind ? 1.f : 0.f))};
}

std::vector<unsigned char> threepp::fauna::butterfly::paint(const Art& art, int size) {

    const int half = size / 2;
    std::vector<unsigned char> pixels(static_cast<size_t>(size) * size * 4, 255);
    threepp::ThreadPool::shared().parallelFor(0, 4, [&](int tile) {
        const bool under = tile % 2 != 0, hind = tile >= 2;
        const Wing& wing = hind ? art.hind : art.fore;
        Tile t(wing, half);
        int seed = 100 + tile;
        for (const Op& op : under ? wing.under : wing.upper) t.paint(wing, op, seed += 7);
        t.grain();
        for (int j = 0; j < half; ++j) {
            for (int i = 0; i < half; ++i) {
                const size_t at = (static_cast<size_t>(j + (hind ? half : 0)) * size + static_cast<size_t>(i + (under ? half : 0))) * 4;
                const auto& c = t.colour[static_cast<size_t>(j) * half + i];
                for (int n = 0; n < 3; ++n) pixels[at + n] = static_cast<unsigned char>(c[n] * 255.f + 0.5f);
            }
        }
    });
    return pixels;
}
