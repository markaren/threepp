#include "threepp/extras/geometry/Bake.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/BVH.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

using namespace threepp;

namespace {

    constexpr unsigned int kNone = 0xffffffffu;
    // Rows of the picture that are drawn together, and columns that are gone down together.
    constexpr int kBand = 64;
    constexpr int kColumns = 256;
    // Looking up a place mixes the four texels round it, which are nearer to it than this.
    constexpr double kNear = 1.41421356237;
    // How much of a normal map's normal is at least straight up: from the side it is all glare.
    constexpr float kUpright = 0.1f;

    template<class Fn>
    void each(std::size_t count, const Fn& fn) {
        constexpr std::size_t kBlock = 1024;
        ThreadPool::shared().parallelFor(0, static_cast<int>((count + kBlock - 1) / kBlock), [&](int b) {
            const std::size_t from = static_cast<std::size_t>(b) * kBlock, to = std::min(from + kBlock, count);
            for (std::size_t i = from; i < to; ++i) fn(i);
        });
    }

    Vector3 cross(const Vector3& a, const Vector3& b) {
        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }

    // Of length 1, or `otherwise` if it has no direction.
    Vector3 unit(const Vector3& v, const Vector3& otherwise) {
        const float l = v.length();
        return l > 1e-20f && std::isfinite(l) ? v * (1.f / l) : otherwise;
    }

    struct Point {
        double x, y;
    };
    Point operator-(const Point& a, const Point& b) { return {a.x - b.x, a.y - b.y}; }
    double dot(const Point& a, const Point& b) { return a.x * b.x + a.y * b.y; }
    double cross(const Point& a, const Point& b) { return a.x * b.y - a.y * b.x; }

    unsigned char byte(float v) { return v > 0.f ? static_cast<unsigned char>(std::min(v, 1.f) * 255.f + 0.5f) : 0; }

    float coded(float linear) { return linear <= 0.0031308f ? 12.92f * linear : 1.055f * std::pow(linear, 1.f / 2.4f) - 0.055f; }

}// namespace

struct Bake::Mesh {

    std::vector<Vector3> positions, normals;
    std::vector<unsigned int> index;

    explicit Mesh(const BufferGeometry& geometry) {
        const auto read = [&](const char* name) {
            const auto* from = geometry.getAttribute<float>(name);
            std::vector<Vector3> to(from ? static_cast<std::size_t>(from->count()) : 0);
            for (std::size_t i = 0; i < to.size(); ++i) to[i].set(from->getX(i), from->getY(i), from->getZ(i));
            return to;
        };
        positions = read("position"), normals = read("normal");
        if (positions.empty()) throw std::invalid_argument("Bake: the geometry has no positions");
        if (normals.size() != positions.size()) normals.clear();
        if (geometry.hasIndex()) index = geometry.getIndex()->array();
        else {
            index.resize(positions.size());
            std::iota(index.begin(), index.end(), 0u);
        }
        index.resize(index.size() / 3 * 3);
        if (index.empty()) throw std::invalid_argument("Bake: the geometry has no triangles");
        if (*std::max_element(index.begin(), index.end()) >= positions.size()) throw std::invalid_argument("Bake: the index has vertices that the geometry doesn't");
    }

    [[nodiscard]] Vector3 mixed(const std::vector<Vector3>& of, const Spot& s) const {
        const unsigned int* v = &index[3 * static_cast<std::size_t>(s.triangle)];
        const Vector3 a = of[v[0]];
        return a + (of[v[1]] - a) * s.b + (of[v[2]] - a) * s.c;
    }

    // Square to the triangle, and twice as long as its area.
    [[nodiscard]] Vector3 across(unsigned int triangle) const {
        const unsigned int* v = &index[3 * static_cast<std::size_t>(triangle)];
        return cross(positions[v[1]] - positions[v[0]], positions[v[2]] - positions[v[0]]);
    }

    // The way it is shaded. Without normals of its own it is as flat as its triangles.
    [[nodiscard]] Vector3 facing(const Spot& s) const {
        if (!normals.empty())
            if (const Vector3 n = unit(mixed(normals, s), {}); n.x != 0.f || n.y != 0.f || n.z != 0.f) return n;
        return unit(across(s.triangle), {0.f, 0.f, 1.f});
    }

    [[nodiscard]] std::vector<float> interpolate(const std::vector<Spot>& spots, std::span<const float> values, int channels) const {
        const auto c = static_cast<std::size_t>(std::max(channels, 0));
        if (c == 0 || values.size() != positions.size() * c)
            throw std::invalid_argument("Bake: " + std::to_string(values.size()) + " values for " + std::to_string(positions.size()) + " vertices with " + std::to_string(channels) + " each");
        std::vector<float> out(spots.size() * c);
        each(spots.size(), [&](std::size_t i) {
            const Spot& s = spots[i];
            const unsigned int* v = &index[3 * static_cast<std::size_t>(s.triangle)];
            for (std::size_t k = 0; k < c; ++k) {
                const float a = values[v[0] * c + k];
                out[i * c + k] = a + (values[v[1] * c + k] - a) * s.b + (values[v[2] * c + k] - a) * s.c;
            }
        });
        return out;
    }

    [[nodiscard]] std::vector<float> interpolate(const std::vector<Spot>& spots, const FloatBufferAttribute& values) const {
        return interpolate(spots, std::span<const float>(values.array()), values.itemSize());
    }
};

std::vector<float> Bake::Places::interpolate(std::span<const float> values, int channels) const {
    if (!mesh_) throw std::invalid_argument("Bake: a function has no vertices with values to interpolate");
    return mesh_->interpolate(spots, values, channels);
}

std::vector<float> Bake::Places::interpolate(const FloatBufferAttribute& values) const {
    if (!mesh_) throw std::invalid_argument("Bake: a function has no vertices with values to interpolate");
    return mesh_->interpolate(spots, values);
}

Bake::Bake(const BufferGeometry& geometry, int size): size_(size) {
    if (size < 1 || size > 32768) throw std::invalid_argument("Bake: a picture has 1 to 32768 texels to a side");
    mesh_ = std::make_shared<const Mesh>(geometry);
    const auto* uv = geometry.getAttribute<float>("uv");
    if (!uv || static_cast<std::size_t>(uv->count()) != mesh_->positions.size()) throw std::invalid_argument("Bake: the geometry has no uv; unwrap() gives it one");
    uv_.resize(2 * mesh_->positions.size());
    for (std::size_t i = 0; i < mesh_->positions.size(); ++i) uv_[2 * i] = uv->getX(i), uv_[2 * i + 1] = uv->getY(i);
    draw();
    if (texels_.empty()) throw std::invalid_argument("Bake: the uv has nothing between 0 and 1");
    fill();
}

// Each triangle on the texels it covers the middle of and those just beside it.
void Bake::draw() {
    const auto& index = mesh_->index;
    const auto n = static_cast<std::size_t>(size_);
    const std::size_t count = index.size() / 3;
    // Texels have their middles at whole numbers.
    const auto corners = [&](std::size_t t) {
        std::array<Point, 3> p{};
        for (std::size_t k = 0; k < 3; ++k) {
            const std::size_t v = 2 * static_cast<std::size_t>(index[3 * t + k]);
            p[k] = {static_cast<double>(uv_[v]) * size_ - 0.5, static_cast<double>(uv_[v + 1]) * size_ - 0.5};
        }
        return p;
    };
    // The rows each reaches, none if it is a line; and how large it is, twice, on the surface and on the picture.
    std::vector<std::array<int, 2>> reached(count);
    constexpr std::size_t kBlock = 4096;
    std::vector<std::array<double, 2>> sizes((count + kBlock - 1) / kBlock, {0., 0.});
    ThreadPool::shared().parallelFor(0, static_cast<int>(sizes.size()), [&](int b) {
        const std::size_t from = static_cast<std::size_t>(b) * kBlock;
        for (std::size_t t = from; t < std::min(from + kBlock, count); ++t) {
            const auto p = corners(t);
            const double area = std::abs(cross(p[1] - p[0], p[2] - p[0]));
            const double low = std::min({p[0].y, p[1].y, p[2].y}) - kNear, high = std::max({p[0].y, p[1].y, p[2].y}) + kNear;
            reached[t] = {0, -1};
            if (!(area > 0.) || !std::isfinite(area) || high < 0. || low > size_ - 1.) continue;
            reached[t] = {static_cast<int>(std::ceil(std::max(low, 0.))), static_cast<int>(std::floor(std::min(high, size_ - 1.)))};
            auto& [surface, sheet] = sizes[static_cast<std::size_t>(b)];
            surface += static_cast<double>(mesh_->across(static_cast<unsigned int>(t)).length()), sheet += area;
        }
    });
    double surface = 0., sheet = 0.;
    for (const auto& [a, b] : sizes) surface += a, sheet += b;
    if (!(sheet > 0.)) return;
    texelSize_ = static_cast<float>(std::sqrt(surface / sheet));

    // The triangles of each band of rows, in order.
    const int bands = (size_ + kBand - 1) / kBand;
    std::vector<std::size_t> first(static_cast<std::size_t>(bands) + 1, 0);
    for (const auto& [low, high] : reached)
        for (int b = low / kBand; high >= low && b <= high / kBand; ++b) ++first[static_cast<std::size_t>(b) + 1];
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<unsigned int> in(first.back());
    auto next = first;
    for (std::size_t t = 0; t < count; ++t)
        for (int b = reached[t][0] / kBand; reached[t][1] >= reached[t][0] && b <= reached[t][1] / kBand; ++b) in[next[static_cast<std::size_t>(b)]++] = static_cast<unsigned int>(t);

    struct Band {
        std::vector<unsigned int> texels;
        std::vector<Spot> spots;
    };
    std::vector<Band> drawn(static_cast<std::size_t>(bands));
    const auto cover = [&](int b) {
        const int top = b * kBand, rows = std::min(kBand, size_ - top);
        std::vector<Spot> spots(static_cast<std::size_t>(rows) * n);
        std::vector<float> off(spots.size(), static_cast<float>(kNear * kNear));// how far from its triangle each is, squared
        for (std::size_t i = first[static_cast<std::size_t>(b)]; i < first[static_cast<std::size_t>(b) + 1]; ++i) {
            const unsigned int t = in[i];
            const auto p = corners(t);
            const std::array<Point, 3> side{p[1] - p[0], p[2] - p[1], p[0] - p[2]};
            const double area = cross(side[0], p[2] - p[0]);
            for (int y = std::max(reached[t][0], top); y <= std::min(reached[t][1], top + rows - 1); ++y) {
                // From where to where the triangle goes, as near to this row as counts.
                double left = std::numeric_limits<double>::infinity(), right = -left;
                const auto to = [&](double x) { left = std::min(left, x), right = std::max(right, x); };
                for (std::size_t k = 0; k < 3; ++k) {
                    const Point &from = p[k], &till = p[(k + 1) % 3];
                    if (std::abs(from.y - y) <= kNear) to(from.x);
                    for (const double edge : {y - kNear, y + kNear})
                        if ((from.y < edge) != (till.y < edge)) to(from.x + (till.x - from.x) * (edge - from.y) / (till.y - from.y));
                }
                if (!(left <= right)) continue;
                const int start = static_cast<int>(std::ceil(std::clamp(left - kNear, 0., 1. * size_))), end = static_cast<int>(std::floor(std::clamp(right + kNear, -1., size_ - 1.)));
                for (int x = start; x <= end; ++x) {
                    const std::size_t at = static_cast<std::size_t>(y - top) * n + static_cast<std::size_t>(x);
                    if (off[at] == 0.f) continue;// on one before
                    const Point here{static_cast<double>(x), static_cast<double>(y)};
                    const double second = cross(here - p[0], p[2] - p[0]) / area, third = cross(side[0], here - p[0]) / area;
                    if (second >= 0. && third >= 0. && second + third <= 1.) {
                        off[at] = 0.f, spots[at] = {t, static_cast<float>(second), static_cast<float>(third)};
                        continue;
                    }
                    for (std::size_t k = 0; k < 3; ++k) {
                        const Point from = here - p[k];
                        const double u = std::clamp(dot(from, side[k]) / dot(side[k], side[k]), 0., 1.);
                        const Point d{from.x - u * side[k].x, from.y - u * side[k].y};
                        if (const auto far = static_cast<float>(dot(d, d)); far < off[at]) {
                            std::array<float, 3> of{};
                            of[k] = static_cast<float>(1. - u), of[(k + 1) % 3] = static_cast<float>(u);
                            off[at] = far, spots[at] = {t, of[1], of[2]};
                        }
                    }
                }
            }
        }
        Band& out = drawn[static_cast<std::size_t>(b)];
        for (std::size_t i = 0; i < off.size(); ++i)
            if (off[i] < static_cast<float>(kNear * kNear)) out.texels.push_back(static_cast<unsigned int>(static_cast<std::size_t>(top) * n + i)), out.spots.push_back(spots[i]);
    };
    ThreadPool::shared().parallelFor(0, bands, cover, 1);

    std::vector<std::size_t> start(drawn.size() + 1, 0);
    for (std::size_t b = 0; b < drawn.size(); ++b) start[b + 1] = start[b] + drawn[b].texels.size();
    texels_.resize(start.back()), spots_.resize(start.back());
    const auto join = [&](int b) {
        const auto k = static_cast<std::size_t>(b);
        std::copy(drawn[k].texels.begin(), drawn[k].texels.end(), texels_.begin() + static_cast<std::ptrdiff_t>(start[k]));
        std::copy(drawn[k].spots.begin(), drawn[k].spots.end(), spots_.begin() + static_cast<std::ptrdiff_t>(start[k]));
    };
    ThreadPool::shared().parallelFor(0, bands, join, 1);
}

// Finds the nearest texel on the surface for each of the picture, exactly (Meijster, Roerdink and Hesselink 2000): first the
// nearest in its column, then along its row the nearest of those.
void Bake::fill() {
    const auto n = static_cast<std::size_t>(size_);
    constexpr std::uint16_t kNoRow = 0xffff;
    nearest_.assign(n * n, kNone);
    each(texels_.size(), [&](std::size_t i) { nearest_[texels_[i]] = static_cast<unsigned int>(i); });

    std::vector<std::uint16_t> row(n * n);
    const auto down = [&](int c) {
        const std::size_t from = static_cast<std::size_t>(c) * kColumns, to = std::min(from + kColumns, n);
        for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t i = y * n + from; i < y * n + to; ++i) {
                if (nearest_[i] != kNone) row[i] = static_cast<std::uint16_t>(y);
                else
                    row[i] = y > 0 ? row[i - n] : kNoRow;
            }
        }
        for (std::size_t y = n - 1; y-- > 0;) {
            for (std::size_t i = y * n + from; i < y * n + to; ++i) {
                const int above = row[i + n], below = row[i], here = static_cast<int>(y);
                if (above != kNoRow && (below == kNoRow || above - here < here - below)) row[i] = row[i + n];
            }
        }
    };
    ThreadPool::shared().parallelFor(0, (size_ + kColumns - 1) / kColumns, down, 1);

    ThreadPool::shared().parallelFor(0, size_, [&](int line) {
        const auto y = static_cast<std::size_t>(line);
        const std::uint16_t* of = &row[y * n];
        // Columns whose texel is the nearest one from some place on until the next takes over.
        std::vector<std::pair<int, int>> best;
        const auto far = [&](int x, int column) {
            const std::int64_t across = x - column, along = of[column] - line;
            return across * across + along * along;
        };
        for (int c = 0; c < size_; ++c) {
            if (of[c] == kNoRow) continue;
            while (!best.empty() && far(best.back().first, best.back().second) > far(best.back().first, c)) best.pop_back();
            if (best.empty()) {
                best.emplace_back(0, c);
                continue;
            }
            const std::int64_t o = best.back().second, from = (far(0, c) - far(0, static_cast<int>(o))) / (2 * (c - o)) + 1;
            if (from < size_) best.emplace_back(static_cast<int>(from), c);
        }
        for (int x = size_ - 1; x >= 0; --x) {
            const auto c = static_cast<std::size_t>(best.back().second);
            if (of[x] != y) nearest_[y * n + static_cast<std::size_t>(x)] = nearest_[of[c] * n + c];
            if (x == best.back().first) best.pop_back();
        }
    });
}

// How wide a texel is on one triangle.
float Bake::texelOf(unsigned int triangle) const {
    const unsigned int* v = &mesh_->index[3 * static_cast<std::size_t>(triangle)];
    const float *p = &uv_[2 * static_cast<std::size_t>(v[0])], *q = &uv_[2 * static_cast<std::size_t>(v[1])], *r = &uv_[2 * static_cast<std::size_t>(v[2])];
    const float sheet = std::abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
    const float wide = std::sqrt(mesh_->across(triangle).length() / sheet) / static_cast<float>(size_);
    return wide > 0.f && std::isfinite(wide) ? wide : texelSize_;
}

std::vector<float> Bake::texelSizes() const {
    std::vector<float> out(texels_.size());
    each(out.size(), [&](std::size_t i) { out[i] = texelOf(spots_[i].triangle); });
    return out;
}

void Bake::check(std::size_t count, const char* what) const {
    if (count != texels_.size()) throw std::invalid_argument("Bake: " + std::to_string(count) + " " + what + " for " + std::to_string(texels_.size()) + " texels");
}

void Bake::rows(const std::function<void(std::size_t from, std::size_t to)>& fn) const {
    const auto n = static_cast<std::size_t>(size_);
    ThreadPool::shared().parallelFor(0, size_, [&](int y) { fn(static_cast<std::size_t>(y) * n, static_cast<std::size_t>(y + 1) * n); });
}

std::vector<Vector3> Bake::positions() const {
    std::vector<Vector3> out(spots_.size());
    each(out.size(), [&](std::size_t i) { out[i] = mesh_->mixed(mesh_->positions, spots_[i]); });
    return out;
}

std::vector<Vector3> Bake::normals() const {
    std::vector<Vector3> out(spots_.size());
    each(out.size(), [&](std::size_t i) { out[i] = mesh_->facing(spots_[i]); });
    return out;
}

std::vector<float> Bake::interpolate(const FloatBufferAttribute& values) const { return mesh_->interpolate(spots_, values); }

std::vector<float> Bake::interpolate(std::span<const float> values, int channels) const { return mesh_->interpolate(spots_, values, channels); }

Bake::Places Bake::onto(const BufferGeometry& detailed, float reach) const {
    if (!(reach > 0.f) || !std::isfinite(reach)) throw std::invalid_argument("Bake: the reach must be above 0");
    Places out;
    out.mesh_ = std::make_shared<const Mesh>(detailed);
    const Mesh& mesh = *out.mesh_;
    // A ray skips what is nearer to its start than a fixed length. So that this is next to nothing the mesh is made large.
    Vector3 low = mesh.positions[mesh.index[0]], high = low;
    for (const unsigned int v : mesh.index)
        for (std::size_t a = 0; a < 3; ++a) low[a] = std::min(low[a], mesh.positions[v][a]), high[a] = std::max(high[a], mesh.positions[v][a]);
    const Vector3 middle = (low + high) * 0.5f;
    const float scale = 1000.f / std::max((high - low).length(), 1e-20f);
    const auto large = [&](const Vector3& p) { return (p - middle) * scale; };
    std::vector<float> places(3 * mesh.positions.size());
    each(mesh.positions.size(), [&](std::size_t i) {
        const Vector3 p = large(mesh.positions[i]);
        places[3 * i] = p.x, places[3 * i + 1] = p.y, places[3 * i + 2] = p.z;
    });
    BVH bvh;
    bvh.build(places, mesh.index);
    if (bvh.keptTriangleCount() == 0) throw std::invalid_argument("Bake: the detailed geometry has no triangles");

    out.positions = positions(), out.normals = normals();
    out.found.assign(texels_.size(), 0), out.spots.resize(texels_.size());
    each(texels_.size(), [&](std::size_t i) {
        const Vector3 own = out.normals[i], here = large(out.positions[i]);
        Spot& spot = out.spots[i];
        // Straight in from in front of it. What faces away is the back of something that the way started in.
        Vector3 from = here + own * (reach * scale);
        float left = 2.f * reach * scale;
        while (!out.found[i] && left > 0.f) {
            const auto hit = bvh.raycast(Ray(from, own * -1.f), left);
            if (!hit) break;
            const auto triangle = static_cast<unsigned int>(hit->triangleIndex);
            if (mesh.across(triangle).dot(own) > 0.f) {
                const unsigned int* v = &mesh.index[3 * static_cast<std::size_t>(triangle)];
                const Vector3 a = large(mesh.positions[v[0]]), e = large(mesh.positions[v[1]]) - a, f = large(mesh.positions[v[2]]) - a, p = hit->point - a;
                const double ee = e.dot(e), ef = e.dot(f), ff = f.dot(f), pe = p.dot(e), pf = p.dot(f), all = std::max(ee * ff - ef * ef, 1e-300);
                const double b = std::clamp((ff * pe - ef * pf) / all, 0., 1.), c = std::clamp((ee * pf - ef * pe) / all, 0., 1. - b);
                spot = {triangle, static_cast<float>(b), static_cast<float>(c)};
                out.found[i] = 1;
            }
            from = hit->point, left -= std::max(hit->distance, 1e-4f);
        }
        if (!out.found[i]) {// as past the edge of a cloth
            const auto near = bvh.closestPoint(here);
            if (!near) return;
            spot = {static_cast<unsigned int>(near->triangleIndex), near->barycentric.y, near->barycentric.z};
            out.found[i] = near->distance <= reach * scale && mesh.across(spot.triangle).dot(own) > 0.f;
        }
        out.positions[i] = mesh.mixed(mesh.positions, spot);
        if (out.found[i]) out.normals[i] = mesh.facing(spot);
    });
    return out;
}

Bake::Places Bake::onto(const sdf::Distances& distance, float reach, std::size_t batch) const {
    if (!(reach > 0.f) || !std::isfinite(reach)) throw std::invalid_argument("Bake: the reach must be above 0");
    batch = std::max<std::size_t>(batch, 1);
    Places out;
    out.positions = positions(), out.normals = normals();
    out.found.assign(texels_.size(), 0);

    // From in front of each texel straight in, always as far as there is nothing; and once past the surface, between the
    // last two places until they are as good as one.
    constexpr int kRounds = 64;
    const float close = 0.01f * texelSize_, least = 0.25f * texelSize_;
    struct Walk {
        std::size_t of;
        float at;                                       // in front of the texel, or behind it if below zero
        float before = 0.f, free = 0.f;                 // the last place outside, and how far the surface was from there
        float behind = 0.f, deep = 0.f;                 // one inside, and how far
        bool outside = false, past = false, end = false;// it has been outside, it has been past the surface, it's over
    };
    const auto go = [&](Walk& w, float d, bool start) {
        if (!std::isfinite(d)) {
            w.end = true;
            return;
        }
        if (std::abs(d) <= close && (w.outside || start)) {
            out.found[w.of] = 1, w.end = true;
            return;
        }
        if (!w.past && (d > 0.f || !w.outside)) {
            float step = std::max(std::abs(d), least);// out of what it started in
            if (d > close) {
                // Near the surface, and at a slant to it, the next step is worked out from the last.
                step = w.outside && d < 2.f * texelSize_ && w.free > d ? d * std::min((w.before - w.at) / (w.free - d), 4.f) : d;
                w.before = w.at, w.free = d, w.outside = true;
            }
            w.end = w.at <= -reach;
            w.at = std::max(w.at - step, -reach);
            return;
        }
        if (d > 0.f) w.before = w.at, w.free = d;
        else
            w.behind = w.at, w.deep = d, w.past = true;
        const float gap = w.before - w.behind;
        if (gap <= close) out.found[w.of] = 1, w.end = true;
        else
            w.at = w.behind + gap * std::clamp(w.deep / (w.deep - w.free), 0.05f, 0.95f);
    };
    std::vector<Walk> walks;
    std::vector<Vector3> p;
    std::vector<float> d;
    for (std::size_t from = 0; from < texels_.size(); from += batch) {
        walks.assign(std::min(batch, texels_.size() - from), {});
        for (std::size_t i = 0; i < walks.size(); ++i) walks[i].of = from + i, walks[i].at = reach;
        for (int round = 0; round < kRounds && !walks.empty(); ++round) {
            p.resize(walks.size()), d.resize(walks.size());
            each(walks.size(), [&](std::size_t i) { p[i] = out.positions[walks[i].of] + out.normals[walks[i].of] * walks[i].at; });
            distance(p.data(), d.data(), p.size());
            each(walks.size(), [&](std::size_t i) {
                go(walks[i], d[i], round == 0);
                if (out.found[walks[i].of]) out.positions[walks[i].of] = p[i];
            });
            std::erase_if(walks, [](const Walk& w) { return w.end; });
        }
    }

    std::vector<std::size_t> which;
    std::vector<Vector3> there;
    std::vector<float> steps;
    for (std::size_t i = 0; i < out.found.size(); ++i)
        if (out.found[i]) which.push_back(i), there.push_back(out.positions[i]), steps.push_back(std::max(texelOf(spots_[i].triangle), 0.05f * texelSize_));
    const auto slopes = sdf::normals(distance, there, steps, batch);
    each(which.size(), [&](std::size_t i) { out.normals[which[i]] = unit(slopes[i], out.normals[which[i]]); });
    return out;
}

std::vector<Vector3> Bake::relief(std::span<const float> heights, std::span<const Vector3> positions, std::span<const Vector3> normals) const {
    check(heights.size(), "heights"), check(positions.size(), "positions"), check(normals.size(), "normals");
    std::vector<Vector3> out(texels_.size());
    each(texels_.size(), [&](std::size_t i) {
        const int x = static_cast<int>(texels_[i]) % size_, y = static_cast<int>(texels_[i]) / size_;
        const Vector3 up = normals[i], one = unit(cross(up, std::abs(up.y) < 0.9f ? Vector3(0.f, 1.f, 0.f) : Vector3(1.f, 0.f, 0.f)), {}), other = cross(up, one);
        const float texel = texelOf(spots_[i].triangle), far = 5.f * texel;
        // The slope that goes best with the texels round it. Outside of a piece all four beside it can have their places
        // on its edge, in a line, and tell nothing of the slope across; then those a little farther off are asked too.
        float aa = 0.f, ab = 0.f, bb = 0.f, ah = 0.f, bh = 0.f;
        for (int ring = 1; ring <= 3; ++ring) {
            for (int row = std::max(y - ring, 0); row <= std::min(y + ring, size_ - 1); ++row) {
                for (int column = std::max(x - ring, 0); column <= std::min(x + ring, size_ - 1); ++column) {
                    const int across = std::abs(column - x), along = std::abs(row - y);
                    if (ring == 1 ? across + along != 1 : std::max(across, along) != ring && (ring != 2 || across * along != 1)) continue;// asked before
                    const auto there = static_cast<std::size_t>(row) * static_cast<std::size_t>(size_) + static_cast<std::size_t>(column);
                    const std::size_t o = nearest_[there];
                    if (texels_[o] != there) continue;
                    const Vector3 way = positions[o] - positions[i];
                    if (way.lengthSq() > far * far || normals[o].dot(up) <= 0.f) continue;// on another piece
                    const float p = way.dot(one) / texel, q = way.dot(other) / texel, h = heights[o] - heights[i];
                    aa += p * p, ab += p * q, bb += q * q, ah += p * h, bh += q * h;
                }
            }
            if (aa * bb - ab * ab > 0.03f * (aa + bb) * (aa + bb)) break;
        }
        const float some = 1e-3f * (aa + bb);// along a strip that is a texel wide there is only one way to go
        aa += some, bb += some;
        const float all = (aa * bb - ab * ab) * texel;
        out[i] = all > 0.f ? unit(up - one * ((bb * ah - ab * bh) / all) - other * ((aa * bh - ab * ah) / all), up) : up;
    });
    return out;
}

std::shared_ptr<DataTexture> Bake::normalMap(std::span<const Vector3> normals) const {
    check(normals.size(), "normals");
    std::vector<float> out(3 * texels_.size());
    each(texels_.size(), [&](std::size_t i) {
        // The axes the renderers take: along the surface where u grows, square to the normal, and the third to these two, on the side where v grows.
        const unsigned int* v = &mesh_->index[3 * static_cast<std::size_t>(spots_[i].triangle)];
        const Vector3 a = mesh_->positions[v[0]], e = mesh_->positions[v[1]] - a, f = mesh_->positions[v[2]] - a, up = mesh_->facing(spots_[i]);
        const float* p = &uv_[2 * static_cast<std::size_t>(v[0])];
        const float *q = &uv_[2 * static_cast<std::size_t>(v[1])], *r = &uv_[2 * static_cast<std::size_t>(v[2])];
        const bool mirrored = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) < 0.f;
        const Vector3 along = (e * (r[1] - p[1]) - f * (q[1] - p[1])) * (mirrored ? -1.f : 1.f);
        const Vector3 x = unit(along - up * along.dot(up), {}), y = cross(up, x) * (mirrored ? -1.f : 1.f);
        const Vector3 is = unit({normals[i].dot(x), normals[i].dot(y), std::max(normals[i].dot(up), kUpright)}, {0.f, 0.f, 1.f});
        for (std::size_t k = 0; k < 3; ++k) out[3 * i + k] = is[k] * 0.5f + 0.5f;
    });
    return texture(out, 3, false);
}

std::shared_ptr<DataTexture> Bake::texture(std::span<const unsigned char> values, int channels, bool srgb) const {
    if (channels != 1 && channels != 3 && channels != 4) throw std::invalid_argument("Bake: a texture is made of 1, 3 or 4 values to a texel, not " + std::to_string(channels));
    const auto c = static_cast<std::size_t>(channels);
    if (values.size() != c * texels_.size()) throw std::invalid_argument("Bake: " + std::to_string(values.size()) + " values for " + std::to_string(texels_.size()) + " texels with " + std::to_string(channels) + " each");
    std::vector<unsigned char> pixels(4 * nearest_.size());
    rows([&](std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) {
            const unsigned char* of = &values[c * nearest_[i]];
            for (std::size_t k = 0; k < 3; ++k) pixels[4 * i + k] = of[c == 1 ? 0 : k];
            pixels[4 * i + 3] = c == 4 ? of[3] : 255;
        }
    });
    auto out = DataTexture::create(ImageData(std::move(pixels)), static_cast<unsigned int>(size_), static_cast<unsigned int>(size_));
    out->colorSpace = srgb ? ColorSpace::sRGB : ColorSpace::Linear;
    out->magFilter = Filter::Linear, out->minFilter = Filter::LinearMipmapLinear;
    out->generateMipmaps = true;
    out->wrapS = out->wrapT = TextureWrapping::ClampToEdge;
    out->needsUpdate();
    return out;
}

std::shared_ptr<DataTexture> Bake::texture(std::span<const float> values, int channels, bool srgb) const {
    std::vector<unsigned char> bytes(values.size());
    each(values.size(), [&](std::size_t i) { bytes[i] = byte(srgb && (channels != 4 || i % 4 != 3) ? coded(values[i]) : values[i]); });
    return texture(bytes, channels, srgb);
}

std::shared_ptr<DataTexture> Bake::texture(std::span<const Color> colors) const {
    std::vector<float> values(3 * colors.size());
    each(colors.size(), [&](std::size_t i) { values[3 * i] = colors[i].r, values[3 * i + 1] = colors[i].g, values[3 * i + 2] = colors[i].b; });
    return texture(values, 3, true);
}
