// What a piece of land is like, read off its heights once: where the water goes, how wet, sunny and exposed each place
// is. The roads and the streams over it come from Corridors afterwards.

#include "threepp/extras/terrain/Land.hpp"

#include "CorridorWay.hpp"
#include "TerrainFieldOps.hpp"
#include "TerrainFlow.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kFar = std::numeric_limits<float>::infinity();
    constexpr float kNear = 14.f, kWide = 60.f;// metres about a place that its rise and its crest are taken over

    std::vector<float> heightsOf(const TerrainGenerator& generator, const TerrainParams& params) {
        const auto geometry = generator.makeGeometry(params);
        const auto* position = geometry->getAttribute<float>("position");
        std::vector<float> out(position->count());
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = position->getY(i);
        return out;
    }

    float share(float a, float b, float x) { return std::clamp((x - a) / (b - a), 0.f, 1.f); }

}// namespace

// ── what the ground is like ─────────────────────────────────────────────────

Land::Land(const TerrainGenerator& generator, const TerrainParams& params, const LandOptions& options)
    : Land(heightsOf(generator, params), params.worldSize, options) {}

Land::Land(std::vector<float> heights, float size, const LandOptions& options): size_(size), height_(std::move(heights)) {

    n_ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(height_.size()))));
    if (n_ < 3 || static_cast<std::size_t>(n_) * n_ != height_.size()) throw std::invalid_argument("Land: the heights are not a square of 3 x 3 or more");
    if (!(size > 0.f) || !std::isfinite(size)) throw std::invalid_argument("Land: its size must be above 0");
    if (!std::all_of(height_.begin(), height_.end(), [](float h) { return std::isfinite(h); })) throw std::invalid_argument("Land: a height is not finite");
    cell_ = size / static_cast<float>(n_ - 1);
    survey(options);
}

void Land::survey(const LandOptions& options) {

    const int n = n_, count = n * n;
    const auto [low, high] = std::minmax_element(height_.begin(), height_.end());
    lowest_ = *low;
    highest_ = *high;

    // Above the mean about it. A bell of r / sqrt 2 weighs a dome as a ring at r does.
    const auto above = [&](float radius) {
        auto out = detail::blurred(height_, n, std::max(0.7071f * radius / cell_, 0.8f));
        for (int i = 0; i < count; ++i) out[i] = height_[i] - out[i];
        return out;
    };
    rise_ = above(kNear);
    crest_ = above(kWide);

    detail::Flow flow;
    flow.route(height_, n, cell_, 1u);
    area_ = std::move(flow.area);
    receiver_.assign(flow.receiver.begin(), flow.receiver.end());

    // How wet: the topographic index ln(a / tan b) of Beven and Kirkby (1979), the land that drains through a metre's
    // width against how fast the slope takes it away. About 3 on a ridge, 6 on a hillside and 12 in a valley's floor.
    std::vector<float> gathered(count), steep(count);
    for (int i = 0; i < count; ++i) gathered[i] = std::log(area_[i] / cell_);
    gathered = detail::blurred(gathered, n, std::max(5.f / cell_, 0.8f));
    ThreadPool::shared().parallelFor(0, n, [&](int j) {
        for (int i = 0; i < n; ++i) {
            const auto h = [&](int a, int b) { return height_[static_cast<std::size_t>(std::clamp(b, 0, n - 1)) * n + std::clamp(a, 0, n - 1)]; };
            steep[static_cast<std::size_t>(j) * n + i] = std::hypot(h(i + 1, j) - h(i - 1, j), h(i, j + 1) - h(i, j - 1)) / (2.f * cell_);
        }
    });
    const auto slopes = detail::blurred(steep, n, std::max(5.f / cell_, 0.8f));
    // And right where the water runs and beside it, however narrow the bottom of its valley is.
    std::vector<float> own(count);
    ThreadPool::shared().parallelFor(0, n, [&](int j) {
        for (int i = 0; i < n; ++i) {
            float most = 0;
            for (int b = std::max(j - 1, 0); b <= std::min(j + 1, n - 1); ++b) {
                for (int a = std::max(i - 1, 0); a <= std::min(i + 1, n - 1); ++a) {
                    const std::size_t k = static_cast<std::size_t>(b) * n + a;
                    most = std::max(most, std::log(area_[k] / cell_) - std::log(std::max(steep[k], 0.02f)));
                }
            }
            own[static_cast<std::size_t>(j) * n + i] = most;
        }
    });
    wet_.resize(count);
    for (int i = 0; i < count; ++i) {
        const float index = gathered[i] - std::log(std::max(slopes[i], 0.02f));
        const float pool = flow.filled[i] - height_[i];// under the rim of a hollow without a way out
        wet_[i] = std::max({share(3.5f, 11.f, index), 0.9f * share(8.5f, 11.f, own[i]), share(0.f, 0.5f, pool)});
    }

    // The direct sun of a day about the 20th of April or the 23rd of August, behind the hills when it is.
    Vector3 up(0, 1, 0), north = options.north;
    north.y = 0;
    if (north.lengthSq() < 1e-8f) north.set(0, 0, -1);
    north.normalize();
    Vector3 east = north;
    east.cross(up);
    const float latitude = options.latitude * math::DEG2RAD, declination = 11.5f * math::DEG2RAD;
    std::vector<Vector3> suns;
    float open = 0;
    for (int k = -6; k <= 6; ++k) {
        const float hour = static_cast<float>(k) * 15.f * math::DEG2RAD;
        const float sine = std::sin(latitude) * std::sin(declination) + std::cos(latitude) * std::cos(declination) * std::cos(hour);
        if (sine < 0.05f) continue;
        suns.push_back(up * sine + north * (std::cos(latitude) * std::sin(declination) - std::sin(latitude) * std::cos(declination) * std::cos(hour)) +
                       east * (-std::cos(declination) * std::sin(hour)));
        open += sine;
    }
    sun_.assign(count, 1.f);
    if (!suns.empty()) {
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            for (int i = 0; i < n; ++i) {
                const std::size_t here = static_cast<std::size_t>(j) * n + i;
                const auto h = [&](int a, int b) { return height_[static_cast<std::size_t>(std::clamp(b, 0, n - 1)) * n + std::clamp(a, 0, n - 1)]; };
                Vector3 normal(h(i - 1, j) - h(i + 1, j), 2.f * cell_, h(i, j - 1) - h(i, j + 1));
                normal.normalize();
                float got = 0;
                for (const auto& sun : suns) {
                    const float facing = normal.dot(sun);
                    if (facing <= 0.f) continue;
                    // Away from here the steps grow: a hill far off is wide.
                    const float level = std::hypot(sun.x, sun.z), climb = sun.y / level * cell_;
                    const float dx = sun.x / level, dz = sun.z / level;
                    bool lit = true;
                    for (float t = 1.5f, step = 1.f; lit; t += step, step *= 1.15f) {
                        const float x = static_cast<float>(i) + dx * t, z = static_cast<float>(j) + dz * t, ray = height_[here] + climb * t;
                        if (ray > highest_ || x < 0.f || z < 0.f || x > static_cast<float>(n - 1) || z > static_cast<float>(n - 1)) break;
                        lit = detail::bilinear(height_, n, x, z) <= ray;
                    }
                    if (lit) got += facing;
                }
                sun_[here] = got / open;
            }
        });
    }
}

// ── asking it ───────────────────────────────────────────────────────────────

bool Land::covers(float x, float z) const { return std::abs(x) <= 0.5f * size_ && std::abs(z) <= 0.5f * size_; }

float Land::read(const std::vector<float>& values, float x, float z) const {

    return detail::bilinear(values, n_, (x + 0.5f * size_) / cell_, (z + 0.5f * size_) / cell_);
}

float Land::heightAt(float x, float z) const {

    if (ways_) return ways_->heightAt(x, z);
    // On the triangles of the mesh: their squares are split from the second corner to the third.
    const float most = static_cast<float>(n_ - 1);
    const float fx = std::clamp((x + 0.5f * size_) / cell_, 0.f, most), fz = std::clamp((z + 0.5f * size_) / cell_, 0.f, most);
    const int i = std::min(static_cast<int>(fx), n_ - 2), j = std::min(static_cast<int>(fz), n_ - 2);
    const float u = fx - static_cast<float>(i), v = fz - static_cast<float>(j);
    const float* p = &height_[static_cast<std::size_t>(j) * n_ + i];
    const float a = p[0], d = p[1], b = p[n_], c = p[n_ + 1];
    return u + v < 1.f ? a + (d - a) * u + (b - a) * v : c + (b - c) * (1.f - u) + (d - c) * (1.f - v);
}

Site Land::at(float x, float z) const {

    Site out;
    out.height = heightAt(x, z);
    const float dx = 0.5f * (heightAt(x + 1.f, z) - heightAt(x - 1.f, z)), dz = 0.5f * (heightAt(x, z + 1.f) - heightAt(x, z - 1.f));
    out.normal.set(-dx, 1.f, -dz).normalize();
    out.slope = std::hypot(dx, dz);
    out.rise = read(rise_, x, z);
    out.crest = read(crest_, x, z);
    out.low = 1.f - share(lowest_, std::max(highest_, lowest_ + 0.1f), out.height);
    const auto nearest = [&](float v) { return static_cast<std::size_t>(std::clamp(static_cast<int>(std::lround((v + 0.5f * size_) / cell_)), 0, n_ - 1)); };
    out.catchment = area_[nearest(z) * n_ + nearest(x)];
    out.sun = read(sun_, x, z);
    out.road = roadDistance(x, z);
    out.water = waterDistance(x, z);
    out.wet = read(wet_, x, z);
    // The ground beside a stream draws water from it, less the higher it stands above it.
    if (out.water < 12.f) out.wet = std::max(out.wet, 0.85f * std::exp(-std::max(out.water, 0.f) / 4.f) * std::exp(-2.f * out.slope));
    return out;
}

bool Land::blocks(float x, float z, float height) const { return !covers(x, z) || (ways_ && ways_->blocks(x, z, height)); }

float Land::roadDistance(float x, float z) const { return distance(roads_, x, z); }

float Land::waterDistance(float x, float z) const { return distance(waters_, x, z); }

// ── how far it is to something ──────────────────────────────────────────────

// Each point of the lattice knows the nearest place there is, or one that is hardly farther off: they hear of it from
// their neighbours (Danielsson, 1980). Asked between them, it is the nearest that the four about it know.
Land::Nearest Land::nearestOf(std::vector<Nearest::Point> points) const {

    Nearest out;
    if (points.empty()) return out;
    out.points = std::move(points);
    out.index.assign(static_cast<std::size_t>(n_) * n_, -1);
    const float half = 0.5f * size_;
    const auto far = [&](int i, int j, std::int32_t k) {
        const auto& p = out.points[k];
        return std::hypot(static_cast<float>(i) * cell_ - half - p.x, static_cast<float>(j) * cell_ - half - p.z) - p.half;
    };
    const auto tell = [&](int i, int j, std::int32_t k) {
        if (k < 0 || i < 0 || j < 0 || i >= n_ || j >= n_) return;
        auto& now = out.index[static_cast<std::size_t>(j) * n_ + i];
        if (now < 0 || (k != now && far(i, j, k) < far(i, j, now))) now = k;
    };
    for (std::int32_t k = 0; k < static_cast<std::int32_t>(out.points.size()); ++k) {
        const int i = static_cast<int>(std::floor((out.points[k].x + half) / cell_)), j = static_cast<int>(std::floor((out.points[k].z + half) / cell_));
        for (const auto& [a, b] : {std::pair{0, 0}, {1, 0}, {0, 1}, {1, 1}}) tell(i + a, j + b, k);
    }
    const auto from = [&](int i, int j, int a, int b) {
        if (i + a >= 0 && j + b >= 0 && i + a < n_ && j + b < n_) tell(i, j, out.index[static_cast<std::size_t>(j + b) * n_ + i + a]);
    };
    for (int round = 0; round < 2; ++round) {
        for (int j = 0; j < n_; ++j) {
            for (int i = 0; i < n_; ++i) {
                for (const auto& [a, b] : {std::pair{-1, 0}, {-1, -1}, {0, -1}, {1, -1}}) from(i, j, a, b);
            }
            for (int i = n_ - 1; i >= 0; --i) from(i, j, 1, 0);
        }
        for (int j = n_ - 1; j >= 0; --j) {
            for (int i = n_ - 1; i >= 0; --i) {
                for (const auto& [a, b] : {std::pair{1, 0}, {1, 1}, {0, 1}, {-1, 1}}) from(i, j, a, b);
            }
            for (int i = 0; i < n_; ++i) from(i, j, -1, 0);
        }
    }
    return out;
}

float Land::distance(const Nearest& to, float x, float z) const {

    if (to.points.empty()) return kFar;
    const float most = static_cast<float>(n_ - 1), half = 0.5f * size_;
    const int i = std::min(static_cast<int>(std::clamp((x + half) / cell_, 0.f, most)), n_ - 2), j = std::min(static_cast<int>(std::clamp((z + half) / cell_, 0.f, most)), n_ - 2);
    const auto last = static_cast<std::int32_t>(to.points.size()) - 1;
    const auto far = [&](std::int32_t k) { return std::hypot(x - to.points[k].x, z - to.points[k].z) - to.points[k].half; };
    float out = kFar;
    for (const auto& [a, b] : {std::pair{0, 0}, {1, 0}, {0, 1}, {1, 1}}) {
        std::int32_t k = to.index[static_cast<std::size_t>(j + b) * n_ + i + a];
        float here = far(k);
        for (const int way : {-1, 1}) {// along the line one may be nearer still
            while (k + way >= 0 && k + way <= last && far(k + way) < here) here = far(k += way);
        }
        for (const auto l : {k - 1, k + 1}) {// and between two of its points
            if (l < 0 || l > last) continue;
            const auto &p = to.points[k], &q = to.points[l];
            const float dx = q.x - p.x, dz = q.z - p.z, length = std::hypot(dx, dz);
            if (q.half != p.half || length > 2.5f || length < 1e-4f) continue;
            const float t = std::clamp(((x - p.x) * dx + (z - p.z) * dz) / (length * length), 0.f, 1.f);
            here = std::min(here, std::hypot(x - p.x - t * dx, z - p.z - t * dz) - p.half);
        }
        out = std::min(out, here);
    }
    return out;
}

void Land::lay(std::shared_ptr<const Corridors> ways) {

    std::vector<Nearest::Point> roads, waters;
    if (ways) {
        for (const auto& way : ways->ways()) {
            auto& to = way.kind == LaidWay::Kind::Stream ? waters : roads;
            for (const auto& p : way.middle) {
                if (way.kind != LaidWay::Kind::Stream && ways->heightAt(p.x, p.z) > p.y + 3.f) continue;// in a tunnel
                if (to.empty() || std::hypot(to.back().x - p.x, to.back().z - p.z) > 0.7f || to.back().half != 0.5f * way.width) to.push_back({p.x, p.z, 0.5f * way.width});
            }
        }
    }
    roads_ = nearestOf(std::move(roads));
    waters_ = nearestOf(std::move(waters));
    ways_ = std::move(ways);
}

// ── its streams ─────────────────────────────────────────────────────────────

std::vector<StreamCourse> Land::streams(const StreamSearch& search) const {

    const int count = n_ * n_;
    const float least = std::max(search.catchment, 4.f * cell_ * cell_);

    // The places whose water comes to each, where enough of it runs.
    std::vector<std::vector<std::int32_t>> donors(count);
    std::vector<std::int32_t> ends;
    for (std::int32_t i = 0; i < count; ++i) {
        if (area_[i] < least) continue;
        if (receiver_[i] == i) ends.push_back(i);
        else donors[receiver_[i]].push_back(i);
    }

    // A stream goes on up the larger arm at every fork, and the other one is a stream that joins it. The largest first.
    struct Mouth {
        float area;
        std::int32_t at, joins;
        bool operator<(const Mouth& o) const { return area != o.area ? area < o.area : at > o.at; }
    };
    std::priority_queue<Mouth> next;
    for (const auto i : ends) next.push({area_[i], i, -1});
    std::vector<std::int32_t> owner(count, -1);
    std::vector<StreamCourse> out;
    while (!next.empty() && static_cast<int>(out.size()) < search.most) {
        const Mouth mouth = next.top();
        next.pop();
        std::vector<std::int32_t> cells;
        if (mouth.joins >= 0) cells.push_back(mouth.joins);
        std::vector<Mouth> arms;
        for (std::int32_t at = mouth.at; at >= 0;) {
            cells.push_back(at);
            std::int32_t up = -1;
            for (const auto d : donors[at]) {
                if (up < 0 || area_[d] > area_[up]) up = d;
            }
            for (const auto d : donors[at]) {
                if (d != up) arms.push_back({area_[d], d, at});
            }
            at = up;
        }
        MapLine line;
        for (auto it = cells.rbegin(); it != cells.rend(); ++it) {
            line.push_back({static_cast<double>(static_cast<float>(*it % n_) * cell_ - 0.5f * size_), static_cast<double>(static_cast<float>(*it / n_) * cell_ - 0.5f * size_)});
        }
        // Water that gathers in a hollow fills it before it goes on: there is a stream from the rim, or from where it is above that.
        const float level = heightAt(static_cast<float>(line.back().x), static_cast<float>(line.back().z)) + 0.2f;
        std::size_t start = 0;
        while (start < line.size() && heightAt(static_cast<float>(line[start].x), static_cast<float>(line[start].z)) < level) ++start;
        line.erase(line.begin(), line.begin() + static_cast<std::ptrdiff_t>(start));
        if (line.size() < 3 || lengthOf(line) < search.shortest) continue;// and none of its arms: they would end nowhere

        StreamCourse course;
        course.catchment = area_[mouth.at];
        if (mouth.joins >= 0) course.into = owner[mouth.joins];
        for (const auto c : cells) {
            if (c != mouth.joins) owner[c] = static_cast<std::int32_t>(out.size());
        }
        for (const auto& arm : arms) next.push(arm);

        // Without the corners of the lattice; the points are far enough apart for the stream to wind between them.
        line = spaced(line, 5.0);
        ease(line, {}, 12);
        line = spaced(line, std::clamp(lengthOf(line) / 3.0, 20.0, 45.0));
        const float inside = 0.5f * size_ - 0.5f;
        for (const auto& p : line) {
            const float x = std::clamp(static_cast<float>(p.x), -inside, inside), z = std::clamp(static_cast<float>(p.z), -inside, inside);
            course.points.emplace_back(x, heightAt(x, z), z);
        }
        // How wide so much water makes its bed: with the root of the flow, and that with the land it comes from.
        const float water = std::max(search.rain, 0.f) * course.catchment * 1e-6f;
        course.options.width = std::clamp(2.8f * std::sqrt(water), 0.5f, 12.f);
        course.options.depth = std::clamp(0.2f * std::pow(course.options.width, 0.6f), 0.12f, 1.f);
        course.options.bank = std::clamp(0.2f + 0.12f * course.options.width, 0.25f, 0.8f);
        out.push_back(std::move(course));
    }
    return out;
}

std::vector<int> threepp::terrain::addStreams(Corridors& ways, const std::vector<StreamCourse>& courses) {

    std::vector<int> out;
    for (const auto& course : courses) {
        auto points = course.points;
        auto options = course.options;
        const int into = course.into < 0 ? -1 : out.at(course.into);
        if (course.into >= 0 && into < 0) {
            out.push_back(-1);
            continue;
        }
        if (into >= 0) {
            const auto line = ways.stream(into);
            const auto nearest = [&](const Vector3& p) {
                return *std::min_element(line.begin(), line.end(), [&](const Vector3& a, const Vector3& b) { return std::hypot(a.x - p.x, a.z - p.z) < std::hypot(b.x - p.x, b.z - p.z); });
            };
            // Straight in from some way off, not along beside it.
            const float clear = 4.f * courses[course.into].options.width + 12.f;
            Vector3 end = nearest(points.back());
            while (points.size() > 1) {
                const Vector3 q = nearest(points.back());
                if (std::hypot(q.x - points.back().x, q.z - points.back().z) > clear) break;
                end = q;
                points.pop_back();
            }
            if (points.size() < 2) {
                out.push_back(-1);
                continue;
            }
            points.push_back(nearest(points.back().clone().lerp(end, 0.7f)));
            options.into = into;
        }
        out.push_back(ways.addStream(points, options));
    }
    return out;
}

// ── a road through it ───────────────────────────────────────────────────────

namespace {

    // The whole land in squares, for a road.
    class RoadGrid: public WayGrid {

    public:
        RoadGrid(const Land& land, const RoadSearch& search)
            : WayGrid({-0.5 * land.size(), -0.5 * land.size()}, {0.5 * land.size(), 0.5 * land.size()}, 0.0, 4.0),
              land_(land), search_(search), height_(count()), toll_(count()) {

            const float half = 0.5f * land.size();
            ThreadPool::shared().parallelFor(0, nz_, [&](int j) {
                for (int i = 0; i < nx_; ++i) {
                    const float x = std::clamp(static_cast<float>(place(i, j).x), -half, half), z = std::clamp(static_cast<float>(place(i, j).z), -half, half);
                    const Site site = land.at(x, z);
                    height_[at(i, j)] = site.height;
                    // To dig it into a slope, to stand on wet ground, and to run beside water, where it would wash away.
                    float toll = 1.f + 5.f * smooth(0.08f, 0.5f, site.slope) + 12.f * smooth(0.5f, 1.f, site.slope) + 0.8f * site.wet;
                    if (site.water < 24.f) toll += 3.f * (1.f - smooth(8.f, 24.f, site.water)) + 14.f * (1.f - smooth(3.f, 9.f, site.water));
                    const float margin = half - std::max(std::abs(x), std::abs(z));
                    if (margin < 40.f) toll += 3.f * (1.f - margin / 40.f);// in from the edge, not along it
                    toll_[at(i, j)] = toll;
                }
            });
        }

        // The best way between two edges across from each other, and what it takes.
        [[nodiscard]] std::pair<MapLine, double> across(bool alongX) const {
            const MapPoint from = gate(alongX, -1), to = gate(alongX, 1);
            int heading = -1;
            MapLine line = easiest(from, to, heading, 30.f, [&](std::size_t a, std::size_t b, float run) {
                const float steep = std::abs(height_[a] - height_[b]) / run / search_.maxGrade;
                return 0.5f * (toll_[a] + toll_[b]) + 1.5f * steep * steep + 25.f * std::max(steep - 0.9f, 0.f);
            });
            double effort = 0;
            for (std::size_t i = 1; i < line.size(); ++i) {
                const double run = (line[i] - line[i - 1]).length();
                const float steep = std::abs(land_.heightAt(static_cast<float>(line[i].x), static_cast<float>(line[i].z)) - land_.heightAt(static_cast<float>(line[i - 1].x), static_cast<float>(line[i - 1].z))) /
                                    static_cast<float>(std::max(run, 0.1)) / search_.maxGrade;
                effort += run * (1.0 + 1.5 * steep * steep + 25.0 * std::max(steep - 0.9f, 0.f));
            }
            return {std::move(line), effort};
        }

    private:
        const Land& land_;
        RoadSearch search_;
        std::vector<float> height_, toll_;

        // Where a road comes in: low, level along the edge, and beside the water rather than in it.
        [[nodiscard]] MapPoint gate(bool alongX, int side) const {
            const float half = 0.5f * land_.size(), out = side * (half - std::max(search_.edge, 0.f));
            MapPoint best;
            float least = kFar;
            for (int k = 0; k <= 160; ++k) {
                const float v = half * 0.84f * (static_cast<float>(k) / 80.f - 1.f);
                const float x = alongX ? out : v, z = alongX ? v : out;
                const Site site = land_.at(x, z);
                float toll = site.height + 60.f * site.slope + 25.f * std::pow(std::abs(v) / half, 2.f);
                if (site.water < 20.f) toll += 6.f * (20.f - std::max(site.water, 0.f));
                if (toll < least) {
                    least = toll;
                    best = {x, z};
                }
            }
            return best;
        }
    };

}// namespace

std::vector<Vector3> Land::road(const RoadSearch& search) const {

    if (!(search.maxGrade > 0.f)) throw std::invalid_argument("Land: a road's steepest grade must be above 0");
    const RoadGrid grid(*this, search);
    auto one = grid.across(true), other = grid.across(false);
    MapLine line = one.second <= other.second ? std::move(one.first) : std::move(other.first);
    line = spaced(line, 6.0);
    ease(line, {}, 30);
    widen(line, {}, 1.4 * search.minRadius, 6.0);
    line = spaced(line, 36.0);
    std::vector<Vector3> out;
    for (const auto& p : line) out.emplace_back(static_cast<float>(p.x), heightAt(static_cast<float>(p.x), static_cast<float>(p.z)), static_cast<float>(p.z));
    return out;
}

// ── what stands on it ───────────────────────────────────────────────────────

void Land::place(OnLand thing) {

    if (!thing.object) throw std::invalid_argument("Land: there is nothing to place");
    placed_.push_back(std::move(thing));
}

void Land::place(std::shared_ptr<Object3D> object, LandClass what, LandBodies bodies) { place({std::move(object), what, std::move(bodies)}); }

void Land::label(Renderer& renderer) const {

    for (const auto& thing : placed_) {
        thing.object->traverseType<Mesh>([&](Mesh& mesh) { renderer.setObjectClassId(mesh, static_cast<std::uint32_t>(thing.what)); });
    }
}
