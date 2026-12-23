#include "BodyKit.hpp"

#include "threepp/extras/ShapeUtils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <unordered_map>

using namespace threepp;
using namespace threepp::vehicle::build;

namespace {

    constexpr float kPi = math::PI;

    Vector3 normalOf(const std::vector<Vector3>& points, const std::vector<int>& face) {

        Vector3 n;
        for (std::size_t i = 0; i < face.size(); ++i) {
            n = n + crossed(points[face[i]], points[face[(i + 1) % face.size()]]);
        }
        return n;// twice its area long
    }

    // From about the first point, or a small solid far from the origin loses its digits.
    float volumeOf(const Solid& s) {

        if (s.points.empty()) return 0.f;
        const Vector3 o = s.points.front();
        double sum = 0;
        for (const auto& f : s.faces) {
            const Vector3 a = s.points[f[0]] - o;
            for (std::size_t i = 1; i + 1 < f.size(); ++i) {
                sum += a.dot(crossed(s.points[f[i]] - o, s.points[f[i + 1]] - o));
            }
        }
        return static_cast<float>(sum / 6.0);
    }

    Vector3 squareTo(const Vector3& v, const Vector3& n) { return v - n * v.dot(n); }

}// namespace

// ---------------------------------------------------------------------- Solid

Solid Solid::moved(const Matrix4& m) const {

    Solid out = *this;
    for (auto& p : out.points) p.applyMatrix4(m);
    if (m.determinant() < 0.f) {
        for (auto& f : out.faces) std::reverse(f.begin(), f.end());
    }
    return out;
}

Solid Solid::moved(const Vector3& by) const {

    Solid out = *this;
    for (auto& p : out.points) p = p + by;
    return out;
}

Solid Solid::mirrored() const {

    Solid out = *this;
    for (auto& p : out.points) p.x = -p.x;
    for (auto& f : out.faces) std::reverse(f.begin(), f.end());
    return out;
}

Solid Solid::oriented() const {

    if (volumeOf(*this) >= 0.f) return *this;
    Solid out = *this;
    for (auto& f : out.faces) std::reverse(f.begin(), f.end());
    return out;
}

// ---------------------------------------------------------------------- frames

namespace threepp::vehicle::build {

    Matrix4 at(const Vector3& position) {

        Matrix4 m;
        m.setPosition(position);
        return m;
    }

    Matrix4 along(const Vector3& position, const Vector3& axis, const Vector3& front) {

        const Vector3 y = unit(axis);
        Vector3 z = squareTo(front, y);
        if (z.length() < 1e-4f) z = squareTo(std::abs(y.x) < 0.9f ? Vector3(1.f, 0.f, 0.f) : Vector3(0.f, 0.f, 1.f), y);
        z = unit(z);
        Matrix4 m;
        m.makeBasis(crossed(y, z), y, z);
        m.setPosition(position);
        return m;
    }

    Matrix4 turned(const Vector3& axis, float radians, const Vector3& about) {

        Matrix4 m;
        m.makeRotationAxis(unit(axis), radians);
        Vector3 p = about;
        p.applyMatrix4(m);
        m.setPosition(about - p);
        return m;
    }

    // ------------------------------------------------------------------ both sides

    Path across(const Path& left) {

        Path out = left;
        for (auto p = left.rbegin(); p != left.rend(); ++p) {
            if (p->x > 1e-4f) out.push_back(other(*p));
        }
        return out;
    }

    std::vector<Path> whole(const std::vector<Path>& half) {

        std::vector<Path> out;
        for (const auto& row : half) {
            Path r;
            for (std::size_t i = row.size(); i-- > 1;) r.push_back(other(row[i]));
            r.insert(r.end(), row.begin(), row.end());
            out.push_back(std::move(r));
        }
        return out;
    }

    // ------------------------------------------------------------------ outlines

    Outline circle(float radius, int sides) {

        Outline out;
        for (int i = 0; i < sides; ++i) {
            const float a = math::TWO_PI * static_cast<float>(i) / static_cast<float>(sides);
            out.emplace_back(radius * std::cos(a), radius * std::sin(a));
        }
        return out;
    }

    Outline roundedRect(float width, float height, float radius, int steps) {

        Outline out;
        const float x = 0.5f * width - radius, y = 0.5f * height - radius;
        const std::array<std::array<float, 3>, 4> corners{{{x, y, 0.f}, {-x, y, 0.5f}, {-x, -y, 1.f}, {x, -y, 1.5f}}};
        for (const auto& c : corners) {
            for (int k = 0; k <= steps; ++k) {
                const float a = kPi * (c[2] + 0.5f * static_cast<float>(k) / static_cast<float>(steps));
                out.emplace_back(c[0] + radius * std::cos(a), c[1] + radius * std::sin(a));
            }
        }
        return out;
    }

    // ------------------------------------------------------------------ solids

    Solid box(const Vector3& centre, const Vector3& size) {

        const Vector3 h = size * 0.5f;
        Solid out;
        for (const float z : {-h.z, h.z}) {
            out.points.push_back(centre + Vector3(-h.x, -h.y, z));
            out.points.push_back(centre + Vector3(h.x, -h.y, z));
            out.points.push_back(centre + Vector3(h.x, h.y, z));
            out.points.push_back(centre + Vector3(-h.x, h.y, z));
        }
        out.faces = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {3, 7, 6, 2}, {0, 4, 7, 3}, {1, 2, 6, 5}};
        return out;
    }

    Solid revolved(const Outline& profile, int sides, bool ring) {

        Solid out;
        const int m = static_cast<int>(profile.size());
        std::vector<int> first(m);
        std::vector<bool> pole(m);
        for (int j = 0; j < m; ++j) {
            first[j] = static_cast<int>(out.points.size());
            pole[j] = profile[j].x < 1e-6f;
            for (int i = 0; i < (pole[j] ? 1 : sides); ++i) {
                const float a = math::TWO_PI * static_cast<float>(i) / static_cast<float>(sides);
                out.points.emplace_back(profile[j].x * std::cos(a), profile[j].y, profile[j].x * std::sin(a));
            }
        }
        const auto point = [&](int j, int i) { return first[j] + (pole[j] ? 0 : i % sides); };
        for (int j = 0; j < (ring ? m : m - 1); ++j) {
            const int k = (j + 1) % m;
            for (int i = 0; i < sides; ++i) {
                std::vector<int> f{point(j, i), point(k, i)};
                if (!pole[k]) f.push_back(point(k, i + 1));
                if (!pole[j]) f.push_back(point(j, i + 1));
                if (f.size() > 2) out.faces.push_back(std::move(f));
            }
        }
        if (!ring) {
            for (const int j : {0, m - 1}) {
                if (pole[j]) continue;
                std::vector<int> f;
                for (int i = 0; i < sides; ++i) f.push_back(point(j, j == 0 ? i : sides - 1 - i));
                out.faces.push_back(std::move(f));
            }
        }
        return out.oriented();
    }

    Solid cylinder(float radius, float y0, float y1, int sides) { return revolved({{radius, y0}, {radius, y1}}, sides); }

    Solid loft(const std::vector<Path>& sections, bool ring) {

        Solid out;
        const int n = static_cast<int>(sections.front().size()), m = static_cast<int>(sections.size());
        for (const auto& s : sections) out.points.insert(out.points.end(), s.begin(), s.end());
        for (int j = 0; j < (ring ? m : m - 1); ++j) {
            const int k = (j + 1) % m;
            for (int i = 0; i < n; ++i) {
                const int i2 = (i + 1) % n;
                out.faces.push_back({j * n + i, j * n + i2, k * n + i2, k * n + i});
            }
        }
        if (!ring) {
            std::vector<int> a, b;
            for (int i = 0; i < n; ++i) {
                a.push_back(n - 1 - i);
                b.push_back((m - 1) * n + i);
            }
            out.faces.push_back(a);
            out.faces.push_back(b);
        }
        return out.oriented();
    }

    Solid extruded(const Outline& outline, float z0, float z1) {

        Path a, b;
        for (const auto& p : outline) {
            a.emplace_back(p.x, p.y, z0);
            b.emplace_back(p.x, p.y, z1);
        }
        return loft({a, b});
    }

    Solid plate(const Path& outline, float thick) {

        std::vector<int> all(outline.size());
        for (std::size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int>(i);
        const Vector3 n = unit(normalOf(outline, all)) * (0.5f * thick);
        Path a, b;
        for (const auto& p : outline) {
            a.push_back(p - n);
            b.push_back(p + n);
        }
        return loft({a, b});
    }

    Solid swept(const Path& path, const Outline& section, bool ring, const Vector3& up, const std::vector<float>& scale) {

        const int m = static_cast<int>(path.size());
        std::vector<Path> sections;
        Vector3 side;
        for (int i = 0; i < m; ++i) {
            const Vector3 before = i > 0 ? path[i] - path[i - 1] : (ring ? path[0] - path[m - 1] : path[1] - path[0]);
            const Vector3 after = i + 1 < m ? path[i + 1] - path[i] : (ring ? path[0] - path[m - 1] : path[m - 1] - path[m - 2]);
            const Vector3 way = unit(unit(before) + unit(after));
            if (i == 0) {
                side = squareTo(up, way);
                if (side.length() < 0.05f) side = squareTo(std::abs(way.x) < 0.8f ? Vector3(1.f, 0.f, 0.f) : Vector3(0.f, 0.f, 1.f), way);
            }
            side = unit(squareTo(side, way));
            const Vector3 other = crossed(way, side);
            // on the slant of a corner the section is wider, by as much as keeps the tube round
            const float half = std::sqrt(std::max(0.5f * (1.f + unit(before).dot(unit(after))), 0.3f));
            const Vector3 fold = unit(after) - unit(before);
            const Vector3 bend = fold.length() > 1e-4f ? unit(fold) : Vector3();
            const float s = scale.empty() ? 1.f : scale[i];
            Path here;
            for (const auto& p : section) {
                Vector3 q = side * (p.x * s) + other * (p.y * s);
                q = q + bend * (q.dot(bend) * (1.f / half - 1.f));
                here.push_back(path[i] + q);
            }
            sections.push_back(std::move(here));
        }
        return loft(sections, ring);
    }

    Solid tube(const Path& path, float radius, int sides) { return swept(path, circle(radius, sides)); }

    Solid tube(const Vector3& a, const Vector3& b, float radius, int sides) { return swept({a, b}, circle(radius, sides)); }

    Solid torus(float radius, float wire, int around, int sides) {

        Path path;
        for (int i = 0; i < around; ++i) {
            const float a = math::TWO_PI * static_cast<float>(i) / static_cast<float>(around);
            path.emplace_back(radius * std::cos(a), 0.f, radius * std::sin(a));
        }
        return swept(path, circle(wire, sides), true);
    }

    Solid spring(float radius, float wire, float length, float turns, int around, int sides) {

        constexpr float flat = 0.7f;
        const float all = turns + 2.f * flat;
        const int n = static_cast<int>(all * static_cast<float>(around));
        Path path;
        for (int i = 0; i <= n; ++i) {
            const float t = all * static_cast<float>(i) / static_cast<float>(n);
            const float s = std::clamp((t - flat) / turns, 0.f, 1.f);
            const float a = math::TWO_PI * t;
            path.emplace_back(radius * std::cos(a), wire + (length - 2.f * wire) * s, radius * std::sin(a));
        }
        return swept(path, circle(wire, sides));
    }

    Solid sheet(const std::vector<Path>& rows, float thick, const std::function<Vector3(const Vector3&)>& out,
                const std::vector<std::pair<int, int>>& holes) {

        Solid s;
        const int m = static_cast<int>(rows.size()), n = static_cast<int>(rows.front().size());
        for (const auto& row : rows) s.points.insert(s.points.end(), row.begin(), row.end());
        std::vector<bool> open(static_cast<std::size_t>(m) * n, false);
        for (const auto& [i, j] : holes) open[static_cast<std::size_t>(i) * n + j] = true;
        const auto quad = [n](int i, int j) { return std::vector<int>{i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j}; };
        float facing = 0.f;// all of it, one way or the other
        for (int i = 0; i + 1 < m; ++i) {
            for (int j = 0; j + 1 < n; ++j) {
                if (open[static_cast<std::size_t>(i) * n + j]) continue;
                const auto f = quad(i, j);
                Vector3 middle;
                for (const int k : f) middle = middle + s.points[k] * 0.25f;
                facing += normalOf(s.points, f).dot(unit(out(middle)));
            }
        }
        std::vector<std::vector<int>> faces;
        std::vector<int> column;
        for (int i = 0; i + 1 < m; ++i) {
            for (int j = 0; j + 1 < n; ++j) {
                if (open[static_cast<std::size_t>(i) * n + j]) continue;
                auto f = quad(i, j);
                if (facing < 0.f) std::reverse(f.begin(), f.end());
                // a twisted one is folded along the diagonal that stands out
                const Vector3 &a = s.points[f[0]], &b = s.points[f[1]], &c = s.points[f[2]], &d = s.points[f[3]];
                const float proud = 0.5f * (a + c - b - d).dot(unit(normalOf(s.points, f)));
                if (proud > 3e-4f) {
                    faces.push_back({f[0], f[1], f[2]});
                    faces.push_back({f[0], f[2], f[3]});
                } else if (proud < -3e-4f) {
                    faces.push_back({f[0], f[1], f[3]});
                    faces.push_back({f[1], f[2], f[3]});
                } else {
                    faces.push_back(f);
                }
                column.resize(faces.size(), j);
            }
        }

        // the inner skin, along the mean of the faces' normals as far as makes it `thick`
        const std::size_t count = s.points.size();
        std::vector<Vector3> mean(count);
        std::vector<Vector3> normals;
        std::vector<bool> used(count, false);
        for (const auto& f : faces) {
            normals.push_back(unit(normalOf(s.points, f)));
            for (const int k : f) {
                mean[k] = mean[k] + normals.back();
                used[k] = true;
            }
        }
        std::vector<float> least(count, 1.f);
        for (auto& v : mean) v = unit(v);
        for (std::size_t i = 0; i < faces.size(); ++i) {
            for (const int k : faces[i]) least[k] = std::min(least[k], mean[k].dot(normals[i]));
        }
        std::vector<int> outer(count, -1), inner(count, -1);
        Solid result;
        for (std::size_t k = 0; k < count; ++k) {
            if (!used[k]) continue;
            outer[k] = static_cast<int>(result.points.size());
            result.points.push_back(s.points[k]);
            inner[k] = static_cast<int>(result.points.size());
            result.points.push_back(s.points[k] - mean[k] * (thick / std::max(least[k], 0.5f)));
        }
        std::set<std::pair<int, int>> edges;
        for (const auto& f : faces) {
            for (std::size_t i = 0; i < f.size(); ++i) edges.emplace(f[i], f[(i + 1) % f.size()]);
        }
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto& f = faces[i];
            std::vector<int> top, under;
            for (const int k : f) top.push_back(outer[k]);
            for (auto k = f.rbegin(); k != f.rend(); ++k) under.push_back(inner[*k]);
            result.faces.push_back(top);
            result.tags.push_back(column[i]);
            result.faces.push_back(under);
            result.tags.push_back(kInside);
        }
        for (const auto& [a, b] : edges) {
            if (edges.contains({b, a})) continue;
            result.faces.push_back({outer[b], outer[a], inner[a], inner[b]});
            result.tags.push_back(kEdge);
        }
        return result;
    }

    // ------------------------------------------------------------------ curves

    namespace {

        // Its slope at every point, by the length of the way from one to the next: a parabola through three.
        Path slopesOf(const Path& p, bool ring) {

            const int n = static_cast<int>(p.size());
            Path out(p.size());
            if (n < 2) return out;
            const auto far = [&](int i, int k) { return std::max(p[i].distanceTo(p[k]), 1e-6f); };
            for (int i = 0; i < n; ++i) {
                if (!ring && (i == 0 || i == n - 1)) continue;
                const int a = (i + n - 1) % n, b = (i + 1) % n;
                const float h0 = far(a, i), h1 = far(i, b);
                out[i] = ((p[b] - p[i]) * (h0 / h1) + (p[i] - p[a]) * (h1 / h0)) * (1.f / (h0 + h1));
            }
            if (!ring) {
                const Vector3 first = (p[1] - p[0]) * (1.f / far(0, 1)), last = (p[n - 1] - p[n - 2]) * (1.f / far(n - 2, n - 1));
                out[0] = n > 2 ? first * 2.f - out[1] : first;
                out[n - 1] = n > 2 ? last * 2.f - out[n - 2] : last;
            }
            return out;
        }

        Vector3 blend(const Vector3& a, const Vector3& b, const Vector3& da, const Vector3& db, float t) {

            const float h = a.distanceTo(b), t2 = t * t, t3 = t2 * t;
            return a * (2.f * t3 - 3.f * t2 + 1.f) + da * (h * (t3 - 2.f * t2 + t)) + b * (3.f * t2 - 2.f * t3) + db * (h * (t3 - t2));
        }

    }// namespace

    Path eased(const Path& path, int steps, bool ring) {

        const int n = static_cast<int>(path.size());
        const Path slope = slopesOf(path, ring);
        Path out;
        for (int i = 0; i < (ring ? n : n - 1); ++i) {
            const int k = (i + 1) % n;
            for (int j = 0; j < steps; ++j) out.push_back(blend(path[i], path[k], slope[i], slope[k], static_cast<float>(j) / static_cast<float>(steps)));
        }
        if (!ring) out.push_back(path.back());
        return out;
    }

    std::vector<Path> eased(const std::vector<Path>& sections, int steps, int round) {

        std::vector<Path> lines(sections.front().size()), out;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            for (const auto& s : sections) lines[i].push_back(s[i]);
            lines[i] = eased(lines[i], steps);
        }
        for (std::size_t j = 0; j < lines.front().size(); ++j) {
            Path s;
            for (const auto& l : lines) s.push_back(l[j]);
            out.push_back(round > 1 ? eased(s, round, true) : std::move(s));
        }
        return out;
    }

    Skin::Skin(std::vector<Path> rows, std::vector<int> folds): rows_(std::move(rows)), folds_(std::move(folds)) {

        slopes_ = rows_;
        for (std::size_t j = 0; j < rows_.front().size(); ++j) {
            Path line;
            for (const auto& r : rows_) {
                if (r.size() <= j) break;
                line.push_back(r[j]);
            }
            const Path s = slopesOf(line, false);
            for (std::size_t i = 0; i < s.size(); ++i) slopes_[i][j] = s[i];
        }
        folds_.push_back(0);
        folds_.push_back(columns() - 1);
        std::sort(folds_.begin(), folds_.end());
        folds_.erase(std::unique(folds_.begin(), folds_.end()), folds_.end());
    }

    Vector3 Skin::at(float column, float row) const {

        const int i = std::clamp(static_cast<int>(std::floor(row + 1e-5f)), 0, rows() - 1);
        const float t = row - static_cast<float>(i);
        const bool more = t > 1e-4f && i + 1 < rows();
        const int wide = more ? std::min(columns(i), columns(i + 1)) : columns(i);
        const int j = std::clamp(static_cast<int>(std::floor(column + 1e-5f)), 0, wide - 2);
        // between which two folds
        const auto next = std::upper_bound(folds_.begin(), folds_.end(), j);
        const int from = *(next - 1), to = std::min(*next, wide - 1);
        Path across;
        for (int k = from; k <= to; ++k) {
            across.push_back(more ? blend(rows_[i][k], rows_[i + 1][k], slopes_[i][k], slopes_[i + 1][k], t) : rows_[i][k]);
        }
        const Path slope = slopesOf(across, false);
        const int q = j - from;
        return blend(across[q], across[q + 1], slope[q], slope[q + 1], column - static_cast<float>(j));
    }

    Vector3 Skin::normal(float column, float row, const Vector3& out) const {

        constexpr float e = 0.02f;
        const float u = std::clamp(column, e, static_cast<float>(columns() - 1) - e), v = std::clamp(row, e, static_cast<float>(rows() - 1) - e);
        const Vector3 n = unit(crossed(at(u + e, v) - at(u - e, v), at(u, v + e) - at(u, v - e)));
        return n.dot(out) < 0.f ? n * -1.f : n;
    }

    // ------------------------------------------------------------------ paths

    Path bent(const Path& path, float radius, int steps) {

        if (path.size() < 3) return path;
        Path out{path.front()};
        for (std::size_t i = 1; i + 1 < path.size(); ++i) {
            const Vector3 u = path[i - 1] - path[i], w = path[i + 1] - path[i];
            const float lu = u.length(), lw = w.length();
            const float angle = std::acos(std::clamp(unit(u).dot(unit(w)), -1.f, 1.f));
            if (angle > kPi - 0.02f) {
                out.push_back(path[i]);
                continue;
            }
            const float d = std::min({radius / std::tan(0.5f * angle), 0.48f * lu, 0.48f * lw});
            const float r = d * std::tan(0.5f * angle);
            const Vector3 in = unit(unit(u) + unit(w));
            const Vector3 centre = path[i] + in * (r / std::sin(0.5f * angle));
            const Vector3 from = path[i] + unit(u) * d - centre;
            const Vector3 axis = unit(crossed(unit(w), unit(u)) * -1.f);
            const Vector3 end = path[i] + unit(w) * d - centre;
            const float sweep = std::acos(std::clamp(unit(from).dot(unit(end)), -1.f, 1.f));
            // whichever way round leads to the end
            Matrix4 m;
            m.makeRotationAxis(axis, sweep);
            Vector3 test = from;
            test.applyMatrix4(m);
            const float way = (test - end).length() < 0.1f * r + 1e-5f ? 1.f : -1.f;
            for (const auto& p : arc(centre, from, axis, way * sweep, steps)) out.push_back(p);
        }
        out.push_back(path.back());
        return out;
    }

    Path arc(const Vector3& centre, const Vector3& from, const Vector3& axis, float radians, int steps) {

        Path out;
        for (int k = 0; k <= steps; ++k) {
            Matrix4 m;
            m.makeRotationAxis(axis, radians * static_cast<float>(k) / static_cast<float>(steps));
            Vector3 p = from;
            p.applyMatrix4(m);
            out.push_back(centre + p);
        }
        return out;
    }

    // ------------------------------------------------------------------ Part

    void Part::face(std::vector<Corner>& out, const std::vector<Corner>& polygon, const Vector3& normal) {

        const auto n = polygon.size();
        const auto put = [&](std::size_t a, std::size_t b, std::size_t c) {
            const Vector3 area = crossed(polygon[b].position - polygon[a].position, polygon[c].position - polygon[a].position);
            if (area.length() < 1e-10f) return;
            out.push_back(polygon[a]);
            out.push_back(polygon[b]);
            out.push_back(polygon[c]);
        };
        if (n == 3) return put(0, 1, 2);
        bool convex = true;
        for (std::size_t i = 0; i < n && convex; ++i) {
            const Vector3 a = polygon[(i + 1) % n].position - polygon[i].position, b = polygon[(i + 2) % n].position - polygon[(i + 1) % n].position;
            convex = crossed(a, b).dot(normal) > -1e-9f;
        }
        if (n == 4 && convex) {
            const bool first = polygon[0].position.distanceTo(polygon[2].position) <= polygon[1].position.distanceTo(polygon[3].position);
            if (first) {
                put(0, 1, 2);
                put(0, 2, 3);
            } else {
                put(1, 2, 3);
                put(1, 3, 0);
            }
            return;
        }
        if (convex) {
            // from both ends inwards: a fan about one corner makes slivers
            std::size_t a = 0, b = n - 1;
            while (b - a > 1) {
                put(a, a + 1, b);
                ++a;
                if (b - a > 1) {
                    put(a, b - 1, b);
                    --b;
                }
            }
            return;
        }
        const Vector3 u = unit(squareTo(std::abs(normal.x) < 0.8f ? Vector3(1.f, 0.f, 0.f) : Vector3(0.f, 1.f, 0.f), normal));
        const Vector3 v = crossed(normal, u);
        std::vector<Vector2> flat;
        for (const auto& c : polygon) flat.emplace_back(c.position.dot(u), c.position.dot(v));
        std::vector<std::vector<Vector2>> holes;
        std::map<std::pair<std::size_t, std::size_t>, int> rim;// how much oftener an edge is to be run than it has been
        const auto run = [&](std::size_t a, std::size_t b, int times) { rim[std::minmax(a, b)] += a < b ? times : -times; };
        for (std::size_t i = 0; i < n; ++i) run(i, (i + 1) % n, 1);
        for (const auto& t : shapeutils::triangulateShape(flat, holes)) {
            put(t[0], t[1], t[2]);
            for (int k = 0; k < 3; ++k) run(t[k], t[(k + 1) % 3], -1);
        }
        // Where an outline crosses itself by a hair a sliver was left out: what remains of the rim goes round it.
        std::multimap<std::size_t, std::size_t> rest;
        for (const auto& [edge, times] : rim) {
            for (int k = 0; k < std::abs(times); ++k) times > 0 ? rest.emplace(edge.first, edge.second) : rest.emplace(edge.second, edge.first);
        }
        while (!rest.empty()) {
            const auto from = rest.begin()->first;
            std::size_t last = from;
            for (auto next = rest.find(from); next != rest.end() && next->second != from; next = rest.find(last)) {
                if (last != from) put(from, last, next->second);
                last = next->second;
                rest.erase(next);
            }
            rest.erase(rest.find(last));
        }
    }

    void Part::add(const Solid& solid, Slot slot, const Matrix4& m, float bevel, float crease) { add(solid.moved(m), slot, bevel, crease); }

    void Part::both(const Solid& solid, Slot slot, float bevel, float crease) {

        add(solid, slot, bevel, crease);
        add(solid.mirrored(), slot, bevel, crease);
    }

    void Part::both(const Solid& solid, const Choice& slot, float bevel, float crease) {

        add(solid, slot, bevel, crease);
        add(solid.mirrored(), slot, bevel, crease);
    }

    void Part::add(const Solid& s, Slot slot, float bevel, float crease) {

        add(s, [slot](int) { return slot; }, bevel, crease);
    }

    void Part::add(const Solid& s, const Choice& slot, float bevel, float crease) {

        const auto& P = s.points;
        const auto& F = s.faces;
        const auto of = [&](std::size_t f) -> std::vector<Corner>& { return corners_[slot(s.tags.empty() ? 0 : s.tags[f])]; };
        const float alike = std::cos(crease * math::DEG2RAD);

        // the corners of the faces, numbered; one also stands for the edge that leaves it
        std::vector<int> start(F.size()), faceOf, before, after, point;
        for (std::size_t f = 0; f < F.size(); ++f) {
            start[f] = static_cast<int>(point.size());
            const auto n = static_cast<int>(F[f].size());
            for (int i = 0; i < n; ++i) {
                point.push_back(F[f][i]);
                faceOf.push_back(static_cast<int>(f));
                before.push_back(start[f] + (i + n - 1) % n);
                after.push_back(start[f] + (i + 1) % n);
            }
        }
        const auto corners = static_cast<int>(point.size());
        std::vector<int> first(P.size() + 1, 0), at_(corners);// the corners at a point
        for (const int v : point) ++first[v + 1];
        for (std::size_t v = 0; v < P.size(); ++v) first[v + 1] += first[v];
        {
            auto fill = first;
            for (int c = 0; c < corners; ++c) at_[fill[point[c]]++] = c;
        }
        // the same edge in the face beside
        std::vector<int> twin(corners, -1);
        bool closed = true;
        for (int c = 0; c < corners; ++c) {
            const int to = point[after[c]];
            for (int k = first[to]; k < first[to + 1] && twin[c] < 0; ++k) {
                if (point[after[at_[k]]] == point[c]) twin[c] = at_[k];
            }
            closed = closed && twin[c] >= 0;
        }

        std::vector<Vector3> normal(F.size());
        std::vector<float> area(F.size()), width(F.size());
        for (std::size_t f = 0; f < F.size(); ++f) {
            const Vector3 n = normalOf(P, F[f]);
            area[f] = 0.5f * n.length();
            normal[f] = unit(n);
            float round = 0.f;
            for (std::size_t i = 0; i < F[f].size(); ++i) round += P[F[f][i]].distanceTo(P[F[f][(i + 1) % F[f].size()]]);
            width[f] = std::min(bevel, 0.84f * area[f] / std::max(round, 1e-9f));
        }
        for (std::size_t f = 0; f < F.size(); ++f) {// one without an area goes with what is beside its longest edge
            if (area[f] > 1e-11f) continue;
            float most = 0.f;
            for (int c = start[f]; c < start[f] + static_cast<int>(F[f].size()); ++c) {
                const float l = P[point[c]].distanceTo(P[point[after[c]]]);
                if (l > most && twin[c] >= 0 && area[faceOf[twin[c]]] > 1e-11f) {
                    most = l;
                    normal[f] = normal[faceOf[twin[c]]];
                }
            }
            width[f] = bevel;
        }
        const auto sharp = [&](int c) { return twin[c] < 0 || normal[faceOf[c]].dot(normal[faceOf[twin[c]]]) < alike; };

        // Round every point its faces fall into sectors, from one sharp edge to the next. Those of a sector are
        // one surface: they share a normal, and a place that is drawn in from the edges.
        std::vector<Corner> places;
        std::vector<int> sector(corners, -1);
        std::vector<std::vector<int>> caps;
        std::vector<int> loop;
        for (std::size_t v = 0; v < P.size(); ++v) {
            const auto all = static_cast<std::size_t>(first[v + 1] - first[v]);
            for (int k = first[v]; k < first[v + 1]; ++k) {
                if (sector[at_[k]] >= 0) continue;
                // round the point, from behind a sharp edge if there is one
                int from = at_[k];
                int c = from;
                for (std::size_t i = 0; i < all; ++i) {
                    if (sharp(before[c])) {
                        from = c;
                        break;
                    }
                    c = twin[before[c]];
                    if (c == at_[k]) break;
                }
                loop.clear();
                int edges = 0;
                c = from;
                do {
                    loop.push_back(c);
                    if (sharp(c)) ++edges;
                    if (twin[c] < 0) break;
                    c = after[twin[c]];
                } while (c != from && loop.size() < all);
                const int begun = static_cast<int>(places.size());
                for (std::size_t i = 0; i < loop.size();) {
                    std::size_t j = i;
                    Vector3 sum;
                    float w = bevel;
                    for (;; ++j) {
                        c = loop[j];
                        const int f = faceOf[c];
                        const Vector3 a = unit(P[point[before[c]]] - P[v]), b = unit(P[point[after[c]]] - P[v]);
                        if (area[f] > 1e-11f) sum = sum + normal[f] * std::acos(std::clamp(a.dot(b), -1.f, 1.f));
                        w = std::min(w, width[f]);
                        sector[c] = static_cast<int>(places.size());
                        if (sharp(c) || j + 1 == loop.size()) break;
                    }
                    Vector3 move;
                    if (closed && bevel > 0.f && edges > 1) {
                        const int a = loop[i], b = loop[j];
                        const Vector3 back = P[point[before[a]]] - P[v], on = P[point[after[b]]] - P[v];
                        const Vector3 inA = crossed(normal[faceOf[a]], unit(back) * -1.f), inB = crossed(normal[faceOf[b]], unit(on));
                        const Vector3 both = inA + inB;
                        const float most = 0.45f * std::min(back.length(), on.length());// in a sharp point it does not run away
                        move = both.length() > 0.05f ? both * (w / (1.f + inA.dot(inB))) : unit(unit(back) + unit(on)) * most;
                        if (inA.dot(inB) > 0.9f) {// from a straight edge along what leads away from it, so that lines stay lines
                            const Vector3 in = unit(both);
                            float best = 0.75f;
                            for (std::size_t k = i; k < j; ++k) {
                                const Vector3 d = unit(P[point[after[loop[k]]]] - P[v]);
                                if (const float s_ = d.dot(in); s_ > best) {
                                    best = s_;
                                    move = d * (w / s_);
                                }
                            }
                        }
                        if (const float l = move.length(); l > most && l > 0.f) move = move * (most / l);
                    }
                    places.push_back({P[v] + move, unit(sum, normal[faceOf[loop[i]]])});
                    i = j + 1;
                }
                if (closed && bevel > 0.f && static_cast<int>(places.size()) - begun > 2) {
                    std::vector<int> cap{faceOf[loop.front()]};
                    for (int i = static_cast<int>(places.size()); i-- > begun;) cap.push_back(i);
                    caps.push_back(std::move(cap));
                }
            }
        }

        std::vector<Corner> polygon;
        for (std::size_t f = 0; f < F.size(); ++f) {
            if (area[f] < 1e-12f) continue;
            polygon.clear();
            for (std::size_t i = 0; i < F[f].size(); ++i) polygon.push_back(places[sector[start[f] + static_cast<int>(i)]]);
            face(of(f), polygon, normal[f]);
        }
        if (!closed || bevel <= 0.f) return;
        // a strip along every sharp edge
        for (int c = 0; c < corners; ++c) {
            const int t = twin[c];
            if (c > t || !sharp(c)) continue;
            polygon = {places[sector[after[c]]], places[sector[c]], places[sector[after[t]]], places[sector[t]]};
            face(of(faceOf[c]), polygon, unit(normal[faceOf[c]] + normal[faceOf[t]]));
        }
        // and a cap on every corner where more than two sectors meet
        for (const auto& cap : caps) {
            polygon.clear();
            Vector3 sum;
            for (std::size_t i = 1; i < cap.size(); ++i) {
                polygon.push_back(places[cap[i]]);
                sum = sum + places[cap[i]].normal;
            }
            face(of(static_cast<std::size_t>(cap.front())), polygon, unit(sum));
        }
    }

    void Part::merge(const Part& other) {

        for (const auto& [slot, corners] : other.corners_) {
            auto& mine = corners_[slot];
            mine.insert(mine.end(), corners.begin(), corners.end());
        }
    }

    Part Part::mirrored() const {

        Part out = *this;
        for (auto& [slot, corners] : out.corners_) {
            for (auto& c : corners) {
                c.position.x = -c.position.x;
                c.normal.x = -c.normal.x;
            }
            for (std::size_t i = 0; i + 2 < corners.size(); i += 3) std::swap(corners[i + 1], corners[i + 2]);
        }
        return out;
    }

    Part Part::moved(const Matrix4& m) const {

        Part out = *this;
        const Vector3 zero = Vector3().applyMatrix4(m);
        for (auto& [slot, corners] : out.corners_) {
            for (auto& c : corners) {
                c.position.applyMatrix4(m);
                c.normal = unit(c.normal.applyMatrix4(m) - zero);
            }
        }
        return out;
    }

    void Part::bolt(const Vector3& position, const Vector3& normal, float across, Slot slot) {

        const Matrix4 m = along(position, normal);
        add(revolved({{across, -0.001f}, {across, 0.12f * across}, {0.96f * across, 0.2f * across}}, 12), slot, m);
        add(revolved({{0.68f * across, 0.f}, {0.68f * across, 0.75f * across}, {0.5f * across, 0.92f * across}}, 6), slot, m, 0.f, 20.f);
    }

    std::map<Slot, std::shared_ptr<BufferGeometry>> Part::build(const Vector3& origin) const {

        std::map<Slot, std::shared_ptr<BufferGeometry>> out;
        for (const auto& [slot, corners] : corners_) {
            if (corners.empty()) continue;
            std::vector<float> positions, normals, uvs;
            std::vector<unsigned int> index;
            std::unordered_map<std::uint64_t, std::vector<unsigned int>> seen;
            for (const auto& c : corners) {
                const Vector3 p = c.position - origin;
                // metres of the surface, laid on from the side it faces
                const Vector3 n(std::abs(c.normal.x), std::abs(c.normal.y), std::abs(c.normal.z));
                const Vector2 uv = n.x > n.y && n.x > n.z ? Vector2(p.z, p.y) : (n.y > n.z ? Vector2(p.x, p.z) : Vector2(p.x, p.y));
                const auto cell = [](float v) { return static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(v * 2e4f)) & 0x1fffff); };
                auto& same = seen[cell(p.x) << 42 | cell(p.y) << 21 | cell(p.z)];
                unsigned int found = ~0u;
                for (const unsigned int k : same) {
                    if (normals[3 * k] * c.normal.x + normals[3 * k + 1] * c.normal.y + normals[3 * k + 2] * c.normal.z > 0.9999f &&
                        std::abs(uvs[2 * k] - uv.x) + std::abs(uvs[2 * k + 1] - uv.y) < 1e-4f) {
                        found = k;
                        break;
                    }
                }
                if (found == ~0u) {
                    found = static_cast<unsigned int>(positions.size() / 3);
                    positions.insert(positions.end(), {p.x, p.y, p.z});
                    normals.insert(normals.end(), {c.normal.x, c.normal.y, c.normal.z});
                    uvs.insert(uvs.end(), {uv.x, uv.y});
                    same.push_back(found);
                }
                index.push_back(found);
            }
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));
            geometry->setIndex(index);
            geometry->computeBoundingBox();
            geometry->computeBoundingSphere();
            out[slot] = geometry;
        }
        return out;
    }

    std::size_t Part::triangles() const {

        std::size_t n = 0;
        for (const auto& [slot, corners] : corners_) n += corners.size() / 3;
        return n;
    }

}// namespace threepp::vehicle::build
