// Plots in three dimensions. What is data is rendered here, on the CPU, into a
// picture with depth, light, shadows and smooth edges, so that a figure looks the same
// in a window, in a file and on a machine without a GPU. The walls, the ticks and
// the text around it are drawn as everywhere else. Axes::object() gives the same
// things as meshes, for a scene and its renderer.

#include "Marks.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/geometries/TubeGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <cstring>
#include <numbers>
#include <stdexcept>

using namespace threepp;
using namespace threepp::plot;

namespace threepp::plot {

    // ---- What there is to render, in the box: x and y on its floor, z up, its
    // longest side 1 and its middle at the origin. ------------------------------------

    struct Corner {
        Vector3 at, normal;
        float value{0};     // 0 to 1, along the colours
        float u{0}, v{0};   // a mesh line wherever one of them is whole
        float level{0};     // a contour wherever it is whole
        float open{1};      // what reaches it of the light from all around
        float lit{1};       // and of the light from one side
        float tone{1};      // makes its colour darker
        std::uint32_t spot{0};// of those that Drawn3::spots gives, the one it stands for
    };

    struct Solid {
        std::vector<Corner> corners;
        std::vector<std::uint32_t> faces;
        std::vector<Vector3> colors;// linear, 256 of them
        bool mesh{false}, contours{false}, flat{false}, banded{false};
        float opacity{1};
        // Of a field of heights: its columns and rows, for what shades what.
        int cols{0}, rows{0};
        // The corners from `cuts` on are where the box cuts it, and have the light of one inside.
        size_t cuts{0};
        std::vector<std::uint32_t> inside;
        size_t mark{0};// of the axes
    };

    struct Ball {
        Vector3 at;
        float radius;// units of the figure, in the middle of the box
        Vector3 color;
    };

    struct Rod {
        Vector3 a, b;
        float radius;// units of the figure
        Vector3 colorA, colorB;
        bool arrow{false};// with a head at b
        float end{-1};    // its radius at b, if it is another: of such a head
    };

    // Text at a point, in front of everything.
    struct Word {
        Vector3 at;
        std::string text;
        Rgba color;
        float dx, dy;
        bool arrow;
    };

    // Points and lines of one opacity.
    struct Cloud {
        std::vector<Ball> balls;
        std::vector<Rod> rods;
        float opacity{1};
    };

    // What is on the limits is within them.
    constexpr float kHair = 1.0e-4f;

    inline Vector3 between(const Vector3& a, const Vector3& b, float t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }

    struct Scene3 {
        const Theme& theme;
        Scale x, y, z;// to the box
        std::vector<Solid> solids;
        std::vector<Cloud> clouds = std::vector<Cloud>(1);// what is opaque, and each mark that is not
        // Drawn on the floor with lines.
        std::vector<std::pair<std::vector<Vector3>, Rgba>> floor;
        struct Shadow {
            Vector3 at;
            float radius, opacity;
        };
        std::vector<Shadow> shadows;// of balls
        std::vector<Word> words;
        float fade{1};// of the mark being built, where another stands out

        [[nodiscard]] Vector3 at(double px, double py, double pz) const { return {x(px), y(py), z(pz)}; }
        [[nodiscard]] Vector3 half() const { return {x.to, y.to, z.to}; }
        [[nodiscard]] bool holds(const Vector3& p) const { return std::abs(p.x) <= x.to + kHair && std::abs(p.y) <= y.to + kHair && std::abs(p.z) <= z.to + kHair; }

        // Where a mark of this opacity puts its points and lines.
        Cloud& cloud(float opacity) {
            opacity *= fade;
            return opacity >= 1.f ? clouds.front() : clouds.emplace_back(Cloud{{}, {}, opacity});
        }

        // Leaves of a rod what is in the box. Returns whether there is any.
        [[nodiscard]] bool cut(Rod& rod) const {
            float from = 0.f, to = 1.f;
            for (size_t k = 0; k < 3; ++k) {
                const float a = rod.a[k], way = rod.b[k] - a, end = half()[k] + kHair;
                if (way == 0.f) {
                    if (std::abs(a) > end) return false;
                    continue;
                }
                const float p = (-end - a) / way, q = (end - a) / way;
                from = std::max(from, std::min(p, q));
                to = std::min(to, std::max(p, q));
            }
            if (from > to) return false;
            const Rod all = rod;
            if (from > 0.f) {
                rod.a = between(all.a, all.b, from);
                rod.colorA = between(all.colorA, all.colorB, from);
            }
            if (to < 1.f) {
                rod.b = between(all.a, all.b, to);
                rod.colorB = between(all.colorA, all.colorB, to);
            }
            return true;
        }
        // A step (u, v, w) from a point, in the box.
        [[nodiscard]] Vector3 way(double px, double py, double pz, double u, double v, double w) const {
            const auto along = [](const Scale& s, double at, double by) {
                const double full = s.to - s.from;
                return static_cast<float>(s.log ? by * full / (at * std::log(s.hi / s.lo)) : by * full / (s.hi - s.lo));
            };
            return {along(x, px, u), along(y, py, v), along(z, pz, w)};
        }
    };

    // A unit of the figure, where the box is as wide as a plot of ordinary size.
    constexpr float kUnit = 1.f / 420.f;

    class Drawn3: public Drawn {
    public:
        [[nodiscard]] bool is3d() const override { return true; }
        void draw(const Frame&) const override {}
        virtual void build(Scene3& scene, const Rgba& color) const = 0;
        // Points that can be read, and what is said of them.
        struct Spot {
            double x, y, z;
            std::string extra;
        };
        virtual void spots(const std::function<void(const Spot&)>&) const {}
    };

    // A picture being rendered, with more samples than pixels.
    class Raster {

    public:
        static constexpr int kBand = 32;// rows that one thread takes at a time
        int w{0}, h{0};
        std::vector<float> depth;  // 1 / distance: larger is nearer, 0: nothing there
        std::vector<Vector3> color;// linear
        std::vector<float> cover;

        // Empties it. The memory stays, as getting it anew takes longer than filling it.
        void start(int width, int height) {
            w = width;
            h = height;
            const size_t n = static_cast<size_t>(w) * h;
            if (depth.size() < n) {
                depth.resize(n);
                color.resize(n);
                cover.resize(n);
            }
            ThreadPool::shared().parallelFor(0, bands(), [&](int band) {
                const size_t from = static_cast<size_t>(band) * kBand * w, to = std::min(n, from + static_cast<size_t>(kBand) * w);
                std::fill(depth.begin() + static_cast<std::ptrdiff_t>(from), depth.begin() + static_cast<std::ptrdiff_t>(to), 0.f);
                std::fill(cover.begin() + static_cast<std::ptrdiff_t>(from), cover.begin() + static_cast<std::ptrdiff_t>(to), 0.f);
            });
        }

        [[nodiscard]] int bands() const { return (h + kBand - 1) / kBand; }

        // Sorts things into the bands they are in, by the rows they span.
        template<class F>
        [[nodiscard]] std::vector<std::vector<std::uint32_t>> sorted(size_t count, F&& rows) const {
            std::vector<std::vector<std::uint32_t>> out(bands());
            for (size_t i = 0; i < count; ++i) {
                const auto [lo, hi] = rows(i);
                if (!(hi >= 0.f) || !(lo < static_cast<float>(h))) continue;
                const int a = std::max(0, static_cast<int>(lo) / kBand), b = std::min(bands() - 1, static_cast<int>(hi) / kBand);
                for (int k = a; k <= b; ++k) out[k].push_back(static_cast<std::uint32_t>(i));
            }
            return out;
        }
    };

    struct SpaceCache {
        std::vector<double> key;
        Pixels pixels;
        Rect place;// of the picture
        Raster raster, translucent;
        std::vector<double> sceneKey;
        std::unique_ptr<Scene3> scene;
    };

}// namespace threepp::plot

namespace {

    constexpr float kPi = std::numbers::pi_v<float>;

    // Vector3's own are calls into another file, which is most of the time of a pixel.
    inline float dot(const Vector3& a, const Vector3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline void shrink(Vector3& v, float by) {
        v.x *= by;
        v.y *= by;
        v.z *= by;
    }

    Vector3 linear(const Rgba& c) {
        const Color k = c.toColor();
        return {k.r, k.g, k.b};
    }

    std::vector<Vector3> linearMap(const Colormap& map) {
        std::vector<Vector3> out(256);
        for (int i = 0; i < 256; ++i) out[i] = linear(map(i / 255.0));
        return out;
    }

    Vector3 lookup(const std::vector<Vector3>& map, float t) {
        if (map.size() == 1) return map.front();
        const float at = (t > 0.f ? std::min(t, 1.f) : 0.f) * static_cast<float>(map.size() - 1);// 0 if it is not a number
        const auto i = std::min(static_cast<size_t>(at), map.size() - 2);
        const float f = at - static_cast<float>(i);
        const Vector3 &a = map[i], &b = map[i + 1];
        return {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f};
    }

    // How open each point of a field of heights is to the sky: one less what the horizon
    // takes of it, over twelve directions.
    void open(Solid& s) {
        const int cols = s.cols, rows = s.rows;
        ThreadPool::shared().parallelFor(0, rows, [&](int j) {
            for (int i = 0; i < cols; ++i) {
                Corner& c = s.corners[static_cast<size_t>(j) * cols + i];
                float taken = 0.f;
                constexpr int ways = 12;
                for (int w = 0; w < ways; ++w) {
                    const float a = 2.f * kPi * (static_cast<float>(w) + 0.5f) / ways, dx = std::cos(a), dy = std::sin(a);
                    float steepest = 0.f;
                    for (float far = 1.f; far < 0.3f * static_cast<float>(std::max(cols, rows)); far *= 1.5f) {
                        const int u = i + static_cast<int>(std::lround(dx * far)), v = j + static_cast<int>(std::lround(dy * far));
                        if (u < 0 || v < 0 || u >= cols || v >= rows) break;
                        const Vector3& q = s.corners[static_cast<size_t>(v) * cols + u].at;
                        const float run = std::hypot(q.x - c.at.x, q.y - c.at.y);
                        // What is far away counts for less.
                        if (run > 0.f && std::isfinite(q.z)) steepest = std::max(steepest, (q.z - c.at.z) / run * (1.f - std::min(1.f, run / 0.55f)));
                    }
                    taken += steepest / std::sqrt(1.f + steepest * steepest);
                }
                c.open = 1.f - taken / ways;
            }
        });
    }

    // What the heights between a point and the light leave of it, with soft borders.
    void shade(Solid& s, const Vector3& light) {
        const int cols = s.cols, rows = s.rows;
        if (cols < 2 || rows < 2 || light.z <= 0.f) return;
        const Vector3 &p0 = s.corners.front().at, &p1 = s.corners[static_cast<size_t>(cols) * rows - 1].at;
        const float cellX = (p1.x - p0.x) / static_cast<float>(cols - 1), cellY = (p1.y - p0.y) / static_cast<float>(rows - 1);
        // One step of the way is one cell along the longer side.
        float stepX = light.x / cellX, stepY = light.y / cellY;
        const float longer = std::max(std::abs(stepX), std::abs(stepY));
        if (!(longer > 1.0e-6f) || !std::isfinite(longer)) return;
        const float rise = light.z / longer, length = std::hypot(light.x, light.y) / longer;
        stepX /= longer;
        stepY /= longer;
        ThreadPool::shared().parallelFor(0, rows, [&](int j) {
            for (int i = 0; i < cols; ++i) {
                Corner& c = s.corners[static_cast<size_t>(j) * cols + i];
                float most = 0.f, x = static_cast<float>(i), y = static_cast<float>(j);
                for (int k = 1; k < cols + rows; ++k) {
                    x += stepX;
                    y += stepY;
                    if (x < 0.f || y < 0.f || x > static_cast<float>(cols - 1) || y > static_cast<float>(rows - 1)) break;
                    const int u = std::min(static_cast<int>(x), cols - 2), v = std::min(static_cast<int>(y), rows - 2);
                    const float fx = x - static_cast<float>(u), fy = y - static_cast<float>(v);
                    const auto z = [&](int a, int b) { return s.corners[static_cast<size_t>(b) * cols + a].at.z; };
                    const float h = (z(u, v) * (1 - fx) + z(u + 1, v) * fx) * (1 - fy) + (z(u, v + 1) * (1 - fx) + z(u + 1, v + 1) * fx) * fy;
                    const float over = h - (c.at.z + rise * static_cast<float>(k));
                    if (std::isfinite(over)) most = std::max(most, over / (0.16f * length * static_cast<float>(k)) + 0.5f);
                    if (c.at.z + rise * static_cast<float>(k) > 0.75f) break;
                }
                c.lit = 1.f - std::clamp(most, 0.f, 1.f);
            }
        });
        // The border of a shadow follows the grid in steps; its neighbours even them out.
        std::vector<float> even(static_cast<size_t>(cols) * rows);
        ThreadPool::shared().parallelFor(0, rows, [&](int j) {
            for (int i = 0; i < cols; ++i) {
                float sum = 0.f, n = 0.f;
                for (int v = std::max(0, j - 1); v <= std::min(rows - 1, j + 1); ++v) {
                    for (int u = std::max(0, i - 1); u <= std::min(cols - 1, i + 1); ++u) {
                        const float k = (u == i ? 2.f : 1.f) * (v == j ? 2.f : 1.f);
                        sum += k * s.corners[static_cast<size_t>(v) * cols + u].lit;
                        n += k;
                    }
                }
                even[static_cast<size_t>(j) * cols + i] = sum / n;
            }
        });
        for (size_t i = 0; i < even.size(); ++i) s.corners[i].lit = even[i];
    }

    // Faces and normals of a grid of corners.
    void weave(Solid& s, int cols, int rows) {
        const auto at = [&](int i, int j) -> const Vector3& { return s.corners[static_cast<size_t>(std::clamp(j, 0, rows - 1)) * cols + std::clamp(i, 0, cols - 1)].at; };
        const auto finite = [](const Vector3& p) { return std::isfinite(p.x + p.y + p.z); };
        for (int j = 0; j < rows; ++j) {
            for (int i = 0; i < cols; ++i) {
                Vector3 du = at(i + 1, j), dv = at(i, j + 1);
                const Vector3 &c = at(i, j), &l = at(i - 1, j), &d = at(i, j - 1);
                du = finite(du) ? du : c;
                dv = finite(dv) ? dv : c;
                du.sub(finite(l) ? l : c);
                dv.sub(finite(d) ? d : c);
                Vector3 n;
                n.crossVectors(du, dv);
                const float length = n.length();
                s.corners[static_cast<size_t>(j) * cols + i].normal = length > 1.0e-12f ? n.multiplyScalar(1.f / length) : Vector3(0, 0, 1);
            }
        }
        for (int j = 0; j + 1 < rows; ++j) {
            for (int i = 0; i + 1 < cols; ++i) {
                const auto a = static_cast<std::uint32_t>(j * cols + i), b = a + 1, c = a + static_cast<std::uint32_t>(cols), d = c + 1;
                const bool fa = finite(s.corners[a].at), fb = finite(s.corners[b].at), fc = finite(s.corners[c].at), fd = finite(s.corners[d].at);
                // Along the diagonal that bends less.
                if (std::abs(s.corners[a].at.z - s.corners[d].at.z) < std::abs(s.corners[b].at.z - s.corners[c].at.z)) {
                    if (fa && fb && fd) s.faces.insert(s.faces.end(), {a, b, d});
                    if (fa && fd && fc) s.faces.insert(s.faces.end(), {a, d, c});
                } else {
                    if (fa && fb && fc) s.faces.insert(s.faces.end(), {a, b, c});
                    if (fb && fd && fc) s.faces.insert(s.faces.end(), {b, d, c});
                }
            }
        }
    }

    // A side from an edge down to the floor, darker the deeper.
    void stand(Solid& s, Corner a, Corner b, const Vector3& normal, float floor) {
        if (!std::isfinite(a.at.z) || !std::isfinite(b.at.z)) return;
        // The way that has the outside to its right.
        if ((b.at.y - a.at.y) * normal.x - (b.at.x - a.at.x) * normal.y < 0.f) std::swap(a, b);
        const auto first = static_cast<std::uint32_t>(s.corners.size());
        for (const auto& [from, down] : {std::pair{&a, true}, std::pair{&b, true}, std::pair{&b, false}, std::pair{&a, false}}) {
            Corner c = *from;
            if (down) c.at.z = std::min(floor, c.at.z);
            c.normal = normal;
            c.u = c.v = c.level = 0.5f;
            c.open = c.lit = 1.f;
            c.tone = down ? 0.35f : 0.9f;
            s.corners.push_back(c);
        }
        s.faces.insert(s.faces.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
    }

    // Sides from the edges of a field of heights down to the floor, into `s`, which may
    // be the field's own.
    void wall(Solid& s, const Solid& field, int cols, int rows, float floor) {
        const auto at = [&](int i, int j) -> const Corner& { return field.corners[static_cast<size_t>(j) * cols + i]; };
        // Columns and rows may run down.
        const float x = at(cols - 1, 0).at.x < at(0, 0).at.x ? -1.f : 1.f, y = at(0, rows - 1).at.y < at(0, 0).at.y ? -1.f : 1.f;
        for (int i = 0; i + 1 < cols; ++i) {
            stand(s, at(i, 0), at(i + 1, 0), {0, -y, 0}, floor);
            stand(s, at(i, rows - 1), at(i + 1, rows - 1), {0, y, 0}, floor);
        }
        for (int j = 0; j + 1 < rows; ++j) {
            stand(s, at(0, j), at(0, j + 1), {-x, 0, 0}, floor);
            stand(s, at(cols - 1, j), at(cols - 1, j + 1), {x, 0, 0}, floor);
        }
    }

    // Leaves of a solid what is in the box. Where x or y is cut, `walls` gets a side down to
    // the floor.
    void cut(Solid& s, const Vector3& half, Solid* walls = nullptr) {

        // How far a point is beyond one of the six sides.
        const auto beyond = [&](const Vector3& p, int side) {
            const float at = side < 2 ? p.x : side < 4 ? p.y : p.z, end = side < 2 ? half.x : side < 4 ? half.y : half.z;
            return (side % 2 ? at : -at) - end - kHair;
        };
        const auto out = [&](const Corner& c) { return std::max({std::abs(c.at.x) - half.x, std::abs(c.at.y) - half.y, std::abs(c.at.z) - half.z}) > kHair; };
        if (std::none_of(s.corners.begin(), s.corners.end(), out)) return;

        s.cuts = s.corners.size();
        std::vector<std::uint32_t> faces, piece, rest;
        std::vector<std::tuple<Corner, Corner, Vector3>> edges;
        for (size_t i = 0; i < s.faces.size(); i += 3) {
            piece.assign(s.faces.begin() + static_cast<std::ptrdiff_t>(i), s.faces.begin() + static_cast<std::ptrdiff_t>(i) + 3);
            if (std::none_of(piece.begin(), piece.end(), [&](std::uint32_t k) { return out(s.corners[k]); })) {
                faces.insert(faces.end(), piece.begin(), piece.end());
                continue;
            }
            for (int side = 0; side < 6; ++side) {
                rest.clear();
                for (size_t k = 0; k < piece.size(); ++k) {
                    const std::uint32_t one = piece[k], next = piece[(k + 1) % piece.size()];
                    const Corner a = s.corners[one], b = s.corners[next];
                    const float da = beyond(a.at, side), db = beyond(b.at, side);
                    if (da <= 0.f) rest.push_back(one);
                    if ((da <= 0.f) == (db <= 0.f)) continue;
                    const float t = da / (da - db);
                    const auto mix = [t](float from, float to) { return from + (to - from) * t; };
                    Corner c = da <= 0.f ? a : b;
                    c.at = between(a.at, b.at, t);
                    c.normal = between(a.normal, b.normal, t);
                    c.value = mix(a.value, b.value);
                    c.u = mix(a.u, b.u);
                    c.v = mix(a.v, b.v);
                    c.level = mix(a.level, b.level);
                    c.open = mix(a.open, b.open);
                    c.tone = mix(a.tone, b.tone);
                    rest.push_back(static_cast<std::uint32_t>(s.corners.size()));
                    s.corners.push_back(c);
                    s.inside.push_back(da <= 0.f ? one : next);
                }
                std::swap(piece, rest);
            }
            for (size_t k = 2; k < piece.size(); ++k) faces.insert(faces.end(), {piece[0], piece[k - 1], piece[k]});
            for (size_t k = 0; walls && k < piece.size(); ++k) {
                const std::uint32_t one = piece[k], next = piece[(k + 1) % piece.size()];
                if (one < s.cuts || next < s.cuts) continue;
                const Corner &a = s.corners[one], &b = s.corners[next];
                if (std::abs(a.at.x - b.at.x) + std::abs(a.at.y - b.at.y) < 1.0e-6f) continue;// upright: of a side that is there
                for (int side = 0; side < 4; ++side) {
                    if (std::abs(beyond(a.at, side)) + std::abs(beyond(b.at, side)) > 4.0e-5f) continue;
                    const float way = side % 2 ? 1.f : -1.f;
                    edges.emplace_back(a, b, side < 2 ? Vector3(way, 0, 0) : Vector3(0, way, 0));
                }
            }
        }
        s.faces = std::move(faces);
        // What is gone casts no shadow, nor do corners of one cut that another took away.
        std::vector<bool> used(s.corners.size());
        for (const std::uint32_t k : s.faces) used[k] = true;
        for (size_t i = 0; i < s.corners.size(); ++i) {
            if (!used[i] && (i >= s.cuts || out(s.corners[i]))) s.corners[i].at.z = std::numeric_limits<float>::quiet_NaN();
        }
        for (const auto& [a, b, normal] : edges) stand(*walls, a, b, normal, -half.z);
    }

    // ---- The marks -------------------------------------------------------------------

    template<class Base>
    class Made3: public Base, public Drawn3 {
    public:
        [[nodiscard]] const Mark& mark() const override { return *this; }
    };

    class SurfaceMark: public Made3<Surface> {

    public:
        SurfaceStyle style;
        std::optional<std::pair<Grid, Grid>> shape;// x and y of its points, if they are not on a grid

        SurfaceMark(Grid z, SurfaceStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(z));
        }

        void set(Grid z) override {
            need(!shape || (shape->first.cols == z.cols && shape->first.rows == z.rows), "this surface has a shape of its own: give it x, y and z, or as many z as it had");
            put(std::move(z));
        }
        void set(Grid x, Grid y, Grid z) override {
            need(x.cols == z.cols && y.cols == z.cols && x.rows == z.rows && y.rows == z.rows, "a surface takes three grids of one size");
            put(std::move(z));
            shape.emplace(std::move(x), std::move(y));
        }
        void setValues(Grid values) override {
            need(values.cols == grid_.cols && values.rows == grid_.rows, "the values of a surface are a grid of its size");
            style.values = std::move(values);
            ++version_;
        }
        void put(Grid z) {
            need(z.cols > 1 && z.rows > 1, "a surface takes a grid of two columns and rows or more");
            need(!style.values || (style.values->cols == z.cols && style.values->rows == z.rows), "the values of a surface are a grid of its size");
            Field::set(std::move(z));
        }

        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            if (shape) {
                for (const double v : shape->first.z) e.x.add(v);
                for (const double v : shape->second.z) e.y.add(v);
            } else {
                for (const double v : {grid_.x.first, grid_.x.second}) e.x.add(v);
                for (const double v : {grid_.y.first, grid_.y.second}) e.y.add(v);
                // A logarithm begins at the first that is above zero.
                for (int i = 1; e.x.log && i + 1 < grid_.cols; ++i) e.x.add(grid_.x.first + (grid_.x.second - grid_.x.first) * i / (grid_.cols - 1));
                for (int j = 1; e.y.log && j + 1 < grid_.rows; ++j) e.y.add(grid_.y.first + (grid_.y.second - grid_.y.first) * j / (grid_.rows - 1));
            }
            for (const double v : grid_.z) e.z.add(v);
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (color_) return std::nullopt;
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, style.values ? style.values->range() : grid_.range()), style.label, style.bar};
        }

        [[nodiscard]] double step() const {
            const Range r = grid_.range();
            return niceStep(r.first, r.second, std::max(1, style.contours > 0 ? style.contours : 10));
        }

        void build(Scene3& scene, const Rgba&) const override {

            const auto colors = scale(scene.theme);
            Solid s;
            s.colors = colors ? linearMap(colors->map) : std::vector{linear(*color_)};
            s.opacity = style.opacity * scene.fade;
            s.mesh = style.lines > 0;
            s.contours = style.contours > 0;
            const int cols = grid_.cols, rows = grid_.rows;
            const double level = step();
            const auto lines = [&](int n) { return static_cast<float>(std::max(1, static_cast<int>(std::lround(static_cast<double>(n - 1) / std::max(1, style.lines))))); };
            const float everyU = lines(cols), everyV = lines(rows);
            s.corners.resize(static_cast<size_t>(cols) * rows);
            for (int j = 0; j < rows; ++j) {
                for (int i = 0; i < cols; ++i) {
                    const size_t spot = static_cast<size_t>(j) * cols + i;
                    Corner& c = s.corners[spot];
                    c.spot = static_cast<std::uint32_t>(spot);
                    const double z = grid_.at(i, j);
                    const double x = shape ? shape->first.at(i, j) : grid_.x.first + (grid_.x.second - grid_.x.first) * i / std::max(1, cols - 1);
                    const double y = shape ? shape->second.at(i, j) : grid_.y.first + (grid_.y.second - grid_.y.first) * j / std::max(1, rows - 1);
                    const double v = style.values ? style.values->at(i, j) : z;
                    c.at = scene.at(x, y, z);
                    if (!std::isfinite(z + v)) c.at.z = std::numeric_limits<float>::quiet_NaN();// a hole
                    else if (colors) c.value = static_cast<float>(colors->part(v));
                    c.u = static_cast<float>(i) / everyU;
                    c.v = static_cast<float>(j) / everyV;
                    c.level = static_cast<float>(z / level);
                }
            }
            weave(s, cols, rows);
            if (!shape) {
                // It is seen from above, whichever way its columns and rows run.
                const Vector3 &p = s.corners.front().at, &q = s.corners.back().at;
                if ((q.x - p.x) * (q.y - p.y) < 0.f) {
                    for (auto& c : s.corners) {
                        if (c.normal.z < 0.f) c.normal.multiplyScalar(-1.f);
                    }
                    for (size_t i = 0; i < s.faces.size(); i += 3) std::swap(s.faces[i + 1], s.faces[i + 2]);
                }
                s.cols = cols;
                s.rows = rows;
                open(s);
            }

            if (style.floor && colors) {// the same from above, in bands
                Solid flat = s;
                flat.flat = flat.contours = true;
                flat.banded = !style.values;// the bands are those of the height
                flat.mesh = false;
                flat.opacity = scene.fade;
                flat.cols = flat.rows = 0;
                for (auto& c : flat.corners) c.at.z = scene.z.from + 0.0015f;
                cut(flat, scene.half());
                scene.solids.push_back(std::move(flat));
            }
            if (style.solid && !shape) {
                // Where the top has the colours of a map the sides say nothing, and are gray.
                if (colors && style.opacity >= 1.f) {
                    Solid sides;
                    sides.colors = {linear(scene.theme.background.mix(Rgba::hex(0x8a7f74), 0.62f).withAlpha(1.f))};
                    sides.opacity = scene.fade;
                    wall(sides, s, cols, rows, scene.z.from);
                    cut(sides, scene.half());
                    cut(s, scene.half(), &sides);
                    scene.solids.push_back(std::move(sides));
                } else {
                    wall(s, s, cols, rows, scene.z.from);
                    cut(s, scene.half(), &s);
                }
            } else {
                cut(s, scene.half());
            }
            scene.solids.push_back(std::move(s));
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || !color_) return {};
            return {{label_, color_.valueOr(f.theme.text), LegendKey::Kind::Box}};
        }

        void spots(const std::function<void(const Spot&)>& put) const override {
            for (int j = 0; j < grid_.rows; ++j) {
                for (int i = 0; i < grid_.cols; ++i) {
                    const double x = shape ? shape->first.at(i, j) : grid_.x.first + (grid_.x.second - grid_.x.first) * i / std::max(1, grid_.cols - 1);
                    const double y = shape ? shape->second.at(i, j) : grid_.y.first + (grid_.y.second - grid_.y.first) * j / std::max(1, grid_.rows - 1);
                    put({x, y, grid_.at(i, j), {}});
                }
            }
        }
    };

    // What paths and points share.
    class Path3: public Made3<Series3> {

    public:
        void extend(Extent& e, const AxesState&) const override {
            for (const double v : xs()) e.x.add(v);
            for (const double v : ys()) e.y.add(v);
            for (const double v : zs()) e.z.add(v);
            e.x.tight = e.y.tight = false;
        }

    protected:
        // Whether a sample is anywhere: a logarithm has no place for what is not above zero.
        [[nodiscard]] static bool shown(const Scene3& s, double x, double y, double z) {
            return std::isfinite(x + y + z) && !(s.x.log && x <= 0) && !(s.y.log && y <= 0);
        }
        void tell(const std::string& name, const std::function<void(const Spot&)>& put) const {
            const auto x = xs(), y = ys(), z = zs(), v = values();
            for (size_t i = 0; i < x.size(); ++i) put({x[i], y[i], z[i], v.empty() ? std::string() : (name.empty() ? "value" : name) + "\t" + formatValue(v[i])});
        }
    };

    class Scatter3Mark: public Path3 {

    public:
        Scatter3Style style;

        explicit Scatter3Mark(Scatter3Style s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (values().empty()) return std::nullopt;
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, rangeOf(values())), style.colorLabel};
        }

        void build(Scene3& scene, const Rgba& color) const override {
            const auto colors = scale(scene.theme);
            const auto xs = this->xs(), ys = this->ys(), zs = this->zs(), values = this->values(), sizes = beside(1);
            Cloud& cloud = scene.cloud(style.opacity);
            double sum = 0, n = 0;
            for (const double v : sizes) {
                if (!std::isfinite(v)) continue;
                sum += std::max(0.0, v);
                n += 1;
            }
            const double mean = std::max(1.0e-300, sum / std::max(1.0, n));
            for (size_t i = 0; i < xs.size(); ++i) {
                if (!shown(scene, xs[i], ys[i], zs[i])) continue;
                const Vector3 p = scene.at(xs[i], ys[i], zs[i]);
                if (!scene.holds(p)) continue;
                const float r = style.size * 0.5f * (!sizes.empty() && std::isfinite(sizes[i]) ? static_cast<float>(std::sqrt(std::max(0.0, sizes[i]) / mean)) : 1.f);
                if (r > 0.f) cloud.balls.push_back({p, r, linear(colors ? (*colors)(values[i], scene.theme.muted) : color)});
                if (r > 0.f && xs.size() <= 3000) scene.shadows.push_back({Vector3(p.x, p.y, scene.z.from), r, cloud.opacity});
                if (style.drop) scene.floor.push_back({{p, {p.x, p.y, scene.z.from}}, scene.theme.muted.faded(0.5f * cloud.opacity)});
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, values().empty() ? f.color : f.theme.muted, LegendKey::Kind::Dot}};
        }

        void spots(const std::function<void(const Spot&)>& put) const override { tell(style.colorLabel, put); }
    };

    class Line3Mark: public Path3 {

    public:
        Line3Style style;

        explicit Line3Mark(Line3Style s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (values().empty()) return std::nullopt;
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, rangeOf(values())), style.colorLabel};
        }

        void build(Scene3& scene, const Rgba& color) const override {
            const auto colors = scale(scene.theme);
            const auto xs = this->xs(), ys = this->ys(), zs = this->zs(), values = this->values();
            const auto colorAt = [&](size_t i) { return linear(colors ? (*colors)(values[i], scene.theme.muted) : color); };
            const auto here = [&](size_t i) { return shown(scene, xs[i], ys[i], zs[i]); };
            Cloud& cloud = scene.cloud(style.opacity);
            std::vector<Vector3> under;
            size_t last = 0;// the point it has come to
            // Fainter the longer it is, as it goes over itself the more often.
            const Rgba dark(0, 0, 0, cloud.opacity * (isDark(scene.theme) ? 0.4f : 0.16f) / std::max(1.f, std::sqrt(static_cast<float>(xs.size()) / 300.f)));
            const auto end = [&] {
                if (style.shadow && !under.empty()) scene.floor.emplace_back(std::move(under), dark);
                under = {};
            };
            for (size_t i = 0; i + 1 < xs.size(); ++i) {
                if (!here(i) || !here(i + 1)) continue;
                Rod rod{scene.at(xs[i], ys[i], zs[i]), scene.at(xs[i + 1], ys[i + 1], zs[i + 1]), style.width * 0.5f, colorAt(i), colorAt(i + 1)};
                if (!scene.cut(rod)) continue;
                if (under.empty() || i != last || under.back().x != rod.a.x || under.back().y != rod.a.y) {
                    end();
                    under.emplace_back(rod.a.x, rod.a.y, scene.z.from);
                }
                under.emplace_back(rod.b.x, rod.b.y, scene.z.from);
                last = i + 1;
                cloud.rods.push_back(rod);
            }
            end();
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, values().empty() ? f.color : f.theme.muted}};
        }

        void spots(const std::function<void(const Spot&)>& put) const override { tell(style.colorLabel, put); }
    };

    void arrow(Cloud& cloud, const Vector3& a, const Vector3& way, float width, const Vector3& color) {
        const float length = way.length();
        if (!(length > 1.0e-6f) || !std::isfinite(length)) return;
        Vector3 tip = way;
        cloud.rods.push_back({a, tip.add(a), width * 0.5f, color, color, true});
    }

    // Arrows as a shaft and a head each, and the others as they are. `unit` is one of the
    // figure in the box: a head is in proportion to the shaft, however large the box is.
    std::vector<Rod> parted(const std::vector<Rod>& rods, float unit) {
        std::vector<Rod> out;
        out.reserve(rods.size());
        for (const auto& rod : rods) {
            if (!rod.arrow) {
                out.push_back(rod);
                continue;
            }
            const float length = rod.a.distanceTo(rod.b), head = std::min(0.5f * length, 10.f * rod.radius * unit);
            Vector3 neck = rod.a;
            neck.sub(rod.b).multiplyScalar(head / length).add(rod.b);
            out.push_back({rod.a, neck, rod.radius, rod.colorA, rod.colorA});
            out.push_back({neck, rod.b, rod.radius * 3.4f, rod.colorA, rod.colorA, false, 0.f});
        }
        return out;
    }

    class Arrows3Mark: public Made3<Drawing> {

    public:
        std::array<Values, 6> of;// x, y, z, u, v, w
        Arrow3Style style;
        Range lengths;

        Arrows3Mark(std::vector<Each> numbers, Arrow3Style s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(numbers));
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 6 && std::all_of(n.begin(), n.end(), [&](const Each& v) { return v.size() == n[0].size(); }), "arrows are their x, y and z and their u, v and w, as many of each");
            for (size_t i = 0; i < 6; ++i) of[i] = std::move(n[i]);
            std::vector<double> all;
            for (size_t i = 0; i < of[0].size(); ++i) all.push_back(length(i));
            lengths = rangeOf(all);
            ++version_;
        }

        [[nodiscard]] double length(size_t i) const { return std::hypot(of[3][i], of[4][i], of[5][i]); }
        [[nodiscard]] int colors() const override { return style.map ? 0 : 1; }

        void extend(Extent& e, const AxesState&) const override {
            for (size_t i = 0; i < of[0].size(); ++i) {
                for (const double k : {0.0, style.scale}) {
                    e.x.add(of[0][i] + k * of[3][i]);
                    e.y.add(of[1][i] + k * of[4][i]);
                    e.z.add(of[2][i] + k * of[5][i]);
                }
            }
            e.x.tight = e.y.tight = false;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (!style.map || color_) return std::nullopt;
            return ColorScale{style.map->on(theme), style.range.value_or(lengths), style.label};
        }

        void build(Scene3& scene, const Rgba& color) const override {
            const auto colors = scale(scene.theme);
            const size_t n = of[0].size();
            std::vector<Vector3> ways;
            float longest = 0.f;
            for (size_t i = 0; i < n; ++i) {
                ways.push_back(scene.way(of[0][i], of[1][i], of[2][i], of[3][i], of[4][i], of[5][i]));
                if (const float l = ways.back().length(); std::isfinite(l)) longest = std::max(longest, l);
            }
            if (longest <= 0.f) return;
            // The longest about as long as they are apart.
            const float by = style.scale > 0 ? static_cast<float>(style.scale) : std::clamp(0.9f / std::cbrt(static_cast<float>(n)), 0.07f, 0.24f) / longest;
            Cloud& cloud = scene.cloud(1.f);
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(of[0][i] + of[1][i] + of[2][i] + length(i))) continue;
                const Vector3 at = scene.at(of[0][i], of[1][i], of[2][i]);
                if (!scene.holds(at)) continue;
                arrow(cloud, at, ways[i].multiplyScalar(by), style.width, linear(colors ? (*colors)(length(i)) : color));
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || (style.map && !color_)) return {};
            return {{label_, f.color}};
        }

        void spots(const std::function<void(const Spot&)>& put) const override {
            for (size_t i = 0; i < of[0].size(); ++i) put({of[0][i], of[1][i], of[2][i], (label_.empty() ? "length" : label_) + "\t" + formatValue(length(i))});
        }
    };

    class FramesMark: public Made3<Frames> {

    public:
        std::vector<Matrix4> poses;
        FramesStyle style;

        FramesMark(std::vector<Matrix4> p, FramesStyle s): style(std::move(s)) { set(std::move(p)); }

        void set(std::vector<Matrix4> p) override {
            poses = std::move(p);
            ++version_;
        }

        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            for (const auto& m : poses) {
                for (int k = 0; k < 4; ++k) {// the ends of its axes, and where it is
                    const auto at = [&](int row) { return m.elements[12 + row] + (k < 3 ? style.size * m.elements[4 * k + row] : 0.0); };
                    e.x.add(at(0));
                    e.y.add(at(1));
                    e.z.add(at(2));
                }
            }
            e.x.tight = e.y.tight = false;
        }

        void build(Scene3& scene, const Rgba&) const override {
            static const std::array<Vector3, 3> colors{linear(Rgba::hex(0xe5484d)), linear(Rgba::hex(0x2fa866)), linear(Rgba::hex(0x3d86f5))};
            Cloud& cloud = scene.cloud(1.f);
            for (size_t i = 0; i < poses.size(); ++i) {
                const auto& e = poses[i].elements;
                const Vector3 p = scene.at(e[12], e[13], e[14]);
                if (!scene.holds(p)) continue;
                for (int k = 0; k < 3; ++k) {
                    Vector3 way = scene.way(e[12], e[13], e[14], e[4 * k], e[4 * k + 1], e[4 * k + 2]);
                    const float length = way.length();
                    if (!(length > 0.f)) continue;
                    // As long as the others, however the box stretches them.
                    way.multiplyScalar(style.size > 0 ? static_cast<float>(style.size) : 0.1f / length);
                    arrow(cloud, p, way, style.width, colors[k]);
                }
                cloud.balls.push_back({p, style.width * 0.75f, linear(scene.theme.text)});
                if (i < style.names.size()) scene.words.push_back({p, style.names[i], scene.theme.text, 0.f, 16.f, false});
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void spots(const std::function<void(const Spot&)>& put) const override {
            for (size_t i = 0; i < poses.size(); ++i) put({poses[i].elements[12], poses[i].elements[13], poses[i].elements[14], i < style.names.size() ? "frame\t" + style.names[i] : std::string()});
        }
    };

    class Note3Mark: public Made3<Drawing> {

    public:
        double x, y, z;
        NoteStyle style;

        Note3Mark(double x, double y, double z, std::string text, NoteStyle s): x(x), y(y), z(z), style(std::move(s)) {
            label_ = std::move(text);
            color_ = style.color;
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 3 && std::all_of(n.begin(), n.end(), [](const Each& v) { return v.size() == 1; }), "a note is at one x, one y and one z; setLabel() changes its text");
            x = n[0][0];
            y = n[1][0];
            z = n[2][0];
            ++version_;
        }

        [[nodiscard]] int colors() const override { return 0; }
        void extend(Extent& e, const AxesState&) const override {
            e.x.add(x);
            e.y.add(y);
            e.z.add(z);
        }
        void build(Scene3& scene, const Rgba&) const override {
            if (const Vector3 p = scene.at(x, y, z); scene.holds(p)) scene.words.push_back({p, label_, color_.valueOr(scene.theme.text), style.dx, style.dy, style.arrow});
        }
        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }
    };

    class Bars3Mark: public Made3<Field> {

    public:
        Bars3Style style;

        Bars3Mark(Grid grid, Bars3Style s): style(std::move(s)) {
            grid_ = std::move(grid);
            label_ = style.label;
            color_ = style.color;
        }

        [[nodiscard]] int colors() const override { return style.map ? 0 : 1; }
        [[nodiscard]] double cellX() const { return grid_.cols > 1 ? (grid_.x.second - grid_.x.first) / (grid_.cols - 1) : 1; }
        [[nodiscard]] double cellY() const { return grid_.rows > 1 ? (grid_.y.second - grid_.y.first) / (grid_.rows - 1) : 1; }

        void extend(Extent& e, const AxesState&) const override {
            for (const double k : {-0.5, 0.5}) {
                for (const double v : {grid_.x.first, grid_.x.second}) e.x.add(v + k * cellX());
                for (const double v : {grid_.y.first, grid_.y.second}) e.y.add(v + k * cellY());
            }
            e.z.add(0);
            e.z.zero = true;
            for (const double v : grid_.z) e.z.add(v);
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (!style.map || color_) return std::nullopt;
            return ColorScale{style.map->on(theme), colorRange(style.range, *style.map, grid_.range()), style.label, style.bar};
        }

        void build(Scene3& scene, const Rgba& color) const override {

            const auto colors = scale(scene.theme);
            Solid s;
            s.colors = colors ? linearMap(colors->map) : std::vector{linear(color)};
            s.opacity = style.opacity * scene.fade;
            const double hx = 0.5 * style.width * cellX(), hy = 0.5 * style.width * cellY();
            for (int j = 0; j < grid_.rows; ++j) {
                for (int i = 0; i < grid_.cols; ++i) {
                    const double h = grid_.at(i, j);
                    if (!std::isfinite(h) || h == 0) continue;
                    const double x = grid_.x.first + cellX() * i, y = grid_.y.first + cellY() * j;
                    // As much of it as is in the box, whichever way the axes and the grid run.
                    const Vector3 p = scene.at(x - hx, y - hy, 0), q = scene.at(x + hx, y + hy, h), half = scene.half();
                    Vector3 lo = p, hi = p;
                    lo.min(q).max({-half.x, -half.y, -half.z});
                    hi.max(q).min(half);
                    if (!(lo.x < hi.x && lo.y < hi.y && lo.z <= hi.z)) continue;
                    const int right = q.x < p.x ? -1 : 1, back = q.y < p.y ? -1 : 1;
                    const float value = colors ? static_cast<float>(colors->part(h)) : 0.f;
                    const auto height = [&](int a, int b) { return a < 0 || b < 0 || a >= grid_.cols || b >= grid_.rows || !std::isfinite(grid_.at(a, b)) ? lo.z : scene.z(std::max(0.0, grid_.at(a, b))); };
                    const auto side = [&](const Vector3& n, const std::array<Vector3, 4>& q, float neighbour) {
                        const auto first = static_cast<std::uint32_t>(s.corners.size());
                        // It is dark down between bars, as far up as the one next to it.
                        const float depth = std::clamp((neighbour - lo.z) / std::max(1.0e-4f, hi.z - lo.z), 0.f, 1.f);
                        for (int k = 0; k < 4; ++k) {
                            Corner c;
                            c.at = q[k];
                            c.normal = n;
                            c.value = value;
                            c.spot = static_cast<std::uint32_t>(j * grid_.cols + i);
                            c.open = n.z > 0.5f ? 1.f : q[k].z < hi.z - 1.0e-6f ? 0.72f - 0.4f * depth : 1.f - 0.35f * (neighbour > hi.z ? 1.f : 0.f);
                            s.corners.push_back(c);
                        }
                        s.faces.insert(s.faces.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
                    };
                    side({0, 0, 1}, {Vector3(lo.x, lo.y, hi.z), Vector3(hi.x, lo.y, hi.z), Vector3(hi.x, hi.y, hi.z), Vector3(lo.x, hi.y, hi.z)}, 0.f);
                    side({0, 0, -1}, {Vector3(lo.x, lo.y, lo.z), Vector3(lo.x, hi.y, lo.z), Vector3(hi.x, hi.y, lo.z), Vector3(hi.x, lo.y, lo.z)}, 0.f);
                    side({1, 0, 0}, {Vector3(hi.x, lo.y, lo.z), Vector3(hi.x, hi.y, lo.z), Vector3(hi.x, hi.y, hi.z), Vector3(hi.x, lo.y, hi.z)}, height(i + right, j));
                    side({-1, 0, 0}, {Vector3(lo.x, hi.y, lo.z), Vector3(lo.x, lo.y, lo.z), Vector3(lo.x, lo.y, hi.z), Vector3(lo.x, hi.y, hi.z)}, height(i - right, j));
                    side({0, 1, 0}, {Vector3(hi.x, hi.y, lo.z), Vector3(lo.x, hi.y, lo.z), Vector3(lo.x, hi.y, hi.z), Vector3(hi.x, hi.y, hi.z)}, height(i, j + back));
                    side({0, -1, 0}, {Vector3(lo.x, lo.y, lo.z), Vector3(hi.x, lo.y, lo.z), Vector3(hi.x, lo.y, hi.z), Vector3(lo.x, lo.y, hi.z)}, height(i, j - back));
                }
            }
            scene.solids.push_back(std::move(s));
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || (style.map && !color_)) return {};
            return {{label_, f.color, LegendKey::Kind::Box}};
        }

        void spots(const std::function<void(const Spot&)>& put) const override {
            for (int j = 0; j < grid_.rows; ++j) {
                for (int i = 0; i < grid_.cols; ++i) put({grid_.x.first + cellX() * i, grid_.y.first + cellY() * j, grid_.at(i, j), {}});
            }
        }
    };

    // ---- Seeing it -----------------------------------------------------------------------

    struct Eye {
        Vector3 right, up, back;// back is towards the viewer
        float far{4.2f}, focal{1};
        Vector2 center;

        Eye(const View3& v, const Rect& area, float room) {
            room = std::min(room, 0.25f * std::min(area.w, area.h));
            const auto az = static_cast<float>(v.azimuth * std::numbers::pi / 180), el = static_cast<float>(std::clamp(v.elevation, -89.9, 89.9) * std::numbers::pi / 180);
            far *= std::max(1.f, static_cast<float>(v.sz));// out of the way of a tall box
            back = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
            right = {-std::sin(az), std::cos(az), 0};
            up = {-std::sin(el) * std::cos(az), -std::sin(el) * std::sin(az), std::cos(el)};
            // As large as fits however it is turned, so that it does not grow and shrink
            // on the way round.
            float wide = 1.0e-3f, top = 1.0e9f, bottom = -1.0e9f;
            for (int i = 0; i < 24; ++i) {
                const float a = 2.f * kPi * static_cast<float>(i) / 24.f, r = 0.5f * static_cast<float>(std::hypot(v.sx, v.sy));
                for (const float z : {-0.5f, 0.5f}) {
                    const float h = z * static_cast<float>(v.sz), depth = far - (r * std::cos(a) * std::cos(el) + h * std::sin(el));
                    wide = std::max(wide, std::abs(r * std::sin(a)) / depth);
                    const float y = -(h * std::cos(el) - r * std::cos(a) * std::sin(el)) / depth;
                    top = std::min(top, y);
                    bottom = std::max(bottom, y);
                }
            }
            const float over = 0.35f * room, under = 0.9f * room;// nothing is written above it
            focal = static_cast<float>(v.zoom) * std::min((0.5f * area.w - room) / wide, (area.h - over - under) / (bottom - top));
            center = {area.center().x, area.y + over + 0.5f * (area.h - over - under) - 0.5f * (top + bottom) * focal / static_cast<float>(v.zoom)};
        }

        // Where it is seen, and how far away.
        [[nodiscard]] Vector3 operator()(const Vector3& p) const {
            const float depth = far - p.dot(back), k = focal / depth;
            return {center.x + p.dot(right) * k, center.y - p.dot(up) * k, depth};
        }
        [[nodiscard]] Vector2 flat(const Vector3& p) const {
            const Vector3 q = (*this)(p);
            return {q.x, q.y};
        }
    };

    struct Light {
        Vector3 key, half;// towards it, and between it and the viewer

        explicit Light(const Eye& eye) {
            // Over the left shoulder.
            key = eye.up;
            key.multiplyScalar(0.55f);
            Vector3 left = eye.right;
            key.add(left.multiplyScalar(-0.75f));
            Vector3 toward = eye.back;
            key.add(toward.multiplyScalar(0.55f));
            key.z = std::max(key.z, 0.45f);
            key.normalize();
            half = key;
            half.add(eye.back);
            half.normalize();
        }

        [[nodiscard]] Vector3 on(const Vector3& color, const Vector3& n, float open, float lit, float shine) const {
            const float facing = std::max(0.f, dot(n, key)) * lit;
            const float around = 0.40f * open * open * (0.78f + 0.22f * n.z);
            const float light = around + 0.78f * facing;
            // To the power of 32, which std::pow takes most of the time of a pixel for.
            float gloss = std::max(0.f, dot(n, half));
            for (int i = 0; i < 5; ++i) gloss *= gloss;
            gloss *= shine * lit;
            return {color.x * light + gloss, color.y * light + gloss, color.z * light + gloss};
        }
    };

    float lineCover(float value, float slope, float half) {
        // How much of a line `half` pixels to each side is at `value`, where it has one at
        // every whole number.
        if (slope <= 0.f) return 0.f;
        const float away = std::abs(value - std::round(value)) / slope;
        const float c = std::clamp(0.5f + half - away, 0.f, 1.f);
        // Where they crowd together there are none.
        return c * std::clamp((1.f / slope - 4.f) / 6.f, 0.f, 1.f);
    }

    void rasterize(Raster& out, Solid& solid, const Eye& eye, const Light& light, float scale, const Vector2& origin, const Raster* before) {

        struct Seen {
            float x, y, w;
        };
        std::vector<Seen> seen(solid.corners.size());
        for (size_t i = 0; i < seen.size(); ++i) {
            const Vector3 p = eye(solid.corners[i].at);
            seen[i] = {(p.x - origin.x) * scale, (p.y - origin.y) * scale, 1.f / p.z};
        }
        if (solid.cols > 0 && !solid.flat) {
            shade(solid, light.key);
            for (size_t i = 0; i < solid.inside.size(); ++i) solid.corners[solid.cuts + i].lit = solid.corners[solid.inside[i]].lit;
        }

        const size_t count = solid.faces.size() / 3;
        const auto bands = out.sorted(count, [&](size_t i) {
            const float a = seen[solid.faces[3 * i]].y, b = seen[solid.faces[3 * i + 1]].y, c = seen[solid.faces[3 * i + 2]].y;
            return std::pair{std::min({a, b, c}), std::max({a, b, c})};
        });

        ThreadPool::shared().parallelFor(0, out.bands(), [&](int band) {
            const int top = band * Raster::kBand, bottom = std::min(out.h, top + Raster::kBand);
            for (const auto i : bands[band]) {
                const std::uint32_t* f = &solid.faces[3 * static_cast<size_t>(i)];
                const Corner &a = solid.corners[f[0]], &b = solid.corners[f[1]], &c = solid.corners[f[2]];
                const Seen &A = seen[f[0]], &B = seen[f[1]], &C = seen[f[2]];
                const float area = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);
                if (std::abs(area) < 1.0e-8f || !std::isfinite(area)) continue;
                const float k = 1.f / area;
                // The weights of b and c, and how they change over a pixel.
                const float bx = (C.y - A.y) * k, by = (A.x - C.x) * k, cx = (A.y - B.y) * k, cy = (B.x - A.x) * k;
                const auto slope = [&](float va, float vb, float vc) { return std::hypot((vb - va) * bx + (vc - va) * cx, (vb - va) * by + (vc - va) * cy); };
                const float su = solid.mesh ? slope(a.u, b.u, c.u) : 0.f, sv = solid.mesh ? slope(a.v, b.v, c.v) : 0.f, sl = solid.contours ? slope(a.level, b.level, c.level) : 0.f;

                const int x0 = std::max(0, static_cast<int>(std::floor(std::min({A.x, B.x, C.x}) - 0.5f))), x1 = std::min(out.w - 1, static_cast<int>(std::ceil(std::max({A.x, B.x, C.x}))));
                const int y0 = std::max(top, static_cast<int>(std::floor(std::min({A.y, B.y, C.y}) - 0.5f))), y1 = std::min(bottom - 1, static_cast<int>(std::ceil(std::max({A.y, B.y, C.y}))));
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        const float px = static_cast<float>(x) + 0.5f - A.x, py = static_cast<float>(y) + 0.5f - A.y;
                        const float wb = px * bx + py * by, wc = px * cx + py * cy, wa = 1.f - wb - wc;
                        if (wa < -1.0e-5f || wb < -1.0e-5f || wc < -1.0e-5f) continue;
                        const size_t at = static_cast<size_t>(y) * out.w + x;
                        const float w = A.w * wa + B.w * wb + C.w * wc;
                        if (w <= out.depth[at] || (before && w <= before->depth[at] * 1.00002f)) continue;// a side that two share is the opaque one's
                        const auto mix = [&](float va, float vb, float vc) { return va * wa + vb * wb + vc * wc; };

                        float value = mix(a.value, b.value, c.value);
                        const float level = solid.contours ? mix(a.level, b.level, c.level) : 0.f;
                        Vector3 color = lookup(solid.colors, value);
                        if (solid.banded && sl > 0.f && std::abs(b.level - a.level) + std::abs(c.level - a.level) > 0.f) {
                            // The colour in the middle of the band it is in.
                            const float per = (b.value - a.value) * (b.level - a.level) + (c.value - a.value) * (c.level - a.level);
                            const float run = (b.level - a.level) * (b.level - a.level) + (c.level - a.level) * (c.level - a.level);
                            color = lookup(solid.colors, value + (std::floor(level) + 0.5f - level) * per / run);
                        }
                        if (!solid.flat) {
                            Vector3 n(mix(a.normal.x, b.normal.x, c.normal.x), mix(a.normal.y, b.normal.y, c.normal.y), mix(a.normal.z, b.normal.z, c.normal.z));
                            shrink(n, 1.f / std::sqrt(std::max(1.0e-12f, dot(n, n))));
                            // Seen from behind, unless it only looks so at the rim.
                            if (dot(n, eye.back) < -0.15f) shrink(n, -1.f);
                            color = light.on(color, n, mix(a.open, b.open, c.open), mix(a.lit, b.lit, c.lit), 0.05f);
                        }
                        shrink(color, mix(a.tone, b.tone, c.tone));
                        const float bright = color.x * 0.21f + color.y * 0.72f + color.z * 0.07f;
                        if (solid.mesh) {
                            const float line = 0.30f * std::max(lineCover(mix(a.u, b.u, c.u), su, 0.4f * scale * 0.5f), lineCover(mix(a.v, b.v, c.v), sv, 0.4f * scale * 0.5f));
                            shrink(color, 1.f - line);
                        }
                        if (solid.contours) {
                            const float line = 0.6f * lineCover(level, sl, 0.5f * scale * 0.5f);
                            const float ink = solid.flat ? 0.f : bright > 0.35f ? 0.f : 1.f;
                            color = {color.x + (ink - color.x) * line, color.y + (ink - color.y) * line, color.z + (ink - color.z) * line};
                        }
                        out.depth[at] = w;
                        out.color[at] = color;
                        out.cover[at] = 1.f;
                    }
                }
            }
        });
    }

    void rasterize(Raster& out, const std::vector<Ball>& balls, const Eye& eye, const Light& light, float scale, const Vector2& origin, const Raster* before) {

        struct Seen {
            float x, y, r, w, k;
        };
        std::vector<Seen> seen;
        for (const auto& b : balls) {
            const Vector3 p = eye(b.at);
            const float k = eye.far / p.z;
            seen.push_back({(p.x - origin.x) * scale, (p.y - origin.y) * scale, b.radius * scale * k, 1.f / p.z, p.z / eye.focal / scale});
        }
        const auto bands = out.sorted(seen.size(), [&](size_t i) { return std::pair{seen[i].y - seen[i].r, seen[i].y + seen[i].r}; });
        ThreadPool::shared().parallelFor(0, out.bands(), [&](int band) {
            const int top = band * Raster::kBand, bottom = std::min(out.h, top + Raster::kBand);
            for (const auto i : bands[band]) {
                const Seen& s = seen[i];
                for (int y = std::max(top, static_cast<int>(s.y - s.r)); y <= std::min(bottom - 1, static_cast<int>(s.y + s.r)); ++y) {
                    for (int x = std::max(0, static_cast<int>(s.x - s.r)); x <= std::min(out.w - 1, static_cast<int>(s.x + s.r)); ++x) {
                        const float dx = (static_cast<float>(x) + 0.5f - s.x) / s.r, dy = (static_cast<float>(y) + 0.5f - s.y) / s.r, in = 1.f - dx * dx - dy * dy;
                        if (in <= 0.f) continue;
                        const float dz = std::sqrt(in);
                        const float w = 1.f / (1.f / s.w - dz * s.r * s.k);
                        const size_t at = static_cast<size_t>(y) * out.w + x;
                        if (w <= out.depth[at] || (before && w <= before->depth[at])) continue;
                        Vector3 n = eye.right, up = eye.up, back = eye.back;
                        n.multiplyScalar(dx).add(up.multiplyScalar(-dy)).add(back.multiplyScalar(dz));
                        out.depth[at] = w;
                        out.color[at] = light.on(balls[i].color, n, 1.f, 1.f, 0.35f);
                        out.cover[at] = 1.f;
                    }
                }
            }
        });
    }

    void rasterize(Raster& out, const std::vector<Rod>& rods, const Eye& eye, const Light& light, float scale, const Vector2& origin, const Raster* before) {

        struct Seen {
            Vector3 a, b;
            float r, end;
            // Of one that tapers: how open its foot is to the viewer, and the light on it.
            float foot{0};
            Vector3 under;
        };
        std::vector<Seen> seen;
        for (const auto& rod : rods) {
            Vector3 a = eye(rod.a), b = eye(rod.b);
            for (Vector3* p : {&a, &b}) *p = {(p->x - origin.x) * scale, (p->y - origin.y) * scale, 1.f / p->z};
            Seen s{a, b, std::max(0.5f * scale, rod.radius * scale), 0.f, 0.f, {}};
            s.end = rod.end < 0.f ? s.r : rod.end * scale;
            if (rod.end >= 0.f) {
                Vector3 way = rod.a;
                way.sub(rod.b).normalize();
                s.foot = dot(way, eye.back);
                s.under = light.on(rod.colorA, way, 1.f, 1.f, 0.f);
            }
            seen.push_back(s);
        }
        const auto bands = out.sorted(seen.size(), [&](size_t i) { return std::pair{std::min(seen[i].a.y, seen[i].b.y) - seen[i].r, std::max(seen[i].a.y, seen[i].b.y) + seen[i].r}; });
        ThreadPool::shared().parallelFor(0, out.bands(), [&](int band) {
            const int top = band * Raster::kBand, bottom = std::min(out.h, top + Raster::kBand);
            for (const auto i : bands[band]) {
                const auto& [a, b, start, end, foot, under] = seen[i];
                const bool tapers = rods[i].end >= 0.f;
                float r = start;
                const float ex = b.x - a.x, ey = b.y - a.y, length2 = ex * ex + ey * ey, length = std::sqrt(length2);
                const int y0 = std::max(top, static_cast<int>(std::min(a.y, b.y) - r)), y1 = std::min(bottom - 1, static_cast<int>(std::max(a.y, b.y) + r));
                const int x0 = std::max(0, static_cast<int>(std::min(a.x, b.x) - r)), x1 = std::min(out.w - 1, static_cast<int>(std::max(a.x, b.x) + r));
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        const float px = static_cast<float>(x) + 0.5f - a.x, py = static_cast<float>(y) + 0.5f - a.y;
                        const float t = length2 > 0.f ? std::clamp((px * ex + py * ey) / length2, 0.f, 1.f) : 0.f;
                        const float qx = px - ex * t, qy = py - ey * t, away = std::sqrt(qx * qx + qy * qy);
                        if (tapers) {
                            r = std::max(0.6f, start + (end - start) * t);
                            const bool side = t > 0.f && away <= r;
                            // Its foot is a disc, seen at a slant. It is in front if the tip points away.
                            const float along = length > 0.f ? (px * ex + py * ey) / length : 0.f, across = length > 0.f ? (px * ey - py * ex) / length : std::hypot(px, py), flat = std::max(0.02f, std::abs(foot)) * start;
                            if ((foot > 0.f || !side) && along * along / (flat * flat) + across * across / (start * start) <= 1.f) {
                                const size_t at = static_cast<size_t>(y) * out.w + x;
                                if (a.z <= out.depth[at]) continue;
                                out.depth[at] = a.z;
                                out.color[at] = foot > 0.f ? under : light.on(rods[i].colorA, eye.back, 1.f, 1.f, 0.f);
                                out.cover[at] = 1.f;
                                continue;
                            }
                            if (!side) continue;
                        }
                        if (away > r) continue;
                        const float nx = qx / r, ny = qy / r, nz = std::sqrt(std::max(0.f, 1.f - nx * nx - ny * ny));
                        const float far = 1.f / (a.z + (b.z - a.z) * t), round = t > 0.f && t < 1.f ? 1.f : 0.6f,// the round end of one lies under the side of the next
                                    w = 1.f / (far - round * nz * r * far / eye.focal / scale);
                        const size_t at = static_cast<size_t>(y) * out.w + x;
                        if (w <= out.depth[at] || (before && w <= before->depth[at])) continue;
                        Vector3 n = eye.right, up = eye.up, back = eye.back;
                        n.multiplyScalar(nx).add(up.multiplyScalar(-ny)).add(back.multiplyScalar(nz));
                        const Vector3 &ca = rods[i].colorA, &cb = rods[i].colorB;
                        out.depth[at] = w;
                        out.color[at] = light.on({ca.x + (cb.x - ca.x) * t, ca.y + (cb.y - ca.y) * t, ca.z + (cb.z - ca.z) * t}, n, 1.f, 1.f, 0.2f);
                        out.cover[at] = 1.f;
                    }
                }
            }
        });
    }

    void render(SpaceCache& cache, const Eye& eye, const Rect& area, float density) {

        constexpr int more = 2;// samples to a pixel, each way
        Scene3& scene = *cache.scene;
        cache.pixels = {};

        // Only as much of the area as there is something in.
        float x0 = 1.0e9f, y0 = 1.0e9f, x1 = -1.0e9f, y1 = -1.0e9f;
        const auto add = [&](const Vector3& at, float around) {
            const Vector3 p = eye(at);
            if (!std::isfinite(p.x + p.y)) return;
            x0 = std::min(x0, p.x - around);
            y0 = std::min(y0, p.y - around);
            x1 = std::max(x1, p.x + around);
            y1 = std::max(y1, p.y + around);
        };
        for (const auto& s : scene.solids) {
            for (const auto& c : s.corners) add(c.at, 1.f);
        }
        for (const auto& cloud : scene.clouds) {
            for (const auto& b : cloud.balls) add(b.at, 1.4f * b.radius + 1.f);
            for (const auto& r : cloud.rods) {
                add(r.a, (r.arrow ? 4.8f : 1.4f) * r.radius + 1.f);
                add(r.b, (r.arrow ? 4.8f : 1.4f) * r.radius + 1.f);
            }
        }
        const Rect seen = Rect{x0, y0, x1 - x0, y1 - y0}.intersect(area);
        if (seen.w <= 0.f || seen.h <= 0.f) return;
        // A picture of this many pixels a side takes two gigabytes while it is made.
        density = std::min(density, 5000.f / std::max(seen.w, seen.h));
        const float left = std::floor(seen.x * density), top = std::floor(seen.y * density);
        const int w = static_cast<int>(std::ceil(seen.right() * density) - left), h = static_cast<int>(std::ceil(seen.bottom() * density) - top);
        if (w < 1 || h < 1) return;
        cache.place = {left / density, top / density, static_cast<float>(w) / density, static_cast<float>(h) / density};

        const float scale = density * more;
        const Vector2 origin(cache.place.x, cache.place.y);
        const Light light(eye);

        Raster& out = cache.raster;
        out.start(w * more, h * more);
        for (auto& s : scene.solids) {
            if (s.opacity >= 1.f) rasterize(out, s, eye, light, scale, origin, nullptr);
        }
        const float unit = eye.far / eye.focal;
        rasterize(out, parted(scene.clouds.front().rods, unit), eye, light, scale, origin, nullptr);
        rasterize(out, scene.clouds.front().balls, eye, light, scale, origin, nullptr);
        // Of what is translucent, the side in front is seen, over what is behind it: the one
        // whose middle is furthest away comes first.
        struct Veil {
            Solid* solid;
            const Cloud* cloud;
            double near{0};
            size_t points{0};
            void add(const Vector3& p, const Eye& eye) {
                if (!std::isfinite(p.x + p.y + p.z)) return;
                near += dot(p, eye.back);
                ++points;
            }
            [[nodiscard]] double middle() const { return near / static_cast<double>(std::max<size_t>(1, points)); }
        };
        std::vector<Veil> veils;
        for (auto& s : scene.solids) {
            if (s.opacity >= 1.f) continue;
            auto& veil = veils.emplace_back(Veil{&s, nullptr});
            for (const auto& c : s.corners) veil.add(c.at, eye);
        }
        for (const auto& cloud : scene.clouds) {
            if (cloud.opacity >= 1.f) continue;
            auto& veil = veils.emplace_back(Veil{nullptr, &cloud});
            for (const auto& b : cloud.balls) veil.add(b.at, eye);
            for (const auto& r : cloud.rods) veil.add(r.a, eye);
        }
        std::stable_sort(veils.begin(), veils.end(), [](const Veil& a, const Veil& b) { return a.middle() < b.middle(); });
        for (const auto& veil : veils) {
            Raster& one = cache.translucent;
            one.start(out.w, out.h);
            if (veil.solid) {
                rasterize(one, *veil.solid, eye, light, scale, origin, &out);
            } else {
                rasterize(one, parted(veil.cloud->rods, unit), eye, light, scale, origin, &out);
                rasterize(one, veil.cloud->balls, eye, light, scale, origin, &out);
            }
            for (size_t i = 0; i < static_cast<size_t>(one.w) * one.h; ++i) {
                if (one.cover[i] <= 0.f) continue;
                const float a = veil.solid ? veil.solid->opacity : veil.cloud->opacity, b = out.cover[i] * (1.f - a), all = a + b;
                Vector3 &c = out.color[i], &o = one.color[i];
                c = {(o.x * a + c.x * b) / all, (o.y * a + c.y * b) / all, (o.z * a + c.z * b) / all};
                out.cover[i] = all;
            }
        }

        // From light to bytes by a table; it is done for every pixel.
        static const std::vector<unsigned char> encode = [] {
            std::vector<unsigned char> t(4097);
            for (int i = 0; i <= 4096; ++i) {
                const float c = static_cast<float>(i) / 4096.f;
                t[i] = static_cast<unsigned char>(std::lround(255.f * (c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f)));
            }
            return t;
        }();

        cache.pixels = {w, h, std::vector<unsigned char>(static_cast<size_t>(w) * h * 4, 0), nullptr};
        Pixels& pixels = cache.pixels;
        ThreadPool::shared().parallelFor(0, h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                float r = 0, g = 0, b = 0, a = 0;
                for (int j = 0; j < more; ++j) {
                    for (int i = 0; i < more; ++i) {
                        const size_t at = static_cast<size_t>(y * more + j) * out.w + x * more + i;
                        const float c = out.cover[at];
                        const Vector3& k = out.color[at];
                        // Light beyond white would win over the edge it is averaged with.
                        r += std::min(k.x, 1.f) * c;
                        g += std::min(k.y, 1.f) * c;
                        b += std::min(k.z, 1.f) * c;
                        a += c;
                    }
                }
                if (a <= 0.f) continue;
                const auto byte = [&](float v) { return encode[static_cast<size_t>(std::clamp(v / a, 0.f, 1.f) * 4096.f)]; };
                unsigned char* p = &pixels.rgba[(static_cast<size_t>(y) * w + x) * 4];
                p[0] = byte(r);
                p[1] = byte(g);
                p[2] = byte(b);
                p[3] = static_cast<unsigned char>(std::lround(255.f * a / (more * more)));
            }
        });
    }

    // ---- Axes of three dimensions -----------------------------------------------------------

    std::array<Range, 3> limitsOf(const AxesState& a) {

        Extent e;
        e.x.log = a.x.kind == ScaleKind::Log;
        e.y.log = a.y.kind == ScaleKind::Log;
        for (const auto& m : a.marks) {
            if (m->visible()) drawn(*m).extend(e, a);
        }
        std::array<Range, 3> out;
        int k = 0;
        for (const auto& [axis, state] : {std::pair{&e.x, &a.x}, std::pair{&e.y, &a.y}, std::pair{&e.z, &a.z}}) {
            Range r = axis->empty() ? Range{axis->log ? 1 : 0, axis->log ? 10 : 1} : Range{axis->lo, axis->hi};
            if (r.first == r.second) r = axis->log ? Range{r.first / 2, r.second * 2} : Range{r.first - std::max(0.5, std::abs(r.first) * 0.1), r.second + std::max(0.5, std::abs(r.second) * 0.1)};
            const double span = r.second - r.first;
            if (k == 2) {
                r = roomy(r.first, r.second, 5, axis->zero && r.first >= 0, axis->zero && r.second <= 0);
            } else if (!axis->tight) {
                const double room = std::pow(r.second / r.first, 0.04);
                r = axis->log ? Range{r.first / room, r.second * room} : Range{r.first - 0.04 * span, r.second + 0.04 * span};
            }
            if (state->limits && std::isfinite(state->limits->first + state->limits->second) && state->limits->first != state->limits->second) {
                const Range own = r;
                r = *state->limits;
                // A logarithm has nothing to show from zero down, so an end there is that of the data.
                double &low = r.first < r.second ? r.first : r.second, &high = r.first < r.second ? r.second : r.first;
                if (axis->log && high <= 0) r = own;
                else if (axis->log && low <= 0) low = own.first < high ? own.first : high * 1.0e-3;
            }
            out[k++] = r;
        }
        return out;
    }

    // As it is seen: turned by the mouse, and with the sides of the box as long as what
    // they stand for if that is asked.
    View3 viewOf(const AxesState& a, const std::array<Range, 3>& box) {
        View3 v = a.turned.value_or(a.view);
        v.sx = a.view.sx;
        v.sy = a.view.sy;
        v.sz = a.view.sz;
        if (!a.equal || a.x.kind == ScaleKind::Log || a.y.kind == ScaleKind::Log) return v;
        const auto span = [&](int k) { return std::abs(box[k].second - box[k].first); };
        const double most = std::max(span(0), span(1));
        v.sx = span(0) / most;
        v.sy = span(1) / most;
        v.sz = std::clamp(span(2) / most, 0.01, 12.0);
        return v;
    }

    // With `forward`, the mark of that number stands out from the others.
    std::unique_ptr<Scene3> sceneOf(const AxesState& a, const Theme& theme, const std::array<Range, 3>& box, std::optional<size_t> forward = {}) {
        const View3 v = viewOf(a, box);
        const auto half = [](double s) { return static_cast<float>(0.5 * s); };
        auto scene = std::make_unique<Scene3>(Scene3{theme,
                                                     Scale{box[0].first, box[0].second, -half(v.sx), half(v.sx), a.x.kind == ScaleKind::Log},
                                                     Scale{box[1].first, box[1].second, -half(v.sy), half(v.sy), a.y.kind == ScaleKind::Log},
                                                     Scale{box[2].first, box[2].second, -half(v.sz), half(v.sz), false},
                                                     {}});
        const auto slots = a.slots();
        for (size_t i = 0; i < a.marks.size(); ++i) {
            if (!a.marks[i]->visible()) continue;
            const auto* m = dynamic_cast<const Drawn3*>(a.marks[i].get());
            if (!m) continue;
            const size_t before = scene->solids.size();
            scene->fade = forward && *forward != i ? 0.22f : 1.f;
            m->build(*scene, a.marks[i]->color().valueOr(theme.series[static_cast<size_t>(slots[i]) % theme.series.size()]));
            for (size_t k = before; k < scene->solids.size(); ++k) scene->solids[k].mark = i;
        }
        return scene;
    }

    constexpr float kRoom = 3.1f;// for what is written around the box, in sizes of the font

}// namespace

void threepp::plot::drawSpace(AxesState& a, Pen& pen, const Theme& theme, const Rect& area, const FigureState::Highlight* highlight) {

    const float fs = theme.fontSize, size = fs * 0.9f;
    const auto box = limitsOf(a);
    const View3 view = viewOf(a, box);
    const auto forward = highlight && highlight->axes == &a ? std::optional(highlight->mark) : std::nullopt;
    a.layout.box = box;
    const Eye eye(view, area, a.bare ? fs * 0.5f : fs * kRoom);

    // ---- What is rendered, if anything has changed since ----
    if (!a.space) a.space = std::make_shared<SpaceCache>();
    auto& cache = *a.space;
    std::vector<double> key{view.sx, view.sy, view.sz, box[0].first, box[0].second, box[1].first, box[1].second, box[2].first, box[2].second, static_cast<double>(a.x.kind), static_cast<double>(a.y.kind), forward ? static_cast<double>(*forward) : -1.0};
    const auto add = [&](const Rgba& c) { key.insert(key.end(), {c.r, c.g, c.b, c.a}); };
    for (const Rgba& c : {theme.background, theme.text, theme.muted, theme.grid, theme.axis, theme.middle}) add(c);
    for (const Rgba& c : theme.series) add(c);
    for (const auto& m : a.marks) {
        key.push_back(static_cast<double>(m->version()));
        key.push_back(m->visible());
        key.push_back(static_cast<double>(reinterpret_cast<std::uintptr_t>(m.get()) & 0xffffffffu));
    }
    if (key != cache.sceneKey || !cache.scene) {
        cache.sceneKey = key;
        cache.scene = sceneOf(a, theme, box, forward);
        cache.key.clear();
    }
    auto& scene = *cache.scene;

    const float d = pen.density();
    const std::vector<double> seen{view.azimuth, view.elevation, view.zoom, view.sx, view.sy, view.sz, area.x, area.y, area.w, area.h, d, fs};
    if (seen != cache.key) {
        cache.key = seen;
        render(cache, eye, area, d);
    }

    // ---- The walls behind it ----
    const float hx = scene.x.to, hy = scene.y.to, hz = scene.z.to;
    const float wallX = eye.back.x > 0 ? -hx : hx, wallY = eye.back.y > 0 ? -hy : hy, ground = eye.back.z >= 0 ? -hz : hz;
    const double most = std::clamp((area.w + area.h) / (fs * 11.0), 3.0, 7.0);
    const auto ticksX = ticksFor(a.x, nullptr, box[0], most), ticksY = ticksFor(a.y, nullptr, box[1], most), ticksZ = ticksFor(a.z, nullptr, box[2], std::clamp(area.h / (fs * 5.0) * std::min(1.0, view.sz / 0.5), view.sz < 0.25 ? 1.0 : 3.0, 6.0));

    if (!a.bare) {
        const auto wall = [&](const std::array<Vector3, 4>& q, float tone) {
            Points p;
            for (const auto& c : q) p.push_back(eye.flat(c));
            pen.polygon(p, theme.text.faded(tone));
        };
        wall({Vector3(-hx, -hy, ground), Vector3(hx, -hy, ground), Vector3(hx, hy, ground), Vector3(-hx, hy, ground)}, 0.055f);
        wall({Vector3(wallX, -hy, -hz), Vector3(wallX, hy, -hz), Vector3(wallX, hy, hz), Vector3(wallX, -hy, hz)}, 0.03f);
        wall({Vector3(-hx, wallY, -hz), Vector3(hx, wallY, -hz), Vector3(hx, wallY, hz), Vector3(-hx, wallY, hz)}, 0.015f);

        const Rgba line = theme.axis.faded(0.55f);
        const auto stroke = [&](const Vector3& p, const Vector3& q, const Rgba& c, float w = 1.f) { pen.stroke({eye.flat(p), eye.flat(q)}, w, c); };
        if (a.grid) {
            for (const auto& t : ticksX.ticks) {
                const float x = scene.x(t.at);
                stroke({x, -hy, ground}, {x, hy, ground}, line);
                stroke({x, wallY, -hz}, {x, wallY, hz}, line);
            }
            for (const auto& t : ticksY.ticks) {
                const float y = scene.y(t.at);
                stroke({-hx, y, ground}, {hx, y, ground}, line);
                stroke({wallX, y, -hz}, {wallX, y, hz}, line);
            }
            for (const auto& t : ticksZ.ticks) {
                const float z = scene.z(t.at);
                stroke({-hx, wallY, z}, {hx, wallY, z}, line);
                stroke({wallX, -hy, z}, {wallX, hy, z}, line);
            }
        }
        const Rgba edge = theme.axis;
        stroke({wallX, wallY, -hz}, {wallX, wallY, hz}, edge);
        stroke({-hx, wallY, ground}, {hx, wallY, ground}, edge);
        stroke({wallX, -hy, ground}, {wallX, hy, ground}, edge);
    }

    // ---- What lies on the floor, and what stands on it ----
    if (eye.back.z >= 0) {
        const Rgba dark = isDark(theme) ? Rgba(0, 0, 0, 0.2f) : Rgba(0, 0, 0, 0.1f);
        for (const auto& [at, r, opacity] : scene.shadows) {
            const float k = r * eye.far / eye(at).z;
            Points p;
            for (int i = 0; i < 16; ++i) p.push_back(eye.flat(at) + Vector2(k * std::cos(2 * kPi * i / 16.f), k * std::max(0.15f, eye.back.z) * std::sin(2 * kPi * i / 16.f)));
            pen.polygon(p, dark.faded(opacity));
        }
        for (const auto& [line, color] : scene.floor) {
            Points p;
            for (const auto& q : line) p.push_back(eye.flat(q));
            pen.stroke(p, line.size() == 2 ? 1.f : 2.f, color);
        }
    }
    if (cache.pixels.w > 0) pen.image(cache.place, cache.pixels);

    for (const auto& word : scene.words) {
        const Vector2 p = eye.flat(word.at);
        const float w = pen.textWidth(word.text, fs);
        Vector2 t = p + Vector2(word.dx, word.dy);
        Align align = word.dx > 0.f ? Align::Left : word.dx < 0.f ? Align::Right : Align::Center;
        if (word.dx > 0.f && t.x + w + 4.f > a.layout.cell.right()) {// on the side where there is room
            t.x = p.x - word.dx;
            align = Align::Right;
        }
        if (word.arrow) {
            const Vector2 foot(t.x + (align == Align::Right ? 3.f : -3.f), t.y), d = foot - p;
            const float length = std::sqrt(d.x * d.x + d.y * d.y);
            if (length > 8.f) pen.stroke({p + d * (6.f / length), foot}, 1.2f, theme.muted);
            pen.marker(Marker::Circle, p, 3.5f, theme.background, 1.6f, word.color);
        }
        // It is read over whatever is there.
        Rgba under = theme.background;
        under.a = std::min(under.a, 0.55f);
        const float left = align == Align::Left ? t.x : align == Align::Right ? t.x - w : t.x - 0.5f * w;
        pen.box({left - 3.f, t.y - fs * 0.62f, w + 6.f, fs * 1.24f}, under, {3, 3, 3, 3});
        pen.text(word.text, left, t.y + fs * 0.35f, fs, word.color);
    }
    if (a.bare) return;

    // ---- What is written at it ----
    std::vector<Rect> written;
    const auto write = [&](const Ticks& ticks, const std::string& name, const Scale& scale, const std::function<Vector3(float)>& at, const Vector3& outwards, bool upright = false) {
        // Away from the box, as it is seen.
        const Vector3 mid = at(0.f);
        Vector3 further = mid;
        Vector3 o = outwards;
        further.add(o.multiplyScalar(0.1f));
        Vector2 way = eye.flat(further) - eye.flat(mid);
        const float length = std::sqrt(way.x * way.x + way.y * way.y);
        way = length > 1.0e-4f ? way / length : Vector2(0, 1);
        float widest = 0.f;
        for (const auto& t : ticks.ticks) {
            if (t.text.empty()) continue;
            const Vector2 p = eye.flat(at(scale(t.at)));
            pen.stroke({p, p + way * 4.f}, 1.f, theme.axis);
            const float w = pen.textWidth(t.text, size);
            widest = std::max(widest, w);
            const Vector2 q = p + way * (fs * 0.75f);
            const float x = q.x + (way.x - 1.f) * 0.5f * w, y = q.y + size * 0.35f + way.y * size * 0.45f;
            // Where two axes end in one corner there is room for one number.
            const Rect place{x - 2.f, y - size * 0.8f, w + 4.f, size * 0.9f};
            if (std::any_of(written.begin(), written.end(), [&](const Rect& r) { return r.intersect(place).w > 0.f && r.intersect(place).h > 0.f; })) continue;
            written.push_back(place);
            pen.text(t.text, x, y, size, theme.muted);
        }
        std::string label = name;
        for (const auto& more : {ticks.exponent, ticks.context}) {
            if (!more.empty()) label += (label.empty() ? "" : "  ") + more;
        }
        if (label.empty()) return;
        const float w = pen.textWidth(label, size);
        const Vector2 q = eye.flat(mid) + way * (fs * 1.25f + std::abs(way.x) * widest + std::abs(way.y) * size * 1.1f);
        if (upright) {
            pen.textUp(label, std::clamp(q.x + (way.x > 0.f ? size : 0.f), a.layout.cell.x + size * 0.8f, a.layout.cell.right() - 2.f), q.y, size, theme.text.mix(theme.muted, 0.4f), Align::Center);
            return;
        }
        // Kept inside, whole.
        const float x = std::clamp(q.x + (way.x - 1.f) * 0.5f * w, a.layout.cell.x, std::max(a.layout.cell.x, a.layout.cell.right() - w));
        pen.text(label, x, std::clamp(q.y + size * 0.35f + way.y * size * 0.45f, a.layout.cell.y + size, a.layout.cell.bottom() - 2.f), size, theme.text.mix(theme.muted, 0.4f));
    };
    const float frontX = -wallX, frontY = -wallY;
    write(ticksX, a.x.label, scene.x, [&](float v) { return Vector3(v, frontY, ground); }, {0, frontY, 0});
    write(ticksY, a.y.label, scene.y, [&](float v) { return Vector3(frontX, v, ground); }, {frontX, 0, 0});
    const Vector2 one = eye.flat({frontX, wallY, 0}), other = eye.flat({wallX, frontY, 0});
    if (one.x < other.x) write(ticksZ, a.z.label, scene.z, [&](float v) { return Vector3(frontX, wallY, v); }, {frontX, 0, 0}, true);
    else write(ticksZ, a.z.label, scene.z, [&](float v) { return Vector3(wallX, frontY, v); }, {0, frontY, 0}, true);
}

void threepp::plot::readSpace(const AxesState& a, const Theme& theme, const Vector2& at, Reading& r) {

    if (!a.space || !a.space->scene) return;
    const Eye eye(viewOf(a, a.layout.box), a.layout.area, a.bare ? theme.fontSize * 0.5f : theme.fontSize * kRoom);
    const auto& scene = *a.space->scene;
    const auto slots = a.slots();

    // The surface or the bar the pointer is on, the one in front.
    const Solid* on = nullptr;
    std::uint32_t spot = 0;
    float nearest = 0.f, hidden = 0.f;// 1 / distance: of it, and of what cannot be seen through
    std::vector<Vector3> seen;
    for (const auto& s : scene.solids) {
        if (s.flat) continue;
        seen.clear();
        for (const auto& c : s.corners) seen.push_back(eye(c.at));
        for (size_t i = 0; i < s.faces.size(); i += 3) {
            const std::uint32_t* f = &s.faces[i];
            const Vector3 &A = seen[f[0]], &B = seen[f[1]], &C = seen[f[2]];
            const float area = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);
            const float wb = ((at.x - A.x) * (C.y - A.y) - (at.y - A.y) * (C.x - A.x)) / area, wc = ((B.x - A.x) * (at.y - A.y) - (B.y - A.y) * (at.x - A.x)) / area, wa = 1.f - wb - wc;
            if (!(wa >= 0.f && wb >= 0.f && wc >= 0.f)) continue;
            const float w = wa / A.z + wb / B.z + wc / C.z;
            if (s.opacity >= 1.f) hidden = std::max(hidden, w);
            if (w <= nearest) continue;
            nearest = w;
            on = &s;
            spot = s.corners[f[wa >= wb && wa >= wc ? 0 : wb >= wc ? 1 : 2]].spot;
        }
    }

    const auto read = [&](size_t i, const Drawn3::Spot& s, const Vector3& p) {
        const Rgba color = a.marks[i]->color().valueOr(theme.series[static_cast<size_t>(slots[i]) % theme.series.size()]);
        r = {};
        r.head = a.marks[i]->label();
        r.rows.push_back({{}, a.x.label.empty() ? "x" : a.x.label, readNumber(a.x, s.x)});
        r.rows.push_back({{}, a.y.label.empty() ? "y" : a.y.label, readNumber(a.y, s.y)});
        r.rows.push_back({{}, a.z.label.empty() ? "z" : a.z.label, readNumber(a.z, s.z)});
        if (const size_t tab = s.extra.find('\t'); tab != std::string::npos) r.rows.push_back({{}, s.extra.substr(0, tab), s.extra.substr(tab + 1)});
        r.dots.emplace_back(Vector2(p.x, p.y), color);
        r.distance = std::hypot(p.x - at.x, p.y - at.y);
    };

    float best = 1.0e9f;
    for (size_t i = 0; i < a.marks.size(); ++i) {
        const auto* m = dynamic_cast<const Drawn3*>(a.marks[i].get());
        if (!m || !a.marks[i]->visible() || (on && dynamic_cast<const Field*>(a.marks[i].get()))) continue;
        m->spots([&](const Drawn3::Spot& s) {
            if (!std::isfinite(s.x + s.y + s.z)) return;
            const Vector3 in = scene.at(s.x, s.y, s.z), p = eye(in);
            const float away = std::hypot(p.x - at.x, p.y - at.y);
            // A ball that lies on a surface is not under it.
            if (away > 12.f || !scene.holds(in) || 1.f / p.z < 0.99f * hidden) return;
            // Among those under the pointer, the one in front.
            const float rank = away + 40.f * p.z;
            if (rank >= best) return;
            best = rank;
            read(i, s, p);
        });
    }
    if (best < 1.0e9f || !on || on->mark >= a.marks.size()) return;
    std::uint32_t k = 0;
    dynamic_cast<const Drawn3&>(*a.marks[on->mark]).spots([&](const Drawn3::Spot& s) {
        if (k++ == spot) read(on->mark, s, eye(scene.at(s.x, s.y, s.z)));
    });
}

// ---- As meshes ------------------------------------------------------------------------------

std::shared_ptr<Object3D> Axes::object() const {

    const auto& a = *state_;
    need(a.is3d(), "only axes of three dimensions can stand in a scene");
    const Theme theme = a.figure ? a.figure->theme() : Theme::standard();
    const auto scene = sceneOf(a, theme, limitsOf(a));
    const auto floor = scene->z.from;
    // y is up in a scene, and z in a plot.
    const auto turned = [&](const Vector3& p) { return Vector3(p.x, p.z - floor, -p.y); };

    auto group = Group::create();
    group->name = "plot";
    for (const auto& s : scene->solids) {
        // The colours are a picture, the map along it and its darker tones up it, and not at
        // the corners: that is right between the corners as well, and where light rays meet it.
        constexpr int tones = 16;
        const int wide = static_cast<int>(s.colors.size());
        std::vector<unsigned char> pixels;
        for (int j = 0; j < tones; ++j) {
            for (const auto& k : s.colors) {
                Color c;
                const float tone = static_cast<float>(j) / (tones - 1);
                c.r = k.x * tone;
                c.g = k.y * tone;
                c.b = k.z * tone;
                const auto packed = Rgba::fromColor(c).packed();
                for (int i = 0; i < 4; ++i) pixels.push_back(static_cast<unsigned char>(packed >> (8 * i) & 255u));
            }
        }
        auto map = Texture::create(Image(std::move(pixels), static_cast<unsigned int>(wide), tones));
        map->colorSpace = ColorSpace::sRGB;
        map->generateMipmaps = false;
        map->minFilter = map->magFilter = Filter::Linear;
        map->wrapS = map->wrapT = TextureWrapping::ClampToEdge;
        map->needsUpdate();

        std::vector<float> position, normal, uv;
        // Water stands a hair inside the land around it, so that they do not share a side.
        const float inside = s.opacity < 1.f ? 0.997f : 1.f;
        const auto middle = [](float t, int n) { return (std::clamp(t, 0.f, 1.f) * static_cast<float>(n - 1) + 0.5f) / static_cast<float>(n); };
        for (const auto& c : s.corners) {
            Vector3 p = std::isfinite(c.at.x + c.at.y + c.at.z) ? turned(c.at) : Vector3();
            p.x *= inside;
            p.z *= inside;
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {c.normal.x, c.normal.z, -c.normal.y});
            uv.insert(uv.end(), {middle(c.value, wide), middle(c.tone, tones)});
        }
        std::vector<unsigned int> index(s.faces.begin(), s.faces.end());
        auto geometry = BufferGeometry::create();
        geometry->setIndex(index);
        geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        auto material = MeshStandardMaterial::create();
        material->map = map;
        material->roughness = 0.45f;
        material->side = Side::Double;
        material->transparent = s.opacity < 1.f;
        material->opacity = s.opacity;
        auto mesh = Mesh::create(geometry, material);
        mesh->castShadow = mesh->receiveShadow = true;
        group->add(mesh);
    }
    constexpr float unit = kUnit;
    const auto ballsOf = [&](const Cloud& cloud) {
        if (cloud.balls.empty()) return;
        auto material = MeshStandardMaterial::create();
        material->roughness = 0.3f;
        material->transparent = cloud.opacity < 1.f;
        material->opacity = cloud.opacity;
        auto mesh = InstancedMesh::create(SphereGeometry::create(1.f, 24, 16), material, cloud.balls.size());
        for (size_t i = 0; i < cloud.balls.size(); ++i) {
            const auto& b = cloud.balls[i];
            const float r = b.radius * unit;
            Matrix4 m;
            m.makeScale(r, r, r);
            m.setPosition(turned(b.at));
            mesh->setMatrixAt(i, m);
            Color c;
            c.r = b.color.x;
            c.g = b.color.y;
            c.b = b.color.z;
            mesh->setColorAt(i, c);
        }
        mesh->instanceMatrix()->needsUpdate();
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->frustumCulled = false;
        group->add(mesh);
    };
    const auto rodsOf = [&](const Cloud& cloud) {
        if (cloud.rods.empty()) return;
        // A ring at each end. The colours are a picture here as well: those of all of them in
        // a row, as many as a texture is wide.
        const auto rods = parted(cloud.rods, unit);
        const size_t count = rods.size(), wide = std::min<size_t>(count + 1, 4096);
        std::vector<unsigned char> pixels;
        for (size_t i = 0; i < wide; ++i) {
            const size_t k = wide > 1 ? i * count / (wide - 1) : 0;
            const Vector3& tone = k < count ? rods[k].colorA : rods.back().colorB;
            Color c;
            c.r = tone.x;
            c.g = tone.y;
            c.b = tone.z;
            const auto packed = Rgba::fromColor(c).packed();
            for (int b = 0; b < 4; ++b) pixels.push_back(static_cast<unsigned char>(packed >> (8 * b) & 255u));
        }
        auto map = Texture::create(Image(std::move(pixels), static_cast<unsigned int>(wide), 1));
        map->colorSpace = ColorSpace::sRGB;
        map->generateMipmaps = false;
        map->minFilter = map->magFilter = Filter::Linear;
        map->wrapS = map->wrapT = TextureWrapping::ClampToEdge;
        map->needsUpdate();
        std::vector<float> position, normal, uv;
        std::vector<unsigned int> index;
        constexpr int sides = 10;
        for (size_t number = 0; number < count; ++number) {
            const auto& rod = rods[number];
            const Vector3 p = turned(rod.a), q = turned(rod.b);
            Vector3 way = q;
            way.sub(p);
            if (way.length() < 1.0e-7f) continue;
            way.normalize();
            Vector3 u;
            u.crossVectors(way, std::abs(way.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(1, 0, 0)).normalize();
            Vector3 v;
            v.crossVectors(way, u);
            const auto first = static_cast<unsigned int>(position.size() / 3);
            const float r = std::max(0.5f, rod.radius) * unit;
            const bool tapers = rod.end >= 0.f;
            // It runs into the colour of the next, if that goes on from where it ends.
            const bool joined = number + 1 == count || (!tapers && rods[number + 1].a.distanceTo(rod.b) < 1.0e-6f);
            const float thin = tapers ? rod.end * unit : r, lean = (r - thin) / rod.a.distanceTo(rod.b);
            const auto corner = [&](const Vector3& at, const Vector3& n, size_t along) {
                position.insert(position.end(), {at.x, at.y, at.z});
                normal.insert(normal.end(), {n.x, n.y, n.z});
                uv.insert(uv.end(), {(static_cast<float>(along) / static_cast<float>(count) * static_cast<float>(wide - 1) + 0.5f) / static_cast<float>(wide), 0.5f});
            };
            const auto around = [&](int k) {
                const float c = std::cos(2 * kPi * k / sides), s = std::sin(2 * kPi * k / sides);
                return Vector3(u.x * c + v.x * s, u.y * c + v.y * s, u.z * c + v.z * s);
            };
            for (int k = 0; k < sides; ++k) {
                const Vector3 n = around(k);
                Vector3 out(n.x + way.x * lean, n.y + way.y * lean, n.z + way.z * lean);
                out.normalize();
                corner({p.x + n.x * r, p.y + n.y * r, p.z + n.z * r}, out, number);
                corner({q.x + n.x * thin, q.y + n.y * thin, q.z + n.z * thin}, out, joined ? number + 1 : number);
                const unsigned int i = first + 2 * k, j = first + 2 * ((k + 1) % sides);
                index.insert(index.end(), {i, j, i + 1, j, j + 1, i + 1});
            }
            if (!tapers) continue;
            const auto foot = static_cast<unsigned int>(position.size() / 3);
            const Vector3 down(-way.x, -way.y, -way.z);
            corner(p, down, number);
            for (int k = 0; k < sides; ++k) {
                const Vector3 n = around(k);
                corner({p.x + n.x * r, p.y + n.y * r, p.z + n.z * r}, down, number);
                index.insert(index.end(), {foot, foot + 1 + static_cast<unsigned int>((k + 1) % sides), foot + 1 + static_cast<unsigned int>(k)});
            }
        }
        auto geometry = BufferGeometry::create();
        geometry->setIndex(index);
        geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        auto material = MeshStandardMaterial::create();
        material->map = map;
        material->roughness = 0.35f;
        material->transparent = cloud.opacity < 1.f;
        material->opacity = cloud.opacity;
        auto mesh = Mesh::create(geometry, material);
        mesh->castShadow = mesh->receiveShadow = true;
        group->add(mesh);
    };
    for (const auto& cloud : scene->clouds) {
        ballsOf(cloud);
        rodsOf(cloud);
    }
    return group;
}

// ---- Axes: what makes them -------------------------------------------------------------------

SurfacePtr Axes::surface(Grid z, SurfaceStyle style) { return put(*state_, std::make_shared<SurfaceMark>(std::move(z), std::move(style))); }

SurfacePtr Axes::surface(const Grid& x, const Grid& y, const Grid& z, SurfaceStyle style) {
    auto mark = std::make_shared<SurfaceMark>(z, std::move(style));
    mark->set(x, y, z);
    return put(*state_, mark);
}

Series3Ptr Axes::scatter3(Scatter3Style style) { return put(*state_, std::make_shared<Scatter3Mark>(std::move(style))); }
Series3Ptr Axes::line3(Line3Style style) { return put(*state_, std::make_shared<Line3Mark>(std::move(style))); }

Series3Ptr Axes::scatter3(Values xs, Values ys, Values zs, Scatter3Style style) {
    Beside beside{.values = std::move(style.values), .sizes = std::move(style.sizes)};
    auto mark = std::make_shared<Scatter3Mark>(std::move(style));
    mark->set(std::move(xs), std::move(ys), std::move(zs), std::move(beside));
    return put(*state_, mark);
}

Series3Ptr Axes::line3(Values xs, Values ys, Values zs, Line3Style style) {
    Beside beside{.values = std::move(style.values)};
    auto mark = std::make_shared<Line3Mark>(std::move(style));
    mark->set(std::move(xs), std::move(ys), std::move(zs), std::move(beside));
    return put(*state_, mark);
}

DrawingPtr Axes::arrows3(Values xs, Values ys, Values zs, Values us, Values vs, Values ws, Arrow3Style style) {
    return put(*state_, std::make_shared<Arrows3Mark>(std::vector<Each>{std::move(xs), std::move(ys), std::move(zs), std::move(us), std::move(vs), std::move(ws)}, std::move(style)));
}

FramesPtr Axes::frames(std::vector<Matrix4> poses, FramesStyle style) { return put(*state_, std::make_shared<FramesMark>(std::move(poses), std::move(style))); }
DrawingPtr Axes::text3(double x, double y, double z, const std::string& text, NoteStyle style) { return put(*state_, std::make_shared<Note3Mark>(x, y, z, text, std::move(style))); }
DrawingPtr Axes::note3(double x, double y, double z, const std::string& text, NoteStyle style) { return put(*state_, std::make_shared<Note3Mark>(x, y, z, text, std::move(style))); }

FieldPtr Axes::bars3(Grid heights, Bars3Style style) { return put(*state_, std::make_shared<Bars3Mark>(std::move(heights), std::move(style))); }
