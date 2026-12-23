#include "CorridorsImpl.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/road/RoadNetwork.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <array>
#include <map>
#include <string>
#include <tuple>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kTile = 48.f;// metres of road in the texture: whole periods of every line
    constexpr float kUnder = 0.003f;// a road that ends in another goes under it by a hair
    constexpr float kLevel = 0.001f;// and is level with it at its edge
    constexpr float kPaint = 0.012f;// what is painted across a road lies so far above it
    constexpr float kWarnBefore = 60.f;// the centre line turns into the warning line so far ahead of a junction
    constexpr float kSharpBend = 200.f;// and in bends of a smaller radius

    float mix(float a, float b, float t) { return a + (b - a) * t; }

    // Triangles under way, any number of vertices.
    struct Surface {
        std::vector<float> position, normal, uv;
        std::vector<unsigned int> index;

        unsigned int add(const Vector3& p, const Vector3& n, float u, float v) {
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            uv.insert(uv.end(), {u, v});
            return static_cast<unsigned int>(position.size() / 3 - 1);
        }

        // a, b, c, d round the four sides; the way round that faces up is found here.
        void quad(unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
            triangle(a, b, c);
            triangle(a, c, d);
        }

        void triangle(unsigned int a, unsigned int b, unsigned int c) {
            const auto at = [&](unsigned int i) { return Vector3(position[3 * i], position[3 * i + 1], position[3 * i + 2]); };
            const Vector3 p = at(a);
            Vector3 q = at(b) - p;
            const Vector3 r = at(c) - p;
            const float up = q.z * r.x - q.x * r.z;
            if (std::abs(up) < 1e-9f && q.cross(r).lengthSq() < 1e-14f) return;
            if (up < 0.f) std::swap(b, c);
            index.insert(index.end(), {a, b, c});
        }

        [[nodiscard]] std::shared_ptr<Mesh> mesh(const std::shared_ptr<Material>& material, const std::string& name) const {
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            geometry->setIndex(index);
            auto out = Mesh::create(geometry, material);
            out->name = name;
            out->receiveShadow = true;
            return out;
        }
    };

    enum class Centre { None, Lane, Warning };

    // Each stretch of a road says what is missing there, and what is painted otherwise.
    enum : unsigned int {
        kNoEdge = 1,    // on the left; the same bits one up are the right: the strip with the edge line, and the shoulder
        kNoShoulder = 4,
        kHideEdge = 16, // the strip is there, its line is not
        kHideCentre = 64,
        kWarn = 128
    };

    struct Span {
        float a, b;
        unsigned int what;
    };

    constexpr int kColumns = 12;
    constexpr float kFray = 0.05f;// the asphalt ends so far inside its edge, give or take: worn, not cut
    constexpr float kGravelTile = 8.f;

    // A row of vertices across a road. Near a junction it is slanted, so that the last one lies along the edge of
    // the road it meets.
    struct Row {
        std::array<float, kColumns> s{};
        float drop = 0;
        bool ends = false;// past the end of the road, on the ground
    };

    // One arm of a road: from an end or a junction to the next.
    struct Arm {
        float a = 0, b = 0;
        const Mouth* start = nullptr;
        const Mouth* end = nullptr;
        bool ring = false;
        std::vector<Row> rows;
        std::vector<std::array<Vector3, kColumns>> points, normals;
        std::vector<Span> spans;
    };

}// namespace

struct Corridors::Impl::Builder {

    const Impl& land;
    std::shared_ptr<Group> group = Group::create();

    // Kind, width, shoulder, centre line, edges, wear, variant.
    using Key = std::tuple<int, int, int, int, int, int, int>;
    struct Baked {
        road::RoadSurfaceStyle style;
        std::shared_ptr<MeshStandardMaterial> material;
        bool plain = false;
    };
    std::map<Key, Baked> baked;

    explicit Builder(const Impl& land): land(land) {}

    // ── materials ───────────────────────────────────────────────────────────

    std::shared_ptr<Material> material(const Key& key, const std::function<road::RoadSurfaceStyle()>& style, bool plain) {
        auto& entry = baked[key];
        if (!entry.material) {
            entry.style = style();
            entry.material = MeshStandardMaterial::create();
            addGrain(*entry.material, entry.style.kind == road::SurfaceKind::Gravel ? Grain::Stones : Grain::Asphalt);
            entry.plain = plain;
        }
        return entry.material;
    }

    std::shared_ptr<Material> surfaceOf(const Road& road, bool warning, int variant) {
        const auto& o = road.options;
        const Centre centre = !road.hasCentre() ? Centre::None : warning ? Centre::Warning : Centre::Lane;
        const bool solid = o.width >= 6.f;
        const Key key{o.gravel, std::lround(o.width * 100), std::lround(o.shoulder * 100), static_cast<int>(centre),
                      !road.hasEdges() ? 0 : solid ? 1 : 2, std::lround(o.wear * 100), variant};
        return material(key, [&] {
            using road::LinePattern;
            const road::MarkingRules rules;
            road::RoadSurfaceStyle st;
            st.kind = o.gravel ? road::SurfaceKind::Gravel : road::SurfaceKind::Asphalt;
            st.pavedWidth = o.width - 2.f * kFray;
            st.fullWidth = o.width;
            st.tileLength = kTile;
            st.wear = o.wear;
            st.lineWidth = kLineWidth;
            st.shoulderInset = kLineInset - kFray;
            st.whiteColor = rules.whiteColor;
            st.yellowColor = rules.yellowColor;
            st.centre = centre == Centre::None ? LinePattern::None : LinePattern::Dashed;
            st.centreOn = centre == Centre::Warning ? 9.f : 3.f;
            st.centreOff = centre == Centre::Warning ? 3.f : 9.f;
            st.edge = !road.hasEdges() ? LinePattern::None : solid ? LinePattern::Solid : LinePattern::Dashed;
            st.edgeOn = st.edgeOff = 3.f;
            st.seed = rules.seed + 7919u * static_cast<unsigned int>(variant);
            return st;
        }, false);
    }

    // The middle of a junction: the same stuff, with no lines, no wheel tracks and no edges.
    std::shared_ptr<Material> plain(bool gravel) {
        return material({gravel, -1, 0, 0, 0, 0, 0}, [&] {
            road::RoadSurfaceStyle st;
            st.kind = gravel ? road::SurfaceKind::Gravel : road::SurfaceKind::Asphalt;
            st.pavedWidth = 10.f;
            st.fullWidth = 8.f;
            st.tileLength = kTile;
            st.edge = road::LinePattern::None;
            st.wear = 0.f;
            st.seed = 4711u;
            return st;
        }, true);
    }

    void bake() {
        std::vector<Baked*> list;
        for (auto& [key, entry] : baked) list.push_back(&entry);
        std::vector<road::RoadSurfaceMaps> maps(list.size());
        const road::MarkingRules rules;
        ThreadPool::shared().parallelFor(0, static_cast<int>(list.size()), [&](int i) {
            maps[i] = road::RoadGenerator::bakeSurfaceMaps(list[i]->style, 2 * rules.texWidth, rules.texHeight);
        }, 1);
        for (std::size_t i = 0; i < list.size(); ++i) {
            const auto made = road::makeSurfaceMaterial(std::move(maps[i]));
            if (list[i]->plain) {
                for (const auto& t : {made->map, made->normalMap, made->roughnessMap}) t->wrapS = TextureWrapping::MirroredRepeat;
            }
            auto& m = *list[i]->material;
            m.map = made->map;
            m.normalMap = made->normalMap;
            m.roughnessMap = made->roughnessMap;
            m.metalnessMap = made->metalnessMap;
            m.roughness = m.metalness = 1.f;
        }
    }

    // The gravel of the shoulders, as paint() has it on the ground beside them.
    std::shared_ptr<MeshStandardMaterial> gravel;
    std::shared_ptr<Material> shoulder() {
        if (gravel) return gravel;
        constexpr int n = 256, period = 23;// about 0.35 m
        std::vector<unsigned char> px(n * n * 4, 255);
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                const float fx = static_cast<float>(x * period) / n, fy = static_cast<float>(y * period) / n;
                const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
                const auto h = [&](int i, int j) { return noise::hash2(i % period, j % period, 33u); };
                const float u = smooth(0.f, 1.f, fx - static_cast<float>(ix)), v = smooth(0.f, 1.f, fy - static_cast<float>(iy));
                const float fine = mix(mix(h(ix, iy), h(ix + 1, iy), u), mix(h(ix, iy + 1), h(ix + 1, iy + 1), u), v);
                for (int c = 0; c < 3; ++c) px[(y * n + x) * 4 + c] = noise::toByte(kGravel[c] * (0.86f + 0.28f * fine));
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, n, n);
        t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->anisotropy = 16;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        gravel = MeshStandardMaterial::create();
        gravel->map = t;
        gravel->roughness = 1.f;
        addGrain(*gravel, Grain::Stones);
        return gravel;
    }

    // White, with the wear of a few winters.
    static std::shared_ptr<Material> paint(float wear) {
        constexpr int n = 256;
        std::vector<unsigned char> px(n * n * 4, 255);
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                const float u = static_cast<float>(x) / n, v = static_cast<float>(y) / n;
                float chips = 0, amp = 0.55f;
                for (int o = 0, period = 6; o < 4; ++o, period *= 3, amp *= 0.6f) {
                    // wraps round, so the texture repeats without a seam
                    const float fx = u * static_cast<float>(period), fy = v * static_cast<float>(period);
                    const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
                    const auto h = [&](int i, int j) { return noise::hash2(i % period, j % period, 91u + o); };
                    const float a = fx - static_cast<float>(ix), b = fy - static_cast<float>(iy);
                    const float sa = a * a * (3 - 2 * a), sb = b * b * (3 - 2 * b);
                    chips += amp * mix(mix(h(ix, iy), h(ix + 1, iy), sa), mix(h(ix, iy + 1), h(ix + 1, iy + 1), sa), sb);
                }
                const float gone = wear * math::smoothstep(0.80f, 0.95f, chips);
                const float grain = 0.03f * noise::hash2(x, y, 17u);
                const std::array<float, 3> white = {mix(0.86f, 0.70f, wear), mix(0.86f, 0.69f, wear), mix(0.84f, 0.66f, wear)};
                for (int c = 0; c < 3; ++c) px[(y * n + x) * 4 + c] = noise::toByte(mix(white[c] - grain, 0.38f, gone));
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, n, n);
        t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->anisotropy = 16;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        auto m = MeshStandardMaterial::create();
        m->map = t;
        m->roughness = 0.6f;
        return m;
    }

    // ── heights ─────────────────────────────────────────────────────────────

    // The road's surface near one of its stations, and which way it faces.
    [[nodiscard]] float height(int r, float s, float x, float z) const {
        const Road& road = land.roads[r];
        const int n = static_cast<int>(road.stations.size());
        const int i = std::clamp(static_cast<int>(std::lround(road.wrap(s) / road.step)), 0, n - 1);
        Foot f = footNear(road, i, x, z);
        // Past its end it goes on as it was.
        if (f.past > 0.f) f.s = f.s <= 0.f ? -f.past : road.length + f.past;
        return land.surface(r, f, x, z);
    }

    [[nodiscard]] Vector3 facing(int r, float s, float x, float z) const {
        constexpr float e = 0.35f;
        Vector3 n(height(r, s, x - e, z) - height(r, s, x + e, z), 2.f * e, height(r, s, x, z - e) - height(r, s, x, z + e));
        n.normalize();
        return n;
    }

    // The gravel's outermost vertices lie on the ground, a hair under it, and are lit as it is.
    [[nodiscard]] float onGround(float x, float z) const { return land.drawnAt(x, z) - 0.015f; }
    [[nodiscard]] Vector3 groundFacing(float x, float z) const {
        constexpr float e = 0.6f;
        Vector3 n(land.heightAt(x - e, z) - land.heightAt(x + e, z), 2.f * e, land.heightAt(x, z - e) - land.heightAt(x, z + e));
        n.normalize();
        return n;
    }

    // ── a road's own ribbon ─────────────────────────────────────────────────

    static float strip(const Road& road) { return std::min(kEdgeStrip, 0.4f * road.half()); }
    static float middle(const Road& road) { return std::min(0.15f, 0.16f * road.half()); }

    static std::array<float, kColumns> columns(const Road& road) {
        const float h = road.half(), e = h - strip(road), c = middle(road);
        const float s = h + road.options.shoulder, k = s + kSkirt;
        return {-k, -s, -h, -e, -0.5f * h, -c, c, 0.5f * h, e, h, s, k};
    }

    // Down over the shoulder.
    static float fall(float beyond, float shoulder) { return kShoulderFall * std::clamp(beyond, 0.f, shoulder); }

    [[nodiscard]] static float lineEnd(const Mouth& m) {// from the other road's edge to the end of the centre line
        return m.kind == Junction::GiveWay ? 1.4f : m.kind == Junction::Stop ? 1.25f : 0.6f;
    }

    // What a road's junctions with later roads, its crossings and its bends change along it.
    [[nodiscard]] std::vector<Span> spansOf(const Road& road) const {
        std::vector<Span> out;
        const auto warn = [&](float a, float b) {
            // in step with the lines, so that the pattern changes between two dashes
            out.push_back({12.f * std::floor(a / 12.f), 12.f * std::ceil(b / 12.f), kWarn});
        };
        for (const auto& o : road.openings) {
            const unsigned int side = o.side > 0 ? 2 : 1;
            unsigned int what = side * kNoShoulder;
            if (o.lined) {
                what |= side * kNoEdge;
            } else if (o.paved && (o.kind != Junction::Driveway || !road.hasEdges())) {
                what |= side * kHideEdge;
            }
            if (o.kind == Junction::Equal) what |= kHideCentre;
            out.push_back({o.s0, o.s1, what});
            if (o.kind != Junction::Driveway) warn(o.s0 - kWarnBefore, o.s1 + kWarnBefore);
        }
        for (const float s : road.crossings) {
            out.push_back({s - 1.9f, s + 1.9f, kHideCentre | 3 * kHideEdge});
            warn(s - kWarnBefore, s + kWarnBefore);
        }
        for (const auto& m : road.mouths) {
            if (m.kind == Junction::Driveway) continue;
            m.out > 0 ? warn(m.s, m.s + kWarnBefore) : warn(m.s - kWarnBefore, m.s);
        }
        const int n = static_cast<int>(road.stations.size());
        for (int i = 0; i < n; ++i) {
            int j = i;
            while (j < n && std::abs(road.stations[j].curvature) > 1.f / kSharpBend) ++j;
            if (j > i) warn(static_cast<float>(i) * road.step - 20.f, static_cast<float>(j) * road.step + 20.f);
            i = j;
        }
        return out;
    }

    [[nodiscard]] static unsigned int whatAt(const Road& road, const std::vector<Span>& spans, float s) {
        unsigned int what = 0;
        for (const auto& p : spans) {
            for (const float turn : {0.f, -1.f, 1.f, -2.f}) {
                if (turn != 0.f && !road.closed) break;
                const float at = s + turn * road.length;
                if (at > p.a && at < p.b) what |= p.what;
            }
        }
        return what;
    }

    [[nodiscard]] static std::vector<Arm> armsOf(const Road& road) {
        std::vector<const Mouth*> order;
        for (const auto& m : road.mouths) order.push_back(&m);
        std::sort(order.begin(), order.end(), [](const Mouth* a, const Mouth* b) { return a->s < b->s; });
        std::vector<Arm> arms;
        if (order.empty()) {
            Arm arm;
            arm.b = road.length;
            arm.ring = road.closed;
            arms.push_back(arm);
            return arms;
        }
        const auto add = [&](const Mouth* start, const Mouth* end) {
            Arm arm;
            arm.start = start;
            arm.end = end;
            arm.a = start ? start->s : 0.f;
            arm.b = end ? end->s : road.length;
            if (arm.b < arm.a) arm.b += road.length;
            arms.push_back(arm);
        };
        const Mouth* from = nullptr;
        bool open = !road.closed && order.front()->out < 0;
        for (const Mouth* m : order) {
            if (m->out > 0) {
                from = m;
                open = true;
            } else if (open) {
                add(from, m);
                open = false;
            }
        }
        if (open && !road.closed) add(from, nullptr);
        if (open && road.closed) {
            for (const Mouth* m : order) {
                if (m->out < 0) {
                    add(from, m);
                    break;
                }
            }
        }
        return arms;
    }

    // The rows of an arm's end at a junction, from its last straight row (exclusive) to the other road's edge.
    // `reach` receives the station of that last straight row.
    std::vector<Row> slantedRows(const Road& road, const Arm& arm, const Mouth& m, float& reach) const {
        const Road& other = land.roads[m.onto];
        const auto col = columns(road);
        const auto out = static_cast<float>(m.out);
        const float brink = other.half() - (m.lined ? strip(other) : 0.f);// where the other road's surface ends

        std::array<float, kColumns> end{}, edge{};
        const float inner = road.half() - strip(road);
        for (int c = 0; c < kColumns; ++c) {
            const bool turns = m.lined && m.corner[col[c] < 0.f ? 0 : 1].found;
            const float most = turns ? inner : road.half();
            end[c] = land.reachEdge(road, m, std::clamp(col[c], -most, most), brink - 0.05f);
            edge[c] = land.reachEdge(road, m, std::clamp(col[c], -most, most), brink);
        }
        // A closed road's arm counts on past the end of its first round.
        const float turn = road.closed && std::abs(end[5] - (m.out > 0 ? arm.a : arm.b)) > 0.5f * road.length ? road.length : 0.f;
        for (auto& e : end) e += turn;
        for (auto& e : edge) e += turn;

        float last = end[0];
        for (const float e : end) last = m.out > 0 ? std::max(last, e) : std::min(last, e);
        last += out * 1.6f;
        const float half = 0.5f * (arm.a + arm.b);
        reach = m.out > 0 ? std::min(last, std::max(half, end[5] + 0.3f)) : std::max(last, std::min(half, end[5] - 0.3f));

        // Evenly, and exactly where a line ends or a corner begins.
        std::vector<float> at;
        const auto exact = [&](float s, float columnEnd) {
            const float t = (s - reach) / (columnEnd - reach);
            if (t > 0.01f && t < 0.99f) at.push_back(t);
        };
        exact(land.reachEdge(road, m, 0.f, other.half() + lineEnd(m)) + turn, 0.5f * (end[5] + end[6]));
        for (const int k : {0, 1}) exact(m.corner[k].s0 + turn, end[k == 0 ? 2 : 9]);
        const std::size_t fixed = at.size();
        const int steps = std::max(2, static_cast<int>(std::ceil(std::abs(end[5] - reach))));
        for (int i = 1; i <= steps; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(steps);
            bool taken = false;
            for (std::size_t k = 0; k < fixed; ++k) taken |= std::abs(at[k] - t) < 0.25f / static_cast<float>(steps) && i < steps;
            if (!taken) at.push_back(t);
        }
        std::sort(at.begin(), at.end());

        std::vector<Row> rows;
        for (const float t : at) {
            Row row;
            for (int c = 0; c < kColumns; ++c) row.s[c] = mix(reach, end[c], t);
            rows.push_back(row);
        }
        rows.back().drop = kUnder;

        // One more right at the other's edge: the two are level there, however differently they slope.
        float first = 1.f;
        for (int c = 0; c < kColumns; ++c) first = std::min(first, (edge[c] - reach) / (end[c] - reach));
        const Row under = rows.back();
        rows.pop_back();
        while (!rows.empty() && at[rows.size() - 1] > first - 0.02f) rows.pop_back();
        Row level;
        level.s = edge;
        level.drop = kLevel;
        rows.push_back(level);
        rows.push_back(under);
        return rows;
    }

    void layRows(int r, Arm& arm, const std::vector<Span>& roadSpans) const {
        const Road& road = land.roads[r];

        const auto spansAt = [&](const Mouth& m, float end) {// on this arm's own side of the junction
            const Road& other = land.roads[m.onto];
            const float turn = std::round((end - m.s) / road.length) * (road.closed ? road.length : 0.f);
            const auto span = [&](float s, unsigned int what) {
                const float in = end - static_cast<float>(m.out) * 1000.f;
                arm.spans.push_back({std::min(s + turn, in), std::max(s + turn, in), what});
            };
            span(land.reachEdge(road, m, 0.f, other.half() + lineEnd(m)), kHideCentre);
            if (m.kind == Junction::Equal) {
                span(m.out > 0 ? std::max(m.corner[0].s0, m.corner[1].s0) : std::min(m.corner[0].s0, m.corner[1].s0), kHideCentre);
            }
            for (const int k : {0, 1}) {
                const unsigned int side = k + 1;
                const Corner& c = m.corner[k];
                span(c.s0, side * kNoShoulder | (m.lined && c.found ? side * kNoEdge : road.options.gravel ? 0u : side * kHideEdge));
            }
        };
        if (arm.start) spansAt(*arm.start, arm.a);
        if (arm.end) spansAt(*arm.end, arm.b);

        float from = arm.a, to = arm.b;
        std::vector<Row> first, last;
        if (arm.start) {
            first = slantedRows(road, arm, *arm.start, from);
            std::reverse(first.begin(), first.end());
        }
        if (arm.end) last = slantedRows(road, arm, *arm.end, to);

        std::vector<float> at{from, to};
        const auto exact = [&](float s) {
            if (s > from + 0.01f && s < to - 0.01f) at.push_back(s);
        };
        for (float s = kTile; s < to; s += kTile) exact(s);
        for (const std::vector<Span>* spans : {&roadSpans, static_cast<const std::vector<Span>*>(&arm.spans)}) {
            for (const auto& p : *spans) {
                for (const float turn : {-1.f, 0.f, 1.f, 2.f}) {
                    if (turn != 0.f && !road.closed) continue;
                    exact(p.a + turn * road.length);
                    exact(p.b + turn * road.length);
                }
            }
        }
        std::sort(at.begin(), at.end());
        at.erase(std::unique(at.begin(), at.end(), [](float a, float b) { return b - a < 0.01f; }), at.end());

        const auto straight = [&](float s) {
            Row row;
            row.s.fill(s);
            return row;
        };
        auto& rows = arm.rows;
        if (!arm.ring && !arm.start && road.joined[0] < 0) {
            rows.push_back(straight(from - road.options.shoulder - kSkirt));
            rows.back().ends = true;
        }
        rows.insert(rows.end(), first.begin(), first.end());
        for (std::size_t i = 0; i + 1 < at.size(); ++i) {
            const int steps = std::max(1, static_cast<int>(std::lround(at[i + 1] - at[i])));
            for (int k = 0; k < steps; ++k) {
                rows.push_back(straight(mix(at[i], at[i + 1], static_cast<float>(k) / static_cast<float>(steps))));
            }
        }
        rows.push_back(straight(at.back()));
        rows.insert(rows.end(), last.begin(), last.end());
        if (!arm.ring && !arm.end && road.joined[1] < 0) {
            rows.push_back(straight(to + road.options.shoulder + kSkirt));
            rows.back().ends = true;
        }

        const auto col = columns(road);
        arm.points.resize(rows.size());
        arm.normals.resize(rows.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(rows.size()), [&](int i) {
            for (int c = 0; c < kColumns; ++c) {
                const float s = rows[i].s[c], l = col[c], edge = std::clamp(l, -road.half(), road.half());
                const Frame f = road.frame(s);
                const float ex = f.x - f.tz * edge, ez = f.z + f.tx * edge;
                const float x = f.x - f.tz * l, z = f.z + f.tx * l;
                const bool foot = c <= 1 || c >= kColumns - 2;
                arm.normals[i][c] = foot || rows[i].ends ? groundFacing(x, z) : facing(r, s, ex, ez);
                arm.points[i][c].set(x, c == 0 || c == kColumns - 1 || rows[i].ends ? onGround(x, z) : height(r, s, ex, ez) - fall(std::abs(l) - road.half(), road.options.shoulder) - rows[i].drop, z);
            }
        });
    }

    void ribbon(int r, const Arm& arm, const std::vector<Span>& roadSpans, Group& to) {
        const Road& road = land.roads[r];
        const auto col = columns(road);
        const float width = road.options.width, edge = road.half() - strip(road), mid = middle(road);

        Surface piece, sides;
        int tile = 0;
        bool warning = false;
        std::array<int, kColumns - 1> before{}, state{};
        const auto flush = [&] {
            if (!piece.index.empty()) {
                to.add(piece.mesh(surfaceOf(road, warning, ((tile % 2) + 2) % 2), "road surface"));
            }
            if (!sides.index.empty()) to.add(sides.mesh(shoulder(), "road shoulder"));
            piece = sides = {};
            before.fill(-1);
        };
        before.fill(-1);

        for (std::size_t i = 0; i + 1 < arm.rows.size(); ++i) {
            const Row &p = arm.rows[i], &q = arm.rows[i + 1];
            const float here = 0.25f * (p.s[5] + p.s[6] + q.s[5] + q.s[6]);
            const int t = static_cast<int>(std::floor(here / kTile));
            const bool warn = road.hasCentre() && whatAt(road, roadSpans, here) & kWarn;
            if (i == 0 || t != tile || warn != warning) {
                flush();
                tile = t;
                warning = warn;
            }

            for (int k = 0; k < kColumns - 1; ++k) {
                if (col[k + 1] - col[k] < 1e-4f) continue;
                const float at = 0.25f * (p.s[k] + p.s[k + 1] + q.s[k] + q.s[k + 1]);
                const unsigned int what = whatAt(road, roadSpans, at) | whatAt(road, arm.spans, at);
                const unsigned int side = k < 5 ? 1 : 2;
                const bool beside = k <= 1 || k >= 9, outer = k == 2 || k == 8;
                if ((beside && what & side * kNoShoulder) || (outer && what & side * kNoEdge)) {
                    before[k] = -1;
                    continue;
                }
                const int hidden = (outer && what & side * kHideEdge) || (k == 5 && what & kHideCentre) ? 1 : 0;
                if (hidden != state[k]) before[k] = -1;
                state[k] = hidden;

                // A line is hidden by the asphalt next to it, mirrored.
                const auto across = [&](float l) {
                    if (hidden) l = k == 5 ? 2.f * mid - l : std::copysign(2.f * edge - std::abs(l), l);
                    const float u = 0.5f + l / width;
                    return tile % 2 == 0 ? u : 1.f - u;
                };
                const auto row = [&](std::size_t j) {
                    if (beside) {
                        const auto &p0 = arm.points[j][k], &p1 = arm.points[j][k + 1];
                        const auto a = sides.add(p0, arm.normals[j][k], p0.x / kGravelTile, p0.z / kGravelTile);
                        sides.add(p1, arm.normals[j][k + 1], p1.x / kGravelTile, p1.z / kGravelTile);
                        return static_cast<int>(a);
                    }
                    const auto a = piece.add(arm.points[j][k], arm.normals[j][k], across(col[k]), arm.rows[j].s[k] / kTile);
                    piece.add(arm.points[j][k + 1], arm.normals[j][k + 1], across(col[k + 1]), arm.rows[j].s[k + 1] / kTile);
                    return static_cast<int>(a);
                };
                const int a = before[k] >= 0 ? before[k] : row(i);
                const int b = row(i + 1);
                (beside ? sides : piece).quad(a, a + 1, b + 1, b);
                before[k] = b;
            }
        }
        flush();
    }

    // ── the corners of a junction ───────────────────────────────────────────

    void corner(int r, const Arm& arm, const Mouth& m, int k, Group& to) {
        const Corner& c = m.corner[k];
        if (!c.found) return;
        const Road& road = land.roads[r];
        const Road& other = land.roads[m.onto];
        const Road& lines = m.lined && other.hasEdges() ? other : road;// whose edge line it is that turns here

        // Its inner side runs along this road to the other's edge, then along that: `brink` on the edge, `inner` a
        // little way under the other road.
        std::vector<Vector3> inner, brink;
        std::vector<float> run{0.f};
        const auto add = [&](const Vector3& p, const Vector3& edge) {
            if (!inner.empty()) {
                const float d = std::hypot(p.x - inner.back().x, p.z - inner.back().z);
                if (d < 0.02f) return;
                run.push_back(run.back() + d);
            }
            inner.push_back(p);
            brink.push_back(edge);
        };
        const int column = m.lined ? (k == 0 ? 3 : 8) : (k == 0 ? 2 : 9);
        const float turn = road.closed ? std::round(((m.out > 0 ? arm.a : arm.b) - m.s) / road.length) * road.length : 0.f;
        const int n = static_cast<int>(arm.rows.size());
        for (int i = m.out > 0 ? n - 1 : 0; i >= 0 && i < n; i -= m.out) {
            const float s = arm.rows[i].s[column];
            if (static_cast<float>(m.out) * (s - c.s0 - turn) < 1e-3f && !arm.rows[i].ends) add(arm.points[i][column], arm.points[i][column]);
        }
        const float bend = run.back();
        const float q = other.half() - (m.lined ? strip(other) : 0.f);
        Foot corner;
        if (inner.empty() || !land.foot(m.onto, inner.back().x, inner.back().z, corner)) return;
        float s = corner.s;
        if (other.closed) s -= other.length * std::round((s - c.s1) / other.length);
        const int steps = std::max(2, static_cast<int>(std::ceil(std::abs(c.s1 - s))));
        for (int i = 1; i <= steps; ++i) {
            const float at = mix(s, c.s1, static_cast<float>(i) / static_cast<float>(steps));
            const Frame f = other.frame(at);
            const auto under = [&](float l, float drop) {
                const float x = f.x - f.tz * l, z = f.z + f.tx * l;
                return Vector3(x, height(m.onto, at, x, z) - drop, z);
            };
            add(under(static_cast<float>(m.side) * (q - 0.05f), kUnder), under(static_cast<float>(m.side) * q, kLevel));
        }
        const int count = static_cast<int>(inner.size());
        if (count < 3 || run.back() - bend < 0.05f || bend < 0.05f) return;

        const float band = m.lined ? kEdgeStrip : 0.f;
        const Frame origin = road.frame(c.s0);
        const auto onPlain = [&](float x, float z) {
            const float dx = x - origin.x, dz = z - origin.z;
            return std::pair{(dz * origin.tx - dx * origin.tz) / 8.f, (dx * origin.tx + dz * origin.tz) / kTile};
        };

        // The edge line's strip, and the shoulder out to the ground, bent round the corner.
        Surface asphalt, rim, side;
        constexpr int kAcross = 5;
        std::vector<unsigned int> beforeAsphalt;
        std::array<unsigned int, 2> beforeRim{};
        std::array<unsigned int, 3> beforeSide{};
        for (int i = 0; i < count; ++i) {
            const float g = run[i] <= bend ? 0.5f * run[i] / bend : 0.5f + 0.5f * (run[i] - bend) / (run.back() - bend);
            const float a = mix(c.a0, c.a1, g), ca = std::cos(a), sa = std::sin(a);
            const float near = mix(c.s0, m.s, std::min(2.f * g, 1.f));

            std::vector<unsigned int> now;
            const Vector3 rimEdge(c.x + (c.r + band) * ca, 0, c.z + (c.r + band) * sa);
            for (int j = -1; j <= kAcross; ++j) {
                const float t = static_cast<float>(j) / kAcross;
                Vector3 p = j < 0 ? inner[i] : brink[i];
                if (j > 0) {
                    p.set(mix(p.x, rimEdge.x, t), 0, mix(p.z, rimEdge.z, t));
                    p.y = height(r, near, p.x, p.z);
                }
                const auto [u, v] = onPlain(p.x, p.z);
                now.push_back(asphalt.add(p, facing(r, near, p.x, p.z), u, v));
            }
            if (i > 0) {
                for (int j = run[i] > bend ? 0 : 1; j <= kAcross; ++j) asphalt.quad(beforeAsphalt[j], beforeAsphalt[j + 1], now[j + 1], now[j]);
            }
            beforeAsphalt = now;

            const float wide = std::min(mix(road.options.shoulder, other.options.shoulder, g), std::max(c.r - kSkirt - 0.2f, 0.f));
            const Vector3 edge(c.x + c.r * ca, 0, c.z + c.r * sa);
            const float level = height(r, near, edge.x, edge.z);
            const float v = g * std::abs(c.a1 - c.a0) * c.r / kTile;
            std::array<unsigned int, 2> strip{};
            std::array<unsigned int, 3> foot{};
            if (band > 0.f) {
                strip[0] = rim.add({rimEdge.x, height(r, near, rimEdge.x, rimEdge.z), rimEdge.z}, facing(r, near, rimEdge.x, rimEdge.z),
                                   1.f - band / lines.options.width, v);
                strip[1] = rim.add({edge.x, level, edge.z}, facing(r, near, edge.x, edge.z), 1.f, v);
                if (i > 0) rim.quad(beforeRim[0], beforeRim[1], strip[1], strip[0]);
            }
            for (int j = 0; j < 3; ++j) {
                const float beyond = j == 0 ? 0.f : j == 1 ? wide : wide + kSkirt;
                const float x = c.x + (c.r - beyond) * ca, z = c.z + (c.r - beyond) * sa;
                foot[j] = side.add({x, j == 2 ? onGround(x, z) : level - fall(beyond, wide), z}, j == 0 ? facing(r, near, x, z) : groundFacing(x, z),
                                   x / kGravelTile, z / kGravelTile);
                if (i > 0 && j > 0) side.quad(beforeSide[j - 1], beforeSide[j], foot[j], foot[j - 1]);
            }
            beforeRim = strip;
            beforeSide = foot;
        }
        to.add(asphalt.mesh(plain(road.options.gravel && !m.lined), "road corner"));
        if (band > 0.f) to.add(rim.mesh(surfaceOf(lines, false, 0), "road corner edge"));
        to.add(side.mesh(shoulder(), "road shoulder"));
    }

    // ── what is painted across a road ───────────────────────────────────────

    void giveWay(int r, const Mouth& m, Surface& marks) const {
        if (m.kind != Junction::GiveWay && m.kind != Junction::Stop) return;
        const Road& road = land.roads[r];
        const Road& other = land.roads[m.onto];
        const auto out = static_cast<float>(m.out);
        if (road.options.oneWay && m.out > 0) return;// its traffic only leaves here

        const auto at = [&](float s, float l) {
            const Frame f = road.frame(s);
            const float x = f.x - f.tz * l, z = f.z + f.tx * l;
            return marks.add({x, height(r, s, x, z) + kPaint, z}, facing(r, s, x, z), l, s);
        };
        // From the centre line to the edge line, on the half that drives towards the other road: its right.
        const float towards = -out;
        const auto inside = [&](float s, float l) {
            const Frame f = road.frame(s);
            const Corner& c = m.corner[l < 0.f ? 0 : 1];
            if (!c.found) return std::abs(l) < road.half() - strip(road);
            return std::hypot(f.x - f.tz * l - c.x, f.z + f.tx * l - c.z) > c.r + kLineInset + kLineWidth + 0.15f;
        };
        const float from = road.options.oneWay ? -road.half() + strip(road) : 0.3f;

        if (m.kind == Junction::GiveWay) {
            for (float l = from + 0.25f; l < 3.f * road.half(); l += 1.f) {
                const float s = land.reachEdge(road, m, towards * l, other.half() + 0.5f);
                if (!inside(s, towards * (l + 0.25f))) break;
                const auto a = at(s, towards * (l - 0.25f)), b = at(s, towards * (l + 0.25f));
                marks.triangle(a, b, at(s + out * 0.6f, towards * l));
            }
            return;
        }
        int before = -1;
        for (float l = from - 0.15f; l < 3.f * road.half(); l += 0.25f) {
            const float near = land.reachEdge(road, m, towards * l, other.half() + 0.5f);
            const float far = land.reachEdge(road, m, towards * l, other.half() + 1.f);
            if (!inside(near, towards * l)) break;
            const auto a = static_cast<int>(at(near, towards * l));
            at(far, towards * l);
            if (before >= 0) marks.quad(before, before + 1, a + 1, a);
            before = a;
        }
    }

    void crossing(int r, float s, Surface& marks) const {
        const Road& road = land.roads[r];
        const int stripes = std::max(2, static_cast<int>((road.options.width + 0.3f) / 1.f));
        for (int i = 0; i < stripes; ++i) {
            const float l = static_cast<float>(i) - 0.5f * static_cast<float>(stripes - 1);
            int before = -1;
            for (int k = 0; k <= 3; ++k) {
                const float along = s - 1.5f + static_cast<float>(k);
                const Frame f = road.frame(along);
                int first = -1;
                for (const float side : {-0.25f, 0.25f}) {
                    const float x = f.x - f.tz * (l + side), z = f.z + f.tx * (l + side);
                    const auto v = marks.add({x, height(r, along, x, z) + kPaint, z}, facing(r, along, x, z), l + side, along);
                    if (first < 0) first = static_cast<int>(v);
                }
                if (before >= 0) marks.quad(before, before + 1, first + 1, first);
                before = first;
            }
        }
    }

    // ── all of it ───────────────────────────────────────────────────────────

    void roads() {
        for (int r = 0; r < static_cast<int>(land.roads.size()); ++r) {
            const Road& road = land.roads[r];
            auto here = Group::create();
            here->name = "road " + std::to_string(r);
            const auto spans = spansOf(road);
            Surface marks;
            for (auto& arm : armsOf(road)) {
                layRows(r, arm, spans);
                ribbon(r, arm, spans, *here);
                for (const Mouth* m : {arm.start, arm.end}) {
                    if (!m) continue;
                    for (const int k : {0, 1}) corner(r, arm, *m, k, *here);
                    if (!road.options.gravel) giveWay(r, *m, marks);
                }
            }
            if (!road.options.gravel) {
                for (const float s : road.crossings) crossing(r, s, marks);
            }
            if (!marks.index.empty()) here->add(marks.mesh(paint(road.options.wear), "road marks"));
            group->add(here);
        }
        bake();
    }

    // ── poles and wires ─────────────────────────────────────────────────────

    // A round bar from a to b.
    static void bar(Surface& to, const Vector3& a, const Vector3& b, float ra, float rb, int sides, float uScale = 1.f) {
        Vector3 way = b - a;
        const float length = way.length();
        if (length < 1e-4f) return;
        way.multiplyScalar(1.f / length);
        Vector3 p = std::abs(way.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(1, 0, 0);
        p.cross(way).normalize();
        Vector3 q = way;
        q.cross(p);
        const auto first = static_cast<unsigned int>(to.position.size() / 3);
        for (int i = 0; i <= sides; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(sides), g = 2 * math::PI * t;
            const Vector3 n = p * std::cos(g) + q * std::sin(g);
            to.add(a + n * ra, n, t * uScale, 0.f);
            to.add(b + n * rb, n, t * uScale, length);
        }
        for (unsigned int i = 0; i < static_cast<unsigned int>(sides); ++i) {
            const unsigned int k = first + 2 * i;
            to.index.insert(to.index.end(), {k, k + 2, k + 1, k + 1, k + 2, k + 3});
        }
        for (const bool end : {false, true}) {// the two ends
            const auto centre = to.add(end ? b : a, end ? way : way * -1.f, 0.5f, end ? length : 0.f);
            for (int i = 0; i < sides; ++i) {
                const float g = 2 * math::PI * static_cast<float>(i) / static_cast<float>(sides);
                to.add((end ? b : a) + (p * std::cos(g) + q * std::sin(g)) * (end ? rb : ra), end ? way : way * -1.f, 0.5f, end ? length : 0.f);
            }
            for (int i = 0; i < sides; ++i) {
                const unsigned int u = centre + 1 + i, v = centre + 1 + (i + 1) % sides;
                if (end) to.index.insert(to.index.end(), {centre, u, v});
                else to.index.insert(to.index.end(), {centre, v, u});
            }
        }
    }

    // Grey weathered wood, its grain along v.
    static std::shared_ptr<Material> wood() {
        constexpr int w = 64, h = 256;
        std::vector<unsigned char> px(w * h * 4, 255);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const auto streak = [&](int across, int along, unsigned int seed) {
                    const float fy = static_cast<float>(y) * static_cast<float>(along) / h;
                    const int iy = static_cast<int>(fy), ix = x * across / w;
                    return mix(noise::hash2(ix, iy, seed), noise::hash2(ix, (iy + 1) % along, seed), fy - static_cast<float>(iy));
                };
                const float g = 0.5f * streak(64, 8, 3u) + 0.3f * streak(21, 4, 5u) + 0.2f * streak(64, 64, 7u);
                const std::array<float, 3> c = {0.33f + 0.20f * g, 0.29f + 0.19f * g, 0.24f + 0.18f * g};
                for (int k = 0; k < 3; ++k) px[(y * w + x) * 4 + k] = noise::toByte(c[k]);
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, w, h);
        t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->anisotropy = 8;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        auto m = MeshStandardMaterial::create();
        m->map = t;
        m->roughness = 0.95f;
        return m;
    }

    void poleLines() {
        std::shared_ptr<Material> timber, glass, metal;
        for (std::size_t number = 0; number < land.lines.size(); ++number) {
            const PoleLine& line = land.lines[number];
            const auto& o = line.options;
            const auto feet = land.poles(line);
            const int n = static_cast<int>(feet.size());
            if (n < 2) continue;
            if (!timber) {
                timber = wood();
                auto g = MeshStandardMaterial::create();
                g->color = Color(0.10f, 0.13f, 0.12f);
                g->roughness = 0.25f;
                glass = g;
                auto m = MeshStandardMaterial::create();
                m->color = Color(0.09f, 0.09f, 0.09f);
                m->roughness = 0.6f;
                m->metalness = 0.6f;
                metal = m;
            }

            Surface poles, cups, wires;
            const int count = std::max(o.wires, 0);
            const float gap = count > 1 ? 0.6f : 0.f, arm = 0.5f * gap * static_cast<float>(count - 1) + 0.15f;
            std::vector<std::vector<Vector3>> holds(n);// where each pole holds each wire

            for (int i = 0; i < n; ++i) {
                const Vector3& foot = feet[i];
                const auto towards = [&](int from, int to) {
                    Vector3 v = feet[to] - feet[from];
                    v.y = 0;
                    return v.normalize();
                };
                const Vector3 in = i > 0 ? towards(i - 1, i) : towards(i, i + 1);
                const Vector3 out = i < n - 1 ? towards(i, i + 1) : in;
                Vector3 way = in + out;
                if (way.lengthSq() < 1e-4f) way = in;
                way.normalize();
                const Vector3 side(-way.z, 0, way.x);

                // No two stand quite alike, and none quite upright.
                const auto roll = [&](unsigned int k) { return noise::hash2(static_cast<int>(foot.x * 8.f), static_cast<int>(foot.z * 8.f), k) - 0.5f; };
                const Vector3 top(foot.x + 0.016f * o.height * roll(1), foot.y + o.height, foot.z + 0.016f * o.height * roll(2));
                const float thick = 0.085f + 0.006f * o.height;
                bar(poles, foot - Vector3(0, 1.2f, 0), top, thick, 0.62f * thick, 12, 1.f);

                if (count > 1) {
                    const Vector3 middle(top.x, top.y - 0.35f, top.z);
                    const Vector3 ahead = way * (0.62f * thick + 0.05f);
                    // a squared beam, bolted to the face of the pole
                    bar(poles, middle + ahead - side * arm, middle + ahead + side * arm, 0.075f, 0.075f, 4, 0.5f);
                    for (const float s : {-1.f, 1.f}) {
                        bar(poles, middle + ahead + side * (s * 0.55f * arm), middle + ahead - Vector3(0, 0.55f, 0), 0.02f, 0.02f, 5, 0.2f);
                    }
                    for (int k = 0; k < count; ++k) {
                        const Vector3 at = middle + ahead + side * (gap * (static_cast<float>(k) - 0.5f * static_cast<float>(count - 1)));
                        bar(cups, at + Vector3(0, 0.05f, 0), at + Vector3(0, 0.14f, 0), 0.022f, 0.045f, 8);
                        bar(cups, at + Vector3(0, 0.14f, 0), at + Vector3(0, 0.22f, 0), 0.05f, 0.03f, 8);
                        holds[i].push_back(at + Vector3(0, 0.2f, 0));
                    }
                } else if (count == 1) {
                    const Vector3 at = Vector3(top.x, top.y - 0.4f, top.z) + side * (0.62f * thick + 0.05f);
                    bar(cups, at - side * 0.1f, at + side * 0.03f, 0.03f, 0.03f, 6);
                    holds[i].push_back(at);
                }

                // Stayed against the pull of the wires, where they end or turn.
                const float bend = std::acos(std::clamp(in.dot(out), -1.f, 1.f));
                if (count > 0 && (i == 0 || i == n - 1 || bend > 0.3f)) {
                    Vector3 pull = i == 0 ? out : i == n - 1 ? in * -1.f : out - in;
                    if (pull.lengthSq() > 1e-4f) {
                        pull.normalize();
                        // To solid ground: not into a road.
                        for (const float reach : {0.5f, 0.35f, 0.25f, 0.15f}) {
                            Vector3 down = foot - pull * (reach * o.height);
                            if (land.roadDistance(down.x, down.z) < 0.5f) continue;
                            down.y = land.heightAt(down.x, down.z) - 0.1f;
                            bar(wires, Vector3(top.x, top.y - 0.9f, top.z), down, 0.012f, 0.012f, 4);
                            break;
                        }
                    }
                }
            }

            // Each hangs in a parabola: at these spans nobody tells it from a catenary.
            for (int i = 0; i + 1 < n; ++i) {
                for (std::size_t k = 0; k < holds[i].size(); ++k) {
                    Vector3 a = holds[i][k], b = holds[i + 1][k];
                    const float span = std::hypot(b.x - a.x, b.z - a.z);
                    const float sag = o.sag * span * (1.f + 0.12f * (noise::hash2(i, static_cast<int>(k), 23u) - 0.5f));
                    const int steps = std::clamp(static_cast<int>(span / 2.5f), 4, 48);
                    const Vector3 along((b.x - a.x) / span, 0, (b.z - a.z) / span);
                    const Vector3 side(-along.z, 0, along.x);
                    unsigned int before = 0;
                    for (int j = 0; j <= steps; ++j) {
                        const float t = static_cast<float>(j) / static_cast<float>(steps);
                        Vector3 p = a + (b - a) * t;
                        p.y -= 4.f * sag * t * (1.f - t);
                        const auto first = static_cast<unsigned int>(wires.position.size() / 3);
                        for (int c = 0; c < 4; ++c) {
                            const float g = 0.5f * math::PI * (static_cast<float>(c) + 0.5f);
                            const Vector3 m = side * std::cos(g) + Vector3(0, std::sin(g), 0);
                            wires.add(p + m * 0.013f, m, 0.f, 0.f);
                        }
                        if (j > 0) {
                            for (unsigned int c = 0; c < 4; ++c) {
                                const unsigned int d = (c + 1) % 4;
                                wires.index.insert(wires.index.end(), {before + c, before + d, first + c, first + c, before + d, first + d});
                            }
                        }
                        before = first;
                    }
                }
            }

            auto here = Group::create();
            here->name = "pole line " + std::to_string(number);
            const auto put = [&](const Surface& what, const std::shared_ptr<Material>& material, const char* name, bool shadow) {
                if (what.index.empty()) return;
                auto mesh = what.mesh(material, name);
                mesh->castShadow = shadow;
                here->add(mesh);
            };
            put(poles, timber, "poles", true);
            put(cups, glass, "insulators", true);
            put(wires, metal, "wires", false);// thinner than a texel of any shadow map
            group->add(here);
        }
    }
};

std::shared_ptr<Group> Corridors::Impl::build() const {

    Builder b(*this);
    b.group->name = "corridors";
    b.roads();
    b.poleLines();
    return b.group;
}
