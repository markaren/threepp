// Step 2 of TreeGenerator: the trunk, its foot and roots, and the branches.

#include "threepp/extras/vegetation/TreeGenerator.hpp"

#include "TreeInternal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;
using namespace threepp::vegetation::detail;

namespace {

    struct Ring {
        Vector3 position;
        float radius = 0.f;
    };

    // A point of a branch path at a height, for the trunk's root flare.
    // Below the first point the path goes straight down.
    Ring pathAt(const std::vector<Ring>& path, float y) {
        auto out = path.front();
        if (y <= out.position.y) {
            out.position.y = y;
            return out;
        }
        for (size_t i = 1; i < path.size(); ++i) {
            if (path[i].position.y < y) continue;
            const auto& a = path[i - 1];
            const float f = (y - a.position.y) / std::max(path[i].position.y - a.position.y, 1e-5f);
            out.position.copy(a.position).lerp(path[i].position, f);
            out.radius = a.radius + (path[i].radius - a.radius) * f;
            return out;
        }
        return path.back();
    }

    // How many sides the foot of a trunk of R sides has: a multiple of them.
    int footSides(int R, const TreeDetail& level) {
        return R * std::max(1, static_cast<int>(std::round((level.roundness < 0.5f ? 46.f : 110.f) * level.roundness / static_cast<float>(R))));
    }

    // ── The foot of the trunk ───────────────────────────────────────
    //
    // Below its flare a rooted trunk is one more surface, from the rim of the
    // trunk's lowest ring down into the ground, drawn out into a ridge over
    // every root. Each root then leaves the nose of its ridge as a strip of
    // its own, along the ridge's crest, so the two run on in one line. A root
    // has no underside: its flanks go down into the soil, deep enough that
    // it does not hang in the air on the low side of a slope.
    void appendFoot(TreeMesh& mesh, const TreeParams& tp, const TreeDetail& level, float bumpPhase,
                    const std::vector<Ring>& bole, float top, const std::vector<Vector3>& rim, unsigned int rimBase,
                    float tiles, const Vector3& bark) {
        constexpr float kTau = 6.28318530718f;
        const float R0 = tp.trunkRadius;
        const unsigned int seed = tp.seed ? tp.seed : 1u;
        auto h = [&](int a, int b) { return hashf(static_cast<int>(seed % 100003u) * 7 + a, b, 97); };
        auto wrap = [](float a) { return std::remainder(a, 6.28318530718f); };

        struct Ridge {
            float azimuth, strength, height, reach, girth;
        };
        std::vector<Ridge> ridges;
        const int count = std::max(2, tp.surfaceRoots + static_cast<int>(std::floor(3.f * h(0, 1))) - 1);
        for (int k = 0; k < count; ++k) {
            const float s = 0.62f + 0.63f * h(k, 2);
            ridges.push_back({(static_cast<float>(k) + 0.46f * (h(k, 3) - 0.5f)) / static_cast<float>(count) * kTau + bumpPhase,
                              s, R0 * tp.rootRise * (0.73f + 0.53f * h(k, 4)) * s, R0 * (0.75f + 0.85f * s) * (0.35f + tp.rootFlareAsym) * tp.rootGirth / 0.30f,
                              R0 * tp.rootGirth * s});
        }
        // How far a ridge's crest stands out from the trunk at a height.
        auto out = [&](const Ridge& r, float y) {
            const float end = std::exp(-top / r.height);
            return r.reach * std::max(0.f, std::exp(-std::max(y, 0.7f * r.girth) / r.height) - end) / (1.f - end);
        };
        const Vector3 rimMiddle = pathAt(bole, top).position;
        const float rimRadius = pathAt(bole, top).radius;

        // ── The trunk's own part ────────────────────────────────────
        const bool far = level.roundness < 0.5f;
        const int R = static_cast<int>(rim.size());
        const int K = footSides(R, level) / R;
        const int M = R * K;
        std::vector<float> heights;
        for (const float f : {1.f, 0.74f, 0.55f, 0.40f, 0.29f, 0.20f, 0.13f, 0.075f, 0.03f, 0.f}) {
            if (far && f != 1.f && f != 0.40f && f != 0.13f) continue;
            if (level.evenTo > 0.f && !heights.empty()) {
                const float from = heights.back(), side = kTau * R0 / static_cast<float>(M);
                const int parts = static_cast<int>(std::ceil((from - f * top) / std::max(side, 0.005f)));
                for (int k = 1; k < parts; ++k) heights.push_back(from + (f * top - from) * static_cast<float>(k) / static_cast<float>(parts));
            }
            heights.push_back(f * top);
        }
        heights.push_back(-0.9f * R0);
        const int rows = static_cast<int>(heights.size());
        auto surface = [&](float x, float y) {// x: the way round, in sides of the rim
            x = x - std::floor(x / static_cast<float>(R)) * static_cast<float>(R);
            const int j = std::min(static_cast<int>(x), R - 1);
            Vector3 o;
            o.copy(rim[static_cast<size_t>(j)]).lerp(rim[static_cast<size_t>((j + 1) % R)], x - static_cast<float>(j)).sub(rimMiddle);
            const auto ring = pathAt(bole, y);
            const float azimuth = std::atan2(o.z, o.x);
            const float slope = 1.2f * tp.rootRise * R0;
            const float swell = 0.23f * std::sqrt(tp.rootRise) * (std::exp(-std::max(y, 0.f) / slope) - std::exp(-top / slope));
            o.multiplyScalar(ring.radius / std::max(rimRadius, 1e-4f) * (1.f + swell));
            // The rim is square to the trunk, which may lean. The foot is level
            // before its roots begin, or their ridges end above or below them.
            const float tilt = std::clamp(2.f * y / top - 1.f, 0.f, 1.f);
            o.y *= tilt * tilt * (3.f - 2.f * tilt);
            const float r = std::max(std::hypot(o.x, o.z), 1e-4f);
            float sum = 0.f;
            for (const auto& ridge : ridges) {
                const float e = out(ridge, y);
                const float half = ridge.girth * (0.88f + 1.1f * std::clamp(y / (2.f * ridge.height), 0.f, 1.f));
                const float d = wrap(azimuth - ridge.azimuth) * (r + 0.55f * e) / half;
                const float g = e * std::exp(-0.75f * d * d);
                sum += g * g * g;
            }
            const float more = 1.f + std::cbrt(sum) / r;
            return Vector3{ring.position.x + o.x * more, ring.position.y + o.y, ring.position.z + o.z * more};
        };
        auto soiled = [&](Vector3 c, const Vector3& p) {
            // Damp and earth at the ground, with a ragged edge.
            const float n = noise3(p.x * 5.f, p.y * 5.f + 7.f, p.z * 5.f);
            const float s = std::clamp(1.f - (p.y / (0.45f * R0) + 0.5f * n), 0.f, 1.f);
            return Vector3{c.x * (1.f - 0.30f * s), c.y * (1.f - 0.34f * s), c.z * (1.f - 0.42f * s)};
        };
        auto barkAt = [&](const Vector3& p) {
            float foot = 0.f;
            if (tp.footHeight > 0.f) {
                const float f = 5.f / std::sqrt(std::max(tp.footHeight, 0.2f));
                const float patch = 0.7f * noise3(p.x * 1.2f * f, p.y * 0.8f * f, p.z * 1.2f * f) +
                                    0.3f * noise3(p.x * 2.8f * f, p.y * 2.f * f, p.z * 2.8f * f);
                foot = std::clamp((patch + 0.42f - 0.80f * p.y / tp.footHeight) / 0.07f, 0.f, 1.f);
            }
            Vector3 c{bark.x * (1.f + (tp.footBark[0] - 1.f) * foot), bark.y * (1.f + (tp.footBark[1] - 1.f) * foot),
                      bark.z * (1.f + (tp.footBark[2] - 1.f) * foot)};
            if (tp.barkStyle == BarkStyle::Papery) {
                // Only the stem is white: a birch's roots are brown, and its ridges go
                // brown toward them.
                const auto ring = pathAt(bole, p.y);
                const float away = std::hypot(p.x - ring.position.x, p.z - ring.position.z) / R0;
                const float brown = std::clamp((away - 1.2f - 1.3f * std::max(p.y, 0.f) / R0 + 0.6f * noise3(p.x * 30.f, p.y * 12.f, p.z * 30.f + 5.f)) / 1.1f, 0.f, 1.f);
                c.x *= 1.f - 0.45f * brown;
                c.y *= 1.f - 0.58f * brown;
                c.z *= 1.f - 0.68f * brown;
            }
            return soiled(c, p);
        };
        auto put = [&](const Vector3& p, const Vector3& n, float u, float v, const Vector3& c) {
            mesh.positions.insert(mesh.positions.end(), {p.x, p.y, p.z});
            mesh.normals.insert(mesh.normals.end(), {n.x, n.y, n.z});
            mesh.uvs.insert(mesh.uvs.end(), {u, v});
            mesh.colors.insert(mesh.colors.end(), {c.x, c.y, c.z});
        };
        const auto foot = static_cast<unsigned int>(mesh.positions.size() / 3);
        std::vector<float> down(static_cast<size_t>(M) + 1, 0.f);
        float rimRound = 1.f;
        for (int i = 0; i < rows; ++i) {
            const float y = heights[static_cast<size_t>(i)];
            float round = 0.f, mean = 0.f;
            for (int c = 0; c < M; ++c) {
                const float x = static_cast<float>(c) / static_cast<float>(K);
                round += surface(x, y).distanceTo(surface(x + 1.f / static_cast<float>(K), y));
            }
            if (i == 0) rimRound = round;
            // The same tiles go round a longer way down here, so the bark
            // grows coarser along the ridges as it does across them.
            const float coarser = std::pow(rimRound / round, 0.6f);
            for (int c = 0; c <= M && i > 0; ++c) {
                const float x = static_cast<float>(c) / static_cast<float>(K);
                down[static_cast<size_t>(c)] += coarser * surface(x, y).distanceTo(surface(x, heights[static_cast<size_t>(i - 1)]));
                mean += down[static_cast<size_t>(c)] / static_cast<float>(M + 1);
            }
            // Round the trunk by angle at the rim, by length further down: the
            // flanks of a ridge are long and would smear it.
            float gone = 0.f;
            const float even = std::clamp(1.3f * (1.f - y / top), 0.f, 1.f);
            for (int c = 0; c <= M; ++c) {
                const float x = static_cast<float>(c) / static_cast<float>(K);
                const Vector3 p = surface(x, y);
                if (c) gone += p.distanceTo(surface(x - 1.f / static_cast<float>(K), y));
                const float share = x / static_cast<float>(R) * (1.f - even) + gone / round * even;
                Vector3 n;
                if (i == 0) {
                    // The rim is the trunk's: its own normals, so no line shows.
                    const int j = static_cast<int>(x) % R;
                    const float f = x - std::floor(x);
                    for (int q = 0; q < 3; ++q) {
                        const size_t a = (rimBase + static_cast<unsigned int>(j)) * 3u + static_cast<unsigned int>(q);
                        n[q] = mesh.normals[a] * (1.f - f) + mesh.normals[a + 3] * f;
                    }
                } else {
                    Vector3 around, along;
                    around.subVectors(surface(x + 0.12f, y), surface(x - 0.12f, y));
                    along.subVectors(surface(x, y + 0.02f * R0), surface(x, y - 0.02f * R0));
                    n.crossVectors(along, around);
                    const Vector3 outward{p.x - rimMiddle.x, 0.f, p.z - rimMiddle.z};
                    if (n.dot(outward) < 0.f) n.multiplyScalar(-1.f);
                }
                n.normalize();
                put(p, n, share * tiles / kBarkRepeatU, -(mean + 0.55f * (down[static_cast<size_t>(c)] - mean)) / (kBarkTileHeight * kBarkRepeatV), barkAt(p));
            }
        }
        for (int i = 0; i + 1 < rows; ++i) {
            for (int c = 0; c < M; ++c) {
                const unsigned int a = foot + static_cast<unsigned int>(i * (M + 1) + c), b = a + 1;
                const unsigned int d = a + static_cast<unsigned int>(M) + 1, e = d + 1;
                mesh.indices.insert(mesh.indices.end(), {a, d, b, b, d, e});
            }
        }
        if (level.roundness < 0.3f) return;// from here the ridges are the roots

        // ── The roots ───────────────────────────────────────────────
        struct Station {
            Vector3 position;// the middle of the root
            float radius;
        };
        // The roots of a thin trunk are thin too, and are drawn in longer steps.
        const float coarse = std::clamp(0.25f / R0, 1.f, 1.8f);
        const int sides = level.roundness > 0.8f ? (coarse > 1.4f ? 9 : 11) : far ? 3 : 7;
        const float stride = R0 * (far ? 1.1f : 0.16f * coarse / level.roundness);
        struct Run {
            std::vector<Station> stations;
            Vector3 from;
            float heading, veer, radius, length, lift;// veer: how far it turns from its first heading
            int id, depth;
        };
        std::vector<Run> runs;
        for (int k = 0; k < count; ++k) {
            const Ridge& r = ridges[static_cast<size_t>(k)];
            Run run;
            run.id = k;
            run.depth = 0;
            run.radius = r.girth;
            run.veer = 0.f;
            run.heading = r.azimuth;
            const Vector3 dir{std::cos(r.azimuth), 0.f, std::sin(r.azimuth)};
            // Down the crest: under it at first, then out of it as a narrow
            // spine that widens, so no edge runs across the ridge.
            for (const float f : {1.f, 0.7f, 0.45f, 0.2f, 0.f}) {
                if (far && f != 0.2f) continue;
                const float y = 0.7f * r.girth + f * 1.5f * r.height;
                const auto ring = pathAt(bole, y);
                const float slope = r.reach / r.height * std::exp(-y / r.height);// outward for each metre down
                float crest = 0.f, off = 10.f;// how far out the ridge's surface is here
                for (int c = 0; c < M; ++c) {
                    const Vector3 s = surface(static_cast<float>(c) / static_cast<float>(K), y);
                    const float d = std::abs(wrap(std::atan2(s.z - ring.position.z, s.x - ring.position.x) - r.azimuth));
                    if (d < off) {
                        off = d;
                        crest = std::hypot(s.x - ring.position.x, s.z - ring.position.z);
                    }
                }
                const float l = std::sqrt(1.f + slope * slope);
                const float radius = r.girth * (1.f - 0.45f * f);
                const float under = radius - r.girth * (0.07f - 0.14f * f);
                Vector3 p = ring.position;
                p.addScaledVector(dir, crest - under / l);
                p.y -= under * slope / l;
                run.stations.push_back({p, radius});
            }
            run.from = run.stations.back().position;
            run.length = std::max(R0 * (tp.rootReach * (0.65f + 0.55f * r.strength) * (0.85f + 0.3f * h(k, 5))) - std::hypot(run.from.x, run.from.z), R0);
            run.lift = run.from.y;
            runs.push_back(run);
        }
        for (size_t q = 0; q < runs.size(); ++q) {
            Run run = runs[q];
            const int id = run.id;
            Vector3 p = run.from;
            float heading = run.heading;
            const int steps = std::max(far ? 2 : 5, static_cast<int>(std::ceil(run.length / (run.depth ? 0.75f * stride : stride))));
            const float ds = run.length / static_cast<float>(steps);
            const int forkAt = !far && run.depth < (level.roundness > 0.8f ? 2 : 1) && h(id, 11) < (run.depth == 0 ? 0.9f : 0.45f)
                                       ? static_cast<int>(static_cast<float>(steps) * (0.18f + 0.35f * h(id, 12))) + 1 : -1;
            const float turn = h(id, 13) < 0.5f ? -1.f : 1.f;
            for (int i = 1; i <= steps; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(steps), s = t * run.length / R0;
                // Straight on from where it leaves, then winding.
                const float free = 1.f - std::exp(-0.5f * s);
                const float bend = 1.0f * noise3(static_cast<float>(id) * 13.7f + 0.7f * s, h(id, 14) * 50.f, 3.f) +
                                   0.55f * noise3(static_cast<float>(id) * 7.9f + 2.1f * s, h(id, 14) * 50.f, 8.f);
                const float way = heading + free * (bend + run.veer);
                p.addScaledVector({std::cos(way), 0.f, std::sin(way)}, ds);
                const float radius = run.radius * (0.12f + 0.88f * std::pow(1.f - t, 0.75f));
                // Settles from the crest onto the ground, runs half sunk, dives
                // and comes up again, and is under by its end.
                const float settle = std::exp(-2.6f * s);
                const float wave = noise3(static_cast<float>(id) * 5.3f + 1.5f * s, 9.f, h(id, 15) * 50.f);
                const float ground = radius * (-0.20f - 1.1f * t * t * t * t) + (run.depth ? 0.12f : 0.42f) * run.radius * wave * std::min(1.f, 1.5f * t) * (1.f - t * t);
                p.y = run.lift * settle + ground * (1.f - settle);
                run.stations.push_back({p, radius * (1.f + 0.16f * noise3(s * 2.6f, static_cast<float>(id) * 3.1f, 21.f))});
                if (i == forkAt) {
                    Run fork;
                    fork.id = 40 + static_cast<int>(runs.size());
                    fork.depth = run.depth + 1;
                    fork.radius = radius * (0.60f + 0.2f * h(id, 16));
                    fork.from = p;
                    fork.from.y = p.y - 0.15f * radius;
                    fork.lift = fork.from.y;
                    fork.heading = way + turn * 0.30f;
                    fork.veer = turn * (0.35f + 0.5f * h(id, 17));
                    fork.length = (run.length * (1.f - t)) * (0.75f + 0.35f * h(id, 18));
                    fork.stations.push_back({fork.from, fork.radius * 0.9f});
                    heading -= turn * 0.22f;
                    runs.push_back(fork);
                }
            }
            // The end bends down and goes deep, so on the low side of a slope a
            // root still ends in the ground.
            {
                const float last = run.stations.back().radius;
                for (const float f : {0.35f, 1.f, 2.f}) {
                    if (far && f != 1.f) continue;
                    p.addScaledVector({std::cos(heading + run.veer), 0.f, std::sin(heading + run.veer)}, 0.16f * R0 * f);
                    p.y -= 0.42f * R0 * f;
                    run.stations.push_back({p, last * (1.f - 0.25f * f)});
                }
            }

            const auto& st = run.stations;
            const int len = static_cast<int>(st.size());
            std::vector<Vector3> skin(static_cast<size_t>(len * sides));
            for (int i = 0; i < len; ++i) {
                Vector3 along;
                along.subVectors(st[static_cast<size_t>(std::min(i + 1, len - 1))].position, st[static_cast<size_t>(std::max(i - 1, 0))].position);
                along.normalize();
                Vector3 side{-along.z, 0.f, along.x};
                side.normalize();
                Vector3 up;
                up.crossVectors(side, along).normalize();
                if (up.y < 0.f) up.multiplyScalar(-1.f);
                const auto& c = st[static_cast<size_t>(i)];
                // Inside the ridge it has no flanks, or they show between two ridges.
                const float clear = run.depth > 0 || far ? 1.f : std::clamp(static_cast<float>(i - 3) / 3.f, 0.f, 1.f);
                const float keel = 0.12f * std::hypot(c.position.x, c.position.z) + c.radius;
                for (int j = 0; j < sides; ++j) {
                    Vector3& v = skin[static_cast<size_t>(i * sides + j)];
                    if (j == 0 || j == sides - 1) {
                        v.copy(c.position).addScaledVector(side, (j == 0 ? -1.f : 1.f) * ((0.7f + 0.35f * clear) * c.radius + 0.5f * clear * keel));
                        v.y -= keel;
                        continue;
                    }
                    const float a = far ? 0.5f * kTau / 2.f : static_cast<float>(j - 1) / static_cast<float>(sides - 3) * 3.7f - 0.28f;
                    const float bump = 1.f + clear * tp.barkBumpAmp * 1.3f * std::sin(3.f * a + 2.1f * static_cast<float>(id)) +
                                       clear * 0.10f * noise3(static_cast<float>(j) * 1.7f, static_cast<float>(i) * 0.45f, static_cast<float>(id));
                    v.copy(c.position).addScaledVector(side, -std::cos(a) * c.radius * bump).addScaledVector(up, std::sin(a) * c.radius * bump);
                }
            }
            const auto first = static_cast<unsigned int>(mesh.positions.size() / 3);
            const float u0 = h(id, 31), v0 = h(id, 32);
            float gone = 0.f;
            for (int i = 0; i < len; ++i) {
                if (i) gone += st[static_cast<size_t>(i)].position.distanceTo(st[static_cast<size_t>(i - 1)].position);
                std::array<float, 16> across{};
                for (int j = 1; j < sides; ++j) {
                    across[static_cast<size_t>(j)] = across[static_cast<size_t>(j - 1)] +
                                                     skin[static_cast<size_t>(i * sides + j)].distanceTo(skin[static_cast<size_t>(i * sides + j - 1)]);
                }
                for (int j = 0; j < sides; ++j) {
                    auto g = [&](int a, int b) -> const Vector3& {
                        return skin[static_cast<size_t>(std::clamp(a, 0, len - 1) * sides + std::clamp(b, 0, sides - 1))];
                    };
                    Vector3 around, along, n, outward;
                    around.subVectors(g(i, j + 1), g(i, j - 1));
                    along.subVectors(g(i + 1, j), g(i - 1, j));
                    n.crossVectors(along, around);
                    outward.subVectors(g(i, j), st[static_cast<size_t>(i)].position);
                    if (n.dot(outward) < 0.f) n.multiplyScalar(-1.f);
                    n.normalize();
                    put(g(i, j), n, u0 + (across[static_cast<size_t>(j)] - across[static_cast<size_t>(sides / 2)]) / (kBarkTileWidth * kBarkRepeatU),
                        v0 + gone / (kBarkTileHeight * kBarkRepeatV), barkAt(g(i, j)));
                }
            }
            for (int i = 0; i + 1 < len; ++i) {
                for (int j = 0; j + 1 < sides; ++j) {
                    const unsigned int a = first + static_cast<unsigned int>(i * sides + j), b = a + 1;
                    const unsigned int c = a + static_cast<unsigned int>(sides), d = c + 1;
                    mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
                }
            }
        }
    }

}// namespace

// ── Step 2: skin the skeleton into trunk/branch geometry ─────────
//
// One tube per branch. At a fork the thickest child carries the tube on
// and the others start new ones, so the trunk is a single surface from
// the root to the leader. A side branch's tube starts inside its parent
// at its OWN thickness (with a small collar); started at the parent's it
// is a cone as wide as the trunk, and a trunk full of those is spiked
// with fins.
std::shared_ptr<BufferGeometry> TreeGenerator::makeTrunkGeometry(const TreeParams& tp,
                                                                 const TreeDetail& level) const {
    if (nodes_.size() < 2) return std::make_shared<BufferGeometry>();

    std::vector<int> mainChild(nodes_.size(), -1);
    for (size_t ni = 0; ni < nodes_.size(); ++ni) {
        float best = -1.f;
        for (const int c : nodes_[ni].children) {
            const auto& child = nodes_[static_cast<size_t>(c)];
            // The trunk runs on as the trunk, whatever leaves it. After
            // that thickness, then reach: near the tips radii are equal.
            const float rank = child.trunk ? 1e6f : child.radius + 1e-3f * child.tipDistance;
            if (rank > best) {
                best = rank;
                mainChild[ni] = c;
            }
        }
    }

    TreeMesh mesh;

    // Twig darkening ramp: full bole colour at a third of the trunk
    // radius, fading to twigShade at twig scale. Always written, so the
    // attribute is there whether or not a material reads it.
    const float shadeHi = std::max(tp.trunkRadius * tp.barkReach, 1e-4f);
    const float shadeLo = std::max(tp.minBranchRadius * 2.f, 1e-5f);
    auto twigTint = [&](float r) {
        float t = (r - shadeLo) / std::max(shadeHi - shadeLo, 1e-5f);
        t = std::clamp(t, 0.f, 1.f);
        t = t * t * (3.f - 2.f * t);// smoothstep — no visible band
        const float s = tp.twigShade + (1.f - tp.twigShade) * t;
        // Warm bias so a darkened twig reads as bark, not as shadow.
        const float k = 1.f - t;
        return Vector3{std::min(1.f, s * (1.f + 0.06f * k)), s * (1.f - 0.12f * k), s * (1.f - 0.22f * k)};
    };

    float treeTop = 1e-3f;
    for (const auto& n : nodes_) treeTop = std::max(treeTop, n.position.y);

    std::vector<Ring> path, rings, bole;
    const bool rooted = tp.surfaceRoots > 0;
    float footTopY = 0.f;
    std::vector<Vector3> grid;
    std::vector<float> arc;

    for (size_t start = 0; start < nodes_.size(); ++start) {
        const auto& first = nodes_[start];
        const bool isRoot = first.parent < 0;
        if (!isRoot && mainChild[static_cast<size_t>(first.parent)] == static_cast<int>(start)) continue;
        if (!isRoot && (first.radius < level.minRadius || first.sheathed)) continue;

        path.clear();
        if (!isRoot) {
            const auto& parent = nodes_[static_cast<size_t>(first.parent)];
            path.push_back({parent.position, std::min(parent.radius * 0.85f, first.radius * 1.35f)});
        }
        for (int cur = static_cast<int>(start); cur >= 0; cur = mainChild[static_cast<size_t>(cur)]) {
            const auto& n = nodes_[static_cast<size_t>(cur)];
            if (!isRoot && path.size() > 1 && n.radius < level.minRadius) break;
            path.push_back({n.position, n.radius});
            if (!isRoot && n.sheathed) break;// the wood ends inside its needles
        }
        if (path.size() < 2) continue;

        // ── Rings ────────────────────────────────────────────────
        // Only where the branch bends or thins: a straight stretch needs
        // two however many nodes the skeleton put along it.
        rings.clear();
        if (isRoot) {
            // The root flare is a curve over a few trunk radii, so it
            // gets rings of its own, the first one below the ground.
            const float flareTop = std::min(tp.trunkRadius * (rooted ? std::max(4.f, 5.3f * tp.rootRise) : 4.f), path.back().position.y * 0.5f);
            if (rooted) {
                bole = path;
                footTopY = flareTop;
            } else {
                for (const float f : {-0.22f, 0.f, 0.12f, 0.28f, 0.52f}) {
                    rings.push_back(pathAt(path, f * flareTop));
                }
            }
            const float footTop = std::min(1.6f * tp.footHeight, path.back().position.y * 0.5f);
            const float step = std::max(0.10f, 0.05f * footTop) / std::max(level.roundness, 0.3f);
            for (float y = flareTop; y < footTop - 0.05f; y += step) rings.push_back(pathAt(path, y));
            const float bare = std::max(flareTop, footTop);
            while (path.size() > 2 && path[1].position.y < bare) path.erase(path.begin());
            path.front() = pathAt(path, bare);
        }
        rings.push_back(path.front());
        // A bend shows on a limb as thick as an arm, and not on a twig.
        const float limb = std::clamp(path[1].radius / std::max(tp.trunkRadius * 0.25f, 1e-4f), 0.f, 1.f);
        const float tolerance = std::min(level.bendTolerance * (1.f + 4.f * (1.f - limb)), 0.9f);
        for (size_t i = 1; i + 1 < path.size(); ++i) {
            Vector3 in, out;
            in.subVectors(path[i].position, rings.back().position);
            out.subVectors(path[i + 1].position, path[i].position);
            const float l = std::sqrt(in.lengthSq() * out.lengthSq());
            const bool bends = l < 1e-9f || in.dot(out) < l * std::cos(tolerance);
            const bool thins = path[i].radius < rings.back().radius * 0.72f;
            if (bends || thins || (!isRoot && i == 1)) rings.push_back(path[i]);
        }
        rings.push_back(path.back());
        rings.back().radius *= 0.4f;// the tip closes

        const float girth = isRoot ? pathAt(path, path.front().position.y).radius : rings[1].radius;
        const float relative = std::clamp(girth / std::max(tp.trunkRadius, 1e-4f), 0.f, 1.f);
        int R = std::max(3, static_cast<int>(std::round(
                2.f * static_cast<float>(tp.radialSegments) * std::sqrt(relative) * level.roundness)));
        if (isRoot && level.evenTo > 0.f) {
            if (rooted) R = footSides(R, level);// the foot has as many, and they meet one to one
            const float side = std::max(6.28318530718f * girth / static_cast<float>(R), 0.005f);
            std::vector<Ring> even;
            for (size_t i = 0; i + 1 < rings.size(); ++i) {
                even.push_back(rings[i]);
                if (rings[i].position.y >= level.evenTo) continue;
                const Ring &from = rings[i], &to = rings[i + 1];
                const int parts = static_cast<int>(std::ceil(from.position.distanceTo(to.position) / side));
                for (int k = 1; k < parts; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(parts);
                    even.push_back({from.position + (to.position - from.position) * t, from.radius + (to.radius - from.radius) * t});
                }
            }
            even.push_back(rings.back());
            rings.swap(even);
        }
        const int len = static_cast<int>(rings.size());

        auto tangentAt = [&](int i) {
            Vector3 t;
            t.subVectors(rings[static_cast<size_t>(std::min(i + 1, len - 1))].position,
                         rings[static_cast<size_t>(std::max(i - 1, 0))].position);
            if (t.lengthSq() < 1e-12f) return Vector3{0.f, 1.f, 0.f};
            return t.normalize();
        };

        arc.assign(static_cast<size_t>(len), 0.f);
        for (int i = 1; i < len; ++i) {
            arc[static_cast<size_t>(i)] = arc[static_cast<size_t>(i - 1)] +
                    rings[static_cast<size_t>(i)].position.distanceTo(rings[static_cast<size_t>(i - 1)].position);
        }

        // ── Surface ──────────────────────────────────────────────
        // Species cross-section: two lobe bands, periodic in the angle
        // (integer counts keep the j=0/j=R seam matched), fading out on
        // the thin wood, plus the buttress roots at the base.
        grid.assign(static_cast<size_t>(len) * static_cast<size_t>(R), Vector3{});
        Vector3 tangent = tangentAt(0), P, Q;
        buildFrame(tangent, P, Q);
        for (int i = 0; i < len; ++i) {
            if (i > 0) {
                // Parallel transport: turn the frame with the branch.
                const Vector3 next = tangentAt(i);
                Vector3 axis;
                axis.crossVectors(tangent, next);
                const float sinA = axis.length();
                if (sinA > 1e-6f) {
                    axis.divideScalar(sinA);
                    const float angle = std::atan2(sinA, tangent.dot(next));
                    P.applyAxisAngle(axis, angle);
                    Q.applyAxisAngle(axis, angle);
                }
                tangent = next;
                // Slow per-seed twist about the axis, so the bark ridges
                // spiral gently up the trunk instead of running dead
                // straight. Handedness and rate come from the seed.
                const float dArc = arc[static_cast<size_t>(i)] - arc[static_cast<size_t>(i - 1)];
                P.applyAxisAngle(tangent, twistRate_ * dArc);
                Q.applyAxisAngle(tangent, twistRate_ * dArc);
            }
            const auto& ring = rings[static_cast<size_t>(i)];
            const float lobes = std::clamp(ring.radius / std::max(tp.trunkRadius * 0.5f, 1e-4f), 0.f, 1.f);
            const float flare = isRoot && !rooted ? std::exp(-std::max(ring.position.y, -0.3f * tp.trunkRadius) /
                                                  (1.15f * std::max(tp.trunkRadius, 1e-3f)))
                                       : 0.f;
            for (int j = 0; j < R; ++j) {
                const float a = static_cast<float>(j) / static_cast<float>(R) * 6.28318530718f;
                const float root = 0.5f + 0.5f * std::sin(5.f * a + bumpPhase_ * 1.3f +
                                                          0.8f * std::sin(2.f * a + bumpPhase_));
                const float r = ring.radius *
                        (1.f +
                         lobes * tp.barkBumpAmp * std::sin(static_cast<float>(tp.barkBumpLobes) * a + bumpPhase_) +
                         lobes * tp.barkBumpAmp2 * std::sin(static_cast<float>(tp.barkBumpLobes2) * a - bumpPhase_ * 0.7f) +
                         flare * (0.35f + 1.1f * tp.rootFlareAsym * root * root));
                auto& p = grid[static_cast<size_t>(i) * static_cast<size_t>(R) + static_cast<size_t>(j)];
                p.copy(ring.position).addScaledVector(P, r * std::cos(a)).addScaledVector(Q, r * std::sin(a));
            }
        }
        auto at = [&](int i, int j) -> const Vector3& {
            return grid[static_cast<size_t>(std::clamp(i, 0, len - 1)) * static_cast<size_t>(R) +
                        static_cast<size_t>((j + R) % R)];
        };

        // Bark at one world scale: whole tiles round a trunk, so the seam
        // meets; a thin limb shows part of one, and its seam is too small
        // to see. Each branch starts somewhere else on the tile.
        const float girthTiles = 6.28318530718f * girth / kBarkTileWidth;
        const float tiles = girthTiles > 0.6f ? std::max(1.f, std::round(girthTiles)) : girthTiles;
        const float u0 = isRoot ? 0.f : hashf(static_cast<int>(start), 3, 1);
        const float v0 = isRoot ? 0.f : hashf(static_cast<int>(start), 5, 2);

        const auto base = static_cast<unsigned int>(mesh.positions.size() / 3);
        for (int i = 0; i < len; ++i) {
            Vector3 tint = twigTint(rings[static_cast<size_t>(i)].radius);
            float up = std::clamp((rings[static_cast<size_t>(i)].position.y / treeTop - 0.28f) / 0.30f, 0.f, 1.f);
            up = up * up * (3.f - 2.f * up);
            tint.x *= 1.f + (tp.upperBark[0] - 1.f) * up;
            tint.y *= 1.f + (tp.upperBark[1] - 1.f) * up;
            tint.z *= 1.f + (tp.upperBark[2] - 1.f) * up;
            for (int j = 0; j <= R; ++j) {
                const Vector3& p = at(i, j);
                // The surface's own normal, flare and lobes included.
                Vector3 around, along, n, outward;
                around.subVectors(at(i, j + 1), at(i, j - 1));
                along.subVectors(at(i + 1, j), at(i - 1, j));
                outward.subVectors(p, rings[static_cast<size_t>(i)].position);
                n.crossVectors(along, around);
                if (n.lengthSq() < 1e-16f) n.copy(outward);
                n.normalize();
                if (n.dot(outward) < 0.f) n.multiplyScalar(-1.f);
                mesh.positions.insert(mesh.positions.end(), {p.x, p.y, p.z});
                mesh.normals.insert(mesh.normals.end(), {n.x, n.y, n.z});
                mesh.uvs.push_back(u0 + static_cast<float>(j) / static_cast<float>(R) * tiles / kBarkRepeatU);
                mesh.uvs.push_back(v0 + arc[static_cast<size_t>(i)] / (kBarkTileHeight * kBarkRepeatV));
                float foot = 0.f;
                if (isRoot && tp.footHeight > 0.f) {
                    // Patches of old bark, closed at the ground and fewer
                    // and fewer up to one and a half times footHeight.
                    const float f = 5.f / std::sqrt(std::max(tp.footHeight, 0.2f));
                    const float patch = 0.7f * noise3(p.x * 1.2f * f, p.y * 0.8f * f, p.z * 1.2f * f) +
                                        0.3f * noise3(p.x * 2.8f * f, p.y * 2.f * f, p.z * 2.8f * f);
                    foot = std::clamp((patch + 0.42f - 0.80f * p.y / tp.footHeight) / 0.07f, 0.f, 1.f);
                }
                mesh.colors.insert(mesh.colors.end(), {tint.x * (1.f + (tp.footBark[0] - 1.f) * foot),
                                             tint.y * (1.f + (tp.footBark[1] - 1.f) * foot),
                                             tint.z * (1.f + (tp.footBark[2] - 1.f) * foot)});
            }
        }

        if (isRoot && rooted) {
            std::vector<Vector3> rim;
            for (int j = 0; j < R; ++j) rim.push_back(at(0, j));
            appendFoot(mesh, tp, level, bumpPhase_, bole, footTopY, rim, base, tiles, twigTint(tp.trunkRadius));
        }

        // Connect adjacent rings (CCW winding from outside).
        const auto stride = static_cast<unsigned int>(R + 1);
        for (int i = 0; i < len - 1; ++i) {
            for (int j = 0; j < R; ++j) {
                const unsigned int a = base + static_cast<unsigned int>(i) * stride + static_cast<unsigned int>(j);
                const unsigned int b = a + 1, c = a + stride, d = c + 1;
                mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
            }
        }
    }

    return mesh.toGeometry();
}
