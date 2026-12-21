// The wings: an arm of three bones each, and the feathers that grow out of it, worked out afresh for every pose between
// two: the hands on the bars, and out wide in the wind.
//
// A feather keeps its place on its bone and its angle to it, as a bird's do; only those angles differ between the poses.
// Folded, the flight feathers lie back along the forearm in a tidy stack; opened, the secondaries stand off the forearm
// and the primaries fan out from the hand. The coverts lie in rows over their roots, above and below, and point the way
// the feathers under them point, so the wing is shingled whatever it does.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_WINGS_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_WINGS_HPP

#include "Feathers.hpp"
#include "PelicanBody.hpp"

namespace pb {

    // the torso's skin at (x, y): where a ray along z first meets it, and the outward normal there; false if the spot
    // is off the body
    inline bool bodySurfaceAt(const PelicanBody& a, float x, float y, float side, Vector3& p, Vector3& n) {
        const Loft& L = a.body;
        // the spine sample nearest in x among the torso
        std::size_t best = 0;
        float bd = 1e9f;
        for (std::size_t i = 0; i < L.spine.p.size(); ++i) {
            if (L.spine.s[i] > a.tNeckBase) break;
            const float d = std::abs(L.spine.p[i].x - x);
            if (d < bd) bd = d, best = i;
        }
        const Station st = stationAt(L.stations, L.spine.s[best]);
        const float dy = (y - L.spine.p[best].y - st.shift) / std::max(L.spine.N[best].y, 0.2f);
        const float h = dy >= 0 ? st.up : st.down;
        if (std::abs(dy) >= h * 0.999f) return false;
        const float zz = st.w * std::pow(std::max(1.f - std::pow(std::abs(dy) / h, st.n), 0.f), 1.f / st.n);
        p = Vector3(x, y, side * zz);
        // the normal from the implicit form
        const float gx = std::pow(zz / st.w, st.n - 1.f) / st.w;
        const float gy = std::pow(std::abs(dy) / h, st.n - 1.f) / h * (dy >= 0 ? 1.f : -1.f);
        n = Vector3(0.f, gy, side * gx).normalize();
        return true;
    }

    struct Wings {
        enum Kind { Primary, Secondary, Long, Short, kinds };

        struct Quill {
            Kind kind;
            int wing;
            float q;             // along the arm: -1 .. 0 shoulder to elbow, 0 .. 1 elbow to wrist, 1 .. 2 wrist to the hand's tip
            float back, over;    // off the bone, toward the trailing edge and out of the upper side (m)
            float length, width, lift, roll;
            float side;          // 1 an upper one, -1 one of the underside
            float beat, turn;    // its own quiver, and a slip off its neighbours' line
            V3 tint;
        };

        static constexpr float humerus = 0.225f, forearm = 0.275f, hand = 0.175f;
        // closed, the elbow is bent within the plumage and the arm reads shorter
        static constexpr float closedHumerus = 0.185f, closedForearm = 0.225f;

        std::vector<Quill> quills;
        std::array<std::shared_ptr<InstancedMesh>, kinds> mesh;
        std::array<std::vector<float>, kinds> now;
        std::array<std::array<std::shared_ptr<Mesh>, 3>, 2> bones;
        std::array<Vector3, 2> shoulder;
        std::shared_ptr<Group> root = Group::create();

        void build(const PelicanBody& a, uint32_t seed) {
            for (int w = 0; w < 2; ++w) {
                const float s = w == 0 ? 1.f : -1.f;
                Vector3 p, n;
                bodySurfaceAt(a, 0.075f, 0.095f, s, p, n);
                shoulder[w] = p - n * 0.012f;
                Rng rng(seed);// both wings alike
                const auto add = [&](Kind k, float q, float back, float over, float length, float width, float lift, float side, const V3& tint, float loose = 1.f) {
                    quills.push_back({k, w, q, back, over, length, width, lift, 0.075f + 0.012f * loose * rng.normal(), side, rng.range(0.f, TAU), 0.018f * loose * rng.normal(), tint});
                };
                const auto white = [&] {
                    const float v = 0.70f + 0.06f * rng();
                    return V3(v, v, v);
                };
                // flight feathers: ten primaries on the hand, the secondaries along the forearm, the tertials that close the gap to the body
                for (int i = 0; i < 10; ++i) {
                    const float u = float(i) / 9.f, v = rng.range(0.85f, 1.1f);
                    add(Primary, 1.03f + 0.97f * u, 0.004f, -0.0035f * u, i == 9 ? 0.440f : mill::lerpf(0.300f, 0.465f, std::sin(0.5f * PI * std::min(1.12f * u, 1.f))), mill::lerpf(0.058f, 0.047f, u), 0.02f, 1.f, V3(0.72f * v, 0.75f * v, 0.84f * v), 0.4f);
                }
                for (int i = 0; i < 24; ++i) {
                    const float u = (float(i) + 0.5f) / 24.f, v = rng.range(0.9f, 1.25f);
                    add(Secondary, u, 0.004f, 0.0045f * (1.f - u), mill::lerpf(0.235f, 0.285f, u) * rng.range(0.985f, 1.015f), 0.056f, 0.02f, 1.f, V3(0.80f * v, 0.82f * v, 0.90f * v), 0.4f);
                }
                for (int i = 0; i < 9; ++i) add(Long, -0.04f - 0.10f * float(i), 0.0f, 0.008f + 0.0015f * float(i), 0.245f - 0.008f * float(i), 0.078f, 0.03f, 1.f, white());
                // the coverts: rows from the feathers' roots to the leading edge, each over the last
                struct Row {
                    Kind kind;
                    int n;
                    float back, over, length, width, lift;
                };
                const std::array<Row, 6> above{{{Long, 50, 0.004f, 0.0080f, 0.155f, 0.050f, 0.035f}, {Long, 54, -0.004f, 0.0110f, 0.110f, 0.044f, 0.05f}, {Short, 58, -0.012f, 0.0135f, 0.080f, 0.040f, 0.06f}, {Short, 62, -0.019f, 0.0150f, 0.062f, 0.036f, 0.07f}, {Short, 70, -0.026f, 0.0130f, 0.054f, 0.032f, 0.16f}, {Short, 80, -0.031f, 0.0030f, 0.050f, 0.030f, 0.42f}}};
                const std::array<Row, 4> below{{{Long, 46, 0.004f, 0.007f, 0.150f, 0.050f, 0.035f}, {Long, 50, -0.006f, 0.013f, 0.095f, 0.044f, 0.05f}, {Short, 56, -0.017f, 0.0145f, 0.064f, 0.038f, 0.08f}, {Short, 74, -0.030f, 0.0020f, 0.052f, 0.032f, 0.40f}}};
                const auto lay = [&](const auto& rows, float side) {
                    for (const auto& r : rows)
                        for (int i = 0; i < r.n; ++i) {
                            const float q = mill::lerpf(-0.95f, 1.97f, (float(i) + 0.5f + (r.kind == Short ? 0.34f : 0.16f) * rng.normal()) / float(r.n));
                            const float out = smooth(1.3f, 2.f, q);// smaller toward the tip
                            add(r.kind, q, r.back * (1.f - 0.4f * out), r.over * (1.f - 0.45f * out), r.length * (1.f - 0.28f * out) * (r.kind == Short ? rng.range(0.78f, 1.20f) : rng.range(0.94f, 1.06f)), r.width * (1.f - 0.15f * out), r.lift, side, white());
                        }
                };
                lay(above, 1.f);
                lay(below, -1.f);
            }
        }

        void meshes(const std::array<std::shared_ptr<Material>, kinds>& mat, const std::shared_ptr<Material>& skin) {
            const auto flight = featherCard(0.06f, 0.05f, 4, 16), cover = featherCard(0.06f, 0.24f, 6, 8);
            for (int k = 0; k < kinds; ++k) {
                std::vector<float> rgb;
                for (const auto& q : quills)
                    if (q.kind == k) rgb.insert(rgb.end(), {q.tint.r, q.tint.g, q.tint.b});
                mesh[k] = InstancedMesh::create(k < Long ? flight : cover, mat[k], rgb.size() / 3);
                mesh[k]->setColors(0, rgb.size() / 3, rgb.data());
                mesh[k]->castShadow = mesh[k]->receiveShadow = true;
                mesh[k]->frustumCulled = false;
                now[k].resize(rgb.size() / 3 * 16);
                root->add(mesh[k]);
            }
            const std::array<std::array<float, 3>, 3> taper{{{humerus, 0.019f, 0.013f}, {forearm, 0.013f, 0.010f}, {hand, 0.009f, 0.004f}}};
            for (auto& wing : bones)
                for (int i = 0; i < 3; ++i) {
                    const auto [length, r0, r1] = taper[i];
                    MeshBuild mb;
                    std::vector<Vector3> p;
                    std::vector<float> r;
                    for (int k = -4; k <= 16; ++k) {// round at both ends, so that the joints close
                        const float y = k < 0 ? -r0 * std::sin(0.5f * PI * float(-k) / 4.2f) : length * float(k) / 16.f;
                        p.emplace_back(0.f, y, 0.f);
                        r.push_back(k < 0 ? r0 * std::cos(0.5f * PI * float(-k) / 4.2f) : mill::lerpf(r0, r1, float(k) / 16.f));
                    }
                    SweepOptions o;
                    o.seg = 14;
                    o.colour = srgb(226, 221, 210);
                    appendSweep(mb, p, r, o);
                    wing[i] = mb.mesh(skin);
                    wing[i]->frustumCulled = false;
                    root->add(wing[i]);
                }
        }

        struct Pose {
            Vector3 a, h;           // the upper arm's way from the shoulder, and the hand's from the wrist
            Vector3 f;              // the forearm's from the elbow
            Vector3 back;           // the trailing side of the forearm
            Vector3 atElbow, atWrist;// where the feathers there point
            float tip;              // and the last one's angle to the hand (rad)
            Vector3 stub;           // where those nearest the shoulder point
        };

        // the hand on the bar at `grip`
        [[nodiscard]] Pose holding(int w, const Vector3& grip) const {
            const float s = w == 0 ? 1.f : -1.f;
            const Vector3& S = shoulder[w];
            const Vector3 sw = grip - S;
            const float d = std::min(sw.length(), closedHumerus + closedForearm - 0.004f);
            const Vector3 u = Vector3(sw).normalize();
            const float x = (closedHumerus * closedHumerus - closedForearm * closedForearm + d * d) / (2.f * d), h = std::sqrt(std::max(closedHumerus * closedHumerus - x * x, 0.f));
            Vector3 pole(-0.30f, 0.80f, 0.55f * s);
            pole = (pole - u * pole.dot(u)).normalize();
            const Vector3 E = S + u * x + pole * h;
            Pose p;
            p.a = Vector3(E - S).normalize();
            p.f = Vector3(S + u * d - E).normalize();
            // closed over the flank: everything points to the tail, the hand folded back along the forearm
            const Vector3 W = S + u * d;
            const auto to = [&](float x, float y, float z, const Vector3& from) { return Vector3(Vector3(x, y, z * s) - from).normalize(); };
            p.atElbow = to(-0.42f, 0.01f, 0.15f, E), p.atWrist = to(-0.46f, -0.06f, 0.16f, W);
            p.back = Vector3(p.atElbow - p.f * p.atElbow.dot(p.f)).normalize();
            p.h = to(-0.46f, -0.04f, 0.17f, W);
            p.tip = 0.09f;
            p.stub = to(-0.44f, 0.03f, 0.12f, S);
            return p;
        }

        // out in the wind; `up`: raised (rad), `sweep`: drawn back (rad)
        [[nodiscard]] static Pose spread(int w, float up, float sweep) {
            const float s = w == 0 ? 1.f : -1.f;
            const auto out = [&](float dihedral, float forward) {
                const float e = dihedral + up, b = forward - sweep;
                return Vector3(std::sin(b) * std::cos(e), std::sin(e), s * std::cos(b) * std::cos(e));
            };
            Pose p;
            p.a = out(0.34f, -0.36f);
            p.f = out(0.10f, 0.30f);
            p.h = out(0.02f, -0.10f);
            const Vector3 aft(-1.f, -0.05f, 0.f);
            p.back = Vector3(aft - p.f * aft.dot(p.f)).normalize();
            p.atElbow = p.f * std::cos(1.62f) + p.back * std::sin(1.62f), p.atWrist = p.f * std::cos(1.36f) + p.back * std::sin(1.36f);
            p.tip = 0.10f;
            p.stub = Vector3(-1.f, -0.04f, 0.04f * s).normalize();
            return p;
        }

        // `open` 0 on the bars .. 1 spread; `air` the wind over the wings (m/s)
        void pose(const std::array<Vector3, 2>& grip, const std::array<float, 2>& open, float up, const std::array<float, 2>& bank, float air, float time) {
            struct Arm {
                Vector3 S, E, W, H, f, h, a, back, handBack, stub, atElbow, atWrist, atTip;
                float open;
            };
            std::array<Arm, 2> arm;
            for (int w = 0; w < 2; ++w) {
                const Pose A = holding(w, grip[w]), B = spread(w, up + bank[w], 0.f);
                // the elbow leads and the hand follows
                const float k = smooth(0.f, 0.85f, open[w]), j = smooth(0.12f, 1.f, open[w]);
                const auto between = [](const Vector3& a, const Vector3& b, float t) {
                    Quaternion q, r;
                    q.setFromUnitVectors(a, b);
                    r.slerp(q, t);
                    return Vector3(a).applyQuaternion(r).normalize();
                };
                Arm& m = arm[w];
                m.open = open[w];
                m.S = shoulder[w];
                m.a = between(A.a, B.a, k), m.f = between(A.f, B.f, k);
                // the hand swings out in the wing's own plane, on the far side of the forearm: never through the body
                const Vector3 mid = Vector3(m.f * 0.1f + between(A.back, B.back, k) * -0.3f + Vector3(0.f, 0.25f, w == 0 ? 1.f : -1.f)).normalize();
                m.h = j < 0.5f ? between(A.h, mid, 2.f * j) : between(mid, B.h, 2.f * j - 1.f);
                const auto square = [](Vector3 v, const Vector3& n) { return (v - n * v.dot(n)).normalize(); };
                m.back = square(between(A.back, B.back, k), m.f);
                m.handBack = Vector3(m.h).cross(Vector3(m.back).cross(m.f)).normalize();
                m.stub = between(A.stub, B.stub, k);
                m.E = m.S + m.a * mill::lerpf(closedHumerus, humerus, k), m.W = m.E + m.f * mill::lerpf(closedForearm, forearm, k), m.H = m.W + m.h * hand;
                m.atElbow = between(A.atElbow, B.atElbow, k), m.atWrist = between(A.atWrist, B.atWrist, k);
                const float tip = mill::lerpf(A.tip, B.tip, j);
                m.atTip = m.h * std::cos(tip) + m.handBack * std::sin(tip);
                const std::array<std::pair<Vector3, Vector3>, 3> set{{{m.S, m.a}, {m.E, m.f}, {m.W, m.h}}};
                for (int i = 0; i < 3; ++i) {
                    bones[w][i]->position.copy(set[i].first);
                    alignY(*bones[w][i], set[i].second);
                    if (i < 2) bones[w][i]->scale.y = i == 0 ? mill::lerpf(closedHumerus / humerus, 1.f, k) : mill::lerpf(closedForearm / forearm, 1.f, k);
                }
            }
            std::array<std::size_t, kinds> n{};
            for (const auto& q : quills) {
                const Arm& m = arm[q.wing];
                const float s = q.wing == 0 ? 1.f : -1.f;
                Vector3 at, dir, along, aft;
                const auto turn = [](const Vector3& a, const Vector3& b, float t) { return Vector3(a * (1.f - t) + b * t).normalize(); };
                if (q.q < 0.f) at = lerp3(m.E, m.S, -q.q), dir = turn(m.atElbow, m.stub, smooth(0.f, 0.55f, -q.q)), along = turn(m.f, m.a, smooth(0.f, 0.25f, -q.q));
                else if (q.q < 1.f) at = lerp3(m.E, m.W, q.q), dir = turn(m.atElbow, m.atWrist, q.q), along = m.f;
                else at = lerp3(m.W, m.H, q.q - 1.f), dir = turn(m.atWrist, m.atTip, std::pow(q.q - 1.f, 0.85f)), along = m.h;
                const Vector3 back = q.q < 1.f ? m.back : m.handBack;
                // out of the wing's upper side, smoothly round the wrist and in to the shoulder
                Vector3 up = Vector3(back).cross(along).multiplyScalar(s);
                if (q.q >= 1.f) {
                    const Vector3 of = Vector3(m.back).cross(m.f).multiplyScalar(s);
                    up = turn(of, up, smooth(1.f, 1.35f, q.q));
                }
                up = Vector3(up - dir * up.dot(dir)).normalize();
                const float sideways = q.turn * (0.4f + 0.6f * m.open);
                dir = Vector3(dir + Vector3(up).cross(dir) * sideways).normalize();
                // the bone's own leading side, which the rows step toward
                const Vector3 fore = Vector3(dir * -1.f);
                const float folded = 1.f - m.open;
                // folded, the hand's feathers lie outside the forearm's
                const float stack = q.q > 1.f ? -0.006f * folded * smooth(1.f, 1.2f, q.q) : 0.f;
                at += fore * -q.back + up * (q.side * q.over + stack);
                // the air bends them up and makes them shiver, the long ones most
                // tucked in under the coverts when the wing is closed
                const float length = q.length * (q.kind == Secondary ? mill::lerpf(0.70f, 1.f, m.open) : q.kind == Primary ? mill::lerpf(mill::lerpf(0.66f, 0.94f, q.q - 1.f), 1.f, m.open) : 1.f);// folded, their tips step
                const float flex = length * length * 6.f, wind = m.open * air / 8.f;
                float lift = q.lift * (q.lift < 0.1f ? mill::lerpf(0.8f, 1.f, m.open) : 1.f) + q.side * (wind * flex * 0.13f + 0.010f * wind * flex * std::sin(17.f * time + q.beat)) + 0.05f * folded * flex * 0.2f * std::sin(5.f * time + q.beat) * air / 8.f;
                Vector3 nrm = up * q.side;
                const Vector3 dl = (dir * std::cos(lift) + nrm * std::sin(lift)).normalize(), nl = (nrm * std::cos(lift) - dir * std::sin(lift)).normalize();
                const Vector3 across = Vector3(dl).cross(nl);
                const float cr = std::cos(q.roll), sr = s * std::sin(q.roll);
                const Vector3 x = (across * cr + nl * sr) * (q.width * (q.kind < Long && s < 0.f ? -1.f : 1.f)), y = dl * length, z = (nl * cr - across * sr) * length;
                float* e = &now[q.kind][16 * n[q.kind]++];
                e[0] = x.x, e[1] = x.y, e[2] = x.z, e[3] = 0.f;
                e[4] = y.x, e[5] = y.y, e[6] = y.z, e[7] = 0.f;
                e[8] = z.x, e[9] = z.y, e[10] = z.z, e[11] = 0.f;
                e[12] = at.x, e[13] = at.y, e[14] = at.z, e[15] = 1.f;
            }
            for (int k = 0; k < kinds; ++k) mesh[k]->setMatrices(0, n[k], now[k].data());
        }
    };

}// namespace pb

#endif
