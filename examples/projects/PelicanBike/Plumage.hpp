// The pelican's plumage: contour feathers shingled over the skin in rows, each row lying over the roots of the one in
// front of it, from the head to the tail; small and close on the neck and head, bare round the eye; the tail's own stiff
// feathers; and the nape's yellow crest.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_PLUMAGE_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_PLUMAGE_HPP

#include "Neck.hpp"
#include "Wings.hpp"

namespace pb {

    struct Plumage {
        FeatherSet body, tail, scapulars;
        LiveFeathers neck, crest;

        // does this spot of the skin go bare (the face)?
        static bool bare(const PelicanBody& a, float t, float angle) {
            if (t < a.tHead - 0.03f) return false;
            const float lateral = std::pow(std::abs(std::cos(angle)), 1.5f);
            return smooth(a.tHead, a.tHead + 0.04f, t) * smooth(0.25f, 0.8f, lateral) > 0.35f;
        }

        void layContour(const PelicanBody& a, const Neck& joints, uint32_t seed) {
            Rng rng(seed);
            const Loft& L = a.body;
            float t = 0.035f;
            int row = 0;
            while (t < 0.992f) {
                // long on the back and flanks, down to a plush on the neck and the head
                const float toNeck = smooth(a.tNeckBase - 0.10f, a.tNeckBase + 0.07f, t), toHead = smooth(a.tHead - 0.05f, a.tHead + 0.02f, t), rump = smooth(0.20f, 0.04f, t);
                float len = mill::lerpf(mill::lerpf(0.082f, 0.026f, toNeck), 0.013f, toHead) * (1.f - 0.25f * rump);
                float wid = mill::lerpf(mill::lerpf(0.054f, 0.017f, toNeck), 0.0085f, toHead);
                const float lift = mill::lerpf(0.095f, 0.14f, toNeck);
                const Station st = stationAt(L.stations, t);
                const float hy = 0.5f * (st.up + st.down);
                const float round = PI * (3.f * (st.w + hy) - std::sqrt((3.f * st.w + hy) * (st.w + 3.f * hy)));
                const int n = std::max(8, int(round / (wid * 0.50f)));
                for (int k = 0; k < n; ++k) {
                    const float ang = TAU * (float(k) + 0.5f * float(row % 2) + 0.22f * rng.normal()) / float(n);
                    const float s = std::clamp(t + 0.10f * rng.normal() * len / L.spine.length, 0.f, 1.f);
                    if (bare(a, s, ang)) continue;
                    Vector3 nrm, pp, tt, nn;
                    const Vector3 p = L.surface(s, ang, &nrm);
                    L.spine.at(s, pp, tt, nn);
                    // away from the head, from where it grows to where its tip comes to lie: the skin swells and narrows
                    // between the two, and a feather laid along it at the root alone would run in under it
                    Vector3 flow = L.surface(std::max(s - 0.9f * len / L.spine.length, 0.f), ang) - p;
                    if (flow.lengthSq() < 1e-8f) continue;
                    nrm = Vector3(nrm - flow * (nrm.dot(flow) / flow.lengthSq())).normalize();
                    // and where it swells, the breast above all, it has to clear the bulge on the way
                    const float bulge = std::max(Vector3(L.surface(std::max(s - 0.45f * len / L.spine.length, 0.f), ang) - p - flow * 0.5f).dot(nrm), 0.f);
                    flow.normalize();
                    const float shade = 0.75f + 0.06f * rng();
                    // the breast and the nape are washed with cream
                    const float cream = 0.7f * smooth(a.tNeckBase - 0.16f, a.tNeckBase - 0.02f, s) * smooth(a.tNeckBase + 0.12f, a.tNeckBase, s) * smooth(0.2f, -0.6f, std::sin(ang));
                    const V3 tint(shade, shade * (1.f - 0.045f * cream), shade * (1.f - 0.20f * cream));
                    const float size = rng.range(0.9f, 1.12f);
                    const auto lay = [&](FeatherSet& to) {
                        to.add(p - nrm * (0.05f * len), flow, nrm, len * size, wid * size, lift * rng.range(0.8f, 1.2f) + 2.6f * bulge / len, 0.07f * rng.normal(), tint);
                    };
                    const auto on = joints.share(s);
                    if (on.first == 0 && on.second <= 0.f) lay(body);
                    else lay(neck.rest), neck.on.push_back(on);
                }
                t += 0.34f * len / L.spine.length;
                ++row;
            }
        }

        // the tail: a fan of stiff feathers from the tail base, pointing back and a little down
        void layTail(const PelicanBody& a, uint32_t seed) {
            Rng rng(seed);
            Vector3 pos, tan, nor;
            a.body.spine.at(0.10f, pos, tan, nor);
            const int n = 20;
            for (int layer = 0; layer < 2; ++layer)
                for (int i = 0; i < n; ++i) {
                    const float f = (float(i) + 0.5f) / float(n) * 2.f - 1.f, fan = f * 0.42f;// -1 .. 1 across
                    const Vector3 dir = Vector3(-std::cos(fan), -0.06f - 0.05f * float(layer), std::sin(fan)).normalize();
                    // the middle ones lie on top
                    const Vector3 root = pos + Vector3(0.f, -0.012f * float(layer) - 0.010f * std::abs(f), f * 0.05f);
                    tail.add(root, dir, Vector3(0.f, 1.f, 0.35f * f), 0.21f * rng.range(0.97f, 1.03f) * (1.f - 0.22f * f * f), 0.052f, 0.05f, 0.02f * rng.normal(), V3(0.73f, 0.73f, 0.71f));
                }
        }

        // the scapulars: long feathers over the shoulders, that close the gap between the back and the wing
        void layScapulars(const PelicanBody& a, uint32_t seed) {
            for (float s : {1.f, -1.f}) {
                Rng rng(seed);
                for (int row = 0; row < 7; ++row)
                    for (int k = 0; k < 7; ++k) {
                        const float x = -0.10f + 0.038f * float(row) + 0.006f * rng.normal(), y = 0.050f + 0.0145f * (float(k) + 0.5f * float(row % 2));
                        Vector3 p, n;
                        if (!bodySurfaceAt(a, x, y, s, p, n)) continue;
                        const float v = rng.range(0.69f, 0.76f);
                        scapulars.add(p - n * 0.004f, Vector3(-1.f, -0.10f, 0.05f * s), n, 0.125f * rng.range(0.92f, 1.08f), 0.050f, 0.17f + 0.02f * rng(), 0.06f * s + 0.03f * rng.normal(), V3(v, v, v));
                    }
            }
        }

        // the nape's crest: pale-yellow feathers lying back from the back of the head
        void layCrest(const PelicanBody& a, const Neck& joints, uint32_t seed) {
            Rng rng(seed);
            const Loft& L = a.body;
            for (int i = 0; i < 120; ++i) {
                const float t = a.tHead - 0.012f + rng.range(-0.05f, 0.05f), ang = PI / 2.f + 0.28f * rng.normal();
                Vector3 n, pp, tt, nn;
                const Vector3 p = L.surface(t, ang, &n);
                L.spine.at(t, pp, tt, nn);
                crest.rest.add(p - n * 0.003f, tt * -1.f + n * 0.10f, n, rng.range(0.050f, 0.105f), rng.range(0.0035f, 0.0060f), rng.range(0.06f, 0.30f), 0.25f * rng.normal(), V3(0.88f, 0.88f, 0.86f));
                crest.on.push_back({Neck::joints - 1, 1.f});
            }
        }
    };

}// namespace pb

#endif
