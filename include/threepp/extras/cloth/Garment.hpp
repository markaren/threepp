// A garment worn by a skinned character: a jacket, a coat or a skirt that is
// simulated live, every frame, against the moving body inside it.
//
//     Garment jacket(particles, triangles, params);      // as they lie in the bind pose
//     jacket.setSkin(bones, weights);                     // four bones a particle
//     jacket.setBody(bodyPoints, bodyTriangles, bodyBones, bodyWeights);
//     jacket.setReach(reach);                             // how far each particle may leave its skinned place
//     GarmentSkin skin(jacket, positions, normals);       // the mesh that is drawn
//     each frame, after the bones' world matrices:
//         jacket.step(dt, *skeleton);
//         skin.write(jacket, *mesh->geometry());
//
// Cloth.hpp is the small solver for flags and curtains. This one is for what
// characters wear, and differs in what it has to know:
//
// - THE POSE. Every particle has the place plain skinning would give it, and a
//   reach: the farthest it may be from there. 0 is sewn to the skinned pose (a
//   collar's seam), a few millimetres sits on the shoulders, tens of
//   centimetres is a hem that swings. However fast the character moves, the
//   garment cannot be left behind.
// - THE BODY. A skinned triangle mesh, moved along inside the step, so a fast
//   arm pushes its sleeve instead of jumping through it. Each particle keeps
//   the body point nearest to it and walks along the mesh from there as it
//   slides, which costs a few triangles a frame whatever the body's size.
// - ITSELF. A sleeve rests on the panel beneath it: particles that are not
//   neighbours in the sheet keep `layer` apart.
// - STIFFNESS. Leather is told from cotton by how it bends. Each edge folds
//   like a hinge (Grinspun et al., "Discrete Shells", 2003) that springs back
//   to the fold it has in the rest shape, so `bendStiffness` is the sheet's in
//   N m, whatever the mesh's fineness: about 1e-5 for shirt cotton, 1e-3 to
//   1e-2 for jacket leather.
//
// METHOD: XPBD with small steps (Macklin et al. 2019), one pass over the
// constraints in each of `substeps`.
//
// THREADS: the sheet is cut into patches of about equal size. The constraints
// inside the patches are solved side by side; those between two patches after
// them, in rounds in which no patch is touched twice. The result depends on
// the patches, not on how many threads there are: the same binary and inputs
// give the same garment.
//
// SPACE: the bones' world, metres. Bind pose positions are in that space too:
// a SkinnedMesh's vertices times its bindMatrix. The solver keeps its own origin
// near the character, so it is as exact a kilometre from the world's origin as
// at it.
//
// THE SHEET has one particle for each place. A mesh split along its texture's
// seams has several, and would come apart there: weld it first. The body may be
// split; setBody welds it.
//
// GarmentSkin carries a finer mesh, thickness, seams, zips and all, on the
// simulated sheet.

#ifndef THREEPP_GARMENT_HPP
#define THREEPP_GARMENT_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define THREEPP_GARMENT_SSE
#endif

namespace threepp {

    namespace garment {

        // Four floats; w is free for its owner (an inverse mass, a radius).
        struct alignas(16) V {
            float x = 0, y = 0, z = 0, w = 0;
        };
        inline V operator+(const V& a, const V& b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w}; }
        inline V operator-(const V& a, const V& b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w}; }
        inline V operator*(const V& a, float s) { return {a.x * s, a.y * s, a.z * s, a.w}; }
        inline void add(V& a, const V& b, float s) {
            a.x += b.x * s;
            a.y += b.y * s;
            a.z += b.z * s;
        }
        inline float dot(const V& a, const V& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        inline V cross(const V& a, const V& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x, 0.f}; }
        inline float length(const V& a) { return std::sqrt(dot(a, a)); }
        inline V unit(const V& a) {
            const float l = length(a);
            return l > 1e-12f ? a * (1.f / l) : V{0.f, 1.f, 0.f, 0.f};
        }
        inline V mix(const V& a, const V& b, float t) {
            return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w};
        }
        inline V of(const Vector3& v, float w = 0.f) { return {v.x, v.y, v.z, w}; }

        // The same in one register, for the two loops that take most of the
        // time. cross leaves 0 in w and dot leaves w out, so an inverse mass
        // carried along in w comes through a correction as it was.
#ifdef THREEPP_GARMENT_SSE
        struct F4 {
            __m128 v;
        };
        inline F4 load(const V& a) { return {_mm_load_ps(&a.x)}; }
        inline void store(V& a, const F4& b) { _mm_store_ps(&a.x, b.v); }
        inline F4 operator+(const F4& a, const F4& b) { return {_mm_add_ps(a.v, b.v)}; }
        inline F4 operator-(const F4& a, const F4& b) { return {_mm_sub_ps(a.v, b.v)}; }
        inline F4 operator*(const F4& a, float s) { return {_mm_mul_ps(a.v, _mm_set1_ps(s))}; }
        inline float dot(const F4& a, const F4& b) {
            const __m128 m = _mm_mul_ps(a.v, b.v);
            return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 1, 1, 1))), _mm_movehl_ps(m, m)));
        }
        inline F4 cross(const F4& a, const F4& b) {
            const __m128 p = _mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(3, 0, 2, 1)), q = _mm_shuffle_ps(b.v, b.v, _MM_SHUFFLE(3, 0, 2, 1));
            const __m128 r = _mm_sub_ps(_mm_mul_ps(a.v, q), _mm_mul_ps(p, b.v));
            return {_mm_shuffle_ps(r, r, _MM_SHUFFLE(3, 0, 2, 1))};
        }
        inline F4 flat(const F4& a) { return {_mm_and_ps(a.v, _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)))}; }
        inline float root(float a) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(a))); }
#else
        struct F4 {
            float x, y, z, w;
        };
        inline F4 load(const V& a) { return {a.x, a.y, a.z, a.w}; }
        inline void store(V& a, const F4& b) { a = {b.x, b.y, b.z, b.w}; }
        inline F4 operator+(const F4& a, const F4& b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
        inline F4 operator-(const F4& a, const F4& b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
        inline F4 operator*(const F4& a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
        inline float dot(const F4& a, const F4& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        inline F4 cross(const F4& a, const F4& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x, 0.f}; }
        inline F4 flat(const F4& a) { return {a.x, a.y, a.z, 0.f}; }
        inline float root(float a) { return std::sqrt(a); }
#endif

        // The place on triangle abc nearest to p, as shares of a, b, c
        // (Ericson, Real-Time Collision Detection, 5.1.5).
        inline std::array<float, 3> nearestOn(const V& p, const V& a, const V& b, const V& c) {
            const V ab = b - a, ac = c - a, ap = p - a;
            const float d1 = dot(ab, ap), d2 = dot(ac, ap);
            if (d1 <= 0.f && d2 <= 0.f) return {1.f, 0.f, 0.f};
            const V bp = p - b;
            const float d3 = dot(ab, bp), d4 = dot(ac, bp);
            if (d3 >= 0.f && d4 <= d3) return {0.f, 1.f, 0.f};
            const float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
                const float t = d1 / std::max(d1 - d3, 1e-20f);
                return {1.f - t, t, 0.f};
            }
            const V cp = p - c;
            const float d5 = dot(ab, cp), d6 = dot(ac, cp);
            if (d6 >= 0.f && d5 <= d6) return {0.f, 0.f, 1.f};
            const float vb = d5 * d2 - d1 * d6;
            if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
                const float t = d2 / std::max(d2 - d6, 1e-20f);
                return {1.f - t, 0.f, t};
            }
            const float va = d3 * d6 - d5 * d4;
            if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) {
                const float t = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-20f);
                return {0.f, 1.f - t, t};
            }
            const float s = 1.f / std::max(va + vb + vc, 1e-30f);
            return {va * s, vb * s, vc * s};
        }

        // Points that follow up to four bones each.
        struct Skin {
            std::vector<V> rest;
            std::vector<std::array<int, 4>> bones;
            std::vector<std::array<float, 4>> weights;
        };

        // A bone's world * inverse bind, moved to the solver's origin.
        struct Affine {
            float m[12];
        };

        inline V skinned(const Skin& s, size_t i, const std::vector<Affine>& M) {
            const V& p = s.rest[i];
            V out{0.f, 0.f, 0.f, p.w};
            for (int k = 0; k < 4; ++k) {
                const float w = s.weights[i][k];
                if (w == 0.f) continue;
                const float* m = M[static_cast<size_t>(s.bones[i][k])].m;
                out.x += w * (m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3]);
                out.y += w * (m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7]);
                out.z += w * (m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
            }
            return out;
        }

        // A direction of the bind pose, carried by the same bones.
        inline V turned(const Skin& s, size_t i, const V& n, const std::vector<Affine>& M) {
            V out{};
            for (int k = 0; k < 4; ++k) {
                const float w = s.weights[i][k];
                if (w == 0.f) continue;
                const float* m = M[static_cast<size_t>(s.bones[i][k])].m;
                out.x += w * (m[0] * n.x + m[1] * n.y + m[2] * n.z);
                out.y += w * (m[4] * n.x + m[5] * n.y + m[6] * n.z);
                out.z += w * (m[8] * n.x + m[9] * n.y + m[10] * n.z);
            }
            return unit(out);
        }

        // For each point, the first one at exactly the same place: itself, if it
        // is alone there.
        inline std::vector<unsigned int> firstThere(const std::vector<V>& points) {
            const auto before = [&](unsigned int i, unsigned int j) {
                const V &a = points[i], &b = points[j];
                if (a.x != b.x) return a.x < b.x;
                if (a.y != b.y) return a.y < b.y;
                if (a.z != b.z) return a.z < b.z;
                return i < j;
            };
            std::vector<unsigned int> order(points.size()), first(points.size());
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), before);
            for (size_t k = 0; k < order.size(); ++k) {
                const unsigned int i = order[k];
                first[i] = i;
                if (k == 0) continue;
                const V &a = points[order[k - 1]], &b = points[i];
                if (a.x == b.x && a.y == b.y && a.z == b.z) first[i] = first[order[k - 1]];
            }
            return first;
        }

        inline std::vector<V> places(const std::vector<Vector3>& from, const char* who) {
            std::vector<V> to(from.size());
            for (size_t i = 0; i < from.size(); ++i) {
                to[i] = of(from[i]);
                if (!std::isfinite(to[i].x + to[i].y + to[i].z)) throw std::invalid_argument(std::string(who) + ": position " + std::to_string(i) + " is not finite");
            }
            return to;
        }

    }// namespace garment


    class Garment {

    public:
        struct Params {
            Vector3 gravity{0.f, -9.81f, 0.f};
            // In a sixtieth of a second: a shorter step takes fewer, so the cloth
            // is the same at any frame rate.
            int substeps = 20;
            // A step() longer than this, seconds, is clamped.
            float maxStep = 1.f / 30.f;
            // Mass per area, kg/m2: a lined leather jacket is about 0.9. Read at
            // construction and by setReach.
            float density = 0.9f;
            // m/N; 0 = as stiff as the substeps allow.
            float stretchCompliance = 1e-5f;
            // N m, see STIFFNESS, and how much of a fold's movement dies in
            // the sheet, seconds (a damping force = stiffness * this * rate).
            float bendStiffness = 1e-3f;
            float bendDamping = 0.001f;
            // The share of the rest shape's curvature the sheet springs back to.
            float restBend = 1.f;
            // Distance the sheet's middle keeps from the body, and from other
            // parts of itself.
            float thickness = 0.004f;
            float layer = 0.011f;
            // Coulomb friction against the body and itself.
            float friction = 0.45f;
            // Velocity against the skinned pose lost per second.
            float damping = 3.f;
            // Drag across the sheet: 0.5 * air density * coefficient.
            float drag = 0.7f;
        };

        Params params;

        Garment(const std::vector<Vector3>& positions, const std::vector<unsigned int>& indices)
            : Garment(positions, indices, Params{}) {}

        Garment(const std::vector<Vector3>& positions, const std::vector<unsigned int>& indices, const Params& p)
            : params(p), tris_(indices) {

            const size_t n = positions.size();
            if (n == 0) throw std::invalid_argument("Garment: no particles");
            if (tris_.size() % 3 != 0) throw std::invalid_argument("Garment: index count is not a multiple of 3");
            for (const unsigned int i : tris_) {
                if (i >= n) throw std::invalid_argument("Garment: index out of range");
            }
            skin_.rest = garment::places(positions, "Garment");
            const auto first = garment::firstThere(skin_.rest);
            for (size_t i = 0; i < n; ++i) {
                if (first[i] != i) throw std::invalid_argument("Garment: particles " + std::to_string(first[i]) + " and " + std::to_string(i) + " are at the same place; weld the mesh first");
            }
            skin_.bones.assign(n, {0, 0, 0, 0});
            skin_.weights.assign(n, {1.f, 0.f, 0.f, 0.f});
            area_.assign(n, 0.f);
            for (size_t t = 0; t + 2 < tris_.size(); t += 3) {
                const auto &a = skin_.rest[tris_[t]], &b = skin_.rest[tris_[t + 1]], &c = skin_.rest[tris_[t + 2]];
                const float s = 0.5f * garment::length(garment::cross(b - a, c - a)) / 3.f;
                for (int k = 0; k < 3; ++k) area_[tris_[t + k]] += s;
            }
            reach_.assign(n, 0.05f);
            regions_.assign(n, ~0u);
            x_ = old_ = goal_ = goalWas_ = skin_.rest;
            v_.assign(n, garment::V{});
            normals_.assign(n, garment::V{0.f, 1.f, 0.f, 0.f});
            setWeights();
            build();
        }

        // Four bones and four weights per particle.
        void setSkin(const std::vector<int>& bones, const std::vector<float>& weights) {
            fill(skin_, bones, weights);
            placed_ = false;
        }

        // The body the garment is worn on, in the bind pose, closed or not, its
        // triangles' outer sides counter-clockwise. `regions`, one bit mask per
        // body point, and setRegions' per particle, say what may touch what. A
        // particle is kept out of each part that shares a bit with it, each part
        // on its own: a sleeve out of its arm and out of the hip the arm hangs
        // beside. Where two parts leave no room between them, the lower bit wins.
        void setBody(const std::vector<Vector3>& positions, const std::vector<unsigned int>& indices,
                     const std::vector<int>& bones, const std::vector<float>& weights, const std::vector<std::uint32_t>& regions = {}) {
            if (indices.size() % 3 != 0) throw std::invalid_argument("Garment: the body's index count is not a multiple of 3");
            for (const unsigned int i : indices) {
                if (i >= positions.size()) throw std::invalid_argument("Garment: a body index is out of range");
            }
            if (!regions.empty() && regions.size() != positions.size()) throw std::invalid_argument("Garment: one region mask per body point");
            garment::Skin all;
            all.rest = garment::places(positions, "Garment: the body");
            fill(all, bones, weights);

            // what a texture's seam split is one point again: contact walks from
            // point to point, and would stop at the seam
            const auto first = garment::firstThere(all.rest);
            std::vector<unsigned int> point(first.size());
            body_ = {};
            bodyRegions_.clear();
            for (size_t i = 0; i < first.size(); ++i) {
                const std::uint32_t mask = regions.empty() ? ~0u : regions[i];
                if (first[i] != i) {
                    point[i] = point[first[i]];
                    bodyRegions_[point[i]] |= mask;
                    continue;
                }
                point[i] = static_cast<unsigned int>(body_.rest.size());
                body_.rest.push_back(all.rest[i]);
                body_.bones.push_back(all.bones[i]);
                body_.weights.push_back(all.weights[i]);
                bodyRegions_.push_back(mask);
            }
            bodyTris_.clear();
            for (size_t t = 0; t + 2 < indices.size(); t += 3) {
                const unsigned int c[3] = {point[indices[t]], point[indices[t + 1]], point[indices[t + 2]]};
                if (c[0] != c[1] && c[1] != c[2] && c[2] != c[0]) bodyTris_.insert(bodyTris_.end(), c, c + 3);
            }
            const size_t n = body_.rest.size();
            b_ = bWas_ = bNow_ = body_.rest;
            bn_.assign(n, garment::V{});
            // who is next to whom, and which triangles meet at a point
            std::vector<std::vector<unsigned int>> ring(n), fan(n);
            for (size_t t = 0; t < bodyTris_.size() / 3; ++t) {
                for (int k = 0; k < 3; ++k) {
                    const unsigned int a = bodyTris_[3 * t + k];
                    fan[a].push_back(static_cast<unsigned int>(t));
                    ring[a].push_back(bodyTris_[3 * t + (k + 1) % 3]);
                    ring[a].push_back(bodyTris_[3 * t + (k + 2) % 3]);
                }
            }
            ringAt_.assign(1, 0);
            fanAt_.assign(1, 0);
            ring_.clear();
            fan_.clear();
            for (size_t i = 0; i < n; ++i) {
                auto& r = ring[i];
                std::sort(r.begin(), r.end());
                r.erase(std::unique(r.begin(), r.end()), r.end());
                ring_.insert(ring_.end(), r.begin(), r.end());
                fan_.insert(fan_.end(), fan[i].begin(), fan[i].end());
                ringAt_.push_back(static_cast<unsigned int>(ring_.size()));
                fanAt_.push_back(static_cast<unsigned int>(fan_.size()));
            }
            placed_ = false;
        }

        void setRegions(const std::vector<std::uint32_t>& masks) {
            if (masks.size() != regions_.size()) throw std::invalid_argument("Garment: one region mask per particle");
            regions_ = masks;
            placed_ = false;
        }

        // Lets the pattern out where it is tight as it lies now, as a tailor does
        // at a fitting: what is stretched takes the length it has, at most
        // `most` longer than it was cut. Call it on a garment come to rest.
        void letOut(float most = 0.1f) {
            const auto ease = [&](std::vector<Patch>& all) {
                for (auto& p : all) {
                    for (auto& c : p.stretch) {
                        const float l = garment::length(x_[c.b] - x_[c.a]);
                        const float cut = garment::length(skin_.rest[c.b] - skin_.rest[c.a]);
                        if (l > c.rest) c.rest = std::max(c.rest, std::min(l, cut * (1.f + most)));
                    }
                }
            };
            ease(patches_);
            ease(seams_);
        }

        // Wears the garment in as it lies now: its folds come to rest nearer
        // those it has, all the way at 1, and a length it does not fill is taken
        // in, at most `in` shorter than it was cut. A sleeve cut for an arm held
        // out keeps standing off one that hangs, until it is worn in.
        void wearIn(float folds = 1.f, float in = 0.f) {
            using namespace garment;
            const auto wear = [&](std::vector<Patch>& all) {
                for (auto& p : all) {
                    for (auto& c : p.bend) {
                        Fold f;
                        if (fold(load(x_[c.i[0]]), load(x_[c.i[1]]), load(x_[c.i[2]]), load(x_[c.i[3]]), f)) c.rest += (f.angle - c.rest) * folds;
                    }
                    for (auto& c : p.stretch) {
                        const float l = length(x_[c.b] - x_[c.a]), cut = length(skin_.rest[c.b] - skin_.rest[c.a]);
                        if (l < c.rest) c.rest = std::min(c.rest, std::max(l, cut * (1.f - in)));
                    }
                }
            };
            wear(patches_);
            wear(seams_);
        }

        // How far each particle may be from where skinning puts it, metres.
        // 0 holds it there.
        void setReach(const std::vector<float>& reach) {
            if (reach.size() != reach_.size()) throw std::invalid_argument("Garment: one reach per particle");
            reach_ = reach;
            setWeights();
        }

        // Particles that may lie closer together than `layer`, whatever the
        // rest shape says: one mask per particle, two that share a bit do not
        // push each other.
        void setLayers(const std::vector<std::uint32_t>& masks) {
            if (!masks.empty() && masks.size() != x_.size()) throw std::invalid_argument("Garment: one layer mask per particle");
            layers_ = masks;
        }

        [[nodiscard]] size_t particleCount() const { return x_.size(); }
        [[nodiscard]] size_t stretchCount() const { return stretchCount_; }
        [[nodiscard]] size_t bendCount() const { return bendCount_; }
        [[nodiscard]] size_t patchCount() const { return patches_.size(); }
        [[nodiscard]] size_t touchCount() const { return pairs_.size(); }
        [[nodiscard]] const std::vector<unsigned int>& indices() const { return tris_; }

        // In the solver's own space: add origin() for the world.
        [[nodiscard]] const std::vector<garment::V>& positions() const { return x_; }
        [[nodiscard]] const std::vector<garment::V>& normals() const { return normals_; }
        [[nodiscard]] const std::vector<garment::V>& rest() const { return skin_.rest; }
        [[nodiscard]] const std::vector<garment::V>& bodyPositions() const { return b_; }
        [[nodiscard]] Vector3 origin() const { return {static_cast<float>(origin_[0]), static_cast<float>(origin_[1]), static_cast<float>(origin_[2])}; }

        // Where a particle is in the world.
        [[nodiscard]] Vector3 position(size_t i) const {
            const auto& p = x_.at(i);
            return {static_cast<float>(p.x + origin_[0]), static_cast<float>(p.y + origin_[1]), static_cast<float>(p.z + origin_[2])};
        }

        // Lays the garment where skinning puts it at the next step.
        void reset() { placed_ = false; }

        // Advances by dt. `bones`: each bone's world matrix times its inverse
        // bind matrix, as the renderer's skinning takes them, at the END of the
        // step; within it the pose is carried there from the last one's.
        //
        // A pose farther from the last than anyone moves (kLeap) is a new place:
        // the garment is laid on afresh there, as it is at the first step and
        // after reset(). Give it half a second to settle before it is seen.
        void step(float dt, const std::vector<Matrix4>& bones) {
            using namespace garment;
            if (!(dt > 0.f)) return;
            dt = std::min(dt, params.maxStep);
            const int n = static_cast<int>(x_.size());

            affine(bones);
            auto& threads = ThreadPool::shared();
            goalWas_.swap(goal_);
            bWas_.swap(bNow_);
            threads.parallelFor(0, (n + kRun - 1) / kRun, [&](int r) {
                for (int i = r * kRun; i < std::min(n, (r + 1) * kRun); ++i) {
                    goal_[i] = skinned(skin_, i, bones_);
                    facing_[i] = turned(skin_, i, restNormals_[i], bones_) * side_;
                }
            });
            const int nb = static_cast<int>(body_.rest.size());
            threads.parallelFor(0, (nb + kRun - 1) / kRun, [&](int r) {
                for (int i = r * kRun; i < std::min(nb, (r + 1) * kRun); ++i) bNow_[i] = skinned(body_, i, bones_);
            });

            // a new character, or one set down somewhere else
            bool fresh = false;
            if (placed_) {
                float far = 0.f;
                for (int i = 0; i < n; i += 16) far = std::max(far, length(goal_[i] - goalWas_[i]));
                if (far > kLeap * dt) placed_ = false;
            }
            if (!placed_) {
                goalWas_ = goal_;
                bWas_ = bNow_;
                for (int i = 0; i < n; ++i) {
                    const float w = x_[i].w;
                    x_[i] = goal_[i];
                    x_[i].w = w;
                    v_[i] = V{};
                }
                old_ = x_;
                b_ = bNow_;
                bodyNormals();
                makeContacts();
                placed_ = true;
                fresh = true;
            }

            b_ = bWas_;
            bodyNormals();
            threads.parallelFor(0, (n + kRun - 1) / kRun, [&](int r) {
                for (int i = r * kRun; i < std::min(n, (r + 1) * kRun); ++i) {
                    for (unsigned int k = nearAt_[i]; k < nearAt_[i + 1]; ++k) findNear(i, near_[k]);
                }
            });
            sheetNormals();
            findPairs(dt);
            if (fresh) findSide();

            const int steps = std::max(1, static_cast<int>(std::lround(params.substeps * dt * 60.f)));
            const float h = dt / static_cast<float>(steps);
            for (int s = 0; s < steps; ++s) substep(static_cast<float>(s) / steps, static_cast<float>(s + 1) / steps, h);
            b_ = bNow_;
            sheetNormals();
        }

        // The same from a skeleton whose bones' world matrices are current.
        void step(float dt, const Skeleton& skeleton) {
            if (skeleton.boneInverses.size() < skeleton.bones.size()) throw std::invalid_argument("Garment: the skeleton has no inverse for a bone");
            matrices_.resize(skeleton.bones.size());
            for (size_t i = 0; i < matrices_.size(); ++i) {
                if (skeleton.bones[i]) matrices_[i].multiplyMatrices(*skeleton.bones[i]->matrixWorld, skeleton.boneInverses[i]);
                else
                    matrices_[i].identity();
            }
            step(dt, matrices_);
        }

    private:
        static constexpr int kRun = 256;        // particles a thread takes at a time
        static constexpr int kPatch = 250;      // particles in a patch, about
        static constexpr float kAcross = -0.25f;// a contact's normal this much against the side a particle faces: it came through
        static constexpr float kLost = 0.016f;  // metres deep in one body part, with another to hold it: this one lets go
        static constexpr float kBack = 0.1f;    // share of the way back out of a limb it came through, in one substep
        static constexpr float kDraw = 0.3f;    // share of what is beyond its reach, in one substep
        static constexpr float kLeap = 60.f;    // m/s: a pose that moved faster than this is a new place, not a movement
        static constexpr float kOrigin = 8.f;   // metres the character may walk from the solver's origin before it follows

        struct Stretch {
            unsigned int a, b;
            float rest;
        };
        struct Bend {
            unsigned int i[4];// the edge's ends, then the two points across it
            float rest, soft; // the fold in the rest shape; 1 / (its stiffness per unit of bendStiffness)
        };
        // The fold over an edge, 0 when flat, twice the sine of half its angle,
        // and how it changes as its four points move.
        struct Fold {
            float angle;
            garment::F4 g[4];
        };
        static bool fold(const garment::F4& x0, const garment::F4& x1, const garment::F4& x2, const garment::F4& x3, Fold& f) {
            using namespace garment;
            const F4 e = x1 - x0, a = x2 - x0, b = x3 - x0;
            const F4 n0 = cross(e, a), n1 = cross(b, e);
            const float l2 = dot(e, e), q0 = dot(n0, n0), q1 = dot(n1, n1);
            if (l2 < 1e-14f || q0 < 1e-20f || q1 < 1e-20f) return false;
            const float l = root(l2), i0 = 1.f / q0, i1 = 1.f / q1, both = root(i0 * i1);
            const float cosine = dot(n0, n1) * both;
            // plus: it opens towards the normals
            const float sine = dot(cross(n0, n1), e) * both / l;
            f.angle = sine / root(std::max(0.5f * (1.f + cosine), 1e-3f));
            f.g[2] = n0 * (-l * i0);
            f.g[3] = n1 * (-l * i1);
            const float t0 = dot(a, e) / l2, t1 = dot(b, e) / l2;
            f.g[0] = f.g[2] * (t0 - 1.f) + f.g[3] * (t1 - 1.f);
            f.g[1] = f.g[2] * -t0 + f.g[3] * -t1;
            return true;
        }
        struct Near {
            std::uint32_t mine = ~0u;     // the part of the body it is about
            int at = -1;                  // the body point the search starts from
            unsigned int i[3] = {0, 0, 0};// the triangle nearest to it
            float b[3] = {1.f, 0.f, 0.f};
            bool close = false;
        };
        struct Pair {
            unsigned int a, b;
            float apart;
        };
        struct Patch {
            std::vector<Stretch> stretch;
            std::vector<Bend> bend;
        };

        garment::Skin skin_, body_;
        std::vector<unsigned int> tris_, bodyTris_, ring_, fan_, ringAt_, fanAt_;
        std::vector<std::uint32_t> regions_, bodyRegions_, layers_;
        std::vector<float> area_, reach_;
        // the sheet; w of x_: inverse mass
        std::vector<garment::V> x_, old_, v_, normals_, goal_, goalWas_;
        // the body: now within the step, at its start and end, its normals
        std::vector<garment::V> b_, bWas_, bNow_, bn_;
        std::vector<garment::Affine> bones_;
        std::vector<Matrix4> matrices_;
        std::vector<Near> near_;
        std::vector<unsigned int> nearAt_;
        std::vector<Pair> pairs_;
        std::vector<Patch> patches_;
        // constraints between patches, and the rounds they are solved in
        std::vector<Patch> seams_;
        std::vector<std::pair<int, int>> rounds_;
        std::vector<std::vector<unsigned int>> fanOf_;
        std::vector<unsigned int> sheetFanAt_, sheetFan_;
        std::vector<garment::V> faceNormals_;
        // self-contact's grid
        std::vector<unsigned int> cellAt_, cellOf_, sorted_;
        std::vector<std::vector<Pair>> found_;
        size_t stretchCount_ = 0, bendCount_ = 0;
        // how the sheet looks in the bind pose, and where that is now
        std::vector<garment::V> restNormals_, facing_;
        float side_ = 1.f;
        std::array<double, 3> origin_{0., 0., 0.};
        bool placed_ = false;

        static void fill(garment::Skin& s, const std::vector<int>& bones, const std::vector<float>& weights) {
            const size_t n = s.rest.size();
            if (bones.size() != 4 * n || weights.size() != 4 * n) throw std::invalid_argument("Garment: four bones and four weights per point");
            s.bones.resize(n);
            s.weights.resize(n);
            for (size_t i = 0; i < n; ++i) {
                float sum = 0.f;
                for (int k = 0; k < 4; ++k) {
                    if (bones[4 * i + k] < 0) throw std::invalid_argument("Garment: a bone's number is negative");
                    sum += weights[4 * i + k];
                }
                for (int k = 0; k < 4; ++k) {
                    s.bones[i][k] = bones[4 * i + k];
                    s.weights[i][k] = sum > 0.f ? weights[4 * i + k] / sum : (k == 0 ? 1.f : 0.f);
                }
            }
        }

        void setWeights() {
            for (size_t i = 0; i < x_.size(); ++i) {
                const float m = params.density * area_[i];
                x_[i].w = reach_[i] > 0.f && m > 0.f ? 1.f / m : 0.f;
            }
        }

        // ── Building ─────────────────────────────────────────────────────

        void build() {
            using namespace garment;
            const auto& X = skin_.rest;
            const size_t n = X.size();

            restNormals_.assign(n, V{});
            for (size_t t = 0; t + 2 < tris_.size(); t += 3) {
                const V f = cross(X[tris_[t + 1]] - X[tris_[t]], X[tris_[t + 2]] - X[tris_[t]]);
                for (int k = 0; k < 3; ++k) add(restNormals_[tris_[t + k]], f, 1.f);
            }
            for (auto& v : restNormals_) v = unit(v);
            facing_ = restNormals_;

            // patches: the sheet halved across its longest side, again and again
            std::vector<unsigned int> order(n);
            std::iota(order.begin(), order.end(), 0u);
            std::vector<int> patchOf(n, 0);
            std::vector<std::pair<size_t, size_t>> todo{{0, n}};
            int count = 0;
            while (!todo.empty()) {
                const auto [lo, hi] = todo.back();
                todo.pop_back();
                if (hi - lo <= static_cast<size_t>(kPatch)) {
                    for (size_t k = lo; k < hi; ++k) patchOf[order[k]] = count;
                    ++count;
                    continue;
                }
                V a = X[order[lo]], b = a;
                for (size_t k = lo; k < hi; ++k) {
                    const V& p = X[order[k]];
                    a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z), 0.f};
                    b = {std::max(b.x, p.x), std::max(b.y, p.y), std::max(b.z, p.z), 0.f};
                }
                const V d = b - a;
                const int axis = d.x >= d.y && d.x >= d.z ? 0 : (d.y >= d.z ? 1 : 2);
                const auto at = [&](unsigned int i) { return axis == 0 ? X[i].x : axis == 1 ? X[i].y
                                                                                            : X[i].z; };
                const size_t mid = (lo + hi) / 2;
                std::nth_element(order.begin() + lo, order.begin() + mid, order.begin() + hi, [&](unsigned int i, unsigned int j) { return at(i) != at(j) ? at(i) < at(j) : i < j; });
                todo.emplace_back(lo, mid);
                todo.emplace_back(mid, hi);
            }
            patches_.assign(static_cast<size_t>(std::max(count, 1)), {});

            std::unordered_map<std::uint64_t, int> seamOf;
            std::vector<std::vector<int>> touches;
            const auto home = [&](const unsigned int* v, int k) -> Patch& {
                int p[4], m = 0;
                for (int j = 0; j < k; ++j) {
                    const int q = patchOf[v[j]];
                    if (std::find(p, p + m, q) == p + m) p[m++] = q;
                }
                if (m == 1) return patches_[static_cast<size_t>(p[0])];
                std::sort(p, p + m);
                std::uint64_t key = 0;
                for (int j = 0; j < m; ++j) key = (key << 16) | static_cast<std::uint64_t>(p[j] + 1);
                const auto [it, fresh] = seamOf.emplace(key, static_cast<int>(seams_.size()));
                if (fresh) {
                    seams_.emplace_back();
                    touches.emplace_back(p, p + m);
                }
                return seams_[static_cast<size_t>(it->second)];
            };

            // an edge's two triangles give a stretch and a bend
            struct Edge {
                unsigned int a, b, opposite;
                int uses;
            };
            std::unordered_map<std::uint64_t, size_t> edgeOf;
            std::vector<Edge> edges;
            for (size_t t = 0; t + 2 < tris_.size(); t += 3) {
                for (int e = 0; e < 3; ++e) {
                    unsigned int a = tris_[t + e], b = tris_[t + (e + 1) % 3];
                    const unsigned int c = tris_[t + (e + 2) % 3];
                    if (a == b) continue;
                    const std::uint64_t key = (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
                    const auto [it, fresh] = edgeOf.emplace(key, edges.size());
                    if (fresh) {
                        edges.push_back({a, b, c, 1});
                        const unsigned int v[2] = {a, b};
                        home(v, 2).stretch.push_back({a, b, length(X[a] - X[b])});
                        ++stretchCount_;
                        continue;
                    }
                    Edge& s = edges[it->second];
                    if (++s.uses != 2 || s.opposite == c) continue;
                    Bend q{};
                    q.i[0] = s.a;
                    q.i[1] = s.b;
                    q.i[2] = s.opposite;
                    q.i[3] = c;
                    const V along = X[s.b] - X[s.a];
                    const float A = 0.5f * (length(cross(along, X[s.opposite] - X[s.a])) + length(cross(along, X[c] - X[s.a])));
                    Fold f;
                    if (!(A > 1e-10f) || !fold(load(X[s.a]), load(X[s.b]), load(X[s.opposite]), load(X[c]), f)) continue;
                    q.rest = f.angle;
                    q.soft = A / (3.f * dot(along, along));
                    home(q.i, 4).bend.push_back(q);
                    ++bendCount_;
                }
            }

            // rounds: no patch twice in one
            std::vector<int> round(seams_.size(), -1);
            std::vector<size_t> bySize(seams_.size());
            std::iota(bySize.begin(), bySize.end(), size_t{0});
            std::stable_sort(bySize.begin(), bySize.end(), [&](size_t i, size_t j) { return seams_[i].stretch.size() + seams_[i].bend.size() > seams_[j].stretch.size() + seams_[j].bend.size(); });
            std::vector<std::vector<char>> busy;
            for (const size_t s : bySize) {
                size_t r = 0;
                for (;; ++r) {
                    if (r == busy.size()) busy.emplace_back(patches_.size(), 0);
                    if (std::none_of(touches[s].begin(), touches[s].end(), [&](int p) { return busy[r][static_cast<size_t>(p)] != 0; })) break;
                }
                for (const int p : touches[s]) busy[r][static_cast<size_t>(p)] = 1;
                round[s] = static_cast<int>(r);
            }
            std::vector<Patch> sorted;
            rounds_.clear();
            for (size_t r = 0; r < busy.size(); ++r) {
                const int from = static_cast<int>(sorted.size());
                for (size_t s = 0; s < seams_.size(); ++s) {
                    if (round[s] == static_cast<int>(r)) sorted.push_back(std::move(seams_[s]));
                }
                rounds_.emplace_back(from, static_cast<int>(sorted.size()));
            }
            seams_ = std::move(sorted);

            // which triangles meet at a particle, for the normals
            std::vector<unsigned int> uses(n + 1, 0);
            for (const unsigned int i : tris_) ++uses[i + 1];
            std::partial_sum(uses.begin(), uses.end(), uses.begin());
            sheetFanAt_ = uses;
            sheetFan_.resize(tris_.size());
            for (size_t k = 0; k < tris_.size(); ++k) sheetFan_[uses[tris_[k]]++] = static_cast<unsigned int>(k / 3);
            faceNormals_.resize(tris_.size() / 3);
        }

        // ── A step ───────────────────────────────────────────────────────

        void affine(const std::vector<Matrix4>& bones) {
            int most = 0;
            for (const auto* s : {&skin_, &body_}) {
                for (const auto& b : s->bones) most = std::max({most, b[0], b[1], b[2], b[3]});
            }
            if (static_cast<size_t>(most) >= bones.size()) throw std::invalid_argument("Garment: a bone's matrix is missing");
            for (const auto& b : bones) {
                float sum = 0.f;
                for (const float e : b.elements) sum += e;
                if (!std::isfinite(sum)) throw std::invalid_argument("Garment: a bone's matrix is not finite");
            }
            // the origin follows the character in whole metres
            const auto& r = skin_.rest[0];
            double at[3];
            for (int a = 0; a < 3; ++a) {
                at[a] = 0.;
                for (int k = 0; k < 4; ++k) {
                    const auto& e = bones[static_cast<size_t>(skin_.bones[0][k])].elements;
                    at[a] += skin_.weights[0][k] * (double(e[a]) * r.x + double(e[4 + a]) * r.y + double(e[8 + a]) * r.z + double(e[12 + a]));
                }
            }
            if (std::max({std::abs(at[0] - origin_[0]), std::abs(at[1] - origin_[1]), std::abs(at[2] - origin_[2])}) > kOrigin) {
                garment::V d{};
                const double to[3] = {std::round(at[0]), std::round(at[1]), std::round(at[2])};
                d.x = static_cast<float>(origin_[0] - to[0]);
                d.y = static_cast<float>(origin_[1] - to[1]);
                d.z = static_cast<float>(origin_[2] - to[2]);
                for (auto* a : {&x_, &old_, &goal_, &goalWas_, &b_, &bWas_, &bNow_}) {
                    for (auto& p : *a) garment::add(p, d, 1.f);
                }
                for (int a = 0; a < 3; ++a) origin_[a] = to[a];
            }
            bones_.resize(bones.size());
            for (size_t i = 0; i < bones.size(); ++i) {
                const auto& e = bones[i].elements;
                for (int row = 0; row < 3; ++row) {
                    for (int c = 0; c < 3; ++c) bones_[i].m[4 * row + c] = static_cast<float>(e[4 * c + row]);
                    bones_[i].m[4 * row + 3] = static_cast<float>(double(e[12 + row]) - origin_[row]);
                }
            }
        }

        void bodyNormals() {
            using namespace garment;
            std::fill(bn_.begin(), bn_.end(), V{});
            for (size_t t = 0; t + 2 < bodyTris_.size(); t += 3) {
                const unsigned int i = bodyTris_[t], j = bodyTris_[t + 1], k = bodyTris_[t + 2];
                const V f = cross(b_[j] - b_[i], b_[k] - b_[i]);
                add(bn_[i], f, 1.f);
                add(bn_[j], f, 1.f);
                add(bn_[k], f, 1.f);
            }
            for (auto& v : bn_) v = unit(v);
        }

        void sheetNormals() {
            using namespace garment;
            auto& threads = ThreadPool::shared();
            const int nt = static_cast<int>(faceNormals_.size()), n = static_cast<int>(x_.size());
            threads.parallelFor(0, (nt + 2 * kRun - 1) / (2 * kRun), [&](int r) {
                for (int t = 2 * r * kRun; t < std::min(nt, 2 * (r + 1) * kRun); ++t) {
                    const V& a = x_[tris_[3 * t]];
                    faceNormals_[t] = cross(x_[tris_[3 * t + 1]] - a, x_[tris_[3 * t + 2]] - a);
                }
            });
            threads.parallelFor(0, (n + kRun - 1) / kRun, [&](int r) {
                for (int i = r * kRun; i < std::min(n, (r + 1) * kRun); ++i) {
                    V s{};
                    for (unsigned int k = sheetFanAt_[i]; k < sheetFanAt_[i + 1]; ++k) add(s, faceNormals_[sheetFan_[k]], 1.f);
                    normals_[i] = unit(s);
                }
            });
        }

        // Which side of the sheet is the one away from the body: its triangles
        // may be wound either way.
        void findSide() {
            using namespace garment;
            float sum = 0.f;
            for (size_t i = 0; i < x_.size(); ++i) {
                for (unsigned int k = nearAt_[i]; k < nearAt_[i + 1]; ++k) {
                    const Near& c = near_[k];
                    if (!c.close) continue;
                    V m{};
                    for (int j = 0; j < 3; ++j) add(m, bn_[c.i[j]], c.b[j]);
                    sum += dot(unit(m), normals_[i]);
                }
            }
            const float side = sum < 0.f ? -1.f : 1.f;
            if (side != side_) {
                for (auto& f : facing_) f = f * -1.f;
            }
            side_ = side;
        }

        // One contact for each part of the body a particle may touch, the one
        // that wins last.
        void makeContacts() {
            std::uint32_t there = 0;
            for (const auto m : bodyRegions_) there |= m;
            near_.clear();
            nearAt_.assign(1, 0u);
            for (const auto m : regions_) {
                if (m == ~0u) {
                    near_.emplace_back();
                } else {
                    for (int bit = 31; bit >= 0; --bit) {
                        if (!(m & there & (1u << bit))) continue;
                        near_.emplace_back();
                        near_.back().mine = 1u << bit;
                    }
                }
                nearAt_.push_back(static_cast<unsigned int>(near_.size()));
            }
        }

        // The body point nearest to a particle, walked to from the last one.
        void findNear(int i, Near& q) {
            using namespace garment;
            q.close = false;
            if (x_[i].w == 0.f || b_.empty()) return;
            const V& p = x_[i];
            const auto d2 = [&](unsigned int k) { const V d = b_[k] - p; return dot(d, d); };
            const std::uint32_t mine = q.mine;
            float best = std::numeric_limits<float>::max();
            if (q.at < 0) {
                for (size_t k = 0; k < b_.size(); ++k) {
                    if (!(bodyRegions_[k] & mine) || fanAt_[k] == fanAt_[k + 1]) continue;
                    const float d = d2(static_cast<unsigned int>(k));
                    if (d < best) {
                        best = d;
                        q.at = static_cast<int>(k);
                    }
                }
                if (q.at < 0) return;
            } else {
                best = d2(static_cast<unsigned int>(q.at));
            }
            for (int walk = 0; walk < 64; ++walk) {
                int to = -1;
                for (unsigned int k = ringAt_[q.at]; k < ringAt_[q.at + 1]; ++k) {
                    if (!(bodyRegions_[ring_[k]] & mine)) continue;
                    const float d = d2(ring_[k]);
                    if (d < best) {
                        best = d;
                        to = static_cast<int>(ring_[k]);
                    }
                }
                if (to < 0) break;
                q.at = to;
            }
            if (best > 0.12f * 0.12f) return;
            best = std::numeric_limits<float>::max();
            const auto look = [&](unsigned int t) {
                const unsigned int* c = &bodyTris_[3 * t];
                const auto b = nearestOn(p, b_[c[0]], b_[c[1]], b_[c[2]]);
                V at = b_[c[0]] * b[0];
                add(at, b_[c[1]], b[1]);
                add(at, b_[c[2]], b[2]);
                const V d = p - at;
                const float l = dot(d, d);
                if (l < best) {
                    best = l;
                    for (int k = 0; k < 3; ++k) {
                        q.i[k] = c[k];
                        q.b[k] = b[k];
                    }
                }
            };
            for (unsigned int k = fanAt_[q.at]; k < fanAt_[q.at + 1]; ++k) look(fan_[k]);
            q.close = true;
        }

        // Particles that could touch within this step though the sheet does not
        // join them.
        void findPairs(float dt) {
            using namespace garment;
            pairs_.clear();
            const float r = params.layer;
            if (!(r > 0.f)) return;
            const int n = static_cast<int>(x_.size());
            const float margin = std::min(0.6f * r, 0.5f * dt), cell = r + margin;
            const unsigned int mask = 8191u;
            const auto key = [&](int a, int b, int c) { return (static_cast<unsigned int>(a) * 73856093u ^ static_cast<unsigned int>(b) * 19349663u ^ static_cast<unsigned int>(c) * 83492791u) & mask; };
            const auto at = [&](float v) { return static_cast<int>(std::floor(v / cell)); };
            cellOf_.resize(n);
            cellAt_.assign(mask + 2, 0);
            for (int i = 0; i < n; ++i) {
                cellOf_[i] = key(at(x_[i].x), at(x_[i].y), at(x_[i].z));
                ++cellAt_[cellOf_[i] + 1];
            }
            std::partial_sum(cellAt_.begin(), cellAt_.end(), cellAt_.begin());
            sorted_.resize(n);
            {
                auto fillAt = cellAt_;
                for (int i = 0; i < n; ++i) sorted_[fillAt[cellOf_[i]]++] = static_cast<unsigned int>(i);
            }
            const int runs = (n + kRun - 1) / kRun;
            found_.resize(static_cast<size_t>(runs));
            ThreadPool::shared().parallelFor(0, runs, [&](int run) {
                auto& out = found_[static_cast<size_t>(run)];
                out.clear();
                for (int i = run * kRun; i < std::min(n, (run + 1) * kRun); ++i) {
                    const V& p = x_[i];
                    const int a = at(p.x), b = at(p.y), c = at(p.z);
                    unsigned int seen[27];
                    int m = 0;
                    for (int k = 0; k < 27; ++k) {
                        const unsigned int h = key(a + k % 3 - 1, b + k / 3 % 3 - 1, c + k / 9 - 1);
                        if (std::find(seen, seen + m, h) == seen + m) seen[m++] = h;
                    }
                    for (int k = 0; k < m; ++k) {
                        for (unsigned int e = cellAt_[seen[k]]; e < cellAt_[seen[k] + 1]; ++e) {
                            const unsigned int j = sorted_[e];
                            if (static_cast<int>(j) <= i || (p.w == 0.f && x_[j].w == 0.f)) continue;
                            if (!layers_.empty() && (layers_[i] & layers_[j])) continue;
                            const V d = x_[j] - p;
                            if (dot(d, d) > cell * cell) continue;
                            // as close in the sheet itself: neighbours
                            const V q = skin_.rest[j] - skin_.rest[i];
                            const float was = length(q);
                            if (was < 2.2f * r) continue;
                            out.push_back({static_cast<unsigned int>(i), j, r});
                        }
                    }
                }
            });
            for (const auto& f : found_) pairs_.insert(pairs_.end(), f.begin(), f.end());
        }

        void solve(const Patch& p, float h) {
            using namespace garment;
            const float h2 = h * h;
            const float soft = std::max(0.f, params.stretchCompliance) / h2;
            V* const x = x_.data();
            const V* const was = old_.data();
            const float stiff = params.bendStiffness;
            // XPBD's compliance with its damping (Macklin et al. 2016, eq. 26)
            const float g = params.bendDamping / h, back = stiff > 0.f ? 1.f / (stiff * h2) : 0.f;
            if (stiff > 0.f)
                for (const Bend& c : p.bend) {
                    const float w0 = x[c.i[0]].w, w1 = x[c.i[1]].w, w2 = x[c.i[2]].w, w3 = x[c.i[3]].w;
                    const F4 x0 = load(x[c.i[0]]), x1 = load(x[c.i[1]]), x2 = load(x[c.i[2]]), x3 = load(x[c.i[3]]);
                    Fold f;
                    if (!fold(x0, x1, x2, x3, f)) continue;
                    const float w = w0 * dot(f.g[0], f.g[0]) + w1 * dot(f.g[1], f.g[1]) + w2 * dot(f.g[2], f.g[2]) + w3 * dot(f.g[3], f.g[3]);
                    if (w == 0.f) continue;
                    const float moved = dot(f.g[0], x0 - load(was[c.i[0]])) + dot(f.g[1], x1 - load(was[c.i[1]])) + dot(f.g[2], x2 - load(was[c.i[2]])) + dot(f.g[3], x3 - load(was[c.i[3]]));
                    const float s = -((f.angle - c.rest * params.restBend) + g * moved) / ((1.f + g) * w + c.soft * back);
                    store(x[c.i[0]], x0 + f.g[0] * (s * w0));
                    store(x[c.i[1]], x1 + f.g[1] * (s * w1));
                    store(x[c.i[2]], x2 + f.g[2] * (s * w2));
                    store(x[c.i[3]], x3 + f.g[3] * (s * w3));
                }
            // lengths after folds: they have the last word
            for (const Stretch& c : p.stretch) {
                const float wa = x[c.a].w, wb = x[c.b].w, w = wa + wb;
                if (w == 0.f) continue;
                const F4 a = load(x[c.a]), b = load(x[c.b]), d = flat(b - a);
                const float l = root(dot(d, d));
                if (l < 1e-9f) continue;
                const float s = (l - c.rest) / ((w + soft) * l);
                store(x[c.a], a + d * (wa * s));
                store(x[c.b], b - d * (wb * s));
            }
        }

        void substep(float t0, float t1, float h) {
            using namespace garment;
            auto& threads = ThreadPool::shared();
            const int n = static_cast<int>(x_.size());
            const int runs = (n + kRun - 1) / kRun;
            const V g = of(params.gravity);

            threads.parallelFor(0, runs, [&](int r) {
                for (int i = r * kRun; i < std::min(n, (r + 1) * kRun); ++i) {
                    old_[i] = x_[i];
                    if (x_[i].w == 0.f) {
                        const V q = mix(goalWas_[i], goal_[i], t1);
                        x_[i] = {q.x, q.y, q.z, 0.f};
                        continue;
                    }
                    // drag across the sheet, kept from turning it round
                    const float vn = dot(v_[i], normals_[i]);
                    const float push = std::min(params.drag * area_[i] * std::abs(vn) * x_[i].w * h, 0.5f);
                    add(v_[i], normals_[i], -vn * push);
                    add(v_[i], g, h);
                    add(x_[i], v_[i], h);
                }
            });

            threads.parallelFor(0, static_cast<int>(patches_.size()), [&](int p) { solve(patches_[p], h); });
            for (const auto& [lo, hi] : rounds_) {
                threads.parallelFor(lo, hi, [&](int p) { solve(seams_[p], h); });
            }

            for (const Pair& c : pairs_) {
                V &a = x_[c.a], &b = x_[c.b];
                const float w = a.w + b.w;
                const V d = b - a;
                const float l2 = dot(d, d);
                if (l2 >= c.apart * c.apart || w == 0.f) continue;
                const float l = std::sqrt(l2);
                if (l < 1e-7f) continue;
                const V m = d * (1.f / l);
                const float s = (c.apart - l) / w;
                add(a, m, -a.w * s);
                add(b, m, b.w * s);
                // friction: what they slid past each other in this substep
                V slip = (b - old_[c.b]) - (a - old_[c.a]);
                add(slip, m, -dot(slip, m));
                const float q = length(slip);
                if (q < 1e-9f) continue;
                const float k = std::min(1.f, params.friction * (c.apart - l) / q) / w;
                add(a, slip, a.w * k);
                add(b, slip, -b.w * k);
            }

            const float keep = std::exp(-std::max(0.f, params.damping) * h);
            threads.parallelFor(0, runs, [&](int r) {
                for (int i = r * kRun; i < std::min(n, (r + 1) * kRun); ++i) {
                    V& x = x_[i];
                    if (x.w == 0.f) {
                        v_[i] = (x - old_[i]) * (1.f / h);
                        continue;
                    }
                    // no farther from the pose than it may be: drawn back, not
                    // snapped, so that the sheet round it can follow
                    const V q = mix(goalWas_[i], goal_[i], t1);
                    const V away = x - q;
                    const float l = length(away);
                    if (l > reach_[i]) add(x, away, kDraw * (reach_[i] / l - 1.f));

                    const V free = x;
                    for (unsigned int e = nearAt_[i]; e < nearAt_[i + 1]; ++e) {
                        const Near& c = near_[e];
                        if (!c.close) continue;
                        V at{}, was{}, m{};
                        for (int k = 0; k < 3; ++k) {
                            const unsigned int j = c.i[k];
                            add(at, mix(bWas_[j], bNow_[j], t1), c.b[k]);
                            add(was, mix(bWas_[j], bNow_[j], t0), c.b[k]);
                            add(m, bn_[j], c.b[k]);
                        }
                        m = unit(m);
                        float deep = params.thickness - dot(x - at, m);
                        if (!(deep > 0.f)) continue;
                        // it has come through a limb, out of a bent elbow say:
                        // not held there, but let back to the side it is from
                        if (dot(m, facing_[i]) < kAcross) {
                            add(x, q - x, kBack);
                            continue;
                        }
                        // two parts in each other, a forearm on a thigh: a push out
                        // of this one would only take the sleeve off its arm
                        if (e + 1 < nearAt_[i + 1] && deep > kLost) continue;
                        // pushed into this part by another: the other gives way
                        x = free;
                        deep = params.thickness - dot(x - at, m);
                        if (deep > 0.f) add(x, m, deep);
                        V slip = (x - old_[i]) - (at - was);
                        add(slip, m, -dot(slip, m));
                        const float s = length(slip);
                        if (deep > 0.f && s > 1e-9f) add(x, slip, -std::min(1.f, params.friction * deep / s));
                    }
                    const V with = (goal_[i] - goalWas_[i]) * ((t1 - t0) / h);
                    const V own = (x - old_[i]) * (1.f / h);
                    v_[i] = with + (own - with) * keep;
                }
            });
        }
    };


    // A finer mesh carried by a garment: each vertex keeps its place over the
    // triangle of the sheet nearest to it in the bind pose, and turns with it.
    // The sheet is taken as the smooth surface its normals tell of (Boubekeur
    // and Alexa, "Phong Tessellation", 2008), so its triangles do not show.
    class GarmentSkin {

    public:
        GarmentSkin(const Garment& garment, const std::vector<Vector3>& positions, const std::vector<Vector3>& normals) {
            using namespace garment;
            const auto& X = garment.rest();
            const auto& T = garment.indices();
            if (positions.size() != normals.size()) throw std::invalid_argument("GarmentSkin: one normal per position");
            if (T.empty()) throw std::invalid_argument("GarmentSkin: the garment has no triangles");
            const auto P = places(positions, "GarmentSkin");
            tris_ = T;
            particles_ = X.size();
            std::vector<V> N(X.size());
            for (size_t t = 0; t + 2 < T.size(); t += 3) {
                const V f = cross(X[T[t + 1]] - X[T[t]], X[T[t + 2]] - X[T[t]]);
                for (int k = 0; k < 3; ++k) add(N[T[t + k]], f, 1.f);
            }
            for (auto& v : N) v = unit(v);

            // the sheet's triangles in a grid, by their middles
            float size = 0.f;
            for (size_t t = 0; t + 2 < T.size(); t += 3) {
                for (int k = 0; k < 3; ++k) size = std::max(size, length(X[T[t + k]] - X[T[t + (k + 1) % 3]]));
            }
            const float cell = std::max(size, 1e-4f);
            const auto at = [&](float v) { return static_cast<std::int64_t>(std::floor(v / cell)) + (1 << 20); };
            const auto key = [](std::int64_t a, std::int64_t b, std::int64_t c) { return static_cast<std::uint64_t>((a << 42) | (b << 21) | c); };
            std::unordered_map<std::uint64_t, std::vector<unsigned int>> cells;
            for (size_t t = 0; t < T.size() / 3; ++t) {
                const V m = (X[T[3 * t]] + X[T[3 * t + 1]] + X[T[3 * t + 2]]) * (1.f / 3.f);
                cells[key(at(m.x), at(m.y), at(m.z))].push_back(static_cast<unsigned int>(t));
            }

            points_.resize(positions.size());
            ThreadPool::shared().parallelFor(0, static_cast<int>(positions.size()), [&](int i) {
                const V p = P[i], n = of(normals[i]);
                float best = std::numeric_limits<float>::max();
                Point& q = points_[i];
                const auto look = [&](unsigned int t) {
                    const V &a = X[T[3 * t]], &b = X[T[3 * t + 1]], &c = X[T[3 * t + 2]];
                    const auto s = nearestOn(p, a, b, c);
                    const V d = p - (a * s[0] + b * s[1] + c * s[2]);
                    const float l = dot(d, d);
                    if (l < best) {
                        best = l;
                        q.tri = t;
                        q.b = s;
                    }
                };
                const auto a = at(p.x), b = at(p.y), c = at(p.z);
                for (std::int64_t r = 1; r < 12; ++r) {
                    for (auto x = a - r; x <= a + r; ++x)
                        for (auto y = b - r; y <= b + r; ++y)
                            for (auto z = c - r; z <= c + r; ++z) {
                                if (r > 1 && std::max({std::abs(x - a), std::abs(y - b), std::abs(z - c)}) < r) continue;
                                const auto it = cells.find(key(x, y, z));
                                if (it == cells.end()) continue;
                                for (const unsigned int t : it->second) look(t);
                            }
                    // nothing farther out can be nearer
                    if (best < static_cast<float>((r - 1) * (r - 1)) * cell * cell) break;
                }
                if (best == std::numeric_limits<float>::max()) {
                    for (size_t t = 0; t < T.size() / 3; ++t) look(static_cast<unsigned int>(t));
                }
                V on, f[3];
                frame(X, N, q, on, f);
                const V d = p - on;
                for (int k = 0; k < 3; ++k) {
                    q.off[k] = dot(d, f[k]);
                    q.n[k] = dot(n, f[k]);
                }
            });
        }

        [[nodiscard]] size_t size() const { return points_.size(); }
        // The sheet's triangle a vertex hangs on.
        [[nodiscard]] unsigned int triangleOf(size_t i) const { return points_.at(i).tri; }

        // Writes places and normals, three floats each, `shift` taken off the
        // places (the mesh's own position in the world).
        void write(const Garment& garment, float* positions, float* normals, const Vector3& shift = {}) const {
            using namespace garment;
            if (garment.particleCount() != particles_) throw std::invalid_argument("GarmentSkin: not the garment it was made for");
            const auto& X = garment.positions();
            const auto& N = garment.normals();
            const Vector3 o = garment.origin();
            const V to{o.x - shift.x, o.y - shift.y, o.z - shift.z, 0.f};
            const int n = static_cast<int>(points_.size());
            ThreadPool::shared().parallelFor(0, (n + 511) / 512, [&](int r) {
                for (int i = r * 512; i < std::min(n, (r + 1) * 512); ++i) {
                    const Point& q = points_[i];
                    V on, f[3], m{};
                    frame(X, N, q, on, f);
                    for (int k = 0; k < 3; ++k) {
                        add(on, f[k], q.off[k]);
                        add(m, f[k], q.n[k]);
                    }
                    positions[3 * i] = on.x + to.x;
                    positions[3 * i + 1] = on.y + to.y;
                    positions[3 * i + 2] = on.z + to.z;
                    normals[3 * i] = m.x;
                    normals[3 * i + 1] = m.y;
                    normals[3 * i + 2] = m.z;
                }
            });
        }

        // Into the geometry that is drawn: one vertex for each position given, in
        // that order. Its bounds follow, for culling and ray tracing.
        void write(const Garment& garment, BufferGeometry& geometry, const Vector3& shift = {}) const {
            auto* position = geometry.getAttribute<float>("position");
            auto* normal = geometry.getAttribute<float>("normal");
            const auto fits = [&](const TypedBufferAttribute<float>* a) { return a && a->itemSize() == 3 && a->array().size() == 3 * points_.size(); };
            if (!fits(position) || !fits(normal)) throw std::invalid_argument("GarmentSkin: the geometry's positions and normals are not one per vertex of this skin");
            write(garment, position->array().data(), normal->array().data(), shift);
            position->needsUpdate();
            normal->needsUpdate();
            geometry.computeBoundingBox();
            geometry.computeBoundingSphere();
        }

    private:
        struct Point {
            unsigned int tri = 0;
            std::array<float, 3> b{1.f, 0.f, 0.f};
            float off[3] = {0.f, 0.f, 0.f};
            float n[3] = {0.f, 1.f, 0.f};
        };
        std::vector<Point> points_;
        std::vector<unsigned int> tris_;
        size_t particles_ = 0;

        void frame(const std::vector<garment::V>& X, const std::vector<garment::V>& N, const Point& q, garment::V& on, garment::V (&f)[3]) const {
            using namespace garment;
            constexpr float round = 0.75f;
            const unsigned int* t = &tris_[3 * q.tri];
            const V flat = X[t[0]] * q.b[0] + X[t[1]] * q.b[1] + X[t[2]] * q.b[2];
            V swell{}, n{};
            for (int k = 0; k < 3; ++k) {
                const V& m = N[t[k]];
                add(swell, m, q.b[k] * dot(X[t[k]] - flat, m));
                add(n, m, q.b[k]);
            }
            on = flat;
            add(on, swell, round);
            n = unit(n);
            V e = X[t[1]] - X[t[0]];
            add(e, n, -dot(e, n));
            e = unit(e);
            f[0] = n;
            f[1] = e;
            f[2] = cross(n, e);
        }
    };

}// namespace threepp

#endif//THREEPP_GARMENT_HPP
