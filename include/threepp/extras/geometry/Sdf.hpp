// Solids as functions: how far a point is from a shape, below zero inside it. And the
// triangles of such a solid.
//
//   const auto pear = [](const Vector3& p) {
//       float d = sdf::sphere(p, {0.f, 0.f, 0.f}, 0.5f);
//       d = sdf::join(d, sdf::sphere(p, {0.f, 0.6f, 0.f}, 0.3f), 0.25f);  // runs into the other
//       d = sdf::cut(d, sdf::sphere(p, {0.4f, 0.2f, 0.f}, 0.15f), 0.02f); // a bite
//       return d + 0.01f * sdf::fbm(p * 6.f);
//   };
//   const auto surface = sdf::mesh(pear, {{-1.f, -1.f, -1.f}, {1.f, 1.5f, 1.f}}, 0.02f);
//   Mesh::create(surface.geometry(), material);
//
// Any function will do; the shapes here are only the ones that are wanted most. It has to be
// below zero inside and above it outside, and to change by about as much as the point moves.
// Blends and noise bend that rule a little, which mesh() allows for.
//
// For distances to meshes and scans that exist already there is DistanceField.

#ifndef THREEPP_SDF_HPP
#define THREEPP_SDF_HPP

#include "threepp/math/Box3.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace threepp {

    class BufferGeometry;

}// namespace threepp

namespace threepp::sdf {

    // ---------------------------------------------------------------- shapes

    // The point as a thing sees it that stands `at` a place and is turned by `turn`: any shape
    // about the origin can be put anywhere with it.
    [[nodiscard]] inline Vector3 local(const Vector3& p, const Vector3& at, const Quaternion& turn) {
        return (p - at).applyQuaternion(Quaternion(-turn.x, -turn.y, -turn.z, turn.w));
    }

    [[nodiscard]] inline float sphere(const Vector3& p, const Vector3& at, float radius) {
        return (p - at).length() - radius;
    }

    // Exact on the surface, and near enough away from it.
    [[nodiscard]] inline float ellipsoid(const Vector3& p, const Vector3& at, const Vector3& radii) {
        const Vector3 q = p - at;
        const Vector3 a{q.x / radii.x, q.y / radii.y, q.z / radii.z};
        const float k0 = a.length(), k1 = Vector3(a.x / radii.x, a.y / radii.y, a.z / radii.z).length();
        return k1 < 1e-9f ? -std::min({radii.x, radii.y, radii.z}) : k0 * (k0 - 1.f) / k1;
    }

    // Round at both ends, its radius running from `ra` at `a` to `rb` at `b`.
    [[nodiscard]] inline float cone(const Vector3& p, const Vector3& a, const Vector3& b, float ra, float rb) {
        const Vector3 ab = b - a, ap = p - a;
        const float t = std::clamp(ap.dot(ab) / std::max(ab.dot(ab), 1e-12f), 0.f, 1.f);
        return (ap - ab * t).length() - (ra + (rb - ra) * t);
    }

    [[nodiscard]] inline float capsule(const Vector3& p, const Vector3& a, const Vector3& b, float radius) {
        return cone(p, a, b, radius, radius);
    }

    // `half` its size along each axis, its edges and corners rounded.
    [[nodiscard]] inline float box(const Vector3& p, const Vector3& at, const Vector3& half, float rounded = 0.f) {
        const Vector3 q{std::abs(p.x - at.x) - half.x + rounded, std::abs(p.y - at.y) - half.y + rounded, std::abs(p.z - at.z) - half.z + rounded};
        const Vector3 out{std::max(q.x, 0.f), std::max(q.y, 0.f), std::max(q.z, 0.f)};
        return out.length() + std::min(std::max({q.x, q.y, q.z}), 0.f) - rounded;
    }

    // Standing along y.
    [[nodiscard]] inline float cylinder(const Vector3& p, const Vector3& at, float radius, float halfHeight, float rounded = 0.f) {
        const float side = std::hypot(p.x - at.x, p.z - at.z) - radius + rounded, end = std::abs(p.y - at.y) - halfHeight + rounded;
        return std::min(std::max(side, end), 0.f) + std::hypot(std::max(side, 0.f), std::max(end, 0.f)) - rounded;
    }

    // Lying round y.
    [[nodiscard]] inline float torus(const Vector3& p, const Vector3& at, float radius, float tube) {
        return std::hypot(std::hypot(p.x - at.x, p.z - at.z) - radius, p.y - at.y) - tube;
    }

    // All of space on the side the normal, of unit length, points away from.
    [[nodiscard]] inline float halfspace(const Vector3& p, const Vector3& at, const Vector3& normal) {
        return (p - at).dot(normal);
    }

    // ---------------------------------------------------------------- putting them together

    // Both of them, running into each other where they are less than `blend` apart.
    [[nodiscard]] inline float join(float a, float b, float blend = 0.f) {
        if (blend <= 0.f) return std::min(a, b);
        const float h = std::max(blend - std::abs(a - b), 0.f) / blend;
        return std::min(a, b) - 0.25f * h * h * blend;
    }

    // Where both are, the edge between them rounded.
    [[nodiscard]] inline float meet(float a, float b, float blend = 0.f) { return -join(-a, -b, blend); }

    // The first without the second.
    [[nodiscard]] inline float cut(float a, float b, float blend = 0.f) { return -join(-a, b, blend); }

    // A limb through a line of places, each with its own radius.
    struct Knot {
        Vector3 at;
        float radius;
    };
    [[nodiscard]] inline float tube(const Vector3& p, const std::vector<Knot>& line, float blend = 0.f) {
        float d = line.empty() ? 1e9f : sphere(p, line.front().at, line.front().radius);
        for (std::size_t i = 0; i + 1 < line.size(); ++i) {
            const float piece = cone(p, line[i].at, line[i + 1].at, line[i].radius, line[i + 1].radius);
            d = i == 0 ? piece : join(d, piece, blend);
        }
        return d;
    }

    // ---------------------------------------------------------------- noise

    namespace detail {

        inline std::uint32_t hash(int x, int y, int z, int seed) {
            std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u + static_cast<std::uint32_t>(y) * 668265263u +
                              static_cast<std::uint32_t>(z) * 2147483647u + static_cast<std::uint32_t>(seed) * 1274126177u;
            h = (h ^ (h >> 13)) * 1274126177u;
            return h ^ (h >> 16);
        }

        // So that no two octaves have their lattice along the same axes.
        inline Vector3 turned(const Vector3& p) {
            return {0.36f * p.x - 0.80f * p.y + 0.48f * p.z, 0.48f * p.x + 0.60f * p.y + 0.64f * p.z, -0.80f * p.x + 0.60f * p.z};
        }

    }// namespace detail

    // Smooth and without order, -1..1, with one bump or hollow to about every unit.
    [[nodiscard]] inline float noise(const Vector3& p, int seed = 0) {
        const float fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
        const int x = static_cast<int>(fx), y = static_cast<int>(fy), z = static_cast<int>(fz);
        const auto ease = [](float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); };
        const float u = ease(p.x - fx), v = ease(p.y - fy), w = ease(p.z - fz);
        const auto at = [&](int i, int j, int k) { return static_cast<float>(detail::hash(x + i, y + j, z + k, seed) & 0xffffu) / 32767.5f - 1.f; };
        const auto row = [&](int j, int k) { const float a = at(0, j, k); return a + (at(1, j, k) - a) * u; };
        const auto sheet = [&](int k) { const float a = row(0, k); return a + (row(1, k) - a) * v; };
        const float a = sheet(0);
        return a + (sheet(1) - a) * w;
    }

    // Noise on noise, each octave half as large and half as strong as the one before.
    [[nodiscard]] inline float fbm(Vector3 p, int octaves = 4, int seed = 0) {
        float sum = 0.f, all = 0.f, strength = 1.f;
        for (int o = 0; o < octaves; ++o, strength *= 0.5f) {
            p = o == 0 ? detail::turned(p) : detail::turned(p) * 2.03f + 11.3f;
            sum += strength * noise(p, seed + 17 * o), all += strength;
        }
        return all > 0.f ? sum / all : 0.f;
    }

    // The same with sharp crests, -1..1.
    [[nodiscard]] inline float ridged(Vector3 p, int octaves = 4, int seed = 0) {
        float sum = 0.f, all = 0.f, strength = 1.f;
        for (int o = 0; o < octaves; ++o, strength *= 0.5f) {
            p = o == 0 ? detail::turned(p) : detail::turned(p) * 2.07f + 5.7f;
            sum += strength * (1.f - 2.f * std::abs(noise(p, seed + 17 * o))), all += strength;
        }
        return all > 0.f ? sum / all : 0.f;
    }

    // Space parted into cells round points of which there is one to every unit, laid out in
    // order when `jitter` is 0 and without any when it is 1.
    struct Cell {
        float nearest;// how far its point is
        float next;   // and the next one: they are the same where two cells meet
        float number; // the cell's own, 0..1
    };
    [[nodiscard]] inline Cell cells(const Vector3& p, int seed = 0, float jitter = 1.f) {
        const int x = static_cast<int>(std::floor(p.x)), y = static_cast<int>(std::floor(p.y)), z = static_cast<int>(std::floor(p.z));
        float first = 1e9f, second = 1e9f;
        std::uint32_t whose = 0;
        for (int k = z - 1; k <= z + 1; ++k) {
            for (int j = y - 1; j <= y + 1; ++j) {
                for (int i = x - 1; i <= x + 1; ++i) {
                    const std::uint32_t h = detail::hash(i, j, k, seed), g = detail::hash(i, j, k, seed + 91);
                    const auto off = [&](std::uint32_t bits) { return 0.5f + (static_cast<float>(bits & 1023u) / 1023.f - 0.5f) * jitter; };
                    const Vector3 to{static_cast<float>(i) + off(h) - p.x, static_cast<float>(j) + off(h >> 10) - p.y, static_cast<float>(k) + off(g) - p.z};
                    const float d = to.dot(to);
                    if (d < first) second = first, first = d, whose = g >> 10;
                    else second = std::min(second, d);
                }
            }
        }
        return {std::sqrt(first), std::sqrt(second), static_cast<float>(whose & 1023u) / 1023.f};
    }

    // ---------------------------------------------------------------- many points at once

    // Gives `count` points their distances. What takes one of these calls it from the calling thread only, with up to
    // `batch` points at a time: for a function that is itself spread over many threads or runs on the GPU.
    using Distances = std::function<void(const Vector3* points, float* distances, std::size_t count)>;

    // The same out of float distance(const Vector3&), which is called from several threads at once and must not throw.
    template<class Distance>
    [[nodiscard]] Distances inBatches(Distance distance) {
        return [distance = std::move(distance)](const Vector3* points, float* distances, std::size_t count) {
            constexpr std::size_t kBlock = 256;
            ThreadPool::shared().parallelFor(0, static_cast<int>((count + kBlock - 1) / kBlock), [&](int b) {
                const std::size_t from = static_cast<std::size_t>(b) * kBlock, to = std::min(from + kBlock, count);
                for (std::size_t i = from; i < to; ++i) distances[i] = distance(points[i]);
            });
        };
    }

    // ---------------------------------------------------------------- triangles

    // Triangles that share their vertices, wound to be seen from outside.
    struct Surface {
        std::vector<Vector3> positions, normals;
        std::vector<unsigned int> index;

        [[nodiscard]] bool empty() const { return index.empty(); }
        [[nodiscard]] std::shared_ptr<BufferGeometry> geometry() const;
    };

    // A box in which the nodes of the grid are closer than elsewhere, at most `cell` apart.
    struct Finer {
        Box3 box;
        float cell;
    };

    struct MeshOptions {
        // How many times each vertex is pulled onto the solid's exact surface.
        int pulls = 2;
        // Loose pieces with less than this share of the largest one's vertices are left out.
        float crumbs = 0.f;
        // Over how many cells the slope is taken that gives the normals: more is smoother.
        float normals = 0.5f;
        // Where the grid is to be finer. Cells are halved as often as that takes, and at least one of each size is between
        // small ones and large ones, so that the triangles grow little by little. It is one surface all the same.
        std::vector<Finer> finer;
    };

    // The surface of the solid inside `box`, from a grid with nodes `cell` apart. The first is in
    // the box's lower corner, and its upper sides are moved out to the next node. Nothing thinner
    // than a cell is sure to be found.
    //
    // It is closed, and every edge belongs to two triangles and every vertex to one fan of them,
    // however the solid folds or touches itself. Where the solid runs out of the box the surface
    // ends on the box, exactly, so two halves cut by the same plane meet.
    //
    // Only what is near the surface is looked at, and wherever the surface leads it is followed.
    // A whole part can be missed only when `distance` says that it is a good deal farther away
    // than it is.
    //
    // Throws std::invalid_argument for a cell size or a box that is none, and std::length_error for
    // a grid far too fine for its box, which is a cell size in the wrong unit.
    [[nodiscard]] Surface meshInBatches(const Distances& distance, const Box3& box, float cell,
                                        const MeshOptions& options = {}, std::size_t batch = 400'000);

    template<class Distance>
    [[nodiscard]] Surface mesh(const Distance& distance, const Box3& box, float cell, const MeshOptions& options = {}) {
        return meshInBatches(inBatches(std::cref(distance)), box, cell, options);
    }

    // ---------------------------------------------------------------- what it is like at a place

    // For places on the solid's surface or near it, to paint by.

    // Which way the surface faces at each: where the distance grows fastest, of unit length. `step` is how far off it is
    // looked at, and what is smaller than that isn't seen.
    [[nodiscard]] std::vector<Vector3> normals(const Distances& distance, const std::vector<Vector3>& points, float step,
                                               std::size_t batch = 400'000);
    // The same with a step for each.
    [[nodiscard]] std::vector<Vector3> normals(const Distances& distance, const std::vector<Vector3>& points, std::span<const float> steps,
                                               std::size_t batch = 400'000);

    // How open it is there, seen along the normal: 1 on a plain, 0 deep in a slit. What is farther off than `reach`
    // hides nothing.
    [[nodiscard]] std::vector<float> occlusion(const Distances& distance, const std::vector<Vector3>& points,
                                               const std::vector<Vector3>& normals, float reach, std::size_t batch = 400'000);

    // -1 in a crease, 0 where it is flat and 1 on an edge or a knob, those of about the given size.
    [[nodiscard]] std::vector<float> convexity(const Distances& distance, const std::vector<Vector3>& points, float size,
                                               std::size_t batch = 400'000);

}// namespace threepp::sdf

#endif//THREEPP_SDF_HPP
