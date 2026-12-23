// Step 1 of TreeGenerator for a bush (BranchingMode::Bush): many stems from
// one stool in the ground, and what they carry.

#include "threepp/extras/vegetation/TreeGenerator.hpp"

#include "TreeInternal.hpp"

#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vegetation;
using namespace threepp::vegetation::detail;

namespace {

    constexpr float kTau = 6.28318530718f;
    constexpr float kStoolDepth = 0.12f;// under the ground, where the stems meet (m)

    // A stem's way out of the stool: it leaves the ground at `lean` from upright
    // and has bent over by `arch` more at its tip.
    struct Stem {
        float azimuth, lean, arch;

        [[nodiscard]] Vector3 at(float s, float yaw = 0.f, float nod = 0.f) const {
            const float tilt = lean + arch * std::pow(s, 1.6f) + nod;
            return {std::sin(tilt) * std::cos(azimuth + yaw), std::cos(tilt), std::sin(tilt) * std::sin(azimuth + yaw)};
        }
    };

}// namespace

// The crown is a dome over the stool, a little flat on top: rounder, and the
// middle stem is a spire above the rest. Each stem is as long as it takes to reach
// that dome its own way, so the middle ones make the height and the outer ones
// the width, and a bush of few stems is an open vase and not a ball.
void TreeGenerator::buildBushSkeleton(const TreeParams& tp) {
    math::Rng rng(tp.seed ? tp.seed : 1u);
    nodes_.clear();
    const float height = std::max(tp.trunkHeight + tp.crownHeight, 0.2f);
    makeTrunkShape(rng, tp, 0.f, height);

    TreeNode stool;
    stool.position.set(0.f, -kStoolDepth, 0.f);
    stool.radius = std::max(tp.trunkRadius, 1.5f * tp.minBranchRadius);
    stool.trunk = true;
    nodes_.push_back(stool);

    const int stems = std::max(tp.stems, 1);
    const float spacing = std::max(tp.limbSpacing, 0.03f);
    const float turned = rng.nextFloat(0.f, kTau);
    for (int k = 0; k < stems + std::max(tp.suckers, 0); ++k) {
        // The first stands in the middle and is the thickest. The rest go round it
        // by the golden angle, evenly over the stool.
        const bool first = k == 0, sucker = k >= stems;
        const float out = first    ? 0.f
                          : sucker ? rng.nextFloat(0.3f, 1.f)
                                   : std::sqrt((static_cast<float>(k) + rng.nextFloat(-0.4f, 0.4f)) / static_cast<float>(stems));
        const Stem stem{turned + 2.399963f * static_cast<float>(k) + 0.35f * rng.nextFloat(-1.f, 1.f),
                        first ? 0.03f : tp.stemLean * out * rng.nextFloat(0.7f, 1.25f) * (sucker ? 0.5f : 1.f),
                        tp.stemArch * (0.2f + 0.8f * out) * rng.nextFloat(0.65f, 1.3f) * (sucker ? 0.25f : first ? 0.6f : 1.f)};
        const float c = std::cos(stem.azimuth), s = std::sin(stem.azimuth);
        const Vector3 foot{tp.stoolRadius * out * c, first ? -kStoolDepth : -0.4f * kStoolDepth, tp.stoolRadius * out * s};
        const float reach = 1.f / std::max(std::hypot(c / std::max(tp.crownRadiusX, 0.05f), s / std::max(tp.crownRadiusZ, 0.05f)), 1e-3f);

        float length = height;
        for (int pass = 0; pass < 5; ++pass) {
            float farthest = 1e-3f;
            Vector3 p = foot;
            for (int i = 0; i < 24; ++i) {
                p.addScaledVector(stem.at((static_cast<float>(i) + 0.5f) / 24.f), length / 24.f);
                farthest = std::max(farthest, std::cbrt(std::pow(std::hypot(p.x, p.z) / reach, 3.f) + std::pow(std::max(p.y, 0.f) / height, 3.f)));
            }
            length /= farthest;
        }
        length *= first ? 0.90f : sucker ? rng.nextFloat(0.35f, 0.65f) : rng.nextFloat(0.80f, 1.06f);

        const float girth = first ? stool.radius : std::max(tp.trunkRadius * (sucker ? 0.3f : rng.nextFloat(0.55f, 0.95f)), 1.5f * tp.minBranchRadius);
        int prev = 0;
        if (!first) {
            TreeNode n;
            n.position = foot;
            n.parent = 0;
            n.depth = 1;
            n.radius = girth;
            prev = static_cast<int>(nodes_.size());
            nodes_[0].children.push_back(prev);
            nodes_.push_back(n);
        }

        const int steps = std::max(4, static_cast<int>(std::round(length / std::max(tp.segmentLength, 0.02f))));
        const float step = length / static_cast<float>(steps);
        const float bare = tp.trunkHeight * rng.nextFloat(0.6f, 1.2f);// up to here nothing grows on it
        Vector3 p = foot, dir;
        float yaw = 0.f, nod = 0.f, turn = rng.nextFloat(0.f, kTau), due = spacing * rng.nextFloat(0.2f, 1.f), clothed = 0.f;
        for (int i = 0; i < steps; ++i) {
            const float end = static_cast<float>(i + 1) / static_cast<float>(steps);
            yaw += tp.randomness * rng.nextGaussian();
            nod = 0.85f * nod + tp.randomness * rng.nextGaussian();
            dir = stem.at((static_cast<float>(i) + 0.5f) / static_cast<float>(steps), yaw, nod);
            p.addScaledVector(dir, step);
            TreeNode n;
            n.position = p;
            n.parent = prev;
            n.depth = nodes_[static_cast<size_t>(prev)].depth + 1;
            n.radius = tp.minBranchRadius + (girth - tp.minBranchRadius) * std::pow(std::max(1.f - end, 0.f), 0.85f);
            n.trunk = first;
            n.hanging = sucker && end > 0.2f;// leafy all the way up
            prev = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(n.parent)].children.push_back(prev);
            nodes_.push_back(n);

            // Side branches, round the stem in turn. Into the bush there is no
            // light, and they stay short.
            if (sucker || p.y < bare || end > 0.95f) continue;
            clothed += step;
            for (due -= step; due <= 0.f; due += spacing * rng.nextFloat(0.7f, 1.3f)) {
                turn += 2.399963f + 0.5f * rng.nextFloat(-1.f, 1.f);
                Vector3 u, v, side;
                buildFrame(dir, u, v);
                side.copy(u).multiplyScalar(std::cos(turn)).addScaledVector(v, std::sin(turn));
                const float outward = out < 0.15f ? 0.5f : 0.5f + 0.5f * (side.x * c + side.z * s);
                const float share = (0.09f + 0.46f * std::pow(1.f - end, 0.8f)) * std::min(1.f, 0.45f + clothed / (0.25f * length));
                const float angle = rng.nextFloat(0.60f, 1.05f);
                Vector3 way;
                way.copy(dir).multiplyScalar(std::cos(angle)).addScaledVector(side, std::sin(angle));
                growBushBranch(tp, rng, prev, way, length * share * (0.45f + 0.65f * outward) * rng.nextFloat(0.7f, 1.2f), 1);
            }
        }
    }
    measureTips();
}

// A side branch of a stem (`order` 1) with its twigs, or one of those twigs (2)
// with its short shoots. It turns up to the light as it grows.
void TreeGenerator::growBushBranch(const TreeParams& tp, math::Rng& rng, int parent, Vector3 dir, float length, unsigned char order) {
    if (length < 0.03f) return;
    const float from = nodes_[static_cast<size_t>(parent)].radius;
    const float girth = std::max(std::min(0.6f * from, tp.minBranchRadius + 0.0045f * length), tp.minBranchRadius);
    const float stretch = std::max(order == 1 ? 0.6f * tp.segmentLength : 0.4f * tp.segmentLength, 0.02f);
    const int steps = std::max(2, static_cast<int>(std::round(length / stretch)));
    const float step = length / static_cast<float>(steps);
    const float spacing = std::max(tp.twigSpacing, 0.03f) * (order == 1 ? 1.f : 1.4f);
    float due = spacing * rng.nextFloat(0.3f, 1.2f), side = rng.nextFloat() < 0.5f ? 1.f : -1.f;
    Vector3 p = nodes_[static_cast<size_t>(parent)].position;
    int prev = parent;
    for (int i = 0; i < steps; ++i) {
        const float end = static_cast<float>(i + 1) / static_cast<float>(steps);
        dir.x += tp.randomness * rng.nextGaussian();
        dir.y += tp.randomness * rng.nextGaussian() + 4.f * tp.tropism * step;
        dir.z += tp.randomness * rng.nextGaussian();
        dir.normalize();
        Vector3 next = p;
        next.addScaledVector(dir, step);
        if (next.y < 0.06f) break;
        p = next;
        TreeNode n;
        n.position = p;
        n.parent = prev;
        n.depth = nodes_[static_cast<size_t>(prev)].depth + 1;
        n.order = order;
        n.radius = std::min(tp.minBranchRadius + (girth - tp.minBranchRadius) * std::pow(std::max(1.f - end, 0.f), 0.9f), nodes_[static_cast<size_t>(prev)].radius);
        prev = static_cast<int>(nodes_.size());
        nodes_[static_cast<size_t>(n.parent)].children.push_back(prev);
        nodes_.push_back(n);

        if (order > 2 || end > 0.97f) continue;
        for (due -= step; due <= 0.f; due += spacing * rng.nextFloat(0.7f, 1.3f)) {
            // To the left and right in turn, a little out of the spray.
            side = -side;
            Vector3 level;
            level.crossVectors(dir, Vector3(0.f, 1.f, 0.f));
            if (level.lengthSq() < 1e-4f) level.set(1.f, 0.f, 0.f);
            level.normalize().multiplyScalar(side);
            level.y += 0.45f * rng.nextGaussian();
            const float angle = rng.nextFloat(0.65f, 1.0f);
            Vector3 way;
            way.copy(dir).multiplyScalar(std::cos(angle)).addScaledVector(level.normalize(), std::sin(angle));
            growBushBranch(tp, rng, prev, way, std::min(0.07f + 0.55f * length * (1.f - end), 0.5f) * rng.nextFloat(0.6f, 1.2f), static_cast<unsigned char>(order + 1));
        }
    }
    // One that stopped at the ground ends there, at a tip's width.
    if (prev != parent) nodes_[static_cast<size_t>(prev)].radius = std::min(nodes_[static_cast<size_t>(prev)].radius, tp.minBranchRadius);
}
