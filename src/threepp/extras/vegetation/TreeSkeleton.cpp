// Step 1 of TreeGenerator: the branches.

#include "threepp/extras/vegetation/TreeGenerator.hpp"

#include "TreeInternal.hpp"

#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;
using namespace threepp::vegetation::detail;

namespace {

    // ── This seed's own crown base ───────────────────────────────────
    // (TreeParams::crownBaseSpread.) The trunk ends where it did. A crown
    // that starts lower is wider, has more to grow into and leaves little
    // bare trunk for dead limbs.
    TreeParams withOwnCrownBase(const TreeParams& tp) {
        if (tp.crownBaseSpread <= 0.f || tp.trunkHeight <= 0.f || tp.crownHeight <= 0.f) return tp;
        // Toward the two ends: a long bare bole or limbs low down, fewer between.
        const float u = hashf(static_cast<int>(tp.seed), 3, 97);
        const float drop = std::min(tp.crownBaseSpread, 0.9f) * u * u * (3.f - 2.f * u) * tp.trunkHeight;
        const float bare = 1.f - drop / tp.trunkHeight;// of the bare trunk, what is left
        TreeParams own = tp;
        own.trunkHeight -= drop;
        own.crownHeight += drop;
        own.crownRadiusX *= 1.f + 0.3f * (1.f - bare);
        own.crownRadiusZ *= 1.f + 0.3f * (1.f - bare);
        const float fuller = own.crownHeight / tp.crownHeight;
        own.attractorCount = static_cast<int>(static_cast<float>(tp.attractorCount) * fuller);
        own.crownClumps = static_cast<int>(static_cast<float>(tp.crownClumps) * fuller);
        if (tp.leaderFraction > 0.f) {
            own.leaderFraction = (tp.trunkHeight + tp.leaderFraction * tp.crownHeight - own.trunkHeight) / own.crownHeight;
        }
        own.deadLimbs = static_cast<int>(std::round(static_cast<float>(tp.deadLimbs) * std::clamp(2.f * bare - 1.f, 0.f, 1.f)));
        return own;
    }

    void scatterAttractors(math::Rng& rng, const TreeParams& tp, const Vector3& centre, std::vector<Vector3>& out);

    // ── Attraction points in rounded clouds ──────────────────────────
    //
    // The cloud centres are drawn from the crown envelope, keep apart from
    // each other, and lean to its outside, where the light is.
    void scatterClumps(math::Rng& rng, const TreeParams& tp, const Vector3& centre,
                       std::vector<Vector3>& out) {
        TreeParams even = tp;
        even.crownClumps = 0;
        even.attractorCount = tp.crownClumps * 12;
        std::vector<Vector3> candidates, centres;
        scatterAttractors(rng, even, centre, candidates);
        const float volume = 2.f * tp.crownRadiusX * tp.crownRadiusZ * tp.crownHeight;
        const float radius = 0.62f * std::cbrt(volume / static_cast<float>(tp.crownClumps));
        auto outwardness = [&](const Vector3& p) {
            const float x = (p.x - centre.x) / tp.crownRadiusX, z = (p.z - centre.z) / tp.crownRadiusZ;
            const float y = (p.y - centre.y) / (tp.crownHeight * 0.5f);
            return std::sqrt(x * x + y * y + z * z);
        };
        for (const auto& c : candidates) {
            if (static_cast<int>(centres.size()) >= tp.crownClumps) break;
            if (rng.nextFloat() > 0.15f + outwardness(c)) continue;
            const bool crowded = std::any_of(centres.begin(), centres.end(), [&](const Vector3& o) {
                return o.distanceTo(c) < radius * 1.05f;
            });
            if (!crowded) centres.push_back(c);
        }
        if (centres.empty()) centres.push_back(centre);
        // No crown fills its outline: pull the clouds in on some sides and
        // push them out on others, differently at every height.
        const float p1 = rng.nextFloat(0.f, 6.2831853f), p2 = rng.nextFloat(0.f, 6.2831853f);
        for (auto& c : centres) {
            const float a = std::atan2(c.z - centre.z, c.x - centre.x);
            const float t = (c.y - centre.y) / tp.crownHeight;
            const float k = 1.f + 0.17f * std::sin(a + p1 + 2.5f * t) + 0.12f * std::sin(2.f * a + p2 - 5.f * t);
            c.x = centre.x + (c.x - centre.x) * k;
            c.z = centre.z + (c.z - centre.z) * k;
            c.y += 0.05f * tp.crownHeight * std::sin(a + p2);
        }
        for (int i = 0; i < tp.attractorCount; ++i) {
            const auto& c = centres[static_cast<size_t>(i) % centres.size()];
            Vector3 d;
            do {
                d.x = rng.nextFloat(-1.f, 1.f);
                d.y = rng.nextFloat(-1.f, 1.f);
                d.z = rng.nextFloat(-1.f, 1.f);
            } while (d.lengthSq() > 1.f);
            // Flatter than tall: a cloud spreads to the light.
            out.emplace_back(c.x + d.x * radius, c.y + d.y * radius * tp.clumpHeight, c.z + d.z * radius);
        }
    }

    // ── Scatter attraction points in the crown envelope ──────────────
    void scatterAttractors(math::Rng& rng, const TreeParams& tp,
                           const Vector3& centre,
                           std::vector<Vector3>& out) {
        if (tp.crownClumps > 0) {
            scatterClumps(rng, tp, centre, out);
            return;
        }
        auto u01 = [](math::Rng& r) { return r.nextFloat(); };
        auto angle = [](math::Rng& r) { return r.nextFloat(0.f, 6.28318530718f); };
        const float rx = tp.crownRadiusX;
        const float rz = tp.crownRadiusZ;
        const float hy = tp.crownHeight * 0.5f;

        int placed = 0;
        while (placed < tp.attractorCount) {
            Vector3 p;
            switch (tp.crownShape) {
                case CrownShape::Sphere:
                case CrownShape::Ellipsoid: {
                    // Uniform random in unit sphere, then scale.
                    float x, y, z;
                    do {
                        x = u01(rng) * 2.f - 1.f;
                        y = u01(rng) * 2.f - 1.f;
                        z = u01(rng) * 2.f - 1.f;
                    } while (x * x + y * y + z * z > 1.f);
                    p.set(centre.x + x * rx, centre.y + y * hy, centre.z + z * rz);
                    break;
                }
                case CrownShape::Cone: {
                    // Cone: apex at top, base radius at bottom.
                    const float t = u01(rng);// 0=apex, 1=base
                    const float coneR = t;
                    const float a = angle(rng);
                    const float r = std::sqrt(u01(rng)) * coneR;
                    p.set(centre.x + r * std::cos(a) * rx,
                          centre.y + hy - t * tp.crownHeight,
                          centre.z + r * std::sin(a) * rz);
                    break;
                }
                case CrownShape::Hemisphere: {
                    float x, y, z;
                    do {
                        x = u01(rng) * 2.f - 1.f;
                        y = u01(rng);
                        z = u01(rng) * 2.f - 1.f;
                    } while (x * x + y * y + z * z > 1.f);
                    p.set(centre.x + x * rx,
                          centre.y - hy + y * tp.crownHeight,
                          centre.z + z * rz);
                    break;
                }
                case CrownShape::Ovoid: {
                    float t, r, girth;
                    do {
                        t = u01(rng);
                        r = std::sqrt(u01(rng));
                        girth = std::pow(std::sin(3.14159265f * std::pow(t, 0.72f)), 0.75f);
                    } while (u01(rng) > girth * girth);
                    const float a = angle(rng);
                    p.set(centre.x + r * girth * std::cos(a) * rx,
                          centre.y - hy + t * tp.crownHeight,
                          centre.z + r * girth * std::sin(a) * rz);
                    break;
                }
                case CrownShape::Cylinder: {
                    const float a = angle(rng);
                    const float r = std::sqrt(u01(rng));
                    p.set(centre.x + r * std::cos(a) * rx,
                          centre.y + (u01(rng) - 0.5f) * tp.crownHeight,
                          centre.z + r * std::sin(a) * rz);
                    break;
                }
            }
            out.push_back(p);
            ++placed;
        }
    }

}// namespace

Vector3 TrunkShape::offsetAt(float y) const {
    const float t = std::clamp((y - baseY) / std::max(spanY, 1e-3f), 0.f, 1.f);
    float ox = leanX * t;
    float oz = leanZ * t;
    for (int o = 0; o < 3; ++o) {
        const float a = amp * std::pow(0.5f, static_cast<float>(o));
        ox += a * std::sin(t * fr[o] + ph[o]);
        oz += a * std::cos(t * fr[o] * 1.13f + ph[o] * 1.7f + 2.0f);
    }
    // Plant the base: fade the whole displacement out near the ground.
    const float plant = std::sin(std::clamp(t, 0.f, 1.f) * 1.57079633f);
    return {ox * plant, 0.f, oz * plant};
}

// Derive the per-tree trunk curve + twist from the seed.
void TreeGenerator::makeTrunkShape(math::Rng& rng, const TreeParams& tp,
                                   float baseY, float spanY) {
    auto u01 = [](math::Rng& r) { return r.nextFloat(); };
    auto u11 = [](math::Rng& r) { return r.nextFloat(-1.f, 1.f); };
    const float leanAz = u01(rng) * 6.28318530718f;
    const float leanAmt = spanY * tp.trunkLean * (0.4f + 0.6f * u01(rng));
    trunkShape_.leanX = std::cos(leanAz) * leanAmt;
    trunkShape_.leanZ = std::sin(leanAz) * leanAmt;
    trunkShape_.amp = spanY * 0.05f * tp.trunkBend * (0.5f + u01(rng));
    for (int o = 0; o < 3; ++o) {
        trunkShape_.ph[o] = u01(rng) * 6.28318530718f;
        trunkShape_.fr[o] = (1.5f + 2.2f * static_cast<float>(o)) * (0.8f + 0.4f * u01(rng));
    }
    trunkShape_.baseY = baseY;
    trunkShape_.spanY = spanY;
    twistRate_ = tp.trunkTwist * u11(rng);// per-seed handedness + rate
    bumpPhase_ = u01(rng) * 6.28318530718f;
}

// ── Step 1: build the branching skeleton ─────────────────────────
//
// Standard space colonisation (Runions et al. 2007): every node in
// the tree competes for nearby attractors each iteration, not just
// the active tips.  This is what produces branching — when several
// nodes claim disjoint attractor subsets they each grow a child,
// splitting the tree.
void TreeGenerator::buildSkeleton(const TreeParams& species) {
    // Conifers and bushes have builders of their own; broadleaf crowns use
    // space colonisation. All fill the same nodes_ structure.
    if (species.branchingMode == BranchingMode::Whorl) {
        buildWhorlSkeleton(species);
        return;
    }
    if (species.branchingMode == BranchingMode::Bush) {
        buildBushSkeleton(species);
        return;
    }

    const TreeParams tp = withOwnCrownBase(species);
    math::Rng rng(tp.seed ? tp.seed : 1u);
    nodes_.clear();

    // Grow the trunk as a chain of nodes from the origin to the crown's
    // base, or on into the crown when the species keeps a leader. The
    // per-seed trunk curve (lean + multi-octave bend) keeps it from
    // reading as a ramrod-straight cylinder; the base stays planted.
    const bool leader = tp.leaderFraction > 0.f;
    const float trunkTop = tp.trunkHeight + std::clamp(tp.leaderFraction, 0.f, 1.f) * tp.crownHeight;
    const int trunkSegs = std::max(1, static_cast<int>(std::round(trunkTop / tp.segmentLength)));
    const float trunkStep = trunkTop / static_cast<float>(trunkSegs);
    makeTrunkShape(rng, tp, 0.f, trunkTop);
    for (int i = 0; i <= trunkSegs; ++i) {
        TreeNode n;
        const float y = static_cast<float>(i) * trunkStep;
        const Vector3 off = trunkShape_.offsetAt(y);
        n.position = {off.x, y, off.z};
        n.parent = i > 0 ? i - 1 : -1;
        n.depth = i;
        n.trunk = true;
        if (i > 0) nodes_[static_cast<size_t>(i - 1)].children.push_back(i);
        nodes_.push_back(n);
    }
    const int trunkNodes = trunkSegs + 1;
    if (leader) growLimbs(tp, rng, trunkNodes, trunkStep);
    // A leader's own nodes take no part in the colonisation below. The
    // points round a trunk pull from every side at once, so a node in
    // their middle grows along the trunk, inside it; the limbs already
    // point outward and fill the crown from there.
    const int firstGrower = leader ? trunkNodes - 1 : 0;

    // Scatter attraction points inside the crown envelope.
    std::vector<Vector3> attractors;
    attractors.reserve(static_cast<size_t>(tp.attractorCount));
    const Vector3 crownBase = trunkShape_.offsetAt(tp.trunkHeight);
    const Vector3 crownCentre{crownBase.x, tp.trunkHeight + tp.crownHeight * 0.5f, crownBase.z};
    scatterAttractors(rng, tp, crownCentre, attractors);
    // Grown on the limbs' sweep taken out of them, the crown comes out
    // where it was asked for once the sweep is put back below.
    for (auto& p : attractors) p.y -= limbSweep(tp, p);

    // Colonisation loop — ALL nodes participate every iteration.
    const float killDist2 = tp.killDistance * tp.killDistance;
    const float infDist2 = tp.influenceDistance * tp.influenceDistance;
    auto jitter = [](math::Rng& r) { return r.nextFloat(-1.f, 1.f); };

    for (int iter = 0; iter < tp.maxIterations && !attractors.empty(); ++iter) {
        const int nodeCount = static_cast<int>(nodes_.size());

        struct GrowInfo {
            Vector3 dir{0.f, 0.f, 0.f};
            int count = 0;
        };
        std::vector<GrowInfo> grow(static_cast<size_t>(nodeCount));
        std::vector<bool> killMask(attractors.size(), false);

        // For each attractor find the single closest node that can still
        // fork. A node grows one child per iteration for as long as it
        // keeps winning attractors, and NOTHING stopped it winning: a
        // node sitting in the middle of a pocket of attractors stays the
        // closest one to the points on every side it has not grown
        // toward yet, so it spawns a child, and another, and another —
        // measured at 248 children on one node. That is a hedgehog of
        // stubs at a single point, which the pipe model then makes into
        // an unusually thick branch, and which the leaf pass covers in a
        // cluster per stub: the packed clump of foliage hanging off a
        // fat limb. A real fork is 2- or 3-way, so cap it — and cap it
        // by EXCLUDING saturated nodes from this search, not by skipping
        // them when growing. Skipping at growth time leaves the
        // attractor assigned to a node that cannot use it, and that
        // region of the crown simply stops growing.
        constexpr size_t kMaxChildren = 3;
        for (size_t ai = 0; ai < attractors.size(); ++ai) {
            const auto& ap = attractors[ai];
            float bestDist2 = infDist2;
            int bestNode = -1;
            for (int ni = firstGrower; ni < nodeCount; ++ni) {
                if (nodes_[static_cast<size_t>(ni)].children.size() >= kMaxChildren) continue;
                const auto& np = nodes_[static_cast<size_t>(ni)].position;
                const float dx = ap.x - np.x, dy = ap.y - np.y, dz = ap.z - np.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < bestDist2) {
                    bestDist2 = d2;
                    bestNode = ni;
                }
            }
            if (bestNode >= 0) {
                Vector3 toward;
                toward.subVectors(ap, nodes_[static_cast<size_t>(bestNode)].position).normalize();
                grow[static_cast<size_t>(bestNode)].dir.add(toward);
                grow[static_cast<size_t>(bestNode)].count++;
                if (bestDist2 < killDist2) killMask[ai] = true;
            }
        }

        // Every node that attracted at least one point grows a child.
        for (int ni = 0; ni < nodeCount; ++ni) {
            auto& gi = grow[static_cast<size_t>(ni)];
            if (gi.count == 0) continue;

            Vector3 dir;
            dir.copy(gi.dir).divideScalar(static_cast<float>(gi.count)).normalize();
            dir.x += jitter(rng) * tp.randomness;
            dir.y += jitter(rng) * tp.randomness;
            dir.z += jitter(rng) * tp.randomness;
            dir.y += tp.tropism;
            dir.normalize();

            TreeNode child;
            child.position.copy(nodes_[static_cast<size_t>(ni)].position)
                    .addScaledVector(dir, tp.segmentLength);
            child.parent = ni;
            child.depth = nodes_[static_cast<size_t>(ni)].depth + 1;

            const int childIdx = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(ni)].children.push_back(childIdx);
            nodes_.push_back(child);
        }

        // Kill attractors that are now within kill distance of any
        // node (check newly added nodes as well).
        for (size_t ai = 0; ai < attractors.size(); ++ai) {
            if (killMask[ai]) continue;
            const auto& ap = attractors[ai];
            for (size_t ni = static_cast<size_t>(nodeCount); ni < nodes_.size(); ++ni) {
                const auto& np = nodes_[ni].position;
                const float dx = ap.x - np.x, dy = ap.y - np.y, dz = ap.z - np.z;
                if (dx * dx + dy * dy + dz * dz < killDist2) {
                    killMask[ai] = true;
                    break;
                }
            }
        }

        // Remove killed attractors.
        size_t write = 0;
        for (size_t i = 0; i < attractors.size(); ++i) {
            if (!killMask[i]) attractors[write++] = attractors[i];
        }
        attractors.resize(write);
    }

    smoothBranches(trunkNodes);
    for (size_t i = static_cast<size_t>(trunkNodes); i < nodes_.size(); ++i) {
        auto& p = nodes_[i].position;
        p.y = std::max(p.y + limbSweep(tp, p), std::min(p.y, 0.6f));
    }
    if (leader && tp.leafStyle == LeafStyle::Needle) stripStubLimbs(tp, trunkNodes);
    // Hang the whip shoots off the crown the loop just grew.
    measureTips();
    growPendants(tp, rng);
    growSideShoots(tp, rng);
    growDeadLimbs(tp, rng, trunkNodes, trunkStep);
    measureTips();
    computeRadii(tp);
}

// ── Whorl (conifer) skeleton ─────────────────────────────────────
// Emits into the SAME nodes_ structure as space colonisation, so
// makeTrunkGeometry and makeLeafGeometry work unchanged. The radii are
// set here and not by the pipe model: summed over a spruce's thousands
// of shoots it makes every limb as thick as the trunk.
// Deterministic for a fixed seed.
void TreeGenerator::buildWhorlSkeleton(const TreeParams& tp) {
    math::Rng rng(tp.seed ? tp.seed : 1u);
    nodes_.clear();

    const float H = tp.trunkHeight + tp.crownHeight;// total tree height
    makeTrunkShape(rng, tp, 0.f, H);
    const bool needles = tp.leafStyle == LeafStyle::Needle;

    // 1) Monopodial trunk: one leader from the ground to the apex. Its
    //    nodes are close together so that every limb can leave at its
    //    own height; the mesh drops the ones it does not need.
    const int trunkSegs = std::max(2, static_cast<int>(std::round(H / std::min(tp.segmentLength, 0.16f))));
    const float trunkStep = H / static_cast<float>(trunkSegs);
    // The leader: last year's shoot, bare of limbs, needles all round.
    const float leader = std::clamp(H * 0.025f, 0.15f, 0.30f);// longer, and the top is a spike
    const float tipRadius = tp.minBranchRadius;
    for (int i = 0; i <= trunkSegs; ++i) {
        TreeNode n;
        const float y = static_cast<float>(i) * trunkStep;
        const Vector3 off = trunkShape_.offsetAt(y);
        n.position = {off.x, y, off.z};
        n.parent = i - 1;
        n.trunk = true;
        n.radius = tipRadius + (tp.trunkRadius - tipRadius) * std::pow(std::max(1.f - y / H, 0.f), 0.85f);
        n.leafScale = y > H - leader + 0.5f * trunkStep ? (needles ? 1.f : 0.45f) : 0.f;
        n.up.set(1.f, 0.f, 0.f);
        if (i > 0) nodes_[static_cast<size_t>(i - 1)].children.push_back(i);
        nodes_.push_back(n);
    }

    // 2) Limbs. A ring of them every year, the years longer toward the
    //    top, and weaker limbs between two rings. Within a ring nothing
    //    lines up: every limb has its own height, length and pitch.
    //    Rings of equal limbs at equal heights are a stack of plates.
    const float baseLen = (tp.branchLength > 0.f) ? tp.branchLength
                                                  : std::max(tp.crownRadiusX, tp.crownRadiusZ);
    const int perRing = std::max(2, tp.branchesPerWhorl);
    float az = rng.nextFloat() * 6.28318530718f;
    for (float y = tp.trunkHeight; y < H - 0.65f * leader;) {
        const float t = std::clamp((y - tp.trunkHeight) / std::max(tp.crownHeight, 1e-3f), 0.f, 1.f);
        const int ring = std::max(2, perRing + rng.nextInt(-1, 1));
        for (int b = 0; b < ring; ++b) {
            if (rng.nextFloat() < 0.08f * tp.whorlJitter) continue;// lost
            growLimb(tp, rng, trunkSegs, trunkStep, baseLen, y + 0.02f * rng.nextGaussian(),
                     az + 6.28318530718f * static_cast<float>(b) / static_cast<float>(ring) + 0.3f * tp.whorlJitter * rng.nextGaussian(),
                     rng.nextFloat(0.82f, 1.12f));
        }
        const float gap = std::max(tp.whorlSpacing * (0.80f + 0.40f * t) *
                                           (1.f + 0.2f * tp.whorlJitter * rng.nextFloat(-1.f, 1.f)), 0.08f);
        const int between = rng.nextInt(3, 6);
        for (int b = 0; b < between; ++b) {
            growLimb(tp, rng, trunkSegs, trunkStep, baseLen, y + rng.nextFloat(0.15f, 0.85f) * gap,
                     rng.nextFloat(0.f, 6.28318530718f), rng.nextFloat(0.30f, 0.62f));
        }
        az += 2.399963f;// the next ring falls between this one's limbs
        y += gap;
    }

    measureTips();
}

// One limb of a conifer, from the trunk at height `y` toward azimuth
// `az`: it leaves by its place in the crown (up at the top, level in
// the middle, down at the base), sags under its own weight and turns
// up again toward the tip. `share` scales its length. One node for
// every side twig, so that each twig leaves the limb where it stands.
void TreeGenerator::growLimb(const TreeParams& tp, math::Rng& rng, int trunkSegs, float trunkStep, float baseLen,
                             float y, float az, float share) {
    const float H = tp.trunkHeight + tp.crownHeight;
    if (y > H - 0.22f) return;
    const bool needles = tp.leafStyle == LeafStyle::Needle;
    const float t = std::clamp((y - tp.trunkHeight) / std::max(tp.crownHeight, 1e-3f), 0.f, 1.f);
    // Longest a little above the lowest ring, whose limbs are old and
    // shaded out, to a short tuft at the apex: from far off a crown whose
    // last limbs are stubs ends in a bare needle.
    const float L = (baseLen * std::pow(1.f - t, tp.crownProfileExponent) * std::min(1.f, 0.70f + 1.8f * t) + 0.28f) * share;
    if (L < 0.10f) return;
    const int root = std::clamp(static_cast<int>(std::round(y / trunkStep)), 0, trunkSegs);
    const float trunkRadius = nodes_[static_cast<size_t>(root)].radius;

    const float pitch0 = (-14.f + 66.f * std::pow(t, 1.5f) + 5.f * rng.nextGaussian()) * 0.0174532925f;
    const float sag = tp.branchDroop * (1.f - 0.85f * t) * std::min(L / 1.4f, 1.f) * rng.nextFloat(0.75f, 1.2f);
    const float rise = tp.branchTipUpturn * (1.f - 0.6f * t) * rng.nextFloat(0.7f, 1.15f);
    const float tipRadius = 0.75f * tp.minBranchRadius;
    const float baseRadius = std::max(std::min(0.0035f + 0.0105f * L, 0.6f * trunkRadius), tipRadius);
    // Needles live six or seven years: the inner part of a long limb is bare wood.
    const float bare = L > 0.7f ? std::max(tp.bareInner, 1.f - tp.needledLength / L) : tp.bareInner;
    const float stepLength = std::max(needles ? tp.twigSpacing : tp.segmentLength, 0.02f);

    Vector3 out{std::cos(az), 0.35f, std::sin(az)};
    out.normalize();
    Vector3 p = nodes_[static_cast<size_t>(root)].position;
    p.x += std::cos(az) * 0.6f * trunkRadius;
    p.z += std::sin(az) * 0.6f * trunkRadius;
    int prev = root, k = 0;
    float s = 0.f, yaw = 0.f;
    bool left = rng.nextFloat() < 0.5f;
    while (s < L - 1e-4f) {
        float step = std::min(stepLength * rng.nextFloat(0.7f, 1.3f), L - s);
        if (L - s - step < 0.3f * stepLength) step = L - s;
        const float u = (s + 0.5f * step) / L, uEnd = (s + step) / L;
        float turn = std::clamp((u - 0.52f) / 0.48f, 0.f, 1.f);
        turn = turn * turn * (3.f - 2.f * turn);
        const float pitch = pitch0 - sag * std::pow(std::min(u / 0.55f, 1.f), 0.9f) + rise * turn;
        yaw += 0.035f * rng.nextGaussian() * std::sqrt(step / 0.08f);
        const Vector3 dir{std::cos(az + yaw) * std::cos(pitch), std::sin(pitch), std::sin(az + yaw) * std::cos(pitch)};
        p.addScaledVector(dir, step);
        if (p.y < 0.10f) break;// the lowest limbs end at the ground

        TreeNode n;
        n.position = p;
        n.parent = prev;
        n.depth = ++k;
        n.order = 1;
        n.radius = tipRadius + (baseRadius - tipRadius) * std::pow(std::max(1.f - uEnd, 0.f), 1.25f);// s + step can pass L by an ulp
        n.leafScale = uEnd > bare ? (needles ? 1.3f : 1.f - 0.25f * uEnd) : 0.f;
        const int idx = static_cast<int>(nodes_.size());
        nodes_[static_cast<size_t>(prev)].children.push_back(idx);
        nodes_.push_back(n);
        prev = idx;
        s += step;

        left = !left;
        if (uEnd > 0.10f && s < L - 0.04f && rng.nextFloat() < tp.sideTwigDensity) {
            growTwig(tp, rng, idx, dir, uEnd, L, left ? 1.f : -1.f, t, out);
        }
    }
    // One that stopped at the ground is broken off there, at a tip's width.
    if (prev != root) nodes_[static_cast<size_t>(prev)].radius = std::min(nodes_[static_cast<size_t>(prev)].radius, tipRadius);
}

// A side twig off the limb node `parent`, to the limb's left or right
// (`side`), and the shoots off it. High in the crown the twigs lie in
// the limb's own flat spray; on the old limbs low down they hang.
void TreeGenerator::growTwig(const TreeParams& tp, math::Rng& rng, int parent, const Vector3& limbDir, float u, float L,
                             float side, float crownT, const Vector3& out) {
    const bool needles = tp.leafStyle == LeafStyle::Needle;
    float length = L * 0.44f * std::pow(1.f - u, 0.75f) * std::min(1.f, 0.30f + 2.4f * u) * rng.nextFloat(0.7f, 1.2f);
    if (length < 0.035f) return;
    const float hang = tp.twigHang * std::clamp(1.15f - 1.35f * crownT, 0.f, 1.f);
    Vector3 lateral;
    lateral.crossVectors(limbDir, Vector3(0.f, 1.f, 0.f));
    if (lateral.lengthSq() < 1e-6f) return;
    lateral.normalize().multiplyScalar(side);
    const float beta = rng.nextFloat(46.f, 64.f) * 0.0174532925f;
    Vector3 dir;
    dir.copy(limbDir).multiplyScalar(std::cos(beta)).addScaledVector(lateral, std::sin(beta));
    dir.y -= 0.10f + 0.30f * hang * rng.nextFloat(0.4f, 1.f);
    dir.normalize();
    const float fall = 0.5f + 3.2f * hang * rng.nextFloat(0.5f, 1.f);// how fast it turns down, per metre

    const int steps = std::max(1, static_cast<int>(std::round(length / std::max(tp.segmentLength, 0.03f))));
    const float step = length / static_cast<float>(steps);
    std::vector<Vector3> points{nodes_[static_cast<size_t>(parent)].position};
    for (int i = 0; i < steps; ++i) {
        dir.x += 0.03f * rng.nextGaussian();
        dir.y += 0.03f * rng.nextGaussian() - fall * step;
        dir.z += 0.03f * rng.nextGaussian();
        dir.normalize();
        Vector3 q = points.back();
        q.addScaledVector(dir, step);
        if (q.y < 0.06f) break;
        points.push_back(q);
    }
    const int count = static_cast<int>(points.size()) - 1;
    if (count < 1) return;
    length = step * static_cast<float>(count);

    // The needles part from the spray's own upper side: up where it lies
    // flat, outward where it hangs.
    Vector3 up;
    up.crossVectors(lateral, dir);
    if (up.lengthSq() < 1e-6f) up.set(0.f, 1.f, 0.f);
    if (up.y < 0.f) up.negate();
    up.normalize();
    up.y += 0.6f * (1.f - hang);
    up.addScaledVector(out, 0.6f * hang).normalize();

    const float bare = needles ? std::max(0.f, 1.f - 0.76f * tp.needledLength / length) : 0.f;
    const int cut = static_cast<int>(std::round(bare * static_cast<float>(count)));// stretches of bare wood
    const float r0 = std::min(tp.minBranchRadius, 0.8f * nodes_[static_cast<size_t>(parent)].radius);
    const float r1 = 0.6f * r0;
    const int first = static_cast<int>(nodes_.size());
    int prev = parent;
    for (int k = 0; k < count; ++k) {
        TreeNode n;
        n.position = points[static_cast<size_t>(k) + 1];
        n.parent = prev;
        n.depth = k;
        n.order = 2;
        n.radius = r0 + (r1 - r0) * static_cast<float>(k + 1) / static_cast<float>(count);
        n.leafScale = !needles ? 0.85f : k >= cut ? 1.15f : 0.f;
        n.sheathed = needles && k >= cut;
        n.up = up;
        const int idx = static_cast<int>(nodes_.size());
        nodes_[static_cast<size_t>(prev)].children.push_back(idx);
        nodes_.push_back(n);
        prev = idx;
    }
    if (!needles) return;

    // Shoots, alternately to the two sides of the twig and a little out
    // of its spray, so that a branch has some depth. A long one forks.
    auto shootNode = [&](const Vector3& end, int from, float along, unsigned char order, float scale) {
        TreeNode n;
        n.position = end;
        n.parent = from;
        n.along = along;
        n.order = order;
        n.radius = std::min(0.4f * tp.minBranchRadius, nodes_[static_cast<size_t>(from)].radius);
        n.leafScale = scale;
        n.sheathed = true;
        n.up = up;
        const int idx = static_cast<int>(nodes_.size());
        nodes_[static_cast<size_t>(from)].children.push_back(idx);
        nodes_.push_back(n);
        return idx;
    };
    float at = tp.shootSpacing * rng.nextFloat(0.3f, 1.f);
    bool left = rng.nextFloat() < 0.5f;
    const float spacing = std::max(tp.shootSpacing, 0.005f);
    while (at < length - 0.02f) {
        left = !left;
        const int j = std::min(static_cast<int>(at / step), count - 1);
        const float along = std::clamp(at / step - static_cast<float>(j), 0.f, 0.999f);
        Vector3 base, axis;
        base.copy(points[static_cast<size_t>(j)]).lerp(points[static_cast<size_t>(j) + 1], along);
        axis.subVectors(points[static_cast<size_t>(j) + 1], points[static_cast<size_t>(j)]).normalize();
        const float reach = std::min(tp.shootLength, 0.55f * (length - at) + 0.03f) * rng.nextFloat(0.6f, 1.15f);
        at += spacing * rng.nextFloat(0.7f, 1.3f);
        if (reach < 0.03f || at / length < bare * 0.8f) continue;
        Vector3 sideways;
        sideways.crossVectors(axis, up);
        if (sideways.lengthSq() < 1e-6f) continue;
        sideways.normalize().multiplyScalar(left ? 1.f : -1.f);
        sideways.addScaledVector(up, 0.38f * rng.nextGaussian()).normalize();
        const float gamma = rng.nextFloat(40.f, 58.f) * 0.0174532925f;
        Vector3 sd;
        sd.copy(axis).multiplyScalar(std::cos(gamma)).addScaledVector(sideways, std::sin(gamma));
        sd.y -= 0.12f * rng.nextFloat(0.f, 1.f + hang);
        sd.normalize();
        Vector3 end = base;
        end.addScaledVector(sd, reach);
        const int shoot = shootNode(end, first + j, along, 3, 1.f);
        if (reach <= 0.075f || rng.nextFloat() >= 0.85f) continue;
        Vector3 across;
        across.crossVectors(sd, up);
        if (across.lengthSq() < 1e-6f) continue;
        across.normalize();
        for (const float sg : {-1.f, 1.f}) {
            if (rng.nextFloat() < 0.25f) continue;
            const float where = rng.nextFloat(0.35f, 0.6f);
            Vector3 fd;
            fd.copy(sd).multiplyScalar(0.6967f).addScaledVector(across, sg * 0.7174f).normalize();// 46 degrees off
            Vector3 tip = base;
            tip.addScaledVector(sd, reach * where).addScaledVector(fd, reach * rng.nextFloat(0.35f, 0.55f));
            shootNode(tip, shoot, where, 4, 0.8f);
        }
    }
}

// ── Limbs off a leader ───────────────────────────────────────────
//
// The main branches of a tree that keeps its trunk through the crown:
// one at a time up the leader, each a golden angle on from the last, so
// no two share a side for long. Short stubs only; the colonisation loop
// grows them on into the crown.
void TreeGenerator::growLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep) {
    const float y0 = tp.trunkHeight, y1 = nodes_[static_cast<size_t>(trunkNodes - 1)].position.y;
    const float spacing = std::max(tp.limbSpacing, 0.05f);
    float az = rng.nextFloat(0.f, 6.28318530718f);
    for (float y = y0; y < y1 - 0.5f * trunkStep; y += spacing * rng.nextFloat(0.7f, 1.3f)) {
        const float t = (y - y0) / std::max(y1 - y0, 1e-3f);
        az += 2.399963f + 0.35f * rng.nextFloat(-1.f, 1.f);
        const float pitch = tp.limbPitch + (1.2f - tp.limbPitch) * t * t + 0.12f * rng.nextFloat(-1.f, 1.f);
        const Vector3 dir{std::cos(az) * std::cos(pitch), std::sin(pitch), std::sin(az) * std::cos(pitch)};
        int prev = std::clamp(static_cast<int>(std::round(y / trunkStep)), 0, trunkNodes - 1);
        for (int s = 0; s < 2; ++s) {
            TreeNode n;
            n.position.copy(nodes_[static_cast<size_t>(prev)].position).addScaledVector(dir, tp.segmentLength);
            n.parent = prev;
            n.depth = nodes_[static_cast<size_t>(prev)].depth + 1;
            const int idx = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(prev)].children.push_back(idx);
            nodes_.push_back(n);
            prev = idx;
        }
    }
}

// A low limb that found nothing to grow into is a stub, and needles on
// it are a ball stuck to the trunk: it keeps its wood and loses them.
void TreeGenerator::stripStubLimbs(const TreeParams& tp, int trunkNodes) {
    // Children have higher indices than parents.
    std::vector<float> reach(nodes_.size(), 0.f);
    for (size_t i = nodes_.size(); i-- > static_cast<size_t>(trunkNodes);) {
        const auto parent = static_cast<size_t>(nodes_[i].parent);
        reach[parent] = std::max(reach[parent], reach[i] + nodes_[i].position.distanceTo(nodes_[parent].position));
    }
    std::vector<bool> stub(nodes_.size(), false);
    for (size_t i = static_cast<size_t>(trunkNodes); i < nodes_.size(); ++i) {
        const int parent = nodes_[i].parent;
        stub[i] = parent < trunkNodes ? reach[i] < 0.9f && nodes_[i].position.y < tp.trunkHeight + 0.25f * tp.crownHeight
                                      : stub[static_cast<size_t>(parent)];
        if (stub[i]) nodes_[i].leafScale = 0.f;
    }
}

// ── Dead limbs ───────────────────────────────────────────────────
void TreeGenerator::growDeadLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep) {
    for (int i = 0; i < tp.deadLimbs; ++i) {
        // More of them, and longer, close under the crown.
        const float u = std::sqrt(rng.nextFloat());
        const float y = tp.trunkHeight * (0.38f + 0.64f * u);
        int prev = std::clamp(static_cast<int>(std::round(y / trunkStep)), 1, trunkNodes - 1);
        // As long, against the crown, as the limbs they once were.
        const float az = rng.nextFloat(0.f, 6.28318530718f),
                    length = (0.25f + 1.1f * u * u) * rng.nextFloat(0.5f, 1.2f) * std::max(tp.crownRadiusX / 1.3f, 1.f);
        Vector3 dir{std::cos(az), rng.nextFloat(-0.25f, 0.25f), std::sin(az)};
        auto grow = [&](int from, const Vector3& way, float step) {
            TreeNode n;
            n.position.copy(nodes_[static_cast<size_t>(from)].position).addScaledVector(way, step);
            n.parent = from;
            n.depth = nodes_[static_cast<size_t>(from)].depth + 1;
            n.dead = true;
            n.leafScale = 0.f;
            const int idx = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(from)].children.push_back(idx);
            nodes_.push_back(n);
            return idx;
        };
        constexpr int segs = 7;
        for (int s = 0; s < segs; ++s) {
            dir.x += rng.nextFloat(-0.30f, 0.30f);
            dir.z += rng.nextFloat(-0.30f, 0.30f);
            dir.y += rng.nextFloat(-0.34f, 0.24f);
            dir.normalize();
            prev = grow(prev, dir, length / segs);
            // What is left of its own side branches.
            if (s < 2 || s == segs - 1 || rng.nextFloat() > 0.65f) continue;
            Vector3 side{dir.x + rng.nextFloat(-1.f, 1.f), dir.y + rng.nextFloat(-0.7f, 0.5f), dir.z + rng.nextFloat(-1.f, 1.f)};
            int twig = prev;
            const float step = length / segs * rng.nextFloat(0.5f, 1.3f);
            for (int k = 0; k < 2; ++k) {
                side.y += rng.nextFloat(-0.45f, 0.35f);
                side.normalize();
                twig = grow(twig, side, step);
            }
        }
    }
}

// How much higher than its growth a point of the crown ends up.
float TreeGenerator::limbSweep(const TreeParams& tp, const Vector3& p) const {
    const Vector3 axis = trunkShape_.offsetAt(p.y);
    const float reach = std::hypot(p.x - axis.x, p.z - axis.z);
    return tp.limbRise * reach - tp.limbSag * reach * reach;
}

// ── Smoothing ────────────────────────────────────────────────────
//
// The colonisation loop aims every segment at the points nearest to it
// at that moment, so a branch arrives zig-zagging, with right angles in
// the twigs. Relaxing each node toward the middle of its neighbours
// along the branch leaves the sweep and takes out the kinks. Tips stay
// where they grew, and the first `fixed` nodes (the trunk) do too.
void TreeGenerator::smoothBranches(int fixed) {
    std::vector<int> reach(nodes_.size(), 1);
    for (size_t i = nodes_.size(); i-- > 1;) {
        reach[static_cast<size_t>(nodes_[i].parent)] += reach[i];
    }
    std::vector<Vector3> next(nodes_.size());
    for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < nodes_.size(); ++i) {
            const auto& n = nodes_[i];
            next[i] = n.position;
            if (static_cast<int>(i) < fixed || n.children.empty()) continue;
            const int on = *std::max_element(n.children.begin(), n.children.end(), [&](int a, int b) {
                return reach[static_cast<size_t>(a)] < reach[static_cast<size_t>(b)];
            });
            Vector3 middle;
            middle.addVectors(nodes_[static_cast<size_t>(n.parent)].position,
                              nodes_[static_cast<size_t>(on)].position)
                    .multiplyScalar(0.5f);
            next[i].lerp(middle, 0.55f);
        }
        for (size_t i = 0; i < nodes_.size(); ++i) nodes_[i].position = next[i];
    }
}

// Which nodes are tips, and how far every other one is from its furthest.
void TreeGenerator::measureTips() {
    for (auto& n : nodes_) {
        n.terminal = n.children.empty();
        n.tipDistance = 0.f;
    }
    for (size_t i = nodes_.size(); i-- > 1;) {
        auto& parent = nodes_[static_cast<size_t>(nodes_[i].parent)];
        parent.tipDistance = std::max(parent.tipDistance,
                                      nodes_[i].tipDistance + nodes_[i].position.distanceTo(parent.position));
    }
}

// ── Pendulous whip shoots ────────────────────────────────────────
//
// Grown from the tips the colonisation loop finished on, each starting
// along the shoot that carries it and falling to vertical over its own
// length — a birch whip leaves the limb at whatever angle the limb ends
// at and is hanging straight down well before its tip. Gravity is
// integrated as a weight that RAMPS (t²) rather than a constant
// downward bias: a constant one bends the first segment as hard as the
// last, which reads as a branch that was aimed at the ground rather
// than one that fell to it.
//
// These carry foliage like any other thin twig (they are terminal, and
// deep), so the crown's lower fringe becomes the curtain of leaves that
// gives the species its silhouette.
void TreeGenerator::growPendants(const TreeParams& tp, math::Rng& rng) {
    if (tp.pendantLength <= 0.f || tp.pendantDensity <= 0.f) return;

    auto u01 = [](math::Rng& r) { return r.nextFloat(); };
    auto u11 = [](math::Rng& r) { return r.nextFloat(-1.f, 1.f); };

    const int segs = std::max(2, static_cast<int>(std::round(tp.pendantLength / tp.segmentLength)));
    const float step = tp.pendantLength / static_cast<float>(segs);
    // Snapshot the count: the pendants appended below are themselves
    // tips, and letting them grow pendants of their own would run the
    // crown into the ground one whip at a time.
    const size_t tipCount = nodes_.size();

    for (size_t ni = 0; ni < tipCount; ++ni) {
        // Every tip is a candidate, and a few places on the thin wood
        // behind it: a curtain that hangs from the rim alone is hollow.
        const bool tip = nodes_[ni].children.empty();
        if (!tip && nodes_[ni].tipDistance > tp.segmentLength * 5.f) continue;
        if (u01(rng) > tp.pendantDensity * (tip ? 1.f : 0.3f)) continue;
        // Length varies per whip; a curtain of equal-length shoots
        // hangs to a dead-level hem.
        const float lengthScale = 0.55f + 0.75f * u01(rng);

        Vector3 dir{0.f, 1.f, 0.f};
        if (nodes_[ni].parent >= 0) {
            dir.subVectors(nodes_[ni].position,
                           nodes_[static_cast<size_t>(nodes_[ni].parent)].position);
            if (dir.lengthSq() > 1e-8f) dir.normalize();
            else dir.set(0.f, 1.f, 0.f);
        }

        Vector3 pos;
        pos.copy(nodes_[ni].position);
        int prev = static_cast<int>(ni);
        for (int s = 0; s < segs; ++s) {
            const float t = (static_cast<float>(s) + 1.f) / static_cast<float>(segs);
            const float w = t * t;// gravity accumulates along the shoot
            Vector3 d;
            d.set(dir.x * (1.f - w),
                  dir.y * (1.f - w) - w,
                  dir.z * (1.f - w));
            d.x += u11(rng) * tp.randomness * 0.8f;
            d.z += u11(rng) * tp.randomness * 0.8f;
            if (d.lengthSq() < 1e-8f) d.set(0.f, -1.f, 0.f);
            d.normalize();
            if (pos.y + d.y * step * lengthScale < std::min(0.4f + tp.leafSize, 0.5f * tp.trunkHeight)) break;// its leaves stay off the ground

            TreeNode n;
            n.position.copy(pos).addScaledVector(d, step * lengthScale);
            n.parent = prev;
            n.depth = nodes_[static_cast<size_t>(prev)].depth + 1;
            n.hanging = true;
            const int idx = static_cast<int>(nodes_.size());
            nodes_[static_cast<size_t>(prev)].children.push_back(idx);
            nodes_.push_back(n);
            prev = idx;
            pos.copy(n.position);
        }
    }
}

// ── Side shoots ──────────────────────────────────────────────────
// (TreeParams::sideShoots.) Two stretches each, one side and then the
// other. Off a whip they hang with it; off a limb they first stand up
// and out, longer the farther in, so the limb is clothed from above as
// well and does not lie bare on top of its own leaves.
void TreeGenerator::growSideShoots(const TreeParams& tp, math::Rng& rng) {
    if (tp.sideShoots <= 0.f || tp.sideShootLength <= 0.f) return;
    measureTips();
    const size_t grown = nodes_.size();
    float turn = 0.f, due = 0.f;
    for (size_t ni = 1; ni < grown; ++ni) {
        const auto& n = nodes_[ni];
        if (n.dead || (n.trunk && n.position.y < tp.trunkHeight + 0.45f * tp.crownHeight)) continue;
        const Vector3 from = nodes_[static_cast<size_t>(n.parent)].position, to = n.position;
        Vector3 along, u, v;
        along.subVectors(to, from);
        const float length = along.length();
        if (length < 1e-4f) continue;
        along.divideScalar(length);
        buildFrame(along, u, v);
        const bool hanging = n.hanging;
        const int depth = n.depth;
        // 0 where the leafy ends begin, 1 a couple of metres further in.
        const float inner = hanging ? 0.f : std::clamp((n.tipDistance - tp.pendantLength - tp.needledLength) / 2.f, 0.f, 1.f);
        for (due += length * tp.sideShoots * (1.f - 0.35f * inner); due >= 1.f; due -= 1.f) {
            turn += 2.4f + 0.7f * rng.nextFloat(-1.f, 1.f);
            const float reach = tp.sideShootLength * rng.nextFloat(0.35f, 1.f) * (1.f + 1.2f * inner);
            Vector3 dir;
            dir.copy(along).multiplyScalar(0.75f).addScaledVector(u, std::cos(turn)).addScaledVector(v, std::sin(turn));
            if (!hanging) dir.y += 0.9f;
            dir.normalize();
            Vector3 at = to;
            int prev = static_cast<int>(ni);
            for (int s = 0; s < 2; ++s) {
                dir.y -= (hanging ? 0.55f : s == 0 ? 0.f : 1.1f) * rng.nextFloat(0.6f, 1.3f);
                dir.normalize();
                at.addScaledVector(dir, 0.5f * reach);
                if (at.y < std::min(0.4f, 0.4f * tp.trunkHeight)) break;
                TreeNode shoot;
                shoot.position = at;
                shoot.parent = prev;
                shoot.depth = depth + 1 + s;
                shoot.hanging = true;
                const int idx = static_cast<int>(nodes_.size());
                nodes_[static_cast<size_t>(prev)].children.push_back(idx);
                nodes_.push_back(shoot);
                prev = idx;
            }
        }
    }
}

// ── Branch radii ─────────────────────────────────────────────────
//
// The pipe model: a branch is as thick as what it carries, child radii
// summed at radiusExponent, scaled so the root has the trunk radius.
// That alone leaves the twigs far too thick, because the skeleton has
// hundreds of tips where a tree has tens of thousands, so the sum runs
// out early. A branch is therefore never thicker than one of its length
// can be: thickness goes with length to the power 3/2 (a longer branch
// has to be stouter to carry itself), down to minBranchRadius at a tip.
// The same rule tapers the bare trunk.
void TreeGenerator::computeRadii(const TreeParams& tp) {
    // Children always have higher indices than parents (nodes are only
    // appended), so a reverse sweep sees them first.
    const float e = tp.radiusExponent;
    for (size_t i = nodes_.size(); i-- > 0;) {
        auto& node = nodes_[i];
        float sum = 0.f;
        for (const int c : node.children) sum += std::pow(nodes_[static_cast<size_t>(c)].radius, e);
        node.radius = node.children.empty() ? tp.minBranchRadius : std::pow(sum, 1.f / e);
    }
    if (nodes_.empty() || nodes_[0].radius < 1e-8f) return;
    const float scale = tp.trunkRadius / nodes_[0].radius;
    const float height = std::max(nodes_[0].tipDistance, 1e-3f);
    for (auto& n : nodes_) {
        const float byLength = tp.minBranchRadius +
                               1.15f * tp.trunkRadius * std::pow(n.tipDistance / height, 1.5f);
        n.radius = std::min(n.radius * scale, byLength);
        if (n.dead) n.radius = std::max(n.radius, 0.006f + 0.016f * n.tipDistance);
    }
}
