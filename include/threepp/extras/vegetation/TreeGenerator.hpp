// Procedural tree mesh generator (CPU).
//
// Pipeline:
//   1. buildSkeleton()     — grow the branches. Broadleaves and old pines by
//                            space colonisation (Runions et al. 2007): limbs off
//                            a leader steer toward points scattered in the crown,
//                            gathered in clouds. Spruces as whorls off a straight
//                            trunk. Deterministic for a fixed seed.
//   2. makeTrunkGeometry() — one tapered tube per branch, in a single indexed
//                            BufferGeometry (position, normal, uv, color).
//   3. makeLeafGeometry()  — the foliage on the thin wood: single leaves,
//                            needle sprays, sprig cards or puffs (LeafStyle).
//
// Both meshes take a TreeDetail, for thinner copies of the same tree.
// TreeLod.hpp makes the whole set of levels, down to a baked impostor.
//
// Header-only, dependency-free beyond threepp core.
//
// Coordinate convention: +Y is up.  The trunk grows from the origin upward (its
// root flare reaches a little below it); the crown envelope is centred above the
// trunk at (0, trunkHeight + crownHeight/2, 0).

#ifndef THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP
#define THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"// LeafShape (species blade outline)
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace threepp::vegetation {

    // ── Crown envelope shapes ────────────────────────────────────────────
    enum class CrownShape {
        Sphere = 0,
        Ellipsoid = 1,
        Cone = 2,
        Hemisphere = 3,
        Cylinder = 4,
        Ovoid = 5,// an egg, widest a third of the way up and rounded on top: most grown broadleaves
    };

    // ── Leaf rendering style ─────────────────────────────────────────────
    enum class LeafStyle {
        Quad = 0,     // single flat quad per leaf (cheap, needs a cutout texture to look good)
        Cluster = 1,  // several flat quads jittered around the tip
        CrossQuad = 2,// crossed quad pair (volumetric from any angle)
        Blob = 3,     // low-poly foliage puffs (spheres) — reads as a canopy untextured
        Frond = 4,    // needle sprays: short folded cards standing off the branch to
                      // both sides and hanging from it, one by one (conifers). Use
                      // with a needle cutout and BranchingMode::Whorl.
        Blade = 5,    // one small folded blade per leaf, on its own stalk. What a
                      // broadleaf looks like up close: thousands of separate leaves
                      // with sky between them. The map holds single leaves, each
                      // filling its cell from the stalk (low v) to the tip.
        Leaf = 6,     // every leaf a small opaque mesh on a stalk of its own, a few
                      // to a short shoot (a birch): no map and no cutout. The
                      // colour is in the vertices, and every level is geometry.
        Needle = 7,   // every shoot a narrow dark core with its needles standing out
                      // of it, each needle one opaque triangle: no map and no cutout
                      // (a spruce). The colour is in the vertices. Use with
                      // BranchingMode::Whorl, which grows the twigs and shoots for it.
    };

    // ── Skeleton construction mode ───────────────────────────────────────
    enum class BranchingMode {
        Colonise = 0,// space colonisation (Runions 2007) — broadleaf crowns
        Whorl = 1,   // monopodial trunk + whorled, drooping branches — conifers
    };

    // ── Configurator-facing knobs ────────────────────────────────────────
    struct TreeParams {
        unsigned int seed = 1337;

        // ── Trunk ────────────────────────────────────────────────────────
        float trunkHeight = 4.0f;
        // How much of trunkHeight a tree may do without, drawn from its seed:
        // its crown then starts that much lower and reaches the same top. A
        // pine in a wood has lost its low limbs, one in the open keeps them.
        // 0: every seed alike. (BranchingMode::Colonise.)
        float crownBaseSpread = 0.f;
        float trunkRadius = 0.12f;

        // ── Crown envelope ───────────────────────────────────────────────
        CrownShape crownShape = CrownShape::Ellipsoid;
        float crownRadiusX = 3.0f;
        float crownRadiusZ = 3.0f;
        float crownHeight = 5.0f;
        // Foliage masses the crown is made of; 0 spreads it evenly. A grown
        // crown is a few dozen rounded clouds of leaves with sky between them,
        // and an even one reads as a ball.
        int crownClumps = 0;
        float clumpHeight = 0.72f;// of a cloud's width: low for the flat plates of a pine

        // ── Limbs (Colonise mode) ────────────────────────────────────────
        // How far into the crown the trunk runs on as one leader, 0..1 of
        // crownHeight, and the limbs it carries on the way: their spacing (m)
        // and how steeply they rise from the trunk at the crown's base
        // (radians above level; they steepen toward the top). At 0 the trunk
        // ends at trunkHeight and every limb leaves that one point.
        float leaderFraction = 0.f;
        float limbSpacing = 0.45f;
        float limbPitch = 0.5f;
        // The sweep of the limbs: they climb limbRise metres per metre of reach
        // from the trunk and sink limbSag per square metre of it, so they leave
        // the trunk steeply, bend over and end level or hanging. The whole crown
        // follows the curve, twigs included, and keeps its outline.
        float limbRise = 0.f;
        float limbSag = 0.f;
        // Dead limbs left on the trunk below the crown: short, crooked and bare.
        int deadLimbs = 0;

        // ── Space colonisation ───────────────────────────────────────────
        int attractorCount = 800;
        float influenceDistance = 4.0f;
        float killDistance = 0.8f;
        float segmentLength = 0.4f;
        int maxIterations = 200;
        float randomness = 0.08f;
        float tropism = -0.02f;

        // ── Branch geometry ──────────────────────────────────────────────
        float radiusExponent = 2.2f;
        float minBranchRadius = 0.006f;// at the tips (m)
        int radialSegments = 6;        // round a limb; the trunk gets up to twice this, a twig 3

        // ── Pendulous shoots (Colonise mode) ─────────────────────────────
        //
        // The long whip shoots that hang off the limbs of a birch — the
        // "pendula" in Betula pendula — and the trait that most identifies the
        // species at a distance.
        //
        // They cannot come out of the colonisation loop itself: growth is
        // steered by attractors, the crown envelope holds none BELOW the
        // branches, and a downward bias there just fights the envelope and
        // flattens the crown. So they are grown afterwards, hanging out of the
        // tips the crown already reached.
        float pendantLength = 0.f;  // world units; 0 disables
        float pendantDensity = 0.7f;// 0..1 fraction of tips that carry one
        // Thin side shoots along the limbs and the whips, per metre of them:
        // what the leaves of a birch sit on, and what makes its crown a haze of
        // twigs and not a few dozen wires. 0 grows none.
        float sideShoots = 0.f;
        float sideShootLength = 0.22f;// m, the longest at the rim; about twice that well inside the crown

        // ── Skeleton mode ────────────────────────────────────────────────
        BranchingMode branchingMode = BranchingMode::Colonise;

        // ── Whorl mode (conifers) — ignored unless branchingMode == Whorl ─
        // A straight monopodial trunk carries rings ("whorls") of branches at
        // regular height intervals; branch length follows the crown profile
        // (long at the base → short at the apex) so the silhouette is conical.
        float whorlSpacing = 0.65f;      // vertical gap between whorls (world units)
        int branchesPerWhorl = 5;        // branches radiating from each whorl ring
        float whorlJitter = 0.35f;       // 0..1 azimuth + spacing randomisation
        float branchDroop = 0.38f;       // how far a long low limb sags along its length (radians)
        float branchTipUpturn = 0.35f;   // spruce: how far its outer half turns back up (radians)
        float crownProfileExponent = 1.3f;// >1 = slimmer spire, <1 = fuller cone
        float sideTwigDensity = 0.6f;    // 0..1 second-order twigs per branch node
        float branchLength = 0.f;        // base branch length; 0 → derive from crownRadiusX
        float bareInner = 0.30f;         // share of an old branch, from the trunk out, that has lost its needles
        // Side twigs, alternately left and right along a limb, and the shoots
        // off them (the shoots only with LeafStyle::Needle).
        float twigSpacing = 0.072f;      // between two side twigs along a limb (m)
        float twigHang = 1.f;            // the twigs of the low crown: 0 lie in flat sprays, 1 hang as curtains
        float shootSpacing = 0.042f;     // between two shoots along a twig (m)
        float shootLength = 0.13f;       // of a shoot (m)
        float needledLength = 0.55f;     // how far back from its tip a limb keeps its needles, or its leaves with LeafStyle::Leaf (m); a twig three quarters of that

        // ── Needles as geometry (LeafStyle::Needle) ──────────────────────
        // A needle's length is leafSize. One drawn needle stands for several:
        // at the width of a real one it would be a fifth of a pixel from 5 m.
        float needleWidth = 0.0052f;     // at its base (m)
        float needleDensity = 105.f;     // needles per metre of shoot
        float needleCore = 0.016f;       // width of a shoot's dense middle, where the needles overlap (m)
        float needleParting = 0.6f;      // share of the needles that lie out to the two sides of the shoot

        // ── Trunk shape variation (both modes) ───────────────────────────
        // Per-seed whole-tree lean + a multi-octave noise bend replace the old
        // single sine so no two trunks share a curve; a slow frame twist spirals
        // the bark ridges (per-seed handedness).
        float trunkLean = 0.05f;         // max whole-tree lean (radians, random azimuth)
        float trunkBend = 1.0f;          // multiplier on the bend-polyline amplitude
        float trunkTwist = 0.5f;         // bark-ridge spiral rate (radians / world unit)

        // ── Bark cross-section (both modes) ──────────────────────────────
        // Non-circular tube profile (periodic in the angular coordinate so the
        // j=0/j=R seam matches). Distinct per species: birch nearly smooth, oak
        // gnarly, spruce lightly plated.
        float barkBumpAmp = 0.10f;       // primary lobe amplitude (fraction of radius)
        int barkBumpLobes = 3;           // primary lobe count
        float barkBumpAmp2 = 0.05f;      // secondary (finer) lobe amplitude
        int barkBumpLobes2 = 7;          // secondary lobe count
        float rootFlareAsym = 0.5f;      // 0..1 buttress-lobe strength at the base
        // Roots that leave the trunk as ridges and run out over the ground, about
        // this many (0 = none: the trunk ends in its flare). They are shaped for
        // level ground; on a slope place the tree with followSlope (TreeLod.hpp).
        int surfaceRoots = 0;
        float rootReach = 4.5f;          // how far from the trunk's middle they go under, in trunk radii
        float rootGirth = 0.30f;         // how thick they leave it, in trunk radii
        // Surface character of the bark texture — see makeBarkTextures.
        BarkStyle barkStyle = BarkStyle::Furrowed;
        // How dark the thinnest twigs go relative to the bole, written into the
        // trunk mesh's vertex colours (1 = no change; needs vertexColors on the
        // bark material).
        //
        // One bark texture over the whole skeleton paints twigs in bole colour,
        // and on a birch that is wrong in the most visible way there is: the
        // hanging shoots come out as bright white wires through the canopy,
        // where the real thing is dark red-brown and only the trunk is white.
        // The darkening is warm-biased, so twigs go brown rather than grey.
        float twigShade = 1.0f;
        // The thickness, as a share of trunkRadius, down to which a branch wears
        // the bole's bark: a third on most trees, a seventh on a birch, whose
        // limbs are white far out into the crown.
        float barkReach = 0.33f;
        // Colour of the bark high on the tree relative to the foot, blended in
        // over the middle of the height: a Scots pine is grey and plated below
        // and thin and orange above.
        std::array<float, 3> upperBark = {1.f, 1.f, 1.f};
        // ... and at the foot, up to about footHeight metres with a ragged edge:
        // an old birch is white above a base of dark, broken bark.
        std::array<float, 3> footBark = {1.f, 1.f, 1.f};
        float footHeight = 0.f;

        // ── Leaves ───────────────────────────────────────────────────────
        LeafStyle leafStyle = LeafStyle::CrossQuad;
        // Width of a conifer's spray as a share of its length (LeafStyle::Frond).
        // At 1 it is a whole forked spray, the spruce's. Narrow, about a third,
        // it is one shoot with its needles, the pine's: a wide card blurs into a leaf
        // a few metres off, a narrow one into a stroke.
        float sprayWidth = 1.f;
        // Blade outline the leaf-card atlas is drawn with. Purely a texture
        // concern, but it belongs with the species description — see
        // makeLeafClusterTexture.
        LeafShape leafShape = LeafShape::Ovate;
        float leafSize = 0.7f;// quad half-size (card), or puff radius for Blob
        float leafDensity = 0.9f;
        int leavesPerCluster = 5;
        // Tessellation of a LeafStyle::Blob puff (UV sphere). 5×8 = 80 triangles
        // is the fjord-demo silhouette at ~1000 far trees; a forest planted from
        // a canopy model instances the same prototype tens of thousands of times,
        // where 80 tris × 3 puffs × ~700 tips is the whole frame budget. Drop to
        // 3×5 (30 tris) for a distance tier — the puff is a handful of pixels and
        // the lumpiness noise, not the segment count, carries its outline.
        // Default stays 5×8 so every existing caller is byte-identical.
        int blobLatSegs = 5;
        int blobLonSegs = 8;
        // The leaf map is an N×N grid of INDEPENDENT sprig variants; every card
        // picks one cell and a random horizontal mirror (2·N² distinct cards).
        //
        // With one tile, every card in the forest is the same image at the same
        // orientation, and a canopy stops reading as leaves the moment the
        // viewer resolves a card: it becomes one square stamp repeated a
        // thousand times. No amount of per-card tint or size jitter hides a
        // repeated SILHOUETTE ([[procedural-avoid-perfect-repetition]]).
        //
        // Must match the `variants` argument the leaf texture was generated
        // with — makeLeafClusterTexture / makeNeedleFrondTexture default to the
        // same 2, so the pair agrees unless a caller supplies its own atlas.
        // Set to 1 when using a hand-authored single-sprig texture.
        int leafAtlasCells = 2;
        // How far the sprigs stand off the twig they grow on: 0 along it, 1 at
        // about 45 degrees. (For LeafStyle::Blob, the scatter of the puffs in
        // world units.)
        float leafSpread = 0.5f;
        float leafClumping = 0.5f;// 0 = solid shell, →1 = clumped with sky-gaps
        // How far the card leans from "upright" toward "follows the shoot".
        //
        // 0 stands every card up regardless of the twig it grows on — right for
        // a canopy of ascending shoots. 1 aligns the card with the shoot, which
        // on a pendulous species points DOWN, so the sprig hangs from its stem
        // instead of standing on it. The atlas is drawn stem-at-low-v and the
        // card spans v along this axis, so pointing the axis down is what puts
        // the stem at the top and drapes the leaflets below it — no separate
        // "upside down" texture needed.
        float leafDroop = 0.f;
        float leafSpacing = 0.03f;// between two short shoots along the wood (m), LeafStyle::Leaf
        // Strength of the baked canopy occlusion written into the leaf vertex
        // colours (see makeLeafGeometry). 0 disables it and leaves foliage lit
        // only by its own normals — flat, with no interior depth.
        float foliageOcclusion = 1.0f;
        // Baked canopy occlusion on LeafStyle::Blob puffs, PER VERTEX, as a
        // multiple of foliageOcclusion. 0 (the default, and byte-identical to
        // the old behaviour) shades a puff with ONE tint sampled at its CENTRE.
        //
        // A card carries the occlusion of the point it is drawn at, so a card
        // canopy's outer shell is exposed and its core is dark. A puff sampled
        // at its centre carries the CORE value over its whole surface — the
        // visible shell included — which at leaf-size radii is a voxel or two
        // away from where the pixels are. The tint is not just brightness (it
        // also swings hue from open-canopy yellow-green to buried blue-green),
        // so the far tier ends up hue-shifted against the near one even after
        // the albedos are matched. Sampling per vertex puts each part of the
        // puff on its own occlusion, and >1 pushes the contrast further.
        //
        // MEASURED, and it is why the default is 0. On the fjord demo's far
        // tier it is the wrong lever for the bright-speckle end: the visible
        // SHELL of a puff really is more exposed than its centre, so shading it
        // per vertex makes the sunward cap brighter, not darker. All-L0 against
        // all-L1 over the same frame (geiranger, a lit bench at ~250 m,
        // green-dominant tree mask): tree pixels over G=90 went 0.75% -> 1.00%
        // against the card tier's 0.59% under the demo sun, with the means and
        // G/R unchanged inside 2%. The far tier's residual is COVERAGE (an
        // opaque sphere against a cutout canopy), not baked occlusion.
        float blobOcclusion = 0.f;

        // ── Albedo hints (sRGB) ──────────────────────────────────────────
        std::array<float, 3> barkColor = {0.35f, 0.25f, 0.18f};
        std::array<float, 3> leafColor = {0.25f, 0.45f, 0.15f};

        // Field-wise, which is exactly what a parameter block means by equal:
        // two TreeParams that compare equal describe the same tree, so a
        // caller can skip regenerating one. The editor's TreeConfig defaults
        // its own comparison to this.
        bool operator==(const TreeParams&) const = default;
    };

    // ── Internal skeleton node ───────────────────────────────────────────
    namespace detail {
        struct TreeNode {
            Vector3 position;
            int parent = -1;
            std::vector<int> children;
            float radius = 0.f;
            int depth = 0;
            bool terminal = false;
            // Multiplier on the foliage card size carried by this node.
            //
            // A conifer's apex sprays are SHORT — the crown profile takes branch
            // length to nearly zero at the leader — but a card size fixed by
            // leafSize alone stays full width there, so the top whorls end up
            // wider than the branches holding them and the tree finishes in a
            // club instead of a spire. The whorl builder tapers this with the
            // crown profile; space colonisation leaves it at 1.
            float leafScale = 1.f;
            // The longest way out from here to a tip, along the branches (m).
            float tipDistance = 0.f;
            bool hanging = false;// part of a pendulous whip shoot (growPendants)
            bool trunk = false;  // part of the trunk or its leader
            bool dead = false;   // part of a dead limb: no leaves
            // ── Whorl mode ───────────────────────────────────────────────
            Vector3 up{0.f, 1.f, 0.f};// the side its needles part from: up for a level spray, outward for a hanging one
            // Where on its parent's own stretch this branch leaves: 1 at the parent
            // itself, less for a shoot that leaves between two nodes of its twig.
            float along = 1.f;
            bool sheathed = false;    // its wood is hidden by its needles: no mesh
            unsigned char order = 0;  // 0 trunk, 1 limb, 2 side twig, 3 shoot, 4 a shoot's fork
        };
    }// namespace detail

    // ── Detail of the generated meshes ───────────────────────────────────
    //
    // Both meshes of a tree can be built at any detail from the one skeleton,
    // so a level of detail is a thinner copy of the same tree and not another
    // tree (TreeLod.hpp builds a whole set).
    struct TreeDetail {
        float minRadius = 0.f;      // branches thinner than this are left out (m); the trunk always runs to its tip
        float foliage = 1.f;        // share of the leaf cards kept; the kept ones grow to cover for the rest
        float roundness = 1.f;      // multiplier on the sides round a trunk or limb
        float bendTolerance = 0.07f;// radians a branch may turn between two rings
    };

    // ── Generator ────────────────────────────────────────────────────────
    class TreeGenerator {

    public:
        explicit TreeGenerator(unsigned int seed = 1337) { reseed(seed); }

        void reseed(unsigned int seed) {
            seed_ = seed ? seed : 1u;
        }

        [[nodiscard]] unsigned int seed() const { return seed_; }
        [[nodiscard]] int nodeCount() const { return static_cast<int>(nodes_.size()); }

        // A whole leaf of LeafStyle::Leaf: three triangles either side of the
        // midrib and one for the stalk. A thinned one is two.
        static constexpr int kLeafTriangles = 7;

        // ── Step 1: build the branching skeleton ─────────────────────────
        //
        // Standard space colonisation (Runions et al. 2007): every node in
        // the tree competes for nearby attractors each iteration, not just
        // the active tips.  This is what produces branching — when several
        // nodes claim disjoint attractor subsets they each grow a child,
        // splitting the tree.
        void buildSkeleton(const TreeParams& species) {
            // Conifers use the explicit whorl builder; broadleaf crowns use space
            // colonisation. Both fill the same nodes_ structure.
            if (species.branchingMode == BranchingMode::Whorl) {
                buildWhorlSkeleton(species);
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
                detail::TreeNode n;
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

                    detail::TreeNode child;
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

        // ── Step 2: skin the skeleton into trunk/branch geometry ─────────
        //
        // One tube per branch. At a fork the thickest child carries the tube on
        // and the others start new ones, so the trunk is a single surface from
        // the root to the leader. A side branch's tube starts inside its parent
        // at its OWN thickness (with a small collar); started at the parent's it
        // is a cone as wide as the trunk, and a trunk full of those is spiked
        // with fins.
        [[nodiscard]] std::shared_ptr<BufferGeometry> makeTrunkGeometry(const TreeParams& tp,
                                                                        const TreeDetail& level = {}) const {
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

            std::vector<float> positions, normals, uvs, colors;
            std::vector<unsigned int> indices;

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

            struct Ring {
                Vector3 position;
                float radius = 0.f;
            };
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
                    const float flareTop = std::min(tp.trunkRadius * 4.f, path.back().position.y * 0.5f);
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

                const int len = static_cast<int>(rings.size());
                const float girth = isRoot ? pathAt(path, path.front().position.y).radius : rings[1].radius;
                const float relative = std::clamp(girth / std::max(tp.trunkRadius, 1e-4f), 0.f, 1.f);
                const int R = std::max(3, static_cast<int>(std::round(
                        2.f * static_cast<float>(tp.radialSegments) * std::sqrt(relative) * level.roundness)));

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

                const auto base = static_cast<unsigned int>(positions.size() / 3);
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
                        positions.insert(positions.end(), {p.x, p.y, p.z});
                        normals.insert(normals.end(), {n.x, n.y, n.z});
                        uvs.push_back(u0 + static_cast<float>(j) / static_cast<float>(R) * tiles / kBarkRepeatU);
                        uvs.push_back(v0 + arc[static_cast<size_t>(i)] / (kBarkTileHeight * kBarkRepeatV));
                        float foot = 0.f;
                        if (isRoot && tp.footHeight > 0.f) {
                            // Patches of old bark, closed at the ground and fewer
                            // and fewer up to one and a half times footHeight.
                            const float f = 5.f / std::sqrt(std::max(tp.footHeight, 0.2f));
                            const float patch = 0.7f * noise3(p.x * 1.2f * f, p.y * 0.8f * f, p.z * 1.2f * f) +
                                                0.3f * noise3(p.x * 2.8f * f, p.y * 2.f * f, p.z * 2.8f * f);
                            foot = std::clamp((patch + 0.42f - 0.80f * p.y / tp.footHeight) / 0.07f, 0.f, 1.f);
                        }
                        colors.insert(colors.end(), {tint.x * (1.f + (tp.footBark[0] - 1.f) * foot),
                                                     tint.y * (1.f + (tp.footBark[1] - 1.f) * foot),
                                                     tint.z * (1.f + (tp.footBark[2] - 1.f) * foot)});
                    }
                }

                if (isRoot && rooted) {
                    std::vector<Vector3> rim;
                    for (int j = 0; j < R; ++j) rim.push_back(at(0, j));
                    appendFoot(tp, level, bole, footTopY, rim, base, tiles, twigTint(tp.trunkRadius), positions, normals, uvs, colors, indices);
                }

                // Connect adjacent rings (CCW winding from outside).
                const auto stride = static_cast<unsigned int>(R + 1);
                for (int i = 0; i < len - 1; ++i) {
                    for (int j = 0; j < R; ++j) {
                        const unsigned int a = base + static_cast<unsigned int>(i) * stride + static_cast<unsigned int>(j);
                        const unsigned int b = a + 1, c = a + stride, d = c + 1;
                        indices.insert(indices.end(), {a, b, c, b, d, c});
                    }
                }
            }

            auto geo = std::make_shared<BufferGeometry>();
            geo->setIndex(indices);
            geo->setAttribute("position", FloatBufferAttribute::create(positions, 3));
            geo->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
            geo->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));
            geo->setAttribute("color", FloatBufferAttribute::create(colors, 3));
            geo->computeBoundingBox();
            geo->computeBoundingSphere();
            return geo;
        }

        // ── Step 3: leaf quads at terminal branch tips ───────────────────
        [[nodiscard]] std::shared_ptr<BufferGeometry> makeLeafGeometry(const TreeParams& tp,
                                                                       const TreeDetail& level = {}) const {
            if (nodes_.empty()) return std::make_shared<BufferGeometry>();

            math::Rng rng(tp.seed ^ 0xBEEF);
            auto unit = [](math::Rng& r) { return r.nextFloat(); };
            auto angle = [](math::Rng& r) { return r.nextFloat(0.f, 6.28318530718f); };
            auto sizeVar = [](math::Rng& r) { return r.nextFloat(0.85f, 1.15f); };

            std::vector<float> positions, normals, uvs, colors;
            std::vector<unsigned int> indices;
            unsigned int baseVert = 0;

            // The share of the cards a reduced mesh keeps, and how much those
            // grow so the crown keeps its leaf area. Which cards stay is a hash
            // of the card and not a draw from `rng`, so every card that stays
            // is where it is in the full mesh.
            const float share = std::clamp(level.foliage, tp.leafStyle == LeafStyle::Leaf || tp.leafStyle == LeafStyle::Needle ? 0.001f : 0.02f, 1.f);
            // (Conifer sprays lie over each other, so they need to grow less.)
            const float grow = tp.leafStyle == LeafStyle::Leaf ? (share < 1.f ? 1.06f * std::pow(share, -0.45f) : 1.f)// fitted to the sky the crown hides
                                                               : std::pow(share, tp.leafStyle == LeafStyle::Frond ? -0.40f : -0.5f);
            auto dropped = [&](size_t node, int card) {
                return share < 1.f && hashf(static_cast<int>(node), card, 71) > share;
            };

            // The canopy's vertical extent, for the top-lit tonal gradient.
            float canopyMinY = std::numeric_limits<float>::max();
            float canopyMaxY = -std::numeric_limits<float>::max();
            for (const auto& n : nodes_) {
                if (!bearsFoliage(n, tp)) continue;
                canopyMinY = std::min(canopyMinY, n.position.y);
                canopyMaxY = std::max(canopyMaxY, n.position.y);
            }
            const float canopySpan = std::max(0.5f, canopyMaxY - canopyMinY);

            // ── Canopy occupancy grid (drives per-card AO) ────────────────
            //
            // Without this, every card is lit purely by its own normal, so a
            // canopy renders as full sun on whatever faces the light and pure
            // shadow-map black behind it — no mid-tones, which is exactly what
            // makes procedural foliage read as plastic. Real canopies are a
            // participating volume: a leaf is dimmed by how much foliage sits
            // between it and the sky, and by how buried it is in the crown.
            //
            // Both terms are cheap to bake here: voxelise the leaf-bearing nodes
            // once, then per card (a) march the column above it for sky
            // occlusion and (b) read the local neighbourhood for burial depth.
            // The result goes into the vertex colour, so it costs nothing at
            // draw time and works identically on every backend.
            const CanopyField field = buildCanopyField(tp);

            // Foliage tint at a POINT, with the per-card/per-puff brightness
            // jitter passed in rather than drawn here — so the same shading can
            // be evaluated many times (once per puff vertex) without touching
            // the rng stream, which the geometry itself depends on. See
            // `tintFor` below for what the terms mean.
            auto shadeFor = [&](const Vector3& p, float jitter, float aoScale) {
                const float h = std::clamp((p.y - canopyMinY) / canopySpan, 0.f, 1.f);
                const float ao = std::clamp(tp.foliageOcclusion * aoScale, 0.f, 2.f);
                const float sky = field.skyOcclusion(p) * ao;
                const float deep = field.burial(p) * ao;
                // This dims the sky's light only, so it must not go far: the
                // shadow map already takes the sun from the interior, and light
                // that came through the leaves above still reaches it. Taken
                // near zero, the shaded side of every crown goes black.
                const float occ = std::clamp(1.f - 0.46f * sky - 0.26f * deep, 0.34f, 1.f);
                // Every factor is capped at 1, so the vertex colour only ever
                // DARKENS the texture. Letting it climb above 1 turns it into a
                // brightness gain on top of the albedo, and the best-lit foliage
                // blows past the leaf colour into a pale mint that no amount of
                // tone-mapping brings back.
                const float bright = occ * jitter * (0.88f + 0.12f * h);
                // exposure: 1 in full view of the sky, 0 buried.
                const float expo = std::clamp(1.f - std::max(sky, deep), 0.f, 1.f);
                Vector3 c;
                c.set(bright * (0.86f + 0.14f * expo),
                      bright * (0.94f + 0.06f * expo),
                      bright * (1.00f - 0.18f * expo));
                return c;
            };

            // ── Low-poly foliage puff (deformed UV sphere, radial normals) ──
            //
            // `col` is the puff's tint sampled at its centre; `jitter` is the
            // brightness draw that produced it, replayed per vertex when
            // TreeParams::blobOcclusion turns on per-vertex occlusion (so a
            // puff keeps ONE random brightness and only its baked occlusion
            // varies across the sphere).
            const float blobOcc = std::max(0.f, tp.blobOcclusion);
            auto emitBlob = [&](const Vector3& c, float radius, const Vector3& col,
                                float jitter) {
                const int latSegs = std::max(2, tp.blobLatSegs);
                const int lonSegs = std::max(3, tp.blobLonSegs);
                constexpr float PI = 3.14159265358979f;
                const unsigned int start = baseVert;
                for (int lat = 0; lat <= latSegs; ++lat) {
                    const float v = static_cast<float>(lat) / static_cast<float>(latSegs);
                    const float theta = v * PI;
                    const float sinT = std::sin(theta), cosT = std::cos(theta);
                    for (int lon = 0; lon <= lonSegs; ++lon) {
                        const float u = static_cast<float>(lon) / static_cast<float>(lonSegs);
                        const float phi = u * 2.f * PI;
                        const float nx = sinT * std::cos(phi);
                        const float ny = cosT;
                        const float nz = sinT * std::sin(phi);
                        // Lumpy, not spherical. A smooth UV sphere reads as a
                        // green balloon on a stick — the single thing that gives
                        // away a low-poly foliage puff at any distance. Two
                        // octaves of noise in DIRECTION space (offset per puff by
                        // its centre, so neighbours differ) break the outline
                        // into an irregular clump.
                        //
                        // Sampling by direction rather than by world position is
                        // what keeps the poles safe: at lat 0 and latSegs every
                        // lon shares the same direction, so they all displace
                        // identically and stay coincident. Displacing by a
                        // phi-dependent amount instead would fan the pole vertex
                        // into long sliver triangles whose sub-pixel coverage
                        // flickers with the TAA jitter.
                        const float n1 = noise3(nx * 2.3f + c.x * 0.7f,
                                                ny * 2.3f + c.y * 0.7f,
                                                nz * 2.3f + c.z * 0.7f);
                        const float n2 = noise3(nx * 5.7f + c.z * 1.3f,
                                                ny * 5.7f + c.x * 1.3f,
                                                nz * 5.7f + c.y * 1.3f);
                        const float rr = radius * (0.74f + 0.36f * n1 + 0.16f * (n2 - 0.5f));
                        const Vector3 vp{c.x + nx * rr, c.y + ny * rr, c.z + nz * rr};
                        positions.push_back(vp.x);
                        positions.push_back(vp.y);
                        positions.push_back(vp.z);
                        normals.push_back(nx);
                        normals.push_back(ny);
                        normals.push_back(nz);
                        uvs.push_back(u);
                        uvs.push_back(v);
                        // Off (default): the centre tint, flat over the sphere.
                        // On: this vertex's own burial / sky occlusion, so the
                        // sunward cap of a buried puff is not lit as if it were
                        // the crown's top and the shell is not tinted with the
                        // core's hue. Costs one field lookup per vertex at BUILD
                        // time and nothing at draw time.
                        const Vector3 vc = blobOcc > 0.f ? shadeFor(vp, jitter, blobOcc) : col;
                        colors.push_back(vc.x);
                        colors.push_back(vc.y);
                        colors.push_back(vc.z);
                    }
                }
                const int rowVerts = lonSegs + 1;
                for (int lat = 0; lat < latSegs; ++lat) {
                    for (int lon = 0; lon < lonSegs; ++lon) {
                        const unsigned int a = start + static_cast<unsigned int>(lat * rowVerts + lon);
                        const unsigned int b = a + static_cast<unsigned int>(rowVerts);
                        // CCW from outside — matches the radial normals. Wound the
                        // other way the puff renders inside-out: culling shows the
                        // far INNER wall whose normal points away from the viewer,
                        // so the canopy shades inverted ("lit" on its dark side).
                        indices.push_back(a);
                        indices.push_back(a + 1);
                        indices.push_back(b);
                        indices.push_back(a + 1);
                        indices.push_back(b + 1);
                        indices.push_back(b);
                    }
                }
                baseVert += static_cast<unsigned int>((latSegs + 1) * rowVerts);
            };

            // Which cell of the leaf atlas a card samples, and whether it is
            // mirrored. Drawn per card — see TreeParams::leafAtlasCells.
            struct CardUv {
                float u0 = 0.f, v0 = 0.f, du = 1.f, dv = 1.f;
                bool mirror = false;
            };
            const int atlasN = std::max(1, tp.leafAtlasCells);
            auto pickCard = [&](math::Rng& r) {
                CardUv c;
                if (atlasN > 1) {
                    const int cells = atlasN * atlasN;
                    const int cell = std::min(cells - 1,
                            static_cast<int>(unit(r) * static_cast<float>(cells)));
                    const float s = 1.f / static_cast<float>(atlasN);
                    // Inset the sampled rect: coarse mips average across the
                    // cell boundary, and without a margin a card picks up its
                    // neighbour's leaflets as a fringe at distance.
                    const float inset = s * 0.02f;
                    c.u0 = static_cast<float>(cell % atlasN) * s + inset;
                    c.v0 = static_cast<float>(cell / atlasN) * s + inset;
                    c.du = s - 2.f * inset;
                    c.dv = s - 2.f * inset;
                }
                c.mirror = unit(r) < 0.5f;
                return c;
            };

            auto emitQuad = [&](const Vector3& pos, const Vector3& r2,
                                const Vector3& u2, const Vector3& qn, float hs,
                                const Vector3& col, const CardUv& uvc) {
                Vector3 corners[4];
                corners[0].copy(pos).addScaledVector(r2, -hs).addScaledVector(u2, -hs);
                corners[1].copy(pos).addScaledVector(r2,  hs).addScaledVector(u2, -hs);
                corners[2].copy(pos).addScaledVector(r2,  hs).addScaledVector(u2,  hs);
                corners[3].copy(pos).addScaledVector(r2, -hs).addScaledVector(u2,  hs);

                for (int c = 0; c < 4; ++c) {
                    positions.push_back(corners[c].x);
                    positions.push_back(corners[c].y);
                    positions.push_back(corners[c].z);
                    normals.push_back(qn.x);
                    normals.push_back(qn.y);
                    normals.push_back(qn.z);
                    colors.push_back(col.x);
                    colors.push_back(col.y);
                    colors.push_back(col.z);
                }
                const float uLo = uvc.mirror ? uvc.u0 + uvc.du : uvc.u0;
                const float uHi = uvc.mirror ? uvc.u0 : uvc.u0 + uvc.du;
                const float vLo = uvc.v0, vHi = uvc.v0 + uvc.dv;
                uvs.push_back(uLo); uvs.push_back(vLo);
                uvs.push_back(uHi); uvs.push_back(vLo);
                uvs.push_back(uHi); uvs.push_back(vHi);
                uvs.push_back(uLo); uvs.push_back(vHi);

                // WIND THE CARD SO ITS FRONT FACE IS THE SIDE ITS NORMAL POINTS.
                //
                // A leaf card's shading normal is deliberately NOT its plane
                // normal — it is the crown-hull/up-biased normal, chosen to make
                // the canopy shade as a volume. But the material is
                // Side::Double, and the double-sided path multiplies the normal
                // by gl_FrontFacing (`normal = normal * faceDirection`), which
                // is decided by WINDING. With winding unrelated to the supplied
                // normal, that flip is arbitrary: for any given viewpoint about
                // half the cards get their normal negated into pointing away
                // from the viewer and downward, so they sample lower-hemisphere
                // (ground) irradiance and render as flat desaturated grey
                // patches that swim around the canopy as the camera moves.
                //
                // Ordering the triangles so cross(r2, u2) agrees with the normal
                // makes the flip meaningful again: a viewer on the far side sees
                // the back face and gets -normal, which then points back toward
                // them, instead of the pathological case of a front face whose
                // normal already faced away.
                Vector3 geo;
                geo.crossVectors(r2, u2);
                const bool flip = geo.dot(qn) < 0.f;
                if (flip) {
                    indices.push_back(baseVert);
                    indices.push_back(baseVert + 2);
                    indices.push_back(baseVert + 1);
                    indices.push_back(baseVert);
                    indices.push_back(baseVert + 3);
                    indices.push_back(baseVert + 2);
                } else {
                    indices.push_back(baseVert);
                    indices.push_back(baseVert + 1);
                    indices.push_back(baseVert + 2);
                    indices.push_back(baseVert);
                    indices.push_back(baseVert + 2);
                    indices.push_back(baseVert + 3);
                }
                baseVert += 4;
            };

            // Per-card tint (vertex colour, multiplies the leaf texture).
            //
            // Baked canopy occlusion: `sky` is how much foliage stands between
            // this card and the sky, `deep` how buried it is in the crown. Both
            // darken, but they are kept separate because they do different jobs
            // — sky occlusion produces the top-lit falloff that gives a canopy
            // its form, burial produces the dark core that makes it read as a
            // solid volume rather than a hollow shell of cards.
            //
            // Shaded foliage also shifts HUE, not just brightness: leaves in the
            // open are yellow-green (direct sun, thinner shade leaves), leaves
            // in the core are a deep blue-green. Darkening alone looks like a
            // dirty texture; the hue shift is what sells the depth.
            auto tintFor = [&](const Vector3& p) {
                return shadeFor(p, 0.86f + unit(rng) * 0.14f, 1.f);
            };

            // Shading normal of a card. The plane's own normal, on the side that
            // faces out of the crown, bent a little toward "outward and up" so
            // that neighbouring cards shade together as one mass.
            //
            // Only a little: the sign of normal . light decides whether a leaf
            // is lit on the face you see or glows with the light that came
            // through it (Material translucency), and the shadow of the leaf's
            // own plane decides the same thing. Bent far from the plane the two
            // disagree, and the sunny side of the crown is full of leaves that
            // are neither: black.
            const Vector3 crownCentre = field.valid()
                    ? field.centroid
                    : Vector3{0.f, tp.trunkHeight + tp.crownHeight * 0.5f, 0.f};
            auto cardNormal = [&](const Vector3& p, const Vector3& plane) {
                Vector3 hull;
                hull.subVectors(p, crownCentre);
                if (hull.lengthSq() < 1e-8f) hull.set(0.f, 1.f, 0.f);
                hull.normalize();
                hull.y += 0.35f;
                Vector3 n;
                n.copy(plane).normalize();
                if (n.dot(hull) < 0.f) n.multiplyScalar(-1.f);
                return n.addScaledVector(hull, 0.42f).normalize();
            };

            // ── Needles as geometry (LeafStyle::Needle) ───────────────────
            // Every stretch of a limb, twig or shoot that carries needles gets
            // a core, two crossed strips for the dense middle of the brush
            // where the needles overlap, and needles standing out of it, one
            // triangle each. Nothing is a cutout: needles thinner than a pixel
            // are resolved by the antialiasing into the fine grain that a card
            // turns into leaf-shaped blobs, and a ray needs no any-hit shader.
            if (tp.leafStyle == LeafStyle::Needle) {
                const bool full = share >= 1.f;
                auto toLinear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
                const Vector3 albedo{toLinear(tp.leafColor[0]), toLinear(tp.leafColor[1]), toLinear(tp.leafColor[2])};
                // Where a node's own stretch begins: at its parent, or for a
                // shoot part of the way along the parent's stretch.
                auto startOf = [&](const detail::TreeNode& n) {
                    const auto& p = nodes_[static_cast<size_t>(n.parent)];
                    if (n.along >= 1.f || p.parent < 0) return p.position;
                    const auto& g = nodes_[static_cast<size_t>(p.parent)];
                    Vector3 from = g.position;
                    if (p.along < 1.f && g.parent >= 0) {
                        from.copy(nodes_[static_cast<size_t>(g.parent)].position).lerp(g.position, p.along);
                    }
                    return from.lerp(p.position, n.along);
                };
                auto vertex = [&](const Vector3& p, const Vector3& n, const Vector3& c, float gain) {
                    positions.insert(positions.end(), {p.x, p.y, p.z});
                    normals.insert(normals.end(), {n.x, n.y, n.z});
                    colors.insert(colors.end(), {c.x * gain, c.y * gain, c.z * gain});
                };
                // Wound so that the front face is the side the normal points to
                // (see emitQuad).
                auto wind = [&](const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& n) {
                    Vector3 e1, e2, geo;
                    e1.subVectors(b, a);
                    e2.subVectors(c, a);
                    geo.crossVectors(e1, e2);
                    return geo.dot(n) < 0.f;
                };
                auto strip = [&](const Vector3& p0, const Vector3& p1, const Vector3& across, float w0, float w1,
                                 const Vector3& n, const Vector3& c) {
                    Vector3 q[4];
                    q[0].copy(p0).addScaledVector(across, -0.5f * w0);
                    q[1].copy(p0).addScaledVector(across, 0.5f * w0);
                    q[2].copy(p1).addScaledVector(across, 0.5f * w1);
                    q[3].copy(p1).addScaledVector(across, -0.5f * w1);
                    for (const auto& v : q) vertex(v, n, c, 1.f);
                    const bool flip = wind(q[0], q[1], q[3], n);
                    const unsigned int order[2][6] = {{0, 1, 2, 0, 2, 3}, {0, 2, 1, 0, 3, 2}};
                    for (const unsigned int i : order[flip ? 1 : 0]) indices.push_back(baseVert + i);
                    baseVert += 4;
                };

                // The frame of a stretch: across its spray, the spray's upper
                // side, and the way out of the crown.
                auto frame = [&](const Vector3& p0, const Vector3& axis, const Vector3& hint, Vector3& side, Vector3& up, Vector3& out) {
                    side.crossVectors(axis, hint);
                    if (side.lengthSq() < 1e-6f) buildFrame(axis, side, up);
                    side.normalize();
                    up.crossVectors(side, axis);
                    const Vector3 centre = trunkShape_.offsetAt(p0.y);
                    out.set(p0.x - centre.x, 0.f, p0.z - centre.z);
                    if (out.lengthSq() < 1e-6f) out.copy(up);
                    out.normalize();
                    out.y += 0.35f;
                    out.normalize();
                };
                auto facing = [](const Vector3& n, const Vector3& out) {
                    Vector3 f = n;
                    f.addScaledVector(out, 0.55f).normalize();
                    if (f.dot(out) < 0.f) f.negate();
                    return f;
                };
                // A hash of the node and not a draw: a reduced mesh has the same
                // colours as the full one.
                auto tint = [&](size_t ni, const Vector3& p, bool end) {
                    const int id = static_cast<int>(ni);
                    Vector3 col = shadeFor(p, 0.86f + 0.14f * hashf(id, 1, 5), 1.f);
                    col.x *= albedo.x * (1.f + 0.20f * (hashf(id, 2, 5) - 0.5f));
                    col.y *= albedo.y * (1.f + 0.12f * (hashf(id, 3, 5) - 0.5f));
                    col.z *= albedo.z * (1.f + 0.20f * (hashf(id, 4, 5) - 0.5f));
                    if (end) {// the youngest growth is lighter and yellower
                        col.x *= 1.35f;
                        col.y *= 1.28f;
                        col.z *= 1.05f;
                    }
                    return col;
                };
                // Whether nothing carries a node's axis on: there it tapers to a point.
                auto endsAxis = [&](const detail::TreeNode& n) {
                    for (const int c : n.children) {
                        if (nodes_[static_cast<size_t>(c)].along >= 1.f && nodes_[static_cast<size_t>(c)].order == n.order) return false;
                    }
                    return true;
                };

                // A conifer grown into a crown (the pine) bears its needles on
                // short shoots standing round the ends of its branches too, a
                // brush each, leavesPerCluster to a stretch. Placed by a hash
                // of the node, so a reduced mesh has them where the full one does.
                const bool crowned = tp.branchingMode == BranchingMode::Colonise;
                const int brushesPerNode = crowned ? std::max(tp.leavesPerCluster, 0) : 0;
                auto brushAt = [&](size_t ni, int k, Vector3& from, Vector3& axis, float& length) {
                    const auto& node = nodes_[ni];
                    const int id = static_cast<int>(ni);
                    const Vector3 p0 = startOf(node);
                    Vector3 along;
                    along.subVectors(node.position, p0);
                    if (along.lengthSq() < 1e-8f) return false;
                    along.normalize();
                    Vector3 side, up;
                    buildFrame(along, side, up);
                    const float a = 6.2831853f * hashf(id, k, 11);
                    axis.copy(along).multiplyScalar(0.7f).addScaledVector(side, std::cos(a)).addScaledVector(up, std::sin(a));
                    axis.y += 0.5f;// the shoots turn up
                    axis.normalize();
                    from.copy(p0).lerp(node.position, hashf(id, k, 12));
                    length = tp.shootLength * (0.6f + 0.8f * hashf(id, k, 13));
                    return true;
                };

                // A pine thinned (TreeDetail::foliage is its share of the needles).
                // A brush is a bundle of slivers from its shoot out to the tips
                // of its needles, long and thin at every distance: wide ones
                // read as the leaves of a maple. Far off one sliver stands for
                // several brushes, and grows in length before width. The numbers
                // are fitted to the full crown: the sky it hides, its colour and
                // its grain, each level at the distance it takes over.
                if (!full && crowned) {
                    const float whole = std::max(tp.shootLength * tp.needleDensity * tp.leafDensity, 1.f);// needles on a brush
                    const float pieces = share * whole;                                                   // slivers for them
                    const float each = std::min(pieces, 1.f);                                             // the brushes that get one
                    const bool near = pieces >= 1.f;
                    // What a brush shows of itself: its needles and its dense middle (m2).
                    const float surface = 0.5f * whole * tp.needleWidth * tp.leafSize + 2.f * tp.shootLength * tp.needleCore;
                    const float lengthen = std::pow(each, -0.4f);
                    const float run = tp.shootLength + 0.6f * tp.leafSize;// from the foot of a brush to the tips of its needles
                    const float width = 2.f * (near ? 0.62f : 0.58f * std::pow(each, 0.2f)) * surface / (pieces * run * lengthen);
                    const float tone = near ? 1.20f : 1.13f;
                    const float own = std::min(1.f, 0.25f + 1.5f * std::sqrt(share));// how much of a needle's own look a sliver keeps
                    const float spread = std::clamp(pieces / 3.5f, 0.f, 1.f);        // 0 along the brush, 1 out of it as a needle stands
                    auto sliver = [&](const Vector3& base, const Vector3& dir, const Vector3& roll, float length, float width,
                                      const Vector3& out, const Vector3& col, float g0, float g1) {
                        Vector3 half, nrm;
                        half.crossVectors(dir, roll);
                        if (half.lengthSq() < 1e-8f) return;
                        half.normalize().multiplyScalar(0.5f * width);
                        nrm.crossVectors(half, dir).normalize();
                        if (nrm.dot(out) < 0.f) nrm.negate();
                        nrm.multiplyScalar(own).addScaledVector(out, 0.45f + (1.f - own)).normalize();
                        Vector3 a = base, b = base, tip = base;
                        a.sub(half);
                        b.add(half);
                        tip.addScaledVector(dir, length);
                        const bool flip = wind(a, b, tip, nrm);
                        vertex(a, nrm, col, g0);
                        vertex(b, nrm, col, g0);
                        vertex(tip, nrm, col, g1);
                        indices.insert(indices.end(), {baseVert, baseVert + (flip ? 2u : 1u), baseVert + (flip ? 1u : 2u)});
                        baseVert += 3;
                    };
                    for (size_t ni = 0; ni < nodes_.size(); ++ni) {
                        const auto& node = nodes_[ni];
                        if (!bearsFoliage(node, tp)) continue;
                        const int id = static_cast<int>(ni);
                        for (int k = -1; k < brushesPerNode; ++k) {// the stretch of branch itself, then its brushes
                            if (!near && hashf(id, k + 1, 40) > pieces) continue;
                            Vector3 from, axis;
                            float length;
                            if (k < 0) {
                                from = startOf(node);
                                axis.subVectors(node.position, from);
                                length = axis.length();
                                if (length < 1e-4f) continue;
                                axis.divideScalar(length);
                            } else if (!brushAt(ni, k, from, axis, length)) continue;
                            Vector3 side, up, out;
                            frame(from, axis, node.up, side, up, out);
                            const Vector3 col = tint(ni, from, k < 0 && endsAxis(node));
                            const int count = !near ? 1 : static_cast<int>(pieces * length / tp.shootLength + hashf(id, k + 1, 41));
                            // Close by, the dense middle where its needles overlap.
                            if (near) sliver(from, axis, out, length + 0.3f * tp.leafSize, 1.8f * tp.needleCore, out, col, 0.75f, 0.86f);
                            for (int j = 0; j < count; ++j) {
                                auto h = [&](int salt) { return hashf(id, 64 * (k + 1) + j, 42 + salt); };
                                const float round = 2.4f * static_cast<float>(j) + 6.2831853f * hashf(id, k + 1, 50) + 0.8f * (h(0) - 0.5f);
                                const float lean = (0.35f + 0.60f * spread) * (0.7f + 0.6f * h(1));
                                const float at = spread * h(2) * 0.8f;
                                const float reach = ((1.f - spread) * (length + 0.6f * tp.leafSize) + spread * tp.leafSize * 1.2f) * (0.8f + 0.4f * h(3)) * lengthen;
                                Vector3 radial, dir, base = from;
                                radial.copy(up).multiplyScalar(std::cos(round)).addScaledVector(side, std::sin(round));
                                dir.copy(axis).multiplyScalar(std::cos(lean)).addScaledVector(radial, std::sin(lean)).normalize();
                                base.addScaledVector(axis, at * length);
                                const Vector3 roll{axis.x + 1.2f * (h(4) - 0.5f), axis.y + 1.2f * (h(5) - 0.5f), axis.z + 1.2f * (h(6) - 0.5f)};
                                const float v = tone * (1.f + own * 0.35f * (h(7) - 0.5f));
                                sliver(base, dir, roll, reach, width, out, col, 0.85f * v, 1.15f * v);
                            }
                        }
                    }
                }

                // Without all of its foliage a mesh has no needles: every axis
                // is drawn as thin pieces with sky between them, in as few
                // triangles as still read, since every tree of a stand pays for
                // each one. Wide pieces close the gaps and the crown turns into
                // a blob. Under a quarter (TreeDetail::foliage) a twig is one
                // sliver to its tip, which keeps the outline of every tier, and
                // under an eighth the twigs left stand for the others.
                if (!full && !crowned) {
                    const bool light = share <= 0.25f;
                    const float keep = std::clamp(share / 0.125f, 0.05f, 1.f);// the twigs drawn, which stand for the others
                    const float lengthen = std::pow(keep, -0.25f);
                    const float stripWidth = 1.19f * tp.leafSize;     // a limb or a twig, close by
                    const float shootWidth = 0.55f * tp.leafSize;     // half the base of a shoot's triangle
                    const float twigWidth = 0.088f / (keep * lengthen);// far off (m)
                    const float limbWidth = 0.06f / std::sqrt(keep);
                    // Beside the needles' own shades, by colour and brightness
                    // against the full mesh: there the dark middles and the
                    // feet of the needles show too.
                    Vector3 tone = light ? Vector3{0.56f, 0.48f, 0.46f} : Vector3{0.60f, 0.52f, 0.50f};
                    if (light) tone.multiplyScalar(std::pow(keep, 0.08f));
                    auto triangle = [&](const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& n, const Vector3& col) {
                        for (const auto* v : {&a, &b, &c}) vertex(*v, n, col, 1.f);
                        const bool flip = wind(a, b, c, n);
                        indices.push_back(baseVert);
                        indices.push_back(baseVert + (flip ? 2u : 1u));
                        indices.push_back(baseVert + (flip ? 1u : 2u));
                        baseVert += 3;
                    };
                    std::vector<Vector3> points;
                    for (size_t ni = 0; ni < nodes_.size(); ++ni) {
                        const auto& last = nodes_[ni];
                        if (!bearsFoliage(last, tp)) continue;

                        if (last.order >= 3) {// a shoot: one triangle, and only close by
                            if (light || dropped(ni, 0)) continue;
                            const Vector3 p0 = startOf(last);
                            Vector3 axis;
                            axis.subVectors(last.position, p0);
                            if (axis.lengthSq() < 1e-8f) continue;
                            axis.normalize();
                            Vector3 side, up, out;
                            frame(p0, axis, last.up, side, up, out);
                            // turned partly to the sky: seen from the side as from above
                            Vector3 across = side;
                            across.addScaledVector(up, 0.6f).normalize().multiplyScalar(shootWidth * last.leafScale * grow);
                            Vector3 a = p0, b = p0;
                            a.sub(across);
                            b.add(across);
                            Vector3 col = tint(ni, p0, true);
                            col.multiply(tone);
                            triangle(a, b, last.position, facing(up, out), col);
                            continue;
                        }
                        if (!endsAxis(last)) continue;
                        if (light && last.order == 2 && hashf(static_cast<int>(ni), 0, 71) > keep) continue;

                        // The needled run that ends here, from where it begins.
                        points.assign(1, last.position);
                        size_t first = ni;
                        for (int up = last.parent; up >= 0; up = nodes_[static_cast<size_t>(up)].parent) {
                            const auto& n = nodes_[static_cast<size_t>(up)];
                            if (n.order != last.order || !bearsFoliage(n, tp)) break;
                            points.push_back(n.position);
                            first = static_cast<size_t>(up);
                        }
                        points.push_back(startOf(nodes_[first]));
                        std::reverse(points.begin(), points.end());
                        Vector3 col = tint(ni, points[points.size() / 2], false);
                        col.multiply(tone);

                        if (light) {// one sliver from the foot of the twig to its tip
                            const Vector3 a = points.front();
                            Vector3 b = points.back(), axis;
                            axis.subVectors(b, a);
                            float length = axis.length();
                            if (length < 1e-4f) continue;
                            axis.divideScalar(length);
                            Vector3 side, up, out;
                            frame(a, axis, last.up, side, up, out);
                            const bool twig = last.order == 2;
                            if (twig) {
                                length *= lengthen;
                                b.copy(a).addScaledVector(axis, length);
                            }
                            const float wide = std::min((twig ? twigWidth : limbWidth) * last.leafScale, 0.4f * length);
                            // Tilted, one twig this way and the next one that:
                            // seen from the side as from above.
                            Vector3 across = side;
                            across.addScaledVector(up, twig ? (ni & 1 ? 0.8f : -0.8f) : 2.f).normalize().multiplyScalar(0.5f * wide);
                            Vector3 l = a, r = a;
                            l.sub(across);
                            r.add(across);
                            Vector3 n;
                            n.crossVectors(across, axis).normalize();
                            triangle(l, r, b, facing(n, out), col);
                            if (last.order == 0) {// the leader stands: seen from every side
                                across.copy(side).multiplyScalar(0.5f * wide);
                                l.copy(a).sub(across);
                                r.copy(a).add(across);
                                triangle(l, r, b, facing(up, out), col);
                            }
                            continue;
                        }

                        // Close by: strips along it, one for each quarter metre or so.
                        Vector3 from = points.front();
                        float run = 0.f;
                        for (size_t i = 1; i < points.size(); ++i) {
                            run += points[i].distanceTo(points[i - 1]);
                            const bool tip = i + 1 == points.size();
                            if (run < 0.24f && !tip) continue;
                            Vector3 axis;
                            axis.subVectors(points[i], from);
                            if (axis.lengthSq() > 1e-8f) {
                                axis.normalize();
                                Vector3 side, up, out;
                                frame(from, axis, last.up, side, up, out);
                                const float width = stripWidth * last.leafScale * (last.order == 1 ? 0.75f : 1.f), end = tip ? 0.3f * width : width;
                                Vector3 across = side;
                                across.addScaledVector(up, 0.8f).normalize();
                                strip(from, points[i], across, width, end, facing(up, out), col);
                                if (last.order < 2) strip(from, points[i], up, width, end, facing(side, out), col);
                            }
                            from = points[i];
                            run = 0.f;
                        }
                    }
                }

                // How far inside a whorled crown a point is: 0 in the shell a
                // walker sees, 1 toward the trunk. Told from how far out the
                // needles reach at its height.
                std::array<float, 32> reachAt{};
                auto slice = [&](float y) { return std::clamp((y - canopyMinY) / canopySpan, 0.f, 1.f) * static_cast<float>(reachAt.size() - 1); };
                auto fromTrunk = [&](const Vector3& p) {
                    const Vector3 centre = trunkShape_.offsetAt(p.y);
                    return std::hypot(p.x - centre.x, p.z - centre.z);
                };
                if (full && !crowned) {
                    for (const auto& n : nodes_) {
                        if (!bearsFoliage(n, tp)) continue;
                        auto& r = reachAt[static_cast<size_t>(slice(n.position.y) + 0.5f)];
                        r = std::max(r, fromTrunk(n.position));
                    }
                }
                auto inside = [&](const Vector3& p) {
                    if (crowned) return 0.f;
                    const float s = slice(p.y);
                    const auto i = static_cast<size_t>(s);
                    const auto j = std::min(i + 1, reachAt.size() - 1);
                    const float reach = reachAt[i] + (reachAt[j] - reachAt[i]) * (s - static_cast<float>(i));
                    return std::clamp((0.62f - fromTrunk(p) / std::max(reach, 1e-3f)) / 0.2f, 0.f, 1.f);
                };
                // The needles of one stretch of shoot, from p0 along its axis.
                auto needlesAlong = [&](const Vector3& p0, const Vector3& axis, float length, const Vector3& side,
                                        const Vector3& up, const Vector3& out, float w0, bool end, const Vector3& col) {
                    // Deep in a whorled crown nobody sees them: fewer there, and wider.
                    const float seen = 1.f - 0.75f * inside(p0);
                    const int count = static_cast<int>(length * tp.needleDensity * tp.leafDensity * seen + unit(rng));
                    // A whorled conifer's needles part to the sides of the shoot
                    // and leave its underside bare; a pine's stand all round it.
                    const float spread = crowned ? 3.14159265f : 1.9f;
                    for (int k = 0; k < count; ++k) {
                        const float f = crowned ? unit(rng) : (static_cast<float>(k) + unit(rng)) / static_cast<float>(count);
                        // Most part to the two sides, the rest stand over the shoot.
                        const float theta = unit(rng) < tp.needleParting
                                                    ? (unit(rng) < 0.5f ? 1.f : -1.f) * (1.5708f + (crowned ? 0.42f : 0.35f) * rng.nextGaussian())
                                                    : rng.nextFloat(-spread, spread);
                        // Forward, off the shoot by about 60 degrees, or 55 in a neat comb.
                        const float lean = crowned ? 1.047f + 0.157f * rng.nextGaussian() : 0.95f + 0.10f * rng.nextGaussian();
                        Vector3 radial, dir, base, half, tip, nrm;
                        radial.copy(up).multiplyScalar(std::cos(theta)).addScaledVector(side, std::sin(theta));
                        dir.copy(axis).multiplyScalar(std::cos(lean)).addScaledVector(radial, std::sin(lean)).normalize();
                        base.copy(p0).addScaledVector(axis, f * length).addScaledVector(radial, 0.25f * w0 * (end ? 1.f - 0.75f * f : 1.f));
                        const float reach = tp.leafSize * rng.nextFloat(0.75f, 1.2f) * (end ? 1.f - 0.35f * f : 1.f);
                        // Which way its blade faces: a whorled conifer's out of the
                        // spray, where it is seen from; edge on, it is not there.
                        const Vector3& face = crowned ? axis : up;
                        const Vector3 roll{face.x + rng.nextFloat(-0.6f, 0.6f), face.y + rng.nextFloat(-0.6f, 0.6f), face.z + rng.nextFloat(-0.6f, 0.6f)};
                        half.crossVectors(dir, roll);
                        if (half.lengthSq() < 1e-8f) continue;
                        half.normalize().multiplyScalar(0.5f * tp.needleWidth / std::sqrt(seen));
                        tip.copy(base).addScaledVector(dir, reach);
                        nrm.crossVectors(half, dir).normalize();
                        if (nrm.dot(out) < 0.f) nrm.negate();
                        nrm.addScaledVector(out, crowned ? 0.45f : 0.30f).normalize();
                        Vector3 a = base, b = base;
                        a.sub(half);
                        b.add(half);
                        // A comb of needles is told apart by their shades: dark
                        // where they leave the shoot, light at the tip.
                        const float v = crowned ? rng.nextFloat(0.9f, 1.25f) : rng.nextFloat(0.65f, 1.35f);
                        const float foot = crowned ? 0.85f : 0.45f, point = crowned ? 1.15f : 1.25f;
                        vertex(a, nrm, col, foot * v);
                        vertex(b, nrm, col, foot * v);
                        vertex(tip, nrm, col, point * v);
                        const bool flip = wind(a, b, tip, nrm);
                        indices.push_back(baseVert);
                        indices.push_back(baseVert + (flip ? 2u : 1u));
                        indices.push_back(baseVert + (flip ? 1u : 2u));
                        baseVert += 3;
                    }
                };

                for (size_t ni = 0; full && ni < nodes_.size(); ++ni) {
                    const auto& node = nodes_[ni];
                    if (!bearsFoliage(node, tp)) continue;
                    const Vector3 p0 = startOf(node);
                    const Vector3& p1 = node.position;
                    Vector3 axis;
                    axis.subVectors(p1, p0);
                    const float length = axis.length();
                    if (length < 1e-4f) continue;
                    axis.divideScalar(length);
                    Vector3 side, up, out;
                    frame(p0, axis, node.up, side, up, out);
                    const bool end = endsAxis(node);
                    const Vector3 col = tint(ni, p0, end);

                    // The dense middle: slight in the shell of a whorled crown,
                    // where needles are to be seen and not a prong, and wide
                    // inside it, where it closes the crown for few triangles. A
                    // limb has its wood there.
                    const float fill = crowned ? 1.f : (node.order < 2 ? 0.45f : 1.f + 1.65f * inside(p0));
                    const float w0 = tp.needleCore * node.leafScale * fill, w1 = end ? 0.25f * w0 : w0;
                    Vector3 core = col;
                    core.multiplyScalar(crowned ? 0.55f : 0.21f);
                    if (!crowned) {// a shoot's own brown bark shows between its needles
                        const Vector3 shade = shadeFor(p0, 1.f, 1.f);
                        core.add(Vector3{0.0084f * shade.x, 0.0059f * shade.y, 0.0031f * shade.z});
                    }
                    strip(p0, p1, side, w0, w1, facing(up, out), core);
                    if (node.order < (crowned ? 4 : 3)) strip(p0, p1, up, w0, w1, facing(side, out), core);
                    needlesAlong(p0, axis, length, side, up, out, w0, end, col);

                    for (int k = 0; k < brushesPerNode; ++k) {
                        Vector3 from, stem, across, over, away;
                        float reach;
                        if (!brushAt(ni, k, from, stem, reach)) continue;
                        frame(from, stem, node.up, across, over, away);
                        Vector3 to = from;
                        to.addScaledVector(stem, reach);
                        strip(from, to, across, w0, 0.4f * w0, facing(over, away), core);
                        strip(from, to, over, w0, 0.4f * w0, facing(across, away), core);
                        needlesAlong(from, stem, reach, across, over, away, w0, false, col);
                    }
                }
            }

            // ── Leaves as geometry (LeafStyle::Leaf) ──────────────────────
            // Up to leavesPerCluster on a short shoot, the short shoots a golden angle
            // apart along the thin wood. Every draw is a hash of the leaf's own
            // place, so a thinner mesh keeps leaves of the full one, where they
            // were, each grown to cover for those left out.
            if (tp.leafStyle == LeafStyle::Leaf) {
                auto toLinear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
                const Vector3 albedo{toLinear(tp.leafColor[0]), toLinear(tp.leafColor[1]), toLinear(tp.leafColor[2])};
                const int most = std::max(1, tp.leavesPerCluster);
                const float droop = std::clamp(tp.leafDroop, 0.f, 1.f);
                const float own = std::min(1.f, 0.15f + 1.3f * std::sqrt(share));// how much of a leaf's own look a piece keeps
                auto vertex = [&](const Vector3& p, const Vector3& n, const Vector3& c, float gain) {
                    positions.insert(positions.end(), {p.x, p.y, p.z});
                    normals.insert(normals.end(), {n.x, n.y, n.z});
                    colors.insert(colors.end(), {c.x * gain, c.y * gain, c.z * gain});
                    return baseVert++;
                };
                for (size_t ni = 1; ni < nodes_.size(); ++ni) {
                    const auto& node = nodes_[ni];
                    if (!bearsFoliage(node, tp)) continue;
                    const int id = static_cast<int>(ni);
                    const Vector3& from = nodes_[static_cast<size_t>(node.parent)].position;
                    Vector3 along, u1, u2;
                    along.subVectors(node.position, from);
                    const float length = along.length();
                    if (length < 1e-5f) continue;
                    along.divideScalar(length);
                    buildFrame(along, u1, u2);
                    const float spurs = length / std::max(tp.leafSpacing, 1e-3f) * tp.leafDensity;
                    const int count = static_cast<int>(spurs + hashf(id, 0, 11));
                    const Vector3 shade = shadeFor(node.position, 1.f, 1.f);
                    // A shoot's leaves are of an age, so they share a tone.
                    const float tone = hashf(id, 1, 11) - 0.5f, light = 0.88f + 0.24f * hashf(id, 2, 11);
                    for (int k = 0; k < count; ++k) {
                        const float f = (static_cast<float>(k) + hashf(id, k, 12)) / static_cast<float>(count);
                        const float turn = 2.4f * static_cast<float>(k) + 6.2831853f * hashf(id, 3, 11);
                        const int leaves = node.terminal && k == count - 1 ? most : 1 + static_cast<int>(hashf(id, k, 13) * static_cast<float>(most));
                        for (int l = 0; l < std::min(leaves, most); ++l) {
                            const int leaf = std::max(8, most) * k + l;
                            auto h = [&](int salt) { return hashf(id, leaf, 20 + salt); };
                            if (share < 1.f && h(0) > share) continue;
                            const float a = turn + 2.1f * static_cast<float>(l) + 1.1f * (h(1) - 0.5f);
                            Vector3 radial;
                            radial.copy(u1).multiplyScalar(std::cos(a)).addScaledVector(u2, std::sin(a)).addScaledVector(along, 0.35f);
                            const float size = tp.leafSize * (0.62f + 0.55f * h(2)) * grow;
                            // The stalk stands out from the wood, the blade hangs off its end.
                            Vector3 root, base, axis;
                            root.copy(from).lerp(node.position, f);
                            axis.copy(radial);
                            axis.y += 0.25f - 0.75f * droop;
                            axis.normalize();
                            base.copy(root).addScaledVector(axis, tp.leafSize * (0.30f + 0.35f * h(3) + 0.8f * tp.leafSpread * h(4)));
                            axis.x += 0.5f * (h(5) - 0.5f);
                            axis.z += 0.5f * (h(6) - 0.5f);
                            axis.y += 0.2f - 1.7f * droop * (0.35f + 0.9f * h(7));
                            axis.normalize();
                            // The blade's face, turned to the light and out of the crown.
                            Vector3 face{h(8) - 0.5f, 0.55f, h(9) - 0.5f}, across;
                            face.addScaledVector(radial, 0.7f);
                            across.crossVectors(axis, face);
                            if (across.lengthSq() < 1e-6f) across.crossVectors(axis, u1);
                            across.normalize();
                            face.crossVectors(across, axis).normalize();
                            // A piece that stands for many leaves is lit as they
                            // are together: by the side of the crown it is on, and
                            // with less of a leaf's own chance in its tone.
                            const Vector3 blade = face;
                            if (own < 1.f) {
                                const Vector3 out = field.wayOut(node.position);
                                face.multiplyScalar(own).addScaledVector(out, (1.f - own) * (face.dot(out) < 0.f ? -1.f : 1.f)).normalize();
                            }
                            // Folded a little on the midrib, the tip bent back.
                            const float half = 0.42f * size, lift = 0.30f * half, fall = 0.10f * size;
                            auto at = [&](float along01, float side, float up) {
                                Vector3 p = base;
                                return p.addScaledVector(axis, along01 * size).addScaledVector(across, side * half).addScaledVector(blade, up);
                            };
                            Vector3 col;
                            const float old = h(10) > 0.985f ? 1.f : 0.f, young = own * (tone + 0.5f * (h(11) - 0.5f));
                            const float gain = 1.f + own * (light * (0.84f + 0.32f * h(12)) - 1.f);
                            col.set(shade.x * albedo.x * (1.f + 0.34f * young + 1.6f * old),
                                    shade.y * albedo.y * (1.f + 0.12f * young + 0.35f * old),
                                    shade.z * albedo.z * (1.f - 0.10f * young));
                            Vector3 left, right;
                            left.copy(face).addScaledVector(across, 0.30f).normalize();// of the half on the -across side
                            right.copy(face).addScaledVector(across, -0.30f).normalize();
                            if (share < 1.f) {
                                // From a few metres off: a kite of two triangles.
                                const auto b = vertex(at(0.f, 0.f, 0.f), face, col, gain), t = vertex(at(1.f, 0.f, -fall), face, col, gain),
                                           p = vertex(at(0.36f, 1.f, lift), right, col, gain), q = vertex(at(0.36f, -1.f, lift), left, col, gain);
                                indices.insert(indices.end(), {b, p, t, b, t, q});
                                continue;
                            }
                            // The outline of a birch leaf: broad and nearly straight
                            // across at the stalk, widest low down, a long point.
                            for (const float s : {1.f, -1.f}) {
                                const Vector3& n = s > 0.f ? right : left;
                                const auto b = vertex(at(0.f, 0.f, 0.f), n, col, gain * 0.90f), t = vertex(at(1.f, 0.f, -fall), n, col, gain),
                                           p = vertex(at(0.09f, 0.55f * s, 0.6f * lift), n, col, gain), q = vertex(at(0.34f, s, lift), n, col, gain * 1.06f),
                                           r = vertex(at(0.64f, 0.60f * s, 0.5f * lift), n, col, gain);
                                if (s > 0.f) indices.insert(indices.end(), {b, p, q, b, q, r, b, r, t});
                                else indices.insert(indices.end(), {b, q, p, b, r, q, b, t, r});
                            }
                            // Its stalk.
                            const Vector3 stalk{albedo.x * 1.6f, albedo.y * 1.1f, albedo.z};
                            Vector3 thick;
                            thick.copy(across).multiplyScalar(0.0011f);
                            const auto b = vertex(base, face, stalk, gain), r0 = vertex(Vector3().addVectors(root, thick), face, stalk, gain),
                                       r1 = vertex(Vector3().subVectors(root, thick), face, stalk, gain);
                            indices.insert(indices.end(), {b, r0, r1});
                        }
                    }
                }
            }

            for (size_t ni = 0; tp.leafStyle != LeafStyle::Needle && tp.leafStyle != LeafStyle::Leaf && ni < nodes_.size(); ++ni) {
                const auto& node = nodes_[ni];
                if (!bearsFoliage(node, tp)) continue;

                float prob = tp.leafDensity;
                if (tp.leafStyle != LeafStyle::Frond && !node.terminal) prob *= 0.6f;
                if (unit(rng) > prob) continue;

                // ── Needle sprays (conifers) ──────────────────────────────
                // Short sprays off both sides of this stretch of the branch in
                // turn, and one on the end of every branch. Each has its own
                // angle, droop and roll: laid in the branch's plane they close
                // up into a flat frond, and the tree into a stack of those.
                // The card is folded on its axis like a shallow roof, so it has
                // some thickness from every side.
                if (tp.leafStyle == LeafStyle::Frond) {
                    const Vector3& from = nodes_[static_cast<size_t>(node.parent)].position;
                    Vector3 along;
                    along.subVectors(node.position, from);
                    if (along.lengthSq() < 1e-8f) continue;
                    along.normalize();
                    const bool upright = std::abs(along.y) > 0.85f;// the leader
                    Vector3 side;
                    side.crossVectors(along, upright ? Vector3(1.f, 0.f, 0.3f) : Vector3(0.f, 1.f, 0.f)).normalize();

                    // A pine's shoots stand round the branch, and a ring of them
                    // crowds its end; a spruce's lie out to the two sides.
                    const bool round = upright || tp.branchingMode == BranchingMode::Colonise;
                    const int perStretch = std::max(1, tp.leavesPerCluster);
                    const int sprays = round && node.terminal ? perStretch * 2 : perStretch;
                    for (int k = 0; k < sprays; ++k) {
                        const bool skip = dropped(ni, k);
                        const bool end = node.terminal && (k == sprays - 1 || k >= perStretch);
                        const float f = end ? 1.f : std::clamp((static_cast<float>(k) + unit(rng)) / static_cast<float>(sprays), 0.f, 1.f);
                        const float size = tp.leafSize * sizeVar(rng) * node.leafScale * grow;
                        const float off = end && k == sprays - 1 ? 0.15f * (unit(rng) - 0.5f) : tp.leafSpread * (0.65f + 0.7f * unit(rng));
                        Vector3 sideways;
                        if (round) {
                            const float a = angle(rng);
                            Vector3 other;
                            other.crossVectors(side, along);
                            sideways.copy(side).multiplyScalar(std::cos(a)).addScaledVector(other, std::sin(a));
                        } else {
                            sideways.copy(side).multiplyScalar(((ni + static_cast<size_t>(k)) & 1) ? 1.f : -1.f);
                        }
                        Vector3 axis;
                        axis.copy(along).multiplyScalar(std::cos(off)).addScaledVector(sideways, std::sin(off));
                        if (!upright) axis.y -= tp.leafDroop * (end ? 0.25f : 0.3f + 1.2f * unit(rng));
                        axis.normalize();

                        // The card's frame, rolled a little out of the level.
                        Vector3 across, up;
                        across.crossVectors(axis, std::abs(axis.y) > 0.92f ? Vector3(0.4f, 0.f, 1.f) : Vector3(0.f, 1.f, 0.f)).normalize();
                        const bool brush = tp.sprayWidth < 0.6f;
                        if (brush) {
                            // A brush of needles has no flat side, so its card may
                            // as well face out of the cloud it belongs to: it shows
                            // its full width there, and the cloud is lit as one
                            // body instead of every card by the way it was turned.
                            Vector3 out = field.wayOut(node.position);
                            out.y += 0.45f;
                            Vector3 wide;
                            wide.crossVectors(axis, out);
                            if (wide.lengthSq() > 1e-4f) across.copy(wide).normalize();
                        }
                        across.applyAxisAngle(axis, (brush ? 0.9f : 1.1f) * (unit(rng) - 0.5f));
                        up.crossVectors(across, axis).normalize();
                        Vector3 root;
                        root.copy(from).lerp(node.position, f).addScaledVector(axis, -0.06f * size);

                        const float fold = 0.22f + 0.40f * unit(rng);
                        const Vector3 col = tintFor(root);
                        const CardUv uvc = pickCard(rng);
                        if (skip) continue;

                        Vector3 halfLength;
                        halfLength.copy(axis).multiplyScalar(0.5f * size);
                        if (brush) {// round: two cards that cross
                            Vector3 middle;
                            middle.copy(root).add(halfLength);
                            across.multiplyScalar(0.5f * size * tp.sprayWidth);
                            Vector3 other = up;
                            other.multiplyScalar(0.5f * size * tp.sprayWidth);
                            Vector3 nrm = field.wayOut(node.position);
                            nrm.multiplyScalar(0.8f).addScaledVector(up, 0.8f);
                            nrm.y += 0.35f;
                            nrm.normalize();
                            emitQuad(middle, across, halfLength, nrm, 1.f, col, uvc);
                            emitQuad(middle, other, halfLength, nrm, 1.f, col, uvc);
                            continue;
                        }
                        for (const float s : {-1.f, 1.f}) {
                            Vector3 out, nrm, middle;
                            out.copy(across).multiplyScalar(s * std::cos(fold)).addScaledVector(up, -std::sin(fold));
                            nrm.copy(up).multiplyScalar(std::cos(fold)).addScaledVector(across, s * std::sin(fold));
                            out.multiplyScalar(0.25f * size);
                            middle.copy(root).add(halfLength).add(out);
                            // Half the tile, from the axis out to this side's edge.
                            CardUv h = uvc;
                            h.mirror = false;
                            h.u0 = uvc.u0 + uvc.du * 0.5f;
                            h.du = uvc.du * 0.5f * (uvc.mirror ? -s : s);
                            emitQuad(middle, out, halfLength, cardNormal(middle, nrm), 1.f, col, h);
                        }
                    }
                    continue;
                }

                // ── Single leaves ─────────────────────────────────────────
                // Leaves in twos and threes along the twig, each on a short
                // stalk of its own, turned its own way. A blade is a kite of
                // two triangles folded on the midrib: base, tip, and the widest
                // point of either side.
                if (tp.leafStyle == LeafStyle::Blade) {
                    const Vector3& from = node.parent >= 0 ? nodes_[static_cast<size_t>(node.parent)].position : node.position;
                    Vector3 along, u1, u2;
                    along.subVectors(node.position, from);
                    if (along.lengthSq() < 1e-8f) along.set(0.f, 1.f, 0.f);
                    along.normalize();
                    buildFrame(along, u1, u2);
                    const float droop = std::clamp(tp.leafDroop, 0.f, 1.f);
                    const bool lobed = tp.leafShape == LeafShape::Lobed;// outline in the map
                    const float ratio = lobed ? 0.5f
                                              : tp.leafShape == LeafShape::Serrate ? 0.40f
                                              : tp.leafShape == LeafShape::Lanceolate ? 0.10f : 0.32f;
                    const int leaves = std::max(1, tp.leavesPerCluster);
                    float at = 0.f, turn = angle(rng);
                    Vector3 col = tintFor(node.position);
                    for (int k = 0; k < leaves; ++k) {
                        const bool skip = dropped(ni, k);
                        if (k % 3 == 0) {// the next short shoot
                            at = std::clamp((static_cast<float>(k) + 3.f * unit(rng)) / static_cast<float>(leaves), 0.f, 1.f);
                            turn += 2.4f + 0.8f * (unit(rng) - 0.5f);
                        }
                        const float a = turn + 2.1f * static_cast<float>(k % 3) + 0.9f * (unit(rng) - 0.5f);
                        Vector3 radial;
                        radial.copy(u1).multiplyScalar(std::cos(a)).addScaledVector(u2, std::sin(a));
                        const float length = tp.leafSize * (0.65f + 0.6f * unit(rng)) * grow;
                        Vector3 axis;
                        axis.copy(radial).multiplyScalar(0.75f).addScaledVector(along, 0.45f + 0.4f * unit(rng));
                        axis.y += 0.30f * (1.f - droop) - 1.35f * droop * (0.5f + 0.7f * unit(rng));
                        axis.normalize();
                        Vector3 base;
                        base.copy(from).lerp(node.position, at)
                                .addScaledVector(radial, tp.leafSpread * (0.5f + unit(rng)))
                                .addScaledVector(axis, tp.leafSize * 0.15f);
                        // Which way the blade faces: the light's way, loosely.
                        Vector3 face{unit(rng) - 0.5f, 0.45f, unit(rng) - 0.5f}, across;
                        face.addScaledVector(radial, 0.5f);
                        across.crossVectors(axis, face);
                        if (across.lengthSq() < 1e-6f) across.crossVectors(axis, u1);
                        across.normalize();
                        face.crossVectors(across, axis).normalize();
                        const float shade = 0.72f + 0.42f * unit(rng);
                        const CardUv uvc = pickCard(rng);
                        if (skip) continue;

                        const float half = length * ratio, lift = half * (0.15f + 0.35f * droop);
                        const Vector3 nrm = cardNormal(base, face);
                        Vector3 p[4];
                        if (lobed) {// the outline is in the map's alpha: a plain card
                            p[0].copy(base).addScaledVector(across, -half);
                            p[1].copy(base).addScaledVector(across, half);
                            p[2].copy(p[1]).addScaledVector(axis, length);
                            p[3].copy(p[0]).addScaledVector(axis, length);
                        } else {
                            p[0] = base;
                            p[1].copy(base).addScaledVector(axis, 0.40f * length).addScaledVector(across, half).addScaledVector(face, lift);
                            p[2].copy(base).addScaledVector(axis, length);
                            p[3].copy(base).addScaledVector(axis, 0.40f * length).addScaledVector(across, -half).addScaledVector(face, lift);
                        }
                        const std::array<std::array<float, 2>, 4> uv = lobed
                                ? std::array<std::array<float, 2>, 4>{{{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}}}
                                : std::array<std::array<float, 2>, 4>{{{0.5f, 0.03f}, {0.94f, 0.40f}, {0.5f, 0.96f}, {0.06f, 0.40f}}};
                        for (int c = 0; c < 4; ++c) {
                            positions.insert(positions.end(), {p[c].x, p[c].y, p[c].z});
                            normals.insert(normals.end(), {nrm.x, nrm.y, nrm.z});
                            colors.insert(colors.end(), {std::min(col.x * shade, 1.f), std::min(col.y * shade, 1.f), std::min(col.z * shade, 1.f)});
                            const auto& q = uv[static_cast<size_t>(c)];
                            uvs.push_back(uvc.u0 + uvc.du * (uvc.mirror ? 1.f - q[0] : q[0]));
                            uvs.push_back(uvc.v0 + uvc.dv * q[1]);
                        }
                        // Split along the midrib, front face on the normal's side.
                        if (face.dot(nrm) > 0.f) {
                            indices.insert(indices.end(), {baseVert, baseVert + 1, baseVert + 2, baseVert, baseVert + 2, baseVert + 3});
                        } else {
                            indices.insert(indices.end(), {baseVert, baseVert + 2, baseVert + 1, baseVert, baseVert + 3, baseVert + 2});
                        }
                        baseVert += 4;
                    }
                    continue;
                }

                // ── Foliage puffs ─────────────────────────────────────────
                if (tp.leafStyle == LeafStyle::Blob) {
                    const int puffs = std::max(1, tp.leavesPerCluster);
                    for (int p = 0; p < puffs; ++p) {
                        Vector3 pos;
                        pos.copy(node.position);
                        if (puffs > 1) {
                            pos.x += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                            pos.y += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                            pos.z += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                        }
                        // Hoisted, not inlined as call arguments: both draw from
                        // `rng`, and C++ leaves the evaluation order of call
                        // arguments unspecified — inline, the Blob path's output
                        // depends on the compiler, so a "deterministic for a
                        // given seed" tree differs between toolchains.
                        const float puffR = tp.leafSize * sizeVar(rng) * node.leafScale;
                        const float puffJitter = 0.86f + unit(rng) * 0.14f;
                        const Vector3 puffCol = shadeFor(pos, puffJitter, 1.f);
                        emitBlob(pos, puffR, puffCol, puffJitter);
                    }
                    continue;
                }

                const int count = (tp.leafStyle == LeafStyle::Cluster ||
                                   tp.leafStyle == LeafStyle::CrossQuad)
                                          ? tp.leavesPerCluster
                                          : 1;
                // Growth axis: branch direction blended toward up, so the card
                // stands roughly upright like a spray of leaves. Per NODE, not
                // per card — nothing about it depends on which leaf of the
                // cluster this is.
                Vector3 branchDir{0.f, 1.f, 0.f};
                Vector3 parentPos = node.position;
                if (node.parent >= 0) {
                    parentPos = nodes_[static_cast<size_t>(node.parent)].position;
                    branchDir.subVectors(node.position, parentPos);
                    if (branchDir.lengthSq() > 1e-8f)
                        branchDir.normalize();
                    else
                        branchDir.set(0.f, 1.f, 0.f);
                }
                // Frame for scattering the cluster ABOUT the twig axis.
                Vector3 twigU, twigV;
                buildFrame(branchDir, twigU, twigV);

                for (int li = 0; li < count; ++li) {
                    const bool skip = dropped(ni, li);
                    // A card is a sprig, and a sprig grows out of a twig: its
                    // stem sits on the wood somewhere along the last segment,
                    // and it leaves at an angle, toward the light or, on a
                    // hanging shoot, down (leafDroop). Cards scattered about
                    // the twig instead read as leaves floating beside it.
                    const float f = std::clamp(
                            (static_cast<float>(li) + 0.5f + (unit(rng) - 0.5f) * 0.8f) / static_cast<float>(count),
                            0.f, 1.f);
                    const float a = angle(rng);
                    const float lean = tp.leafSpread * (0.4f + 0.6f * unit(rng));
                    const bool end = node.terminal && li == count - 1;// the shoot's own tip
                    const float upMix = 0.35f - 1.25f * std::clamp(tp.leafDroop, 0.f, 1.f);
                    Vector3 axis;
                    axis.copy(branchDir)
                            .addScaledVector(twigU, std::cos(a) * lean * (end ? 0.2f : 1.f))
                            .addScaledVector(twigV, std::sin(a) * lean * (end ? 0.2f : 1.f));
                    axis.y += upMix;
                    if (axis.lengthSq() < 1e-6f) axis.copy(branchDir);
                    axis.normalize();
                    const float hs = tp.leafSize * 0.5f * sizeVar(rng) * node.leafScale * grow;
                    Vector3 pos;
                    pos.copy(parentPos).lerp(node.position, end ? 1.f : f).addScaledVector(axis, hs * 0.96f);

                    // Two perpendicular vectors around the axis (random roll).
                    Vector3 perpA, perpB;
                    {
                        Vector3 ref{0.f, 1.f, 0.f};
                        if (std::abs(axis.dot(ref)) > 0.95f) ref.set(1.f, 0.f, 0.f);
                        perpA.crossVectors(axis, ref).normalize();
                        perpB.crossVectors(axis, perpA).normalize();
                        const float roll = angle(rng);
                        const float cr = std::cos(roll), sr = std::sin(roll);
                        Vector3 a2, b2;
                        a2.set(perpA.x * cr + perpB.x * sr,
                               perpA.y * cr + perpB.y * sr,
                               perpA.z * cr + perpB.z * sr);
                        b2.set(-perpA.x * sr + perpB.x * cr,
                               -perpA.y * sr + perpB.y * cr,
                               -perpA.z * sr + perpB.z * cr);
                        perpA = a2;
                        perpB = b2;
                    }

                    const Vector3 col = tintFor(pos);

                    // DEPTH DE-TIE. Nearly-coplanar cards (cluster mates, or
                    // single quads from two adjacent tips) raster at near-equal
                    // depth; under a jittered projection (Vulkan TAA) the two
                    // planes shift by DIFFERENT sub-pixel amounts each frame, so
                    // the depth-test winner ALTERNATES — visible as 1-2
                    // "z-fighting" leaves flickering per tree wherever the pair
                    // also differs in normal/texel. A per-card random offset
                    // along the card normal keeps overlapping cards decisively
                    // separated; ±4% of leafSize is invisible inside a canopy.
                    const float depthSep = tp.leafSize * 0.08f * (unit(rng) - 0.5f);

                    if (tp.leafStyle == LeafStyle::CrossQuad) {
                        // Proper 3D cross: two upright quads sharing the growth
                        // axis — one always faces the viewer, no edge-on slivers.
                        // ONE SHARED normal for both halves: the planes intersect
                        // along the axis by design, and in the grazing band where
                        // they raster at near-equal depth the jittered winner
                        // alternates per frame. At that seam both quads sample
                        // the same texel column (u=0.5) and share the tint, so
                        // with a shared normal the G-buffer output is IDENTICAL
                        // whichever quad wins — the alternation becomes
                        // invisible. (Per-quad normals nA/nB made it flicker as
                        // a brightness flip; both were heavily up-biased anyway,
                        // so their average barely changes the lighting.)
                        Vector3 nShared;
                        nShared.addVectors(cardNormal(pos, perpA), cardNormal(pos, perpB)).normalize();
                        Vector3 posSep;
                        posSep.copy(pos).addScaledVector(nShared, depthSep);
                        // ONE atlas cell for BOTH halves, for the same reason
                        // they share the normal and the tint: at the seam the
                        // two planes raster at near-equal depth and the jittered
                        // winner alternates per frame, and the alternation is
                        // only invisible while every G-buffer channel matches.
                        // Give the halves different cells and the seam samples
                        // two different sprigs — the flicker fixed in 9b598c5d,
                        // back. The variety has to come from card to card, not
                        // from the two halves of one card.
                        const CardUv uvc = pickCard(rng);
                        if (skip) continue;
                        emitQuad(posSep, perpA, axis, nShared, hs, col, uvc);// spans perpA × axis
                        emitQuad(posSep, perpB, axis, nShared, hs, col, uvc);// spans perpB × axis
                    } else {
                        const Vector3 nA = cardNormal(pos, perpB);// perpB stands on the quad's plane
                        Vector3 posSep;
                        posSep.copy(pos).addScaledVector(nA, depthSep);
                        const CardUv uvc = pickCard(rng);
                        if (!skip) emitQuad(posSep, perpA, axis, nA, hs, col, uvc);
                    }
                }
            }

            if (positions.empty()) return std::make_shared<BufferGeometry>();

            auto geo = std::make_shared<BufferGeometry>();
            geo->setIndex(indices);
            geo->setAttribute("position", FloatBufferAttribute::create(positions, 3));
            geo->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
            if (!uvs.empty()) geo->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));// needles have no map
            geo->setAttribute("color", FloatBufferAttribute::create(colors, 3));
            geo->computeBoundingBox();
            geo->computeBoundingSphere();
            return geo;
        }

        // ── Convenience: build + bake in one call ────────────────────────
        [[nodiscard]] std::shared_ptr<BufferGeometry> createTrunkGeometry(const TreeParams& tp) {
            buildSkeleton(tp);
            return makeTrunkGeometry(tp);
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> createLeafGeometry(const TreeParams& tp) {
            return makeLeafGeometry(tp);
        }

        // ── Node access (for placement queries, debug viz) ───────────────
        [[nodiscard]] const std::vector<detail::TreeNode>& nodes() const { return nodes_; }

        // ── Leaf positions for external instancing ───────────────────────
        [[nodiscard]] std::vector<Vector3> getLeafPositions(const TreeParams& tp) const {
            std::vector<Vector3> out;
            math::Rng rng(tp.seed ^ 0xBEEF);
            auto unit = [](math::Rng& r) { return r.nextFloat(); };
            for (auto& n : nodes_) {
                if (!n.terminal) continue;
                if (unit(rng) > tp.leafDensity) continue;
                if (tp.leafStyle == LeafStyle::Cluster) {
                    for (int li = 0; li < tp.leavesPerCluster; ++li) {
                        Vector3 p;
                        p.copy(n.position);
                        p.x += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                        p.y += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                        p.z += (unit(rng) - 0.5f) * tp.leafSpread * 2.f;
                        out.push_back(p);
                    }
                } else {
                    out.push_back(n.position);
                }
            }
            return out;
        }

    private:
        unsigned int seed_ = 1337;
        std::vector<detail::TreeNode> nodes_;

        // Whether a node carries leaves: the last stretch of every branch and the
        // whole of a hanging shoot, with
        // regions left bare by low-frequency noise (leafClumping), so the
        // canopy's outline looks grown and not trimmed.
        [[nodiscard]] static bool bearsFoliage(const detail::TreeNode& n, const TreeParams& tp) {
            if (n.dead) return false;
            if (tp.leafStyle == LeafStyle::Needle) {
                if (n.parent < 0 || n.leafScale <= 0.f) return false;
                // A whorled conifer says which wood is bare (leafScale); one
                // grown into a crown keeps its needles toward the tips.
                return tp.branchingMode != BranchingMode::Colonise || n.terminal || (!n.trunk && n.tipDistance <= tp.needledLength);
            }
            if (tp.leafStyle == LeafStyle::Frond) {
                if (n.parent < 0 || n.leafScale <= 0.f) return false;
                // A whorled conifer says which wood is bare (leafScale); one
                // grown into a crown has needles on the last stretch only.
                if (tp.branchingMode == BranchingMode::Colonise && !n.terminal &&
                    (n.trunk || n.tipDistance > tp.segmentLength * 3.6f)) return false;
            } else {
                const float reach = tp.leafStyle == LeafStyle::Leaf ? tp.needledLength : tp.segmentLength * (tp.leafStyle == LeafStyle::Blade ? 5.f : 3.2f);
                if (!n.terminal && !n.hanging && (n.tipDistance > reach || n.radius > tp.trunkRadius * 0.4f)) return false;
            }
            if (tp.leafClumping <= 0.f) return true;
            constexpr float f = 0.6f;
            return noise3(n.position.x * f + 13.1f, n.position.y * f + 7.7f, n.position.z * f + 41.3f) >=
                   tp.leafClumping * 0.55f;
        }

        // ── Voxelised canopy, for baking foliage occlusion ───────────────
        struct CanopyField {
            Vector3 origin;      // grid corner (world)
            Vector3 centroid;    // centre of foliage mass — the "crown centre"
            float cell = 1.f;    // voxel edge (world units)
            int nx = 0, ny = 0, nz = 0;
            std::vector<float> density;// per-voxel leaf-node count
            // Normalisers: the 90th percentile of each raw measure taken over
            // the occupied voxels of THIS tree. Normalising by the busiest voxel
            // instead makes the whole effect hostage to a single outlier cell,
            // and its magnitude then drifts with crown size, leaf size and
            // attractor count — so the same AO settings that look right on an
            // oak wash out completely on a birch.
            float skyNorm = 1.f;
            float burialNorm = 1.f;

            [[nodiscard]] bool valid() const { return nx > 0 && ny > 0 && nz > 0; }

            [[nodiscard]] float at(int ix, int iy, int iz) const {
                if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) return 0.f;
                return density[(static_cast<size_t>(iz) * static_cast<size_t>(ny) +
                                static_cast<size_t>(iy)) *
                                       static_cast<size_t>(nx) +
                               static_cast<size_t>(ix)];
            }

            void index(const Vector3& p, int& ix, int& iy, int& iz) const {
                ix = static_cast<int>(std::floor((p.x - origin.x) / cell));
                iy = static_cast<int>(std::floor((p.y - origin.y) / cell));
                iz = static_cast<int>(std::floor((p.z - origin.z) / cell));
            }

            // How much foliage sits between this point and the sky, 0..1.
            // Nearer voxels shade more (they subtend more of the hemisphere),
            // hence the 1/(1+d) falloff rather than a plain sum.
            [[nodiscard]] float rawSky(int ix, int iy, int iz) const {
                float occ = 0.f;
                for (int y = iy + 1; y < ny; ++y) {
                    const float d = static_cast<float>(y - iy);
                    // Sample a 3-wide column: a 1-voxel ray through a sparse
                    // grid aliases badly (a card either finds a hit directly
                    // above or nothing at all, giving a blotchy canopy).
                    float slab = 0.f;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dx = -1; dx <= 1; ++dx)
                            slab += at(ix + dx, y, iz + dz);
                    occ += (slab / 9.f) / (1.f + d);
                }
                return occ;
            }

            [[nodiscard]] float rawBurial(int ix, int iy, int iz) const {
                float sum = 0.f, wsum = 0.f;
                for (int dz = -2; dz <= 2; ++dz) {
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            const float d2 = static_cast<float>(dx * dx + dy * dy + dz * dz);
                            const float w = 1.f / (1.f + d2);
                            sum += at(ix + dx, iy + dy, iz + dz) * w;
                            wsum += w;
                        }
                    }
                }
                return sum / wsum;
            }

            // How much foliage stands between this point and the sky, 0..1.
            [[nodiscard]] float skyOcclusion(const Vector3& p) const {
                if (!valid()) return 0.f;
                int ix, iy, iz;
                index(p, ix, iy, iz);
                return std::clamp(rawSky(ix, iy, iz) / skyNorm, 0.f, 1.f);
            }

            // The way out of the foliage from a point: down the gradient of its
            // density. Over the top of a cloud of needles it points up, under
            // it down, so the cloud can be lit as the body it is.
            [[nodiscard]] Vector3 wayOut(const Vector3& p) const {
                if (!valid()) return {0.f, 1.f, 0.f};
                int ix, iy, iz;
                index(p, ix, iy, iz);
                Vector3 g;
                g.x = rawBurial(ix - 1, iy, iz) - rawBurial(ix + 1, iy, iz);
                g.y = rawBurial(ix, iy - 1, iz) - rawBurial(ix, iy + 1, iz);
                g.z = rawBurial(ix, iy, iz - 1) - rawBurial(ix, iy, iz + 1);
                const float l = g.length();
                return l > 1e-5f ? g.divideScalar(l) : Vector3{0.f, 1.f, 0.f};
            }

            // How buried the point is in surrounding foliage, 0 (exposed) .. 1.
            [[nodiscard]] float burial(const Vector3& p) const {
                if (!valid()) return 0.f;
                int ix, iy, iz;
                index(p, ix, iy, iz);
                return std::clamp(rawBurial(ix, iy, iz) / burialNorm, 0.f, 1.f);
            }
        };

        // Voxelise the leaf-bearing skeleton nodes. (The per-card `leafDensity`
        // dice roll is a uniform thinning and does not change where the foliage
        // is.)
        [[nodiscard]] CanopyField buildCanopyField(const TreeParams& tp) const {
            CanopyField f;
            std::vector<Vector3> pts;
            pts.reserve(nodes_.size());
            for (const auto& node : nodes_) {
                if (bearsFoliage(node, tp)) pts.push_back(node.position);
            }
            if (pts.size() < 8) return f;

            Vector3 lo{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max()};
            Vector3 hi{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                       -std::numeric_limits<float>::max()};
            Vector3 sum{0.f, 0.f, 0.f};
            for (const auto& p : pts) {
                lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
                hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
                sum.add(p);
            }
            f.centroid.copy(sum).divideScalar(static_cast<float>(pts.size()));

            // Voxel about the size of one leaf card: fine enough to resolve the
            // sky-gaps that clumping carves, coarse enough to stay cheap.
            f.cell = std::max(tp.leafSize * 1.2f, 0.30f);
            const float pad = f.cell * 2.f;
            f.origin.set(lo.x - pad, lo.y - pad, lo.z - pad);
            f.nx = std::clamp(static_cast<int>((hi.x - lo.x + 2.f * pad) / f.cell) + 1, 1, 96);
            f.ny = std::clamp(static_cast<int>((hi.y - lo.y + 2.f * pad) / f.cell) + 1, 1, 96);
            f.nz = std::clamp(static_cast<int>((hi.z - lo.z + 2.f * pad) / f.cell) + 1, 1, 96);
            f.density.assign(static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny) *
                                     static_cast<size_t>(f.nz),
                             0.f);
            for (const auto& p : pts) {
                int ix, iy, iz;
                f.index(p, ix, iy, iz);
                if (ix < 0 || iy < 0 || iz < 0 || ix >= f.nx || iy >= f.ny || iz >= f.nz) continue;
                f.density[(static_cast<size_t>(iz) * static_cast<size_t>(f.ny) +
                           static_cast<size_t>(iy)) *
                                  static_cast<size_t>(f.nx) +
                          static_cast<size_t>(ix)] += 1.f;
            }
            // Calibrate against this tree: evaluate both raw measures over every
            // occupied voxel and take the 90th percentile as "fully occluded".
            std::vector<float> skySamples, burialSamples;
            skySamples.reserve(pts.size());
            burialSamples.reserve(pts.size());
            for (int iz = 0; iz < f.nz; ++iz) {
                for (int iy = 0; iy < f.ny; ++iy) {
                    for (int ix = 0; ix < f.nx; ++ix) {
                        if (f.at(ix, iy, iz) <= 0.f) continue;
                        skySamples.push_back(f.rawSky(ix, iy, iz));
                        burialSamples.push_back(f.rawBurial(ix, iy, iz));
                    }
                }
            }
            auto percentile90 = [](std::vector<float>& v, float fallback) {
                if (v.empty()) return fallback;
                const size_t k = (v.size() * 9) / 10;
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
                return std::max(v[k], 1e-3f);
            };
            f.skyNorm = percentile90(skySamples, 1.f);
            f.burialNorm = percentile90(burialSamples, 1.f);
            return f;
        }

        // ── Per-tree trunk curve (workstream 2) ──────────────────────────
        // A whole-tree lean (random azimuth) + a 3-octave sinusoidal "noise"
        // bend, so every seed traces a different centreline. offsetAt() returns
        // the XZ displacement of the trunk axis at a given height; the base stays
        // planted (displacement → 0 as t → 0). Shared by both skeleton modes.
        struct TrunkShape {
            float leanX = 0.f, leanZ = 0.f; // lean displacement at the crown top
            float amp = 0.f;                // bend amplitude (world units)
            float ph[3] = {0, 0, 0};        // per-octave phase
            float fr[3] = {2.1f, 4.7f, 9.3f};// per-octave frequency (in t)
            float baseY = 0.f, spanY = 1.f; // height range this curve maps over

            [[nodiscard]] Vector3 offsetAt(float y) const {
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
        };
        TrunkShape trunkShape_;
        float twistRate_ = 0.f;// bark-ridge frame spiral (radians / world unit)
        float bumpPhase_ = 0.f;// per-seed root-flare lobe phase

        // Derive the per-tree trunk curve + twist from the seed.
        void makeTrunkShape(math::Rng& rng, const TreeParams& tp,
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

        // ── Whorl (conifer) skeleton ─────────────────────────────────────
        // Emits into the SAME nodes_ structure as space colonisation, so
        // makeTrunkGeometry and makeLeafGeometry work unchanged. The radii are
        // set here and not by the pipe model: summed over a spruce's thousands
        // of shoots it makes every limb as thick as the trunk.
        // Deterministic for a fixed seed.
        void buildWhorlSkeleton(const TreeParams& tp) {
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
                detail::TreeNode n;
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
        void growLimb(const TreeParams& tp, math::Rng& rng, int trunkSegs, float trunkStep, float baseLen,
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

                detail::TreeNode n;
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
        void growTwig(const TreeParams& tp, math::Rng& rng, int parent, const Vector3& limbDir, float u, float L,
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
                detail::TreeNode n;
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
                detail::TreeNode n;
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
        void growLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep) {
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
                    detail::TreeNode n;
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
        void stripStubLimbs(const TreeParams& tp, int trunkNodes) {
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

        // ── This seed's own crown base ───────────────────────────────────
        // (TreeParams::crownBaseSpread.) The trunk ends where it did. A crown
        // that starts lower is wider, has more to grow into and leaves little
        // bare trunk for dead limbs.
        [[nodiscard]] static TreeParams withOwnCrownBase(const TreeParams& tp) {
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

        // ── Dead limbs ───────────────────────────────────────────────────
        void growDeadLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep) {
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
                    detail::TreeNode n;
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
        [[nodiscard]] float limbSweep(const TreeParams& tp, const Vector3& p) const {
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
        void smoothBranches(int fixed) {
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
        void measureTips() {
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
        void growPendants(const TreeParams& tp, math::Rng& rng) {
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

                    detail::TreeNode n;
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
        void growSideShoots(const TreeParams& tp, math::Rng& rng) {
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
                        detail::TreeNode shoot;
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

        // ── Attraction points in rounded clouds ──────────────────────────
        //
        // The cloud centres are drawn from the crown envelope, keep apart from
        // each other, and lean to its outside, where the light is.
        void scatterClumps(math::Rng& rng, const TreeParams& tp, const Vector3& centre,
                           std::vector<Vector3>& out) const {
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
                               std::vector<Vector3>& out) const {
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
        void computeRadii(const TreeParams& tp) {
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

        // â”€â”€ The foot of the trunk â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        //
        // Below its flare a rooted trunk is one more surface, from the rim of the
        // trunk's lowest ring down into the ground, drawn out into a ridge over
        // every root. Each root then leaves the nose of its ridge as a strip of
        // its own, along the ridge's crest, so the two run on in one line. A root
        // has no underside: its flanks go down into the soil, deep enough that
        // it does not hang in the air on the low side of a slope.
        template<class Bole>
        void appendFoot(const TreeParams& tp, const TreeDetail& level, const Bole& bole, float top,
                        const std::vector<Vector3>& rim, unsigned int rimBase, float tiles, const Vector3& bark,
                        std::vector<float>& positions, std::vector<float>& normals, std::vector<float>& uvs,
                        std::vector<float>& colors, std::vector<unsigned int>& indices) const {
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
                ridges.push_back({(static_cast<float>(k) + 0.46f * (h(k, 3) - 0.5f)) / static_cast<float>(count) * kTau + bumpPhase_,
                                  s, R0 * (0.55f + 0.40f * h(k, 4)) * s, R0 * (0.75f + 0.85f * s) * (0.35f + tp.rootFlareAsym) * tp.rootGirth / 0.30f,
                                  R0 * tp.rootGirth * s});
            }
            // How far a ridge's crest stands out from the trunk at a height.
            auto out = [&](const Ridge& r, float y) {
                const float end = std::exp(-top / r.height);
                return r.reach * std::max(0.f, std::exp(-std::max(y, 0.7f * r.girth) / r.height) - end) / (1.f - end);
            };
            const Vector3 rimMiddle = pathAt(bole, top).position;
            const float rimRadius = pathAt(bole, top).radius;

            // â”€â”€ The trunk's own part â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            const bool far = level.roundness < 0.5f;
            const int R = static_cast<int>(rim.size());
            const int K = std::max(1, static_cast<int>(std::round((far ? 46.f : 110.f) * level.roundness / static_cast<float>(R))));
            const int M = R * K;
            std::vector<float> heights;
            for (const float f : {1.f, 0.74f, 0.55f, 0.40f, 0.29f, 0.20f, 0.13f, 0.075f, 0.03f, 0.f}) {
                if (far && f != 1.f && f != 0.40f && f != 0.13f) continue;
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
                const float swell = 0.20f * (std::exp(-std::max(y, 0.f) / (0.9f * R0)) - std::exp(-top / (0.9f * R0)));
                o.multiplyScalar(ring.radius / std::max(rimRadius, 1e-4f) * (1.f + swell));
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
                return soiled({bark.x * (1.f + (tp.footBark[0] - 1.f) * foot), bark.y * (1.f + (tp.footBark[1] - 1.f) * foot),
                               bark.z * (1.f + (tp.footBark[2] - 1.f) * foot)}, p);
            };
            auto put = [&](const Vector3& p, const Vector3& n, float u, float v, const Vector3& c) {
                positions.insert(positions.end(), {p.x, p.y, p.z});
                normals.insert(normals.end(), {n.x, n.y, n.z});
                uvs.insert(uvs.end(), {u, v});
                colors.insert(colors.end(), {c.x, c.y, c.z});
            };
            const auto foot = static_cast<unsigned int>(positions.size() / 3);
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
                            n[q] = normals[a] * (1.f - f) + normals[a + 3] * f;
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
                    indices.insert(indices.end(), {a, d, b, b, d, e});
                }
            }
            if (level.roundness < 0.3f) return;// from here the ridges are the roots

            // â”€â”€ The roots â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            struct Station {
                Vector3 position;// the middle of the root
                float radius;
            };
            const int sides = level.roundness > 0.8f ? 11 : far ? 3 : 7;
            const float stride = R0 * (far ? 1.1f : 0.16f / level.roundness);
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
                const auto first = static_cast<unsigned int>(positions.size() / 3);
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
                        indices.insert(indices.end(), {a, b, c, b, d, c});
                    }
                }
            }
        }

        // A point of a branch path at a height, for the trunk's root flare.
        // Below the first point the path goes straight down.
        template<class Path>
        static typename Path::value_type pathAt(const Path& path, float y) {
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

        // ── Build a local orthonormal frame from a direction vector ──────
        static void buildFrame(const Vector3& dir, Vector3& perp1, Vector3& perp2) {
            // Choose a non-parallel reference vector.
            Vector3 ref{0.f, 1.f, 0.f};
            if (std::abs(dir.dot(ref)) > 0.99f) ref.set(1.f, 0.f, 0.f);
            perp1.crossVectors(dir, ref).normalize();
            perp2.crossVectors(dir, perp1).normalize();
        }

        // ── 3D value noise (trilinear, hash lattice) for canopy clumping ──
        static float hashf(int x, int y, int z) {
            uint32_t n = static_cast<uint32_t>(x) * 374761393u +
                         static_cast<uint32_t>(y) * 668265263u +
                         static_cast<uint32_t>(z) * 1274126177u;
            n = (n ^ (n >> 13)) * 1274126177u;
            n = n ^ (n >> 16);
            return static_cast<float>(n & 0xffffffu) / static_cast<float>(0xffffff);
        }
        static float noise3(float x, float y, float z) {
            const int xi = static_cast<int>(std::floor(x));
            const int yi = static_cast<int>(std::floor(y));
            const int zi = static_cast<int>(std::floor(z));
            auto sm = [](float t) { return t * t * (3.f - 2.f * t); };
            const float fx = sm(x - static_cast<float>(xi));
            const float fy = sm(y - static_cast<float>(yi));
            const float fz = sm(z - static_cast<float>(zi));
            auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
            const float c000 = hashf(xi, yi, zi), c100 = hashf(xi + 1, yi, zi);
            const float c010 = hashf(xi, yi + 1, zi), c110 = hashf(xi + 1, yi + 1, zi);
            const float c001 = hashf(xi, yi, zi + 1), c101 = hashf(xi + 1, yi, zi + 1);
            const float c011 = hashf(xi, yi + 1, zi + 1), c111 = hashf(xi + 1, yi + 1, zi + 1);
            return lerp(lerp(lerp(c000, c100, fx), lerp(c010, c110, fx), fy),
                        lerp(lerp(c001, c101, fx), lerp(c011, c111, fx), fy), fz);
        }
    };

    // ── Species presets ──────────────────────────────────────────────────
    //
    // Applying a preset RESETS to defaults first. Each case only assigns the
    // fields it cares about, so without the reset the previous species leaks
    // through: `branchingMode` and `leafClumping` are set by the Spruce case
    // alone, so Spruce → Oak used to leave a whorled, unclumped "oak" that
    // matches no preset. The seed is carried across, since it identifies the
    // individual tree rather than the species.
    //
    // 0 oak, 1 Norway spruce, 2 silver birch, 3 weeping willow, 4 Scots pine.
    constexpr int kTreePresetCount = 5;

    inline void applyPreset(int preset, TreeParams& p) {
        if (preset < 0 || preset >= kTreePresetCount) return;// Custom — leave params untouched

        const unsigned int keepSeed = p.seed;
        p = TreeParams{};
        p.seed = keepSeed;

        switch (preset) {
            case 0: {// Oak — a short stout trunk, heavy crooked limbs, a broad dense dome
                p.trunkHeight = 1.8f;
                p.trunkRadius = 0.48f;
                p.crownShape = CrownShape::Ellipsoid;
                p.crownRadiusX = 4.8f;
                p.crownRadiusZ = 4.8f;
                p.crownHeight = 8.2f;
                // Fewer, deeper masses of leaves: many thin ones leave the
                // crown a flat screen with sky all through it.
                p.crownClumps = 40;
                p.clumpHeight = 0.85f;
                // The trunk gives up its lead half way into the crown.
                p.leaderFraction = 0.45f;
                p.limbSpacing = 0.40f;
                p.limbPitch = 0.30f;// the low limbs leave nearly level
                p.trunkBend = 0.9f;
                // Kill distance is the twig resolution: see the birch.
                p.attractorCount = 5800;
                p.influenceDistance = 2.8f;
                p.killDistance = 0.33f;
                p.segmentLength = 0.28f;
                p.maxIterations = 300;
                p.randomness = 0.22f;
                p.tropism = 0.02f;
                p.radiusExponent = 2.2f;
                p.minBranchRadius = 0.004f;
                p.radialSegments = 8;
                p.leafStyle = LeafStyle::Blade;
                p.leafShape = LeafShape::Lobed;// deeply scalloped oak blade
                p.leafSize = 0.155f;
                p.leafDensity = 1.0f;
                p.leavesPerCluster = 20;
                p.leafSpread = 0.09f;
                p.barkColor = {0.30f, 0.26f, 0.21f};
                p.leafColor = {0.28f, 0.38f, 0.14f};
                // Oak: gnarly, deeply-ridged bark + strong buttress roots.
                p.barkBumpAmp = 0.07f; p.barkBumpLobes = 5;
                p.barkBumpAmp2 = 0.03f; p.barkBumpLobes2 = 7;
                p.rootFlareAsym = 0.65f; p.trunkTwist = 0.25f;
                p.surfaceRoots = 7;
                p.twigShade = 0.65f;
                p.barkStyle = BarkStyle::Furrowed;
                p.limbSag = 0.035f;
                p.leafAtlasCells = 4;
                p.foliageOcclusion = 0.6f;
                break;
            }
            case 1: {// Norway spruce: rings of limbs off a straight leader, needles as geometry
                p.branchingMode = BranchingMode::Whorl;
                p.trunkHeight = 0.5f;// a tree in the open keeps its limbs to the ground
                p.trunkRadius = 0.09f;
                p.crownShape = CrownShape::Cone;
                // A broad cone, about half as wide as tall, full to near the top.
                p.crownRadiusX = 2.7f;
                p.crownRadiusZ = 2.7f;
                p.crownHeight = 9.5f;
                p.segmentLength = 0.09f;// a stretch of a side twig
                p.minBranchRadius = 0.003f;
                p.radialSegments = 6;
                // A ring a year, about a third of a metre apart, and weaker limbs
                // between the rings: the crown is closed, with no bare trunk
                // showing between its tiers.
                p.whorlSpacing = 0.34f;
                p.branchesPerWhorl = 6;
                p.whorlJitter = 0.75f;
                // The limbs of the low crown sag about 36 degrees and turn up
                // again toward the tip, the swoop that says spruce.
                p.branchDroop = 0.63f;
                p.branchTipUpturn = 0.77f;
                p.crownProfileExponent = 0.75f;// under 1: the sides bow out and the top is blunt
                p.sideTwigDensity = 1.f;
                p.bareInner = 0.10f;
                p.leafStyle = LeafStyle::Needle;
                // Needles fine enough to read as needles at arm's length and wide
                // enough to be seen there, over a thin dark middle.
                p.leafSize = 0.026f;
                p.needleWidth = 0.0039f;
                p.needleDensity = 228.f;
                p.needleCore = 0.0068f;
                p.leafDensity = 1.0f;
                p.leafClumping = 0.0f;
                p.barkColor = {0.40f, 0.32f, 0.27f};
                p.barkReach = 0.8f;// the limbs are brown too, and only the bole is grey
                // A fuller green than a pine's.
                p.leafColor = {0.250f, 0.380f, 0.200f};
                p.foliageOcclusion = 0.40f;
                p.twigShade = 0.45f;// young wood is red-brown, not bole grey
                // A conifer LEADER IS STRAIGHT. The default bend is written for
                // broadleaves, where a wandering trunk is the point; scaled by
                // tree height it puts well over a metre of lateral wander into a
                // 13 m spruce, and every whorl above the bend rides along with
                // it: the tree snakes. A monopodial conifer grows to the light
                // in one shot, so keep only enough to break the ramrod look.
                p.trunkBend = 0.12f;
                p.trunkLean = 0.02f;
                // Spruce bark: lightly plated, gentle spiral.
                p.barkBumpAmp = 0.03f; p.barkBumpLobes = 4;
                p.barkBumpAmp2 = 0.02f; p.barkBumpLobes2 = 5;
                p.rootFlareAsym = 0.35f; p.trunkTwist = 0.3f;
                p.barkStyle = BarkStyle::Plated;
                break;
            }
            case 2: {// Birch — a white stem and steep white limbs in an open crown, hanging shoots
                p.trunkRadius = 0.125f;
                // An open, uneven oval, fullest low down, on a clear stem of
                // about a quarter of the height. The stem gives up its lead
                // well below the top, and several limbs share the crown's head:
                // one leader to the tip under a cone is a Christmas tree.
                p.crownShape = CrownShape::Ovoid;
                p.crownRadiusX = 2.6f;
                p.crownRadiusZ = 2.6f;
                p.trunkHeight = 2.5f;
                p.crownHeight = 9.4f;
                p.leaderFraction = 0.62f;
                p.limbSpacing = 0.28f;
                p.limbPitch = 0.85f;
                p.trunkBend = 0.9f;
                // Few points far apart: long limbs that fork upward with sky
                // between them. Filled closely, the crown is a tangle of thin
                // shoots, and a green ball once it has its leaves.
                p.attractorCount = 1900;
                p.influenceDistance = 2.2f;
                p.killDistance = 0.34f;
                p.segmentLength = 0.22f;
                p.maxIterations = 260;
                p.randomness = 0.11f;
                p.tropism = 0.05f;
                p.radiusExponent = 2.0f;
                p.minBranchRadius = 0.0022f;
                p.radialSegments = 7;
                p.crownClumps = 46;
                p.limbRise = 1.0f;
                p.limbSag = 0.15f;
                // Betula PENDULA: whips hanging off the ends of the limbs, and
                // short shoots along them for the leaves to sit on.
                p.pendantLength = 1.25f;
                p.pendantDensity = 0.95f;
                p.sideShoots = 7.0f;
                p.sideShootLength = 0.30f;
                p.needledLength = 0.7f;
                p.leafStyle = LeafStyle::Leaf;
                p.leafShape = LeafShape::Serrate;
                p.leafSize = 0.055f;
                p.leafDensity = 1.0f;
                p.leavesPerCluster = 3;
                p.leafSpacing = 0.056f;
                p.leafSpread = 0.4f;
                p.leafDroop = 0.8f;
                p.leafClumping = 0.35f;
                p.foliageOcclusion = 0.75f;
                p.barkColor = {0.82f, 0.80f, 0.76f};
                p.leafColor = {0.285f, 0.375f, 0.195f};
                // Birch: nearly smooth papery bark, faint spiral.
                p.barkBumpAmp = 0.025f; p.barkBumpLobes = 3;
                p.barkBumpAmp2 = 0.015f; p.barkBumpLobes2 = 5;
                p.rootFlareAsym = 0.25f; p.trunkTwist = 0.2f;
                p.barkStyle = BarkStyle::Papery;// lenticels — the birch tell
                // White bole and limbs, dark red-brown shoots. Without this the
                // whips hang through the canopy as bright white wires.
                p.twigShade = 0.13f;
                p.barkReach = 0.15f;
                // A stand's birches are not old ones: a short grey foot, not a
                // black one that reaches head height on a large tree.
                p.footHeight = 0.6f;
                p.footBark = {0.22f, 0.20f, 0.19f};
                break;
            }
            case 3: {// Weeping willow — arching limbs under a curtain of long shoots
                p.trunkHeight = 1.9f;
                p.trunkRadius = 0.27f;
                p.crownShape = CrownShape::Ovoid;
                p.crownRadiusX = 3.6f;
                p.crownRadiusZ = 3.6f;
                p.crownHeight = 5.6f;
                p.leaderFraction = 0.28f;
                p.limbSpacing = 0.28f;
                p.limbPitch = 0.95f;
                p.attractorCount = 800;
                p.influenceDistance = 2.8f;
                p.killDistance = 0.60f;
                p.segmentLength = 0.28f;
                p.maxIterations = 320;
                p.randomness = 0.10f;
                p.tropism = 0.03f;
                p.radiusExponent = 2.1f;
                p.minBranchRadius = 0.0025f;
                p.radialSegments = 8;
                // The curtain: shoots several metres long, most of the way to
                // the ground.
                p.pendantLength = 3.4f;
                p.pendantDensity = 1.0f;
                p.leafDroop = 1.0f;
                p.leafStyle = LeafStyle::Cluster;
                p.leafShape = LeafShape::Lanceolate;// long narrow willow blade
                p.leafSize = 0.66f;
                p.leafDensity = 0.95f;
                p.leavesPerCluster = 2;
                p.leafSpread = 0.18f;
                p.barkColor = {0.38f, 0.33f, 0.26f};
                p.leafColor = {0.36f, 0.46f, 0.20f};
                p.barkBumpAmp = 0.06f; p.barkBumpLobes = 5;
                p.barkBumpAmp2 = 0.03f; p.barkBumpLobes2 = 7;
                p.rootFlareAsym = 0.6f; p.trunkTwist = 0.3f;
                p.twigShade = 0.75f;
                p.crownClumps = 34;
                p.limbSag = 0.06f;
                break;
            }
            case 4: {// Scots pine — a long clear bole, crooked limbs, needles in rounded masses at their ends
                // Grown like a broadleaf: an old pine has long lost the rings of
                // branches that a spruce keeps.
                p.trunkHeight = 5.0f;
                p.crownBaseSpread = 0.8f;// from a long bare bole to limbs a man's height up
                p.trunkRadius = 0.165f;
                p.crownShape = CrownShape::Ovoid;
                p.crownRadiusX = 2.55f;
                p.crownRadiusZ = 2.55f;
                p.crownHeight = 9.3f;
                p.crownClumps = 40;
                p.leaderFraction = 0.93f;
                p.limbSpacing = 0.27f;
                p.limbPitch = 0.15f;
                p.limbSag = -0.06f;
                p.attractorCount = 7600;
                p.influenceDistance = 1.9f;
                p.killDistance = 0.16f;
                p.segmentLength = 0.18f;
                p.maxIterations = 260;
                p.randomness = 0.20f;
                p.tropism = 0.05f;
                p.radiusExponent = 2.2f;
                p.minBranchRadius = 0.003f;
                p.radialSegments = 6;
                // Needles as geometry, on the last half metre of each branch
                // and on brushes standing round it.
                p.leafStyle = LeafStyle::Needle;
                p.leafSize = 0.090f;// a needle
                p.needleWidth = 0.0065f;
                p.needleDensity = 140.f;
                p.needleCore = 0.014f;
                p.needleParting = 0.f;// all round the shoot
                p.needledLength = 0.5f;
                p.shootLength = 0.19f;// of a brush
                p.leavesPerCluster = 4;// brushes to a stretch of branch
                p.leafDensity = 1.0f;
                p.foliageOcclusion = 0.10f;
                p.trunkBend = 0.5f;
                p.trunkLean = 0.04f;
                p.barkColor = {0.42f, 0.36f, 0.31f};
                p.leafColor = {0.216f, 0.280f, 0.174f};// about six per cent of the green light
                p.upperBark = {1.75f, 0.98f, 0.55f};
                p.barkBumpAmp = 0.03f; p.barkBumpLobes = 4;
                p.barkBumpAmp2 = 0.02f; p.barkBumpLobes2 = 5;
                p.rootFlareAsym = 0.3f; p.trunkTwist = 0.2f;
                p.barkStyle = BarkStyle::Plated;
                p.deadLimbs = 14;
                p.clumpHeight = 0.54f;
                p.limbRise = -0.10f;
                p.footBark = {0.55f, 0.50f, 0.47f};// grey, not black, where little light reaches
                p.footHeight = 3.2f;
                p.twigShade = 0.6f;
                break;
            }
            default: break;// Custom — leave params unchanged
        }
    }

    // ── The textures a species wants ─────────────────────────────────────
    //
    // The atlas has to show what the leaf style lays out: single leaves for
    // Blade, a needle spray for Frond, a leafy sprig for the card styles, with
    // the cells the cards were laid out for.
    // (None for LeafStyle::Needle and Leaf: their colour is in the vertices.)
    inline std::shared_ptr<DataTexture> makeFoliageTexture(const TreeParams& p, unsigned int size = 256) {
        if (p.leafStyle == LeafStyle::Needle || p.leafStyle == LeafStyle::Leaf) return nullptr;
        switch (p.leafStyle) {
            case LeafStyle::Frond:
                return p.sprayWidth < 0.6f ? makeNeedleBrushTexture(size, p.seed, p.leafColor, p.leafAtlasCells)
                                           : makeNeedleFrondTexture(size, p.seed, p.leafColor, p.leafAtlasCells);
            case LeafStyle::Blade:
                return makeBladeTexture(std::max(32u, size / 2), p.seed, p.leafColor, p.leafShape, p.leafAtlasCells);
            default:
                return makeLeafClusterTexture(size, p.seed, p.leafColor, p.leafShape, 8, p.leafAtlasCells);
        }
    }

    // The alphaTest that goes with it: none where the outline of a leaf is its
    // geometry, and otherwise below the share of its cell a leaf or a sprig
    // covers, which is what its far mips average to (see kLeafAlphaTest). Any
    // higher and a distant tree drops all its leaves at once.
    inline float foliageAlphaTest(const TreeParams& p) {
        if (p.leafStyle == LeafStyle::Blob || p.leafStyle == LeafStyle::Needle || p.leafStyle == LeafStyle::Leaf) return 0.f;
        if (p.leafStyle == LeafStyle::Frond && p.sprayWidth < 0.6f) return 0.20f;
        if (p.leafStyle == LeafStyle::Blade) return p.leafShape == LeafShape::Lobed ? 0.28f : 0.f;
        return kLeafAlphaTest;
    }

}// namespace threepp::vegetation

#endif// THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP
