// Procedural tree mesh generator (CPU).
//
// Pipeline:
//   1. buildSkeleton()     — grow the branches. Broadleaves and old pines by
//                            space colonisation (Runions et al. 2007): limbs off
//                            a leader steer toward points scattered in the crown,
//                            gathered in clouds. Spruces as whorls off a straight
//                            trunk. Bushes as many stems from one stool.
//                            Deterministic for a fixed seed.
//   2. makeTrunkGeometry() — one tapered tube per branch, in a single indexed
//                            BufferGeometry (position, normal, uv, color).
//   3. makeLeafGeometry()  — the foliage on the thin wood: single leaves,
//                            needle sprays, sprig cards or puffs (LeafStyle).
//
// Both meshes take a TreeDetail, for thinner copies of the same tree.
// TreeLod.hpp makes the whole set of levels, down to a baked impostor.
//
// Coordinate convention: +Y is up.  The trunk grows from the origin upward (its
// root flare reaches a little below it); the crown envelope is centred above the
// trunk at (0, trunkHeight + crownHeight/2, 0).

#ifndef THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP
#define THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"// LeafShape, BarkStyle
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <memory>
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
                      // to a short shoot (a birch, a bush): no map and no cutout.
                      // The outline is leafShape's, the colour is in the vertices,
                      // and every level is geometry.
        Needle = 7,   // every shoot a narrow dark core with its needles standing out
                      // of it, each needle one opaque triangle: no map and no cutout
                      // (a spruce). The colour is in the vertices. Use with
                      // BranchingMode::Whorl, which grows the twigs and shoots for it.
    };

    // ── Skeleton construction mode ───────────────────────────────────────
    enum class BranchingMode {
        Colonise = 0,// space colonisation (Runions 2007) — broadleaf crowns
        Whorl = 1,   // monopodial trunk + whorled, drooping branches — conifers
        Bush = 2,    // many stems from one stool in the ground — shrubs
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

        // ── Bushes — ignored unless branchingMode == Bush ────────────────
        // The crown is a dome over the stool, crownRadiusX and Z wide and
        // trunkHeight + crownHeight tall; up to about trunkHeight its stems are
        // bare. trunkRadius is the thickest stem's. limbSpacing sets the side
        // branches along a stem, twigSpacing the twigs along those.
        int stems = 9;
        int suckers = 3;                 // young rods among them: straight, unbranched and leafy all the way up
        float stoolRadius = 0.18f;       // of the ground they rise from (m)
        float stemLean = 0.40f;          // of the outermost stems at the foot (radians from upright); those in the middle stand
        float stemArch = 0.70f;          // how much farther over their tips have bent (radians)

        // ── Trunk shape variation (all modes) ────────────────────────────
        // Per-seed whole-tree lean + a multi-octave noise bend, so no two trunks
        // share a curve; a slow frame twist spirals the bark ridges (per-seed
        // handedness).
        float trunkLean = 0.05f;         // max whole-tree lean (radians, random azimuth)
        float trunkBend = 1.0f;          // multiplier on the bend-polyline amplitude
        float trunkTwist = 0.5f;         // bark-ridge spiral rate (radians / world unit)

        // ── Bark cross-section (all modes) ───────────────────────────────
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
        float rootRise = 0.75f;          // how high their ridges climb it, in trunk radii; it widens with them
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
        // Outline of a leaf: drawn into the atlas (makeLeafClusterTexture), or
        // with LeafStyle::Leaf the shape of the mesh, where Serrate is the
        // birch's, Lanceolate a willow's, and the others a broad round leaf.
        LeafShape leafShape = LeafShape::Ovate;
        float leafSize = 0.7f;// quad half-size (card), or puff radius for Blob
        float leafDensity = 0.9f;
        int leavesPerCluster = 5;
        // Tessellation of a LeafStyle::Blob puff (UV sphere). 5×8 = 80 triangles
        // does for some thousand trees; a forest planted from a canopy model
        // instances the same prototype tens of thousands of times, where 80 tris
        // × 3 puffs × ~700 tips is the whole frame budget. Drop to 3×5 (30 tris)
        // for a distance tier — the puff is a handful of pixels and the lumpiness
        // noise, not the segment count, carries its outline.
        int blobLatSegs = 5;
        int blobLonSegs = 8;
        // The leaf map is an N×N grid of INDEPENDENT sprig variants; every card
        // picks one cell and a random horizontal mirror (2·N² distinct cards).
        //
        // With one tile, every card in the forest is the same image at the same
        // orientation, and a canopy stops reading as leaves the moment the
        // viewer resolves a card: it becomes one square stamp repeated a
        // thousand times. No amount of per-card tint or size jitter hides a
        // repeated SILHOUETTE.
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
        // multiple of foliageOcclusion. 0 (the default) shades a puff with ONE
        // tint sampled at its CENTRE.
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
        // The default is 0 because it is the wrong lever for the bright speckle
        // of a far tier: the visible SHELL of a puff really is more exposed than
        // its centre, so shading it per vertex makes the sunward cap brighter,
        // not darker. On a sunlit slope at ~250 m the tree pixels over G=90 go
        // 0.75% -> 1.00%, against 0.59% for a tier of cards, with the means and
        // G/R unchanged inside 2%. What is left between the tiers is COVERAGE
        // (an opaque sphere against a cutout canopy), not baked occlusion.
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
            bool hanging = false;// part of a shoot with leaves all along it, as a pendulous whip (growPendants)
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

        // ── Per-tree trunk curve ─────────────────────────────────────────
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

            [[nodiscard]] Vector3 offsetAt(float y) const;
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
        float evenTo = 0.f;         // up to this height (m) the trunk has its rings as close as its sides are wide, to be cut finer (BarkRelief)
    };

    // ── Generator ────────────────────────────────────────────────────────
    class TreeGenerator {

    public:
        explicit TreeGenerator(unsigned int seed = 1337) { reseed(seed); }

        void reseed(unsigned int seed) {
            seed_ = seed ? seed : 1u;
        }

        [[nodiscard]] unsigned int seed() const { return seed_; }
        // Of the skeleton that was built last; 0 before there is one.
        [[nodiscard]] int nodeCount() const { return static_cast<int>(nodes_.size()); }

        // Triangles of a whole leaf of LeafStyle::Leaf: those either side of the
        // midrib and one for the stalk. A thinned one is two, a broad one four
        // at first.
        [[nodiscard]] static int leafTriangles(LeafShape shape);

        // Step 1: the branching skeleton, which the meshes below are made from.
        void buildSkeleton(const TreeParams& species);

        // Step 2: the wood, one tapered tube to a branch.
        [[nodiscard]] std::shared_ptr<BufferGeometry> makeTrunkGeometry(const TreeParams& tp,
                                                                        const TreeDetail& level = {}) const;

        // Step 3: the foliage. Without attributes for a tree that bears none.
        [[nodiscard]] std::shared_ptr<BufferGeometry> makeLeafGeometry(const TreeParams& tp,
                                                                       const TreeDetail& level = {}) const;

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
        [[nodiscard]] std::vector<Vector3> getLeafPositions(const TreeParams& tp) const;

    private:
        unsigned int seed_ = 1337;
        std::vector<detail::TreeNode> nodes_;
        detail::TrunkShape trunkShape_;
        float twistRate_ = 0.f;// bark-ridge frame spiral (radians / world unit)
        float bumpPhase_ = 0.f;// per-seed root-flare lobe phase

        void makeTrunkShape(math::Rng& rng, const TreeParams& tp, float baseY, float spanY);

        // BranchingMode::Whorl
        void buildWhorlSkeleton(const TreeParams& tp);
        void growLimb(const TreeParams& tp, math::Rng& rng, int trunkSegs, float trunkStep, float baseLen,
                      float y, float az, float share);
        void growTwig(const TreeParams& tp, math::Rng& rng, int parent, const Vector3& limbDir, float u, float L,
                      float side, float crownT, const Vector3& out);

        // BranchingMode::Colonise
        void growLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep);
        void stripStubLimbs(const TreeParams& tp, int trunkNodes);
        void growDeadLimbs(const TreeParams& tp, math::Rng& rng, int trunkNodes, float trunkStep);
        [[nodiscard]] float limbSweep(const TreeParams& tp, const Vector3& p) const;
        void smoothBranches(int fixed);
        void growPendants(const TreeParams& tp, math::Rng& rng);
        void growSideShoots(const TreeParams& tp, math::Rng& rng);
        void computeRadii(const TreeParams& tp);

        // BranchingMode::Bush
        void buildBushSkeleton(const TreeParams& tp);
        void growBushBranch(const TreeParams& tp, math::Rng& rng, int parent, Vector3 dir, float length, unsigned char order);

        void measureTips();
    };

    // ── Species presets ──────────────────────────────────────────────────
    //
    // Applying a preset RESETS to defaults first. Each case only assigns the
    // fields it cares about, so without the reset the previous species leaks
    // through: `branchingMode` and `leafClumping` are set by the Spruce case
    // alone, so Spruce → Oak would leave a whorled, unclumped "oak" that
    // matches no preset. The seed is carried across, since it identifies the
    // individual tree rather than the species.
    //
    // 0 oak, 1 Norway spruce, 2 silver birch, 3 weeping willow, 4 Scots pine,
    // and two bushes: 5 hazel, 6 grey willow.
    constexpr int kTreePresetCount = 7;

    void applyPreset(int preset, TreeParams& p);

    // Autumn: turns a preset's leaves toward their last colour, a birch's to yellow and an oak's to ochre, and lets them fall.
    // 0 summer .. 1 the last few leaves. Call it once, after applyPreset; conifers stay as they are.
    void applyAutumn(int preset, TreeParams& p, float autumn);

    // ── The textures a species wants ─────────────────────────────────────
    //
    // The atlas has to show what the leaf style lays out: single leaves for
    // Blade, a needle spray for Frond, a leafy sprig for the card styles, with
    // the cells the cards were laid out for.
    // (None for LeafStyle::Needle and Leaf: their colour is in the vertices.)
    std::shared_ptr<DataTexture> makeFoliageTexture(const TreeParams& p, unsigned int size = 256);

    // The alphaTest that goes with it: none where the outline of a leaf is its
    // geometry, and otherwise below the share of its cell a leaf or a sprig
    // covers, which is what its far mips average to (see kLeafAlphaTest). Any
    // higher and a distant tree drops all its leaves at once.
    float foliageAlphaTest(const TreeParams& p);

}// namespace threepp::vegetation

#endif// THREEPP_EXTRAS_VEGETATION_TREEGENERATOR_HPP
