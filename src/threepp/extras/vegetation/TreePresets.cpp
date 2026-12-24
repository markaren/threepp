// The species TreeGenerator knows, and the leaf maps that go with them.

#include "threepp/extras/vegetation/TreeGenerator.hpp"

#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <memory>

using namespace threepp;
using namespace threepp::vegetation;

void vegetation::applyPreset(int preset, TreeParams& p) {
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
            p.rootFlareAsym = 0.75f; p.trunkTwist = 0.3f;
            // A flat plate of roots, many and far out, and a trunk that spreads into it.
            p.surfaceRoots = 8; p.rootReach = 6.5f; p.rootGirth = 0.42f; p.rootRise = 1.6f;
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
            p.rootFlareAsym = 0.65f; p.trunkTwist = 0.2f;
            // They soon go under the ground.
            p.surfaceRoots = 6; p.rootReach = 5.2f; p.rootGirth = 0.42f; p.rootRise = 1.45f;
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
            p.rootFlareAsym = 0.85f; p.trunkTwist = 0.3f;
            p.surfaceRoots = 7; p.rootReach = 6.f; p.rootGirth = 0.44f; p.rootRise = 1.5f;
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
            p.rootFlareAsym = 0.7f; p.trunkTwist = 0.2f;
            // It stands on a taproot: a few stout ones that soon go under.
            p.surfaceRoots = 6; p.rootReach = 4.8f; p.rootGirth = 0.40f; p.rootRise = 1.35f;
            p.barkStyle = BarkStyle::Plated;
            p.deadLimbs = 14;
            p.clumpHeight = 0.54f;
            p.limbRise = -0.10f;
            p.footBark = {0.55f, 0.50f, 0.47f};// grey, not black, where little light reaches
            p.footHeight = 3.2f;
            p.twigShade = 0.6f;
            break;
        }
        case 5: {// Hazel — a vase of long straight stems from one stool, broad soft leaves
            p.branchingMode = BranchingMode::Bush;
            p.trunkHeight = 0.5f;
            p.crownHeight = 3.7f;
            p.crownRadiusX = p.crownRadiusZ = 2.4f;
            p.trunkRadius = 0.030f;
            p.stems = 13;
            p.suckers = 5;
            p.stoolRadius = 0.28f;
            p.stemLean = 0.42f;
            p.stemArch = 0.95f;
            p.limbSpacing = 0.12f;
            p.twigSpacing = 0.075f;
            p.segmentLength = 0.15f;
            p.randomness = 0.065f;
            p.tropism = 0.10f;
            p.minBranchRadius = 0.0016f;
            p.radialSegments = 5;
            p.needledLength = 0.35f;
            p.leafStyle = LeafStyle::Leaf;
            p.leafShape = LeafShape::Ovate;
            p.leafSize = 0.090f;
            p.leafDensity = 1.0f;
            p.leavesPerCluster = 1;
            p.leafSpacing = 0.075f;
            p.leafSpread = 0.2f;
            p.leafDroop = 0.35f;
            p.leafClumping = 0.1f;
            p.foliageOcclusion = 0.85f;
            p.leafColor = {0.275f, 0.390f, 0.155f};
            p.barkColor = {0.40f, 0.33f, 0.26f};
            p.barkStyle = BarkStyle::Furrowed;
            p.barkBumpAmp = 0.02f;
            p.barkBumpAmp2 = 0.01f;
            p.rootFlareAsym = 0.1f;
            p.trunkTwist = 0.1f;
            p.twigShade = 0.6f;
            break;
        }
        case 6: {// Grey willow — a dense low dome down to the ground, narrow grey-green leaves
            p.branchingMode = BranchingMode::Bush;
            p.trunkHeight = 0.2f;
            p.crownHeight = 2.1f;
            p.crownRadiusX = p.crownRadiusZ = 1.8f;
            p.trunkRadius = 0.017f;
            p.stems = 30;
            p.suckers = 0;
            p.stoolRadius = 0.38f;
            p.stemLean = 0.95f;
            p.stemArch = 0.30f;
            p.limbSpacing = 0.085f;
            p.twigSpacing = 0.060f;
            p.segmentLength = 0.12f;
            p.randomness = 0.075f;
            p.tropism = 0.16f;
            p.minBranchRadius = 0.0014f;
            p.radialSegments = 5;
            p.needledLength = 0.30f;
            p.leafStyle = LeafStyle::Leaf;
            p.leafShape = LeafShape::Lanceolate;
            p.leafSize = 0.066f;
            p.leafDensity = 1.0f;
            p.leavesPerCluster = 1;
            p.leafSpacing = 0.028f;
            p.leafSpread = 0.1f;
            p.leafDroop = 0.15f;
            p.leafClumping = 0.1f;
            p.foliageOcclusion = 0.85f;
            p.leafColor = {0.345f, 0.405f, 0.240f};
            p.barkColor = {0.38f, 0.35f, 0.28f};
            p.barkStyle = BarkStyle::Furrowed;
            p.barkBumpAmp = 0.03f;
            p.barkBumpAmp2 = 0.01f;
            p.rootFlareAsym = 0.1f;
            p.trunkTwist = 0.1f;
            p.twigShade = 0.55f;
            break;
        }
        default: break;// Custom — leave params unchanged
    }
}

void vegetation::applyAutumn(int preset, TreeParams& p, float autumn) {
    // The last colour of each, sRGB as leafColor is.
    std::array<float, 3> last;
    switch (preset) {
        case 0: last = {0.640f, 0.430f, 0.165f}; break;// oak: ochre
        case 2: last = {0.800f, 0.640f, 0.170f}; break;// birch: clear yellow
        case 3: last = {0.700f, 0.640f, 0.240f}; break;
        case 5: last = {0.720f, 0.610f, 0.200f}; break;
        case 6: last = {0.620f, 0.570f, 0.260f}; break;
        default: return;
    }
    autumn = std::clamp(autumn, 0.f, 1.f);
    // They turn before they fall: half way they have nearly their last colour, and nearly all still hang.
    const float turned = 1.f - (1.f - autumn) * (1.f - autumn);
    for (size_t k = 0; k < 3; ++k) p.leafColor[k] += (last[k] - p.leafColor[k]) * turned;
    p.leafDensity *= 1.f - 0.85f * autumn * autumn;
}

std::shared_ptr<DataTexture> vegetation::makeFoliageTexture(const TreeParams& p, unsigned int size) {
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

float vegetation::foliageAlphaTest(const TreeParams& p) {
    if (p.leafStyle == LeafStyle::Blob || p.leafStyle == LeafStyle::Needle || p.leafStyle == LeafStyle::Leaf) return 0.f;
    if (p.leafStyle == LeafStyle::Frond && p.sprayWidth < 0.6f) return 0.20f;
    if (p.leafStyle == LeafStyle::Blade) return p.leafShape == LeafShape::Lobed ? 0.28f : 0.f;
    return kLeafAlphaTest;
}
