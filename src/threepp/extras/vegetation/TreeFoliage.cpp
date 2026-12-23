// Step 3 of TreeGenerator: the leaves or needles, one struct to a family of
// leaf styles.

#include "threepp/extras/vegetation/TreeGenerator.hpp"

#include "TreeInternal.hpp"

#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;
using namespace threepp::vegetation::detail;

namespace {

    // Whether a node carries leaves: the last stretch of every branch and the
    // whole of a hanging shoot, with
    // regions left bare by low-frequency noise (leafClumping), so the
    // canopy's outline looks grown and not trimmed.
    bool bearsFoliage(const TreeNode& n, const TreeParams& tp) {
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
    CanopyField buildCanopyField(const std::vector<TreeNode>& nodes, const TreeParams& tp) {
        CanopyField f;
        std::vector<Vector3> pts;
        pts.reserve(nodes.size());
        for (const auto& node : nodes) {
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
        f.cell = std::max(tp.leafSize * 1.2f, tp.branchingMode == BranchingMode::Bush ? 0.16f : 0.30f);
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

    // An sRGB colour, linear.
    Vector3 linear(const std::array<float, 3>& c) {
        auto channel = [](float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); };
        return {channel(c[0]), channel(c[1]), channel(c[2])};
    }

    // ── What every leaf style draws with ─────────────────────────────────
    //
    // The mesh being filled, the tree it grows on, the shade in its crown, and
    // the tree's one stream of random numbers. A style takes its numbers in the
    // order of its code: one more or one less, and every leaf after it moves.
    struct Foliage: TreeMesh {

        const std::vector<TreeNode>& nodes;
        const TreeParams& tp;
        math::Rng rng;
        unsigned int baseVert = 0;
        // The share of the cards a reduced mesh keeps, and how much those
        // grow so the crown keeps its leaf area. Which cards stay is a hash
        // of the card and not a draw from `rng`, so every card that stays
        // is where it is in the full mesh.
        float share, grow;
        // The canopy's vertical extent, for the top-lit tonal gradient.
        float canopyMinY = std::numeric_limits<float>::max();
        float canopyMaxY = -std::numeric_limits<float>::max();
        float canopySpan;
        CanopyField field;

        Foliage(const std::vector<TreeNode>& tree, const TreeParams& params, const TreeDetail& level)
            : nodes(tree), tp(params), rng(params.seed ^ 0xBEEF), field(buildCanopyField(tree, params)) {
            const bool geometry = tp.leafStyle == LeafStyle::Leaf || tp.leafStyle == LeafStyle::Needle;
            share = std::clamp(level.foliage, geometry ? 0.001f : 0.02f, 1.f);
            // (Conifer sprays lie over each other, so they need to grow less.)
            grow = tp.leafStyle == LeafStyle::Leaf ? (share < 1.f ? 1.06f * std::pow(share, -0.45f) : 1.f)// fitted to the sky the crown hides
                                                   : std::pow(share, tp.leafStyle == LeafStyle::Frond ? -0.40f : -0.5f);
            for (const auto& n : nodes) {
                if (!bearsFoliage(n, tp)) continue;
                canopyMinY = std::min(canopyMinY, n.position.y);
                canopyMaxY = std::max(canopyMaxY, n.position.y);
            }
            canopySpan = std::max(0.5f, canopyMaxY - canopyMinY);
        }

        static float unit(math::Rng& r) { return r.nextFloat(); }
        static float angle(math::Rng& r) { return r.nextFloat(0.f, 6.28318530718f); }
        static float sizeVar(math::Rng& r) { return r.nextFloat(0.85f, 1.15f); }

        [[nodiscard]] bool dropped(size_t node, int card) const {
            return share < 1.f && hashf(static_cast<int>(node), card, 71) > share;
        }

        // Foliage tint at a POINT, with the per-card/per-puff brightness
        // jitter passed in rather than drawn here — so the same shading can
        // be evaluated many times (once per puff vertex) without touching
        // the rng stream, which the geometry itself depends on. See
        // `tintFor` below for what the terms mean.
        [[nodiscard]] Vector3 shadeFor(const Vector3& p, float jitter, float aoScale) const {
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
        }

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
        Vector3 tintFor(const Vector3& p) {
            return shadeFor(p, 0.86f + unit(rng) * 0.14f, 1.f);
        }
    };

    // ── Needles as geometry (LeafStyle::Needle) ───────────────────
    // Every stretch of a limb, twig or shoot that carries needles gets
    // a core, two crossed strips for the dense middle of the brush
    // where the needles overlap, and needles standing out of it, one
    // triangle each. Nothing is a cutout: needles thinner than a pixel
    // are resolved by the antialiasing into the fine grain that a card
    // turns into leaf-shaped blobs, and a ray needs no any-hit shader.
    struct NeedleFoliage: Foliage {

        const TrunkShape& trunk;
        const bool full, crowned;
        const Vector3 albedo;
        // A conifer grown into a crown (the pine) bears its needles on
        // short shoots standing round the ends of its branches too, a
        // brush each, leavesPerCluster to a stretch. Placed by a hash
        // of the node, so a reduced mesh has them where the full one does.
        const int brushesPerNode;

        NeedleFoliage(const std::vector<TreeNode>& tree, const TrunkShape& shape, const TreeParams& params, const TreeDetail& level)
            : Foliage(tree, params, level), trunk(shape), full(share >= 1.f), crowned(tp.branchingMode == BranchingMode::Colonise),
              albedo(linear(tp.leafColor)), brushesPerNode(crowned ? std::max(tp.leavesPerCluster, 0) : 0) {}

        std::shared_ptr<BufferGeometry> build() {
            if (full) everyNeedle();
            else if (crowned) thinnedBrushes();
            else thinnedSprays();
            return toGeometry();
        }

        // Where a node's own stretch begins: at its parent, or for a
        // shoot part of the way along the parent's stretch.
        [[nodiscard]] Vector3 startOf(const TreeNode& n) const {
            const auto& p = nodes[static_cast<size_t>(n.parent)];
            if (n.along >= 1.f || p.parent < 0) return p.position;
            const auto& g = nodes[static_cast<size_t>(p.parent)];
            Vector3 from = g.position;
            if (p.along < 1.f && g.parent >= 0) {
                from.copy(nodes[static_cast<size_t>(g.parent)].position).lerp(g.position, p.along);
            }
            return from.lerp(p.position, n.along);
        }

        void vertex(const Vector3& p, const Vector3& n, const Vector3& c, float gain) {
            positions.insert(positions.end(), {p.x, p.y, p.z});
            normals.insert(normals.end(), {n.x, n.y, n.z});
            colors.insert(colors.end(), {c.x * gain, c.y * gain, c.z * gain});
        }

        // Wound so that the front face is the side the normal points to
        // (see CardFoliage::emitQuad).
        [[nodiscard]] static bool wind(const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& n) {
            Vector3 e1, e2, geo;
            e1.subVectors(b, a);
            e2.subVectors(c, a);
            geo.crossVectors(e1, e2);
            return geo.dot(n) < 0.f;
        }

        void strip(const Vector3& p0, const Vector3& p1, const Vector3& across, float w0, float w1,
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
        }

        // The frame of a stretch: across its spray, the spray's upper
        // side, and the way out of the crown.
        void frame(const Vector3& p0, const Vector3& axis, const Vector3& hint, Vector3& side, Vector3& up, Vector3& out) const {
            side.crossVectors(axis, hint);
            if (side.lengthSq() < 1e-6f) buildFrame(axis, side, up);
            side.normalize();
            up.crossVectors(side, axis);
            const Vector3 centre = trunk.offsetAt(p0.y);
            out.set(p0.x - centre.x, 0.f, p0.z - centre.z);
            if (out.lengthSq() < 1e-6f) out.copy(up);
            out.normalize();
            out.y += 0.35f;
            out.normalize();
        }

        [[nodiscard]] static Vector3 facing(const Vector3& n, const Vector3& out) {
            Vector3 f = n;
            f.addScaledVector(out, 0.55f).normalize();
            if (f.dot(out) < 0.f) f.negate();
            return f;
        }

        // A hash of the node and not a draw: a reduced mesh has the same
        // colours as the full one.
        [[nodiscard]] Vector3 tint(size_t ni, const Vector3& p, bool end) const {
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
        }

        // Whether nothing carries a node's axis on: there it tapers to a point.
        [[nodiscard]] bool endsAxis(const TreeNode& n) const {
            for (const int c : n.children) {
                if (nodes[static_cast<size_t>(c)].along >= 1.f && nodes[static_cast<size_t>(c)].order == n.order) return false;
            }
            return true;
        }

        // One brush of a node: where it leaves the branch, which way it points and how long it is.
        bool brushAt(size_t ni, int k, Vector3& from, Vector3& axis, float& length) const {
            const auto& node = nodes[ni];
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
        }

        // A pine thinned (TreeDetail::foliage is its share of the needles).
        // A brush is a bundle of slivers from its shoot out to the tips
        // of its needles, long and thin at every distance: wide ones
        // read as the leaves of a maple. Far off one sliver stands for
        // several brushes, and grows in length before width. The numbers
        // are fitted to the full crown: the sky it hides, its colour and
        // its grain, each level at the distance it takes over.
        void thinnedBrushes() {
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
            for (size_t ni = 0; ni < nodes.size(); ++ni) {
                const auto& node = nodes[ni];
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
        void thinnedSprays() {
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
            for (size_t ni = 0; ni < nodes.size(); ++ni) {
                const auto& last = nodes[ni];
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
                for (int up = last.parent; up >= 0; up = nodes[static_cast<size_t>(up)].parent) {
                    const auto& n = nodes[static_cast<size_t>(up)];
                    if (n.order != last.order || !bearsFoliage(n, tp)) break;
                    points.push_back(n.position);
                    first = static_cast<size_t>(up);
                }
                points.push_back(startOf(nodes[first]));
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

        // How far out the needles of a whorled crown reach, from the foot of the crown to its top.
        std::array<float, 32> reachAt{};

        [[nodiscard]] float slice(float y) const {
            return std::clamp((y - canopyMinY) / canopySpan, 0.f, 1.f) * static_cast<float>(reachAt.size() - 1);
        }

        [[nodiscard]] float fromTrunk(const Vector3& p) const {
            const Vector3 centre = trunk.offsetAt(p.y);
            return std::hypot(p.x - centre.x, p.z - centre.z);
        }

        void measureReach() {
            for (const auto& n : nodes) {
                if (!bearsFoliage(n, tp)) continue;
                auto& r = reachAt[static_cast<size_t>(slice(n.position.y) + 0.5f)];
                r = std::max(r, fromTrunk(n.position));
            }
        }

        // How far inside a whorled crown a point is: 0 in the shell a
        // walker sees, 1 toward the trunk. Told from how far out the
        // needles reach at its height.
        [[nodiscard]] float inside(const Vector3& p) const {
            if (crowned) return 0.f;
            const float s = slice(p.y);
            const auto i = static_cast<size_t>(s);
            const auto j = std::min(i + 1, reachAt.size() - 1);
            const float reach = reachAt[i] + (reachAt[j] - reachAt[i]) * (s - static_cast<float>(i));
            return std::clamp((0.62f - fromTrunk(p) / std::max(reach, 1e-3f)) / 0.2f, 0.f, 1.f);
        }

        // The needles of one stretch of shoot, from p0 along its axis.
        void needlesAlong(const Vector3& p0, const Vector3& axis, float length, const Vector3& side,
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
        }

        void everyNeedle() {
            if (!crowned) measureReach();
            for (size_t ni = 0; ni < nodes.size(); ++ni) {
                const auto& node = nodes[ni];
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
    };

    // ── The shape of a leaf (LeafStyle::Leaf) ────────────────────────────
    //
    // Half of its outline from the stalk to the tip. Lengths are shares of the
    // leaf's, widths and lifts of its half width.
    struct LeafOutline {
        struct Point {
            float along, side, lift, gain;
        };
        float half;// half its width
        float kite;// of a thinned leaf, a kite of the same area
        float bend;// of a large leaf: its midrib sinks this far at half its length, and its face turns with it; 0 = straight
        std::vector<Point> points;

        [[nodiscard]] int triangles() const { return 2 * static_cast<int>(points.size() + (bend > 0.f ? 1 : 0)) + 1; }
    };

    const LeafOutline& leafOutline(LeafShape shape) {
        // A birch's: broad and nearly straight across at the stalk, widest low
        // down, a long point.
        static const LeafOutline birch{0.42f, 0.42f, 0.f, {{0.09f, 0.55f, 0.6f, 1.f}, {0.34f, 1.f, 1.f, 1.06f}, {0.64f, 0.60f, 0.5f, 1.f}}};
        // A willow's: narrow, widest past the middle.
        static const LeafOutline willow{0.17f, 0.18f, 0.f, {{0.16f, 0.45f, 0.6f, 1.f}, {0.54f, 1.f, 1.f, 1.05f}, {0.82f, 0.66f, 0.6f, 1.f}}};
        // A hazel's: nearly round, heart-shaped at the stalk, with a short point.
        // Its edge rises and sinks from rib to rib, and the light with it.
        static const LeafOutline broad{0.44f, 0.52f, 0.10f, {{-0.06f, 0.34f, 0.6f, 1.05f}, {0.10f, 0.80f, 0.6f, 0.91f}, {0.32f, 1.f, 1.2f, 1.08f}, {0.55f, 0.97f, 0.6f, 0.92f}, {0.76f, 0.76f, 0.9f, 1.07f}, {0.90f, 0.36f, 0.3f, 0.98f}}};
        switch (shape) {
            case LeafShape::Serrate: return birch;
            case LeafShape::Lanceolate: return willow;
            default: return broad;
        }
    }

    // ── Leaves as geometry (LeafStyle::Leaf) ──────────────────────
    // Up to leavesPerCluster on a short shoot, the short shoots a golden angle
    // apart along the thin wood. Every draw is a hash of the leaf's own
    // place, so a thinner mesh keeps leaves of the full one, where they
    // were, each grown to cover for those left out.
    struct LeafFoliage: Foliage {

        const LeafOutline& outline;

        LeafFoliage(const std::vector<TreeNode>& tree, const TreeParams& params, const TreeDetail& level)
            : Foliage(tree, params, level), outline(leafOutline(params.leafShape)) {}

        unsigned int vertex(const Vector3& p, const Vector3& n, const Vector3& c, float gain) {
            positions.insert(positions.end(), {p.x, p.y, p.z});
            normals.insert(normals.end(), {n.x, n.y, n.z});
            colors.insert(colors.end(), {c.x * gain, c.y * gain, c.z * gain});
            return baseVert++;
        }

        std::shared_ptr<BufferGeometry> build() {
            const Vector3 albedo = linear(tp.leafColor);
            const int most = std::max(1, tp.leavesPerCluster);
            const float droop = std::clamp(tp.leafDroop, 0.f, 1.f);
            const float own = std::min(1.f, 0.15f + 1.3f * std::sqrt(share));// how much of a leaf's own look a piece keeps
            for (size_t ni = 1; ni < nodes.size(); ++ni) {
                const auto& node = nodes[ni];
                if (!bearsFoliage(node, tp)) continue;
                const int id = static_cast<int>(ni);
                const Vector3& from = nodes[static_cast<size_t>(node.parent)].position;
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
                        const float half = (share < 1.f ? outline.kite : outline.half) * size, lift = 0.30f * half, fall = 0.10f * size;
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
                        if (share > 0.5f && share < 1.f && outline.bend > 0.f) {
                            // A round leaf a few metres off, where a kite's
                            // corners still show: six of them, and as large.
                            const float wide = 0.73f;
                            const auto b = vertex(at(0.f, 0.f, 0.f), face, col, gain), t = vertex(at(1.f, 0.f, -fall), face, col, gain);
                            for (const float s : {1.f, -1.f}) {
                                const Vector3& n = s > 0.f ? right : left;
                                const auto p = vertex(at(0.14f, wide * s, 0.8f * lift), n, col, gain), q = vertex(at(0.68f, wide * s, 0.7f * lift), n, col, gain);
                                indices.insert(indices.end(), {b, s > 0.f ? p : q, s > 0.f ? q : p, b, s > 0.f ? q : t, s > 0.f ? t : q});
                            }
                            continue;
                        }
                        if (share < 1.f) {
                            // From a few metres off: a kite of two triangles.
                            const auto b = vertex(at(0.f, 0.f, 0.f), face, col, gain), t = vertex(at(1.f, 0.f, -fall), face, col, gain),
                                       p = vertex(at(0.36f, 1.f, lift), right, col, gain), q = vertex(at(0.36f, -1.f, lift), left, col, gain);
                            indices.insert(indices.end(), {b, p, t, b, t, q});
                            continue;
                        }
                        for (const float s : {1.f, -1.f}) {
                            const Vector3& n = s > 0.f ? right : left;
                            const auto b = vertex(at(0.f, 0.f, 0.f), n, col, gain * 0.90f), t = vertex(at(1.f, 0.f, -fall), n, col, gain);
                            const unsigned int edge = baseVert;
                            for (const auto& o : outline.points) vertex(at(o.along, o.side * s, o.lift * lift), n, col, gain * o.gain);
                            unsigned int hub = b;// what the edge is joined to: the stalk's end, or on a bent leaf the middle from there on
                            auto join = [&](unsigned int here, unsigned int next) {
                                indices.insert(indices.end(), {hub, s > 0.f ? here : next, s > 0.f ? next : here});
                            };
                            for (unsigned int i = 0; i < outline.points.size(); ++i) {
                                const unsigned int here = edge + i, next = i + 1 < outline.points.size() ? here + 1 : t;
                                if (outline.bend > 0.f && hub == b && outline.points[i].along > 0.4f) {
                                    const auto middle = vertex(at(0.48f, 0.f, -outline.bend * half), n, col, gain * 0.94f);
                                    join(here, middle);
                                    hub = middle;
                                }
                                join(here, next);
                            }
                            if (outline.bend > 0.f) {
                                // The face turns from the stalk to the tip.
                                for (size_t v = b; v < baseVert; ++v) {
                                    Vector3 where{positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]};
                                    const float turned = 0.55f * (where.sub(base).dot(axis) / size - 0.45f);
                                    Vector3 own{n};
                                    own.addScaledVector(axis, turned).normalize();
                                    normals[3 * v] = own.x;
                                    normals[3 * v + 1] = own.y;
                                    normals[3 * v + 2] = own.z;
                                }
                            }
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
            return toGeometry();
        }
    };

    // ── Leaves on cards, single blades and puffs (every other style) ─────
    struct CardFoliage: Foliage {

        const Vector3 crownCentre;

        CardFoliage(const std::vector<TreeNode>& tree, const TreeParams& params, const TreeDetail& level)
            : Foliage(tree, params, level),
              crownCentre(field.valid() ? field.centroid : Vector3{0.f, tp.trunkHeight + tp.crownHeight * 0.5f, 0.f}) {}

        std::shared_ptr<BufferGeometry> build() {
            for (size_t ni = 0; ni < nodes.size(); ++ni) {
                const auto& node = nodes[ni];
                if (!bearsFoliage(node, tp)) continue;

                float prob = tp.leafDensity;
                if (tp.leafStyle != LeafStyle::Frond && !node.terminal) prob *= 0.6f;
                if (unit(rng) > prob) continue;

                switch (tp.leafStyle) {
                    case LeafStyle::Frond: addSprays(ni); break;
                    case LeafStyle::Blade: addBlades(ni); break;
                    case LeafStyle::Blob: addPuffs(ni); break;
                    default: addSprigs(ni);
                }
            }
            return toGeometry();
        }

        // Which cell of the leaf atlas a card samples, and whether it is
        // mirrored. Drawn per card — see TreeParams::leafAtlasCells.
        struct CardUv {
            float u0 = 0.f, v0 = 0.f, du = 1.f, dv = 1.f;
            bool mirror = false;
        };

        CardUv pickCard(math::Rng& r) const {
            const int atlasN = std::max(1, tp.leafAtlasCells);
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
        }

        void emitQuad(const Vector3& pos, const Vector3& r2, const Vector3& u2, const Vector3& qn, float hs,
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
        }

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
        [[nodiscard]] Vector3 cardNormal(const Vector3& p, const Vector3& plane) const {
            Vector3 hull;
            hull.subVectors(p, crownCentre);
            if (hull.lengthSq() < 1e-8f) hull.set(0.f, 1.f, 0.f);
            hull.normalize();
            hull.y += 0.35f;
            Vector3 n;
            n.copy(plane).normalize();
            if (n.dot(hull) < 0.f) n.multiplyScalar(-1.f);
            return n.addScaledVector(hull, 0.42f).normalize();
        }

        // ── Low-poly foliage puff (deformed UV sphere, radial normals) ──
        //
        // `col` is the puff's tint sampled at its centre; `jitter` is the
        // brightness draw that produced it, replayed per vertex when
        // TreeParams::blobOcclusion turns on per-vertex occlusion (so a
        // puff keeps ONE random brightness and only its baked occlusion
        // varies across the sphere).
        void emitBlob(const Vector3& c, float radius, const Vector3& col, float jitter) {
            const float blobOcc = std::max(0.f, tp.blobOcclusion);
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
        }

        // ── Needle sprays (conifers) ──────────────────────────────
        // Short sprays off both sides of this stretch of the branch in
        // turn, and one on the end of every branch. Each has its own
        // angle, droop and roll: laid in the branch's plane they close
        // up into a flat frond, and the tree into a stack of those.
        // The card is folded on its axis like a shallow roof, so it has
        // some thickness from every side.
        void addSprays(size_t ni) {
            const auto& node = nodes[ni];
            const Vector3& from = nodes[static_cast<size_t>(node.parent)].position;
            Vector3 along;
            along.subVectors(node.position, from);
            if (along.lengthSq() < 1e-8f) return;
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
        }

        // ── Single leaves ─────────────────────────────────────────
        // Leaves in twos and threes along the twig, each on a short
        // stalk of its own, turned its own way. A blade is a kite of
        // two triangles folded on the midrib: base, tip, and the widest
        // point of either side.
        void addBlades(size_t ni) {
            const auto& node = nodes[ni];
            const Vector3& from = node.parent >= 0 ? nodes[static_cast<size_t>(node.parent)].position : node.position;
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
        }

        // ── Foliage puffs ─────────────────────────────────────────
        void addPuffs(size_t ni) {
            const auto& node = nodes[ni];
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
        }

        // ── Sprigs (LeafStyle::Quad, Cluster and CrossQuad) ───────────────
        void addSprigs(size_t ni) {
            const auto& node = nodes[ni];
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
                parentPos = nodes[static_cast<size_t>(node.parent)].position;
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
                    // two different sprigs, and it flickers. The variety has
                    // to come from card to card, not from the two halves of
                    // one card.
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
    };

}// namespace

int TreeGenerator::leafTriangles(LeafShape shape) {
    return leafOutline(shape).triangles();
}

std::shared_ptr<BufferGeometry> TreeGenerator::makeLeafGeometry(const TreeParams& tp, const TreeDetail& level) const {
    if (nodes_.empty()) return std::make_shared<BufferGeometry>();

    switch (tp.leafStyle) {
        case LeafStyle::Needle: return NeedleFoliage(nodes_, trunkShape_, tp, level).build();
        case LeafStyle::Leaf: return LeafFoliage(nodes_, tp, level).build();
        default: return CardFoliage(nodes_, tp, level).build();
    }
}

std::vector<Vector3> TreeGenerator::getLeafPositions(const TreeParams& tp) const {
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
