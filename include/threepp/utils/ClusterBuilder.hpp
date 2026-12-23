// ClusterBuilder: the cluster hierarchy of one triangle mesh, for virtualized geometry (Nanite style).
//
// The mesh's triangles are cut into clusters of at most Params::maxTriangles (level 0). The clusters are grouped
// (Params::groupSize each), every group is merged, simplified to about half its triangles with its border to the
// neighbouring groups held fixed, and cut into new clusters (level 1); and so on up to one root, then a short tail of
// one-cluster levels so a mesh a few pixels wide draws a few triangles.
//
// Every cluster records the object-space error of the group that produced it (lodError; 0 at level 0) and of the
// group that consumed it (parentError; +inf for a root), with each group's bounding sphere. All clusters of a group
// carry the group's own values, so a view that draws a cluster exactly when
//     projected(parentError) > tau  &&  projected(lodError) <= tau
// makes ONE decision per group, and the cut it selects is a closed surface wherever the mesh is (no cracks).
//
// Triangles keep the INPUT's vertex ids (simplification collapses onto existing vertices), so a renderer reads the
// vertex buffers it already has; level 0 is the input triangles in cluster order, above it the ids are those of the
// first vertex at the same position with the same attributes. Attributes count: a seam (a position with more than
// one set of normals, uvs or colours) is kept by the simplifier and only ever collapsed along itself, on both sides
// at once; the error of a collapse includes the attribute difference in world units (a uv error is the distance
// the texture pattern moves), and a uv smear the simplifier's estimate missed is measured and added (capped by the
// size of the patch it is in). Vertices that differ by float noise only, along an open edge (a seam written by
// arithmetic), are welded for the purpose, so the two sides cannot part.
//
// A mesh made of sheets (a quarter or more of its edges open: blades of grass, leaves, single-sided boards) also counts
// the surface a level has lost against the input, as the radius of a disc of that area. The simplifier's error is how
// far a collapse moves the surface off its planes, and a thin sheet collapses along its own length with an error of
// about its width: without this, a tile of grass blades lost nearly all of them at an error of a few millimetres, and
// a view drew it as a few triangles from twenty metres off. With it, a group drops blades only where what goes is
// about a pixel's worth on screen.
//
// So does a mesh whose sheets close their own edges: a front and a back written as two triangles on the same positions
// count as one when the open edges are counted (a flat blade with both faces would otherwise collapse to nothing at no
// error), and a mesh with half its surface or more in loose pieces of at most 64 triangles (closed needles, leaves with
// a thickness) counts as made of sheets. A long thin closed piece (a wire as a tube) is neither: it simplifies as a
// solid does, and thins out far off.
//
// Any other mesh with an open border counts what it has lost AT that border, once it is more than a few per cent of the
// group: petals and leaves cut finely enough to have few open edges for their size, round lids and hubs. The loss is the
// change of each piece's area vector, which only a border can make, so a terrain tile or a panel with straight edges is
// simplified as a solid is, and a closed mesh is not touched at all.
//
// The clusters are meshoptimizer's (meshopt_buildMeshletsSpatial, between half the limit and the limit in triangles)
// and so are the groups (meshopt_partitionClusters: clusters that share vertices first, then near ones), over the
// triangles' welded positions, so a seam does not cut the surface in two for them. A group's sphere holds the spheres
// of the groups that produced its members, so the error projected through it never falls going up: the clusters a
// view selects are one cut.
//
// Deterministic: the same input, parameters and kBuilderVersion give the same bytes, on any number of threads.

#ifndef THREEPP_UTILS_CLUSTERBUILDER_HPP
#define THREEPP_UTILS_CLUSTERBUILDER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace threepp::cluster {

    // Bumped whenever the output for the same input and parameters can change: part of the cache key.
    // 4: a mesh of sheets counts the surface a level has lost in its error.
    // 5: Params::attributeErrorCap 0.02 (0.25 before).
    // 6: two-faced sheets and meshes of small loose pieces count as sheets.
    // 7: what an open border has lost counts in the error of any mesh that has one.
    inline constexpr uint32_t kBuilderVersion = 7;

    // 64 bytes, mirrored by the GPU passes' cluster record (scalar layout).
    struct Cluster {
        float sphere[4];      // bounds of this cluster's triangles: centre xyz, radius (object space)
        float lodSphere[4];   // the group that produced it: bounds of its children, grown by lodError; level 0: sphere
        float parentSphere[4];// the group that merges it into the next level; a root: lodSphere
        float lodError;       // object-space error of the group that produced it; 0 at level 0, > 0 above
        float parentError;    // error of the group that consumed it; +inf for a root
        uint32_t firstTriangle;// into Hierarchy::indices, in triangles
        uint16_t triangleCount;
        uint16_t level;        // 0 = the input triangles
    };
    static_assert(sizeof(Cluster) == 64, "Cluster is mirrored on the GPU");

    // The mesh, as arrays the caller keeps alive for the call. Strides are in floats. Positions are required; the
    // optional attributes make the error and the seams attribute aware. indices == nullptr: a triangle soup
    // (0,1,2, 3,4,5, ...) of vertexCount / 3 triangles.
    struct Input {
        const float* positions = nullptr;
        size_t vertexCount = 0;
        size_t positionStride = 3;
        const float* normals = nullptr;
        size_t normalStride = 3;
        const float* uvs = nullptr;
        size_t uvStride = 2;
        const float* colors = nullptr;
        size_t colorStride = 3;
        // One for each vertex: how many times smaller than elsewhere the error must be on screen where it is. For
        // ground that another surface lies close upon. At most 1 is as elsewhere.
        const float* detail = nullptr;
        const uint32_t* indices = nullptr;
        size_t indexCount = 0;
    };

    struct Params {
        uint32_t maxTriangles = 128;// per cluster, 4 to 128 (the cluster expand pass has 128 lanes: more is clamped)
        uint32_t groupSize = 4;     // clusters merged per group, >= 2
        uint32_t tailTriangles = 8; // the tail of one-cluster levels stops at or below this
        bool simplify = true;       // false: level 0 only, every cluster a root
        bool parallel = true;       // groups on ThreadPool::shared(); the result does not depend on it
        // Error added by a unit of attribute difference, in object units. uvWorldPerUnit 0 = estimated from the
        // mesh (the world length of one uv unit); the others are fractions of the mesh's extent.
        float uvWorldPerUnit = 0.f;
        float normalWeight = 0.1f;
        float colorWeight = 0.05f;
        // The most a uv smear (a triangle spanning a jump in the uv mapping, or near the pole of a lat-long one) may add
        // to a group's error, as a fraction of the group's radius: a smear is only as visible as the patch it lies in.
        // It must stay well under the share of an object's size that a view allows as error (View::relativeError, a
        // tenth in the renderer): above it, the error is too large for the object at every distance, and no coarse
        // level of a textured sphere is ever drawn.
        float attributeErrorCap = 0.02f;
        // Vertices at one position whose attributes agree within these (angle between the normals, uv distance,
        // largest colour channel) are one vertex to the simplifier; any that differ are a seam, which it keeps.
        float mergeNormalDegrees = 1.f;
        float mergeUv = 1e-5f;
        float mergeColor = 0.01f;
    };

    struct Stats {
        uint32_t inputTriangles = 0;
        uint32_t droppedTriangles = 0;// out-of-range vertex ids
        uint32_t seamVertices = 0;    // vertices at a position that has more than one set of attributes
        uint32_t levels = 0;
        // per level that was grouped: the share of the positions its groups hold that two groups touch (locked)
        std::vector<float> lockedShare;
        double seconds = 0.0;        // the whole build
        double secondsPrepare = 0.0; // weld, wedges, attributes
        double secondsLevel0 = 0.0;  // the first clusters
        double secondsLevels = 0.0;  // groups, simplification, the clusters above
    };

    struct Hierarchy {
        std::vector<Cluster> clusters;// level by level, level 0 first; a group's clusters sit side by side
        std::vector<uint32_t> indices;// 3 input vertex ids per triangle; each cluster a contiguous run
        uint32_t levels = 0;
        uint32_t lod0Clusters = 0;
        uint32_t inputTriangles = 0;
        float extent = 0.f;           // the mesh's largest bounding-box side
        float center[3] = {0.f, 0.f, 0.f};// the mesh's bounding sphere: the centre of its box,
        float radius = 0.f;               // and the distance to its farthest vertex
        Stats stats;

        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
        [[nodiscard]] size_t byteSize() const {
            return clusters.size() * sizeof(Cluster) + indices.size() * sizeof(uint32_t);
        }
        bool operator==(const Hierarchy& o) const;
    };

    [[nodiscard]] Hierarchy build(const Input& in, const Params& params = {});

    // A key for build()'s result: a hash of every array build() reads, the parameters and kBuilderVersion.
    [[nodiscard]] uint64_t contentHash(const Input& in, const Params& params);

    // The hierarchy as bytes (a header, then the clusters and the indices); deserialize() refuses anything that is not
    // exactly what serialize() wrote for this builder version and returns false, leaving `out` empty.
    [[nodiscard]] std::vector<uint8_t> serialize(const Hierarchy& h, uint64_t key);
    [[nodiscard]] bool deserialize(const uint8_t* data, size_t size, uint64_t key, Hierarchy& out);

    // The disk cache: one file per key under `dir`. load() false = a miss (no file, or one that fails deserialize());
    // a hit renews the file's time, so what is in use is the last to go (trimCache). store() writes through a temporary
    // file and renames, so a reader never sees half a file.
    [[nodiscard]] std::string cacheFile(const std::string& dir, uint64_t key);
    [[nodiscard]] bool load(const std::string& dir, uint64_t key, Hierarchy& out);
    bool store(const std::string& dir, uint64_t key, const Hierarchy& h);
    // Every vertex id of the hierarchy is below vertexCount: what a hierarchy read from the cache must satisfy for the
    // geometry it is used for (its key says it describes that geometry; a file that does not hold to it is a miss).
    [[nodiscard]] bool indicesWithin(const Hierarchy& h, size_t vertexCount);
    // Keeps the cache within maxBytes: deletes its own files (<16 hex digits>.tpcl that begin with the format's magic,
    // and the temporaries of a store that died, once an hour old), oldest first by last write time, until the rest fit.
    // The file of keepKey (0 = none) is never deleted, and nothing else in the directory is touched. maxBytes 0 = no
    // limit. Returns the bytes freed.
    uint64_t trimCache(const std::string& dir, uint64_t maxBytes, uint64_t keepKey = 0);
    // %LOCALAPPDATA%/threepp/clusters, ~/.cache/threepp/clusters, or the temporary directory when neither exists.
    [[nodiscard]] std::string defaultCacheDir();

    // What a view needs to pick a cut (the CPU twin of the GPU pass, used by tests and tools). Object space: the
    // instance's scale divides out for a uniform scale, so give the eye in object space and the near distance
    // divided by the scale.
    struct View {
        float eye[3] = {0.f, 0.f, 0.f};
        float pixelsPerUnit = 1000.f;// perspective: pixels covered by one object unit at distance 1; orthographic: per unit
        float tau = 1.f;             // the error that may show, in pixels
        float nearDistance = 0.1f;
        bool orthographic = false;
        // The tolerance of an object is tau, but not more than relativeError times the radius of its bounding sphere on
        // screen, in pixels, and not less than toleranceFloor times tau: a pixel is a large share of an object a few
        // pixels across, and a far small object would shrink to what its coarsest levels cover. 0 = tau alone.
        float relativeError = 0.f;
        float toleranceFloor = 0.25f;
    };

    [[nodiscard]] float projectedError(float error, const float sphere[4], const View& view);
    // The tolerance the view gives this mesh, in pixels: tau, or less for a small object (View::relativeError).
    [[nodiscard]] float tolerance(const Hierarchy& h, const View& view);
    // The clusters a view draws: parentError > tau and lodError <= tau, in pixels. tau 0 selects exactly level 0.
    [[nodiscard]] std::vector<uint32_t> selectClusters(const Hierarchy& h, const View& view);

}// namespace threepp::cluster

#endif// THREEPP_UTILS_CLUSTERBUILDER_HPP
