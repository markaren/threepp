// The entries of virtualized geometry's lists, as the passes write them and gbuffer_indirect.vert (CLUSTER_MODE) reads them.
//
// Visible list, 16 bytes a cluster: x the DrawInfo record, yz the device address of the cluster's first vertex id, and w
//   bits 0 to 7    its triangles (at most 128)
//   bits 8 and 9   its cull-mode bucket
//   bits 10 to 23  where its triangles start in its chunk's part of the bucket's list (cluster_chunks.comp fills it in)
//
// The list of clusters set aside, 16 bytes a cluster: x the DrawInfo record, y the cluster's first triangle in its hierarchy,
// z its triangles | bucket << 8 | run << 10, w the cluster.
//
// A chunk is 128 clusters side by side in the visible list, drawn by one command for each bucket they have. So an index of
// the triangle lists only has to tell the chunk's clusters and their 384 corners apart, which takes 16 bits: 6 bytes a
// triangle. The command's firstInstance is the chunk.
//
// Needs GL_EXT_shader_explicit_arithmetic_types_int64 in the includer.

#ifndef CLUSTER_LISTS_GLSL
#define CLUSTER_LISTS_GLSL

const uint kChunkClusters = 128u;

// The visible list's entry of a cluster written as one set aside; indexAddr is its run's.
uvec4 visibleEntry(uvec4 aside, uint64_t indexAddr) {
    return uvec4(aside.x, unpackUint2x32(indexAddr + uint64_t(aside.y) * 12ul), aside.z & 0x3FFu);
}
uint asideRun(uvec4 aside) { return aside.z >> 10u; }
uint64_t entryIds(uvec4 entry) { return packUint2x32(entry.yz); }
uint entryTriangles(uvec4 entry) { return entry.w & 0xFFu; }
uint entryBucket(uvec4 entry) { return (entry.w >> 8u) & 3u; }
uint entryStart(uvec4 entry) { return entry.w >> 10u; }

// place: in the visible list; corner: 3 * triangle + 0, 1 or 2
uint clusterIndex(uint place, uint corner) { return (place % kChunkClusters) << 9u | corner; }
uint indexPlace(uint index, uint chunk) { return chunk * kChunkClusters + (index >> 9u); }
uint indexCorner(uint index) { return index & 511u; }

#endif
