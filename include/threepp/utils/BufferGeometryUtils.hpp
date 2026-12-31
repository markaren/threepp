// https://github.com/mrdoob/three.js/blob/r150/examples/jsm/utils/BufferGeometryUtils.js

#ifndef THREEPP_BUFFERGEOMETRYUTILS_HPP
#define THREEPP_BUFFERGEOMETRYUTILS_HPP

#include "threepp/core/BufferGeometry.hpp"

#include <span>
#include <vector>

namespace threepp {

    class Object3D;

    // One geometry of all of them, morph targets included. They must have the same
    // attributes and the same number of morph targets, and all or none an index;
    // otherwise, or with a null among them, the result is null and a warning says why.
    std::shared_ptr<BufferGeometry> mergeBufferGeometries(const std::vector<BufferGeometry*>& geometries, bool useGroups = false);

    std::shared_ptr<BufferGeometry> mergeBufferGeometries(const std::vector<std::shared_ptr<BufferGeometry>>& geometries, bool useGroups = false);

    // Makes one vertex of those that agree in every attribute and morph target, each
    // value rounded to a multiple of `tolerance`. Values closer than a tenth of it
    // always agree.
    std::shared_ptr<BufferGeometry> mergeVertices(const BufferGeometry& geometry, float tolerance = 1e-4f);

    std::shared_ptr<BufferGeometry> simplifyGeometry(const BufferGeometry& geometry, float ratio, float error = 1e-2f);

    // The same surface in as few triangles as stay within `off` of it, in the geometry's own units: they stand where it bends, and
    // where it is flat there are few. Vertices are left out and none is moved, so every attribute and morph target of the others
    // is as it was. What they carry counts as well: a texture slides by less than `off` over most of the mesh, and by a few times
    // that at the most, a morph target counts as a shape of its own, and a normal turned by an eighth of a radian, or a colour an
    // eighth off, counts as `off`. A mesh that gets its normals from a normal map, as Bake makes them, becomes lighter without its
    // own.
    // Where the surface ends, as at the hem of a cloth or round a hole, its edge stays within `off` as well, all along, and only a
    // hole or a scrap that is smaller than that goes. `keepRim` leaves the vertices there alone, for a mesh whose edges meet
    // others. Where two edges of the mesh itself lie exactly on each other, as at a seam of the texture, both are thinned alike.
    // With `detail`, a number above 0 for each vertex, it stays within `off` over that round each: half as far off where it is 2.
    std::shared_ptr<BufferGeometry> thinGeometry(const BufferGeometry& geometry, float off, bool keepRim = false, std::span<const float> detail = {});

    // The triangles thinGeometry() keeps, three each of the geometry's own vertices.
    std::vector<unsigned int> thinnedIndex(const BufferGeometry& geometry, float off, bool keepRim = false, std::span<const float> detail = {});

    // Which attributes compressAttributes() should narrow. Each is only rewritten
    // when it is currently float and its values fit the target range; anything
    // that would lose data is left alone.
    struct AttributeCompression {

        bool normal{true}; // float32x3 -> int16 snorm   (12 -> 6 bytes/vertex)
        bool tangent{true};// float32x4 -> int16 snorm   (16 -> 8 bytes/vertex)
        bool uv{true};     // float32x2 -> uint16 unorm  ( 8 -> 4 bytes/vertex)
        bool color{true};  // float32xN -> uint8 unorm   (12 -> 3 bytes/vertex)
    };

    // Narrow a geometry's vertex attributes in place, returning the number of
    // host bytes reclaimed.
    //
    // Positions and indices are never touched: positions need float's dynamic
    // range unless the mesh is quantised against a known AABB, and index
    // narrowing is a separate change.
    //
    // Precision: int16 snorm resolves a normal to ~0.003 degrees and uint16 unorm
    // a UV to 1/65535 of the [0,1] range, both well below what an 8k texture or a
    // shading normal can distinguish. uint8 colour is the same precision the
    // source PNG had. UVs are skipped when any coordinate falls outside [0,1],
    // since tiled/atlas UVs would clamp; tangents are skipped when the w
    // handedness component is not +/-1.
    //
    // Backend support: the GL renderer consumes these natively — GLAttributes
    // uploads the narrow type and GLBindingStates forwards the normalized flag,
    // so the saving carries through to VRAM with no visible difference. The
    // Vulkan backend widens narrow attributes once at upload (FloatAttributeView
    // in buildBlasFor), so the saving there is host-side only, with identical
    // output. Mesh::raycast reads uv/uv2 through views as well.
    //
    // Deforming geometry is the exception: the Vulkan skinned / softbody /
    // morph / displaced paths rewrite their float device buffers every frame
    // and require float attributes — do NOT compress skinned meshes (the
    // renderer warns and skips them). mergeVertices() on a compressed geometry
    // widens the narrow attributes back to float in its output.
    //
    // Use FloatAttributeView to read a possibly-narrowed attribute as float.
    size_t compressAttributes(BufferGeometry& geometry, const AttributeCompression& what = {});

    // Compress every *safe* geometry under `root`: plain static meshes only.
    // Skinned meshes, DisplacedMesh, morph-target geometry and softbody (tet)
    // geometry are skipped automatically — those deform per frame and both
    // renderers require them to stay float. Shared geometry is naturally
    // handled (compressAttributes is idempotent, the second visit is a no-op).
    // Returns total host bytes reclaimed. Call once, after the scene is built;
    // geometry added later is not affected.
    size_t compressSceneAttributes(Object3D& root, const AttributeCompression& what = {});

}// namespace threepp

#endif//THREEPP_BUFFERGEOMETRYUTILS_HPP
