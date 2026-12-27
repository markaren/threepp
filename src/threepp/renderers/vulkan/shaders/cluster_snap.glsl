// Virtualized geometry (ClusterPass), for the passes that trace from a pixel's surface (the deferred shade, rtao.comp).
//
// The G-buffer of a mesh drawn from a cluster cut shows the cut, which sits up to the cut's error off the triangles the
// rays trace (the BLAS keeps level 0). A ray origin taken from the cut can then lie inside the traced surface (shadow and
// AO self-hits in patches), and one lifted clear of it starts above a feature a few pixels wide. So the pixel's own ray
// is cast against the traced surfaces, and the rays start where it meets the nearest one.
//
// The nearest of ALL the solid surfaces in the stretch, not only the pixel's own mesh's: two meshes laid on one another
// (a road 5 cm over the terrain it is draped on) are cut independently, so the cut of the lower one can be in front of the
// cut of the upper one while the triangles are the other way round. The pixel shows the lower mesh, its own triangles are
// under the upper mesh's, and every ray from there would start inside it and come back black. The surface the pixel
// belongs to, as the triangles have it, is the nearest one.
//
// Its material too, not only its light. A car's dark headliner lies 6 cm under the roof in a mesh of its own, and from
// 40 m on the two cuts cross: the pixel showed the headliner, lit right, a black patch on the roof. Where the mesh the
// cut shows has its own triangles behind the surface the ray met, that surface hides it, and the shade draws the one met
// (deferred_shade_06_prologue_surface.glsl). The same where the mesh shown is drawn exactly and a cut mesh in front of it
// fell behind it (a headliner too small to be cut, under a roof that is): an exactly drawn pixel looks for a surface of
// another mesh a little in front of its own.
//
// Needs: topAS, kRayMaskOpaque, kGeomFlagMaterialShift, kGeomFlagVertexColor, kGeomFlagRtProxy (vulkan_shared.h), the
// includer's geoms[] (GeometryDesc) and mats[] (MaterialDesc) tables, and the ray query built-ins (the real ones or
// ray_query_stub.glsl, in which every ray misses: the caller keeps its lift and its own surface).
#ifndef THREEPP_CLUSTER_SNAP_GLSL
#define THREEPP_CLUSTER_SNAP_GLSL

// The material table's record of an entry (the instance custom index): not entryMat's, the entry's colour plays no part.
MaterialDesc clusterSnapMaterial(int entry) {
    return mats[geoms[entry].flags >> kGeomFlagMaterialShift];
}
// A surface no ray lets through: not glass or a blend, not a cutout (a card's hole is no surface).
bool clusterSnapOpaque(int entry) {
    const MaterialDesc m = clusterSnapMaterial(entry);
    return m.transmission <= 0.0 && m.alphaCutoff >= 0.0 && (!MATERIAL_HAS_ALPHA(m) || m.alphaCutoff == 0.0);
}
// ...met on the side its material draws (sideMode 0 front, 1 back, 2 double, as threepp::Side): a surface the pixel
// could have shown.
bool clusterSnapSolid(int entry, bool frontFace) {
    const int side = clusterSnapMaterial(entry).sideMode;
    return clusterSnapOpaque(entry) && (side == 2 || (side == 1 ? !frontFace : frontFace));
}
// A surface the shade draws from a traced hit as the G-buffer pass would (prologue 06): the material's colour and its
// roughness and metalness maps, the smooth normal. Not one with what only that pass gives it here: vertex colours, a
// terrain's bands, a detail layer, running water, hair, skin, the ripples; not an unlit one (the shade's
// early-out for those is behind); and not a mesh whose rays see a coarser proxy of it (where the proxy is, the mesh need
// not be). Its normal map and AO map are left out (the AO map reads the second UV set, which the hits do not fetch): a
// pixel shows another mesh's surface only where one pixel spans the gap between the two meshes, and what those maps
// hold is finer than that.
bool clusterSnapDrawable(int entry) {
    if ((geoms[entry].flags & (kGeomFlagVertexColor | kGeomFlagRtProxy)) != 0u) return false;
    const MaterialDesc m = clusterSnapMaterial(entry);
    return m.roughness >= 0.0 && m.terrainWeightTexIndex < 0 && m.terrainNormalTexIndex < 0 && m.detailTexIndex < 0 &&
           m.detailNormalTexIndex < 0 && m.flow <= 0.0 && m.hair <= 0.0 && m.skin <= 0.0 && m.ripples <= 0.0;
}

// What the pixel's own ray met (clusterSnapTrace): the nearest solid surface the rays trace, as a distance along the ray
// (t; -1 when it met none), and its triangle: the entry (the instance custom index, which is the draw entry), the
// primitive, its barycentrics, the face and the instance's transforms, for the shade to draw it. A miss leaves those
// neutral, entry 0 as the stub's getters have it: they are read only where t says the ray met a surface, and a build
// without ray queries (ray_query_stub.glsl, every ray misses) folds the miss's entry into those reads, where an index of
// -1 is invalid SPIR-V.
struct ClusterSnap {
    float  t;
    int    entry;
    int    prim;
    vec2   bary;
    bool   front;
    mat4x3 objToWorld;
    mat4x3 worldToObj;
};

// How far either side of the raster surface the ray is cast: 2.5 x tolW / |n.d|, wider where the surface is seen at a
// grazing angle (n: the raster surface's normal, d: the ray's direction, tolW: the cut's error in world units there).
// 2.5: the cut is within tolW of the mesh as seen from the eye, the margin is for the smooth normal against the faces.
float clusterSnapReach(vec3 d, vec3 n, float tolW) {
    return 2.5 * tolW / max(abs(dot(n, d)), 0.1);
}
// A cut pixel whose ray met no solid surface in that stretch (a silhouette, a surface past the stretch at a grazing
// angle) lifts its ray origins off the cut by this times tolW instead.
const float kClusterSnapLift = 1.5;

// The nearest solid surface on the pixel's own ray (origin o, unit direction d) between t0 and t1, of any entry but
// `skip` (-1: none skipped). Every triangle in the stretch is a candidate (NoOpaque: an instance that is force-opaque
// would commit at once, and a card or a rock the surface meets would hide it), the solid ones are confirmed, so what is
// committed in the end is the nearest of them.
ClusterSnap clusterSnapTrace(vec3 o, vec3 d, float t0, float t1, int skip) {
    ClusterSnap s;
    s.t          = -1.0;
    s.entry      = 0;
    s.prim       = 0;
    s.bary       = vec2(0.0);
    s.front      = true;
    s.objToWorld = mat4x3(1.0);
    s.worldToObj = mat4x3(1.0);
    if (!(t1 > t0)) return s;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsNoOpaqueEXT, kRayMaskOpaque, o + d * t0, 0.0, d, t1 - t0);
    bool more = false;
    for (int i = 0; i < 48; ++i) {
        more = rayQueryProceedEXT(rq);
        if (!more) break;
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        const int e = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
        if (e != skip && clusterSnapSolid(e, rayQueryGetIntersectionFrontFaceEXT(rq, false)))
            rayQueryConfirmIntersectionEXT(rq);
    }
    // Only where the loop's cap ended it: once Proceed has returned false, Terminate is undefined (SPV_KHR_ray_query,
    // OpRayQueryTerminateKHR), and the hit is read right after it.
    if (more) rayQueryTerminateEXT(rq);
    if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        s.t          = t0 + rayQueryGetIntersectionTEXT(rq, true);
        s.entry      = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        s.prim       = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        s.bary       = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        s.front      = rayQueryGetIntersectionFrontFaceEXT(rq, true);
        s.objToWorld = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        s.worldToObj = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
    }
    return s;
}

// Whether a triangle of the entry lies on the ray (o, d) between t0 and t1, whatever its face and its material: the
// mesh a pixel's cut shows is there behind the surface the ray met first, so that surface hides it.
bool clusterSnapEntryOn(vec3 o, vec3 d, float t0, float t1, int entry) {
    if (!(t1 > t0)) return false;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsNoOpaqueEXT, kRayMaskOpaque, o + d * t0, 0.0, d, t1 - t0);
    bool on = false, more = false;
    for (int i = 0; i < 48 && !on; ++i) {
        more = rayQueryProceedEXT(rq);
        if (!more) break;
        on = rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT &&
             rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) == entry;
    }
    if (more) rayQueryTerminateEXT(rq);// as in clusterSnapTrace
    return on;
}

// The ray of a whole pixel: its origin o and direction d, the raster surface's point P and normal n there, `eps` what its rays
// leave P by, tolW as above, the entry it shows, and whether that is drawn from clusters. True where the surface met hides
// the entry's own and the shade can draw it: the pixel takes that one.
bool clusterSnapPixel(vec3 o, vec3 d, vec3 P, vec3 n, float eps, float tolW, int own, bool clusters, out ClusterSnap s) {
    const float tPix  = dot(P - o, d);
    const float reach = clusterSnapReach(d, n, tolW);
    if (clusters) {
        s = clusterSnapTrace(o, d, max(tPix - reach, 0.0), tPix + reach, -1);
        return s.t > 0.0 && s.entry != own && clusterSnapOpaque(own) && clusterSnapDrawable(s.entry) &&
               clusterSnapEntryOn(o, d, s.t, tPix + reach, own);
    }
    s.t = -1.0;
    if (!clusterSnapOpaque(own)) return false;
    s = clusterSnapTrace(o, d, max(tPix - reach, 0.0), tPix - 2.0 * eps, own);
    return s.t > 0.0 && clusterSnapDrawable(s.entry);
}

#endif// THREEPP_CLUSTER_SNAP_GLSL
