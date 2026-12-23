#ifndef STAND_IN_GLSL
#define STAND_IN_GLSL

// Flat pictures and the models they are drawn in place of. A far tree is a
// picture on crossed quads, blended by its texture's alpha, which casts nothing;
// its model goes on casting where it stood, unseen (kRayMaskStandIn,
// Object3D::rayShadowStandIn). Shaded by that model a picture would be dark
// throughout, for it lies inside it. So the ray that lights one takes the
// stand-ins only from where it has left its own: from farther off than the
// largest of the scene is wide or high (lights.standInSize). The trees round a
// picture shade it, the one it shows does not. The stand-ins are taken as solid:
// where one's leaves are cut out of cards, by the whole card.
// The includer declares topAS and the lights UBO.

// The surface being lit is a picture (MaterialDesc.alphaCutoff < 0). Set round
// its direct light alone, so the rays of every other surface see the stand-ins.
bool gLitPicture = false;

// The mask of a shadow ray from the surface being lit; a picture's leaves the
// stand-ins to standInVis.
uint litShadowMask() { return gLitPicture ? kRayMaskPlain : kRayMaskShadow; }

float standInVis(vec3 origin, vec3 dir, float tMax) {
    if (max(lights.standInSize.x, lights.standInSize.y) <= 0.0) return 1.0;// the scene has none
    // Out through the side or out through the top, whichever comes first.
    const float own = min(lights.standInSize.x / max(length(dir.xz), 1e-4), lights.standInSize.y / max(abs(dir.y), 1e-4));
    if (own >= tMax) return 1.0;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          kRayMaskStandIn, origin, own, dir, tMax);
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

#endif// STAND_IN_GLSL
