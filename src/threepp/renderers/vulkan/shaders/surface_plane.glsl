// Did a texel of last frame's image show the surface this pixel shows now, where
// something moved in between? Shared by the two passes that carry a history by
// surface: the deferred shade (surface_history.glsl) and the sky visibility
// (rtao.comp).
//
// Both accept a depth within 10 % of the view distance. That is enough while
// nothing moves against anything, and it has to be that loose: the jitter moves
// a pixel over creases and thin blades from frame to frame, and a history thrown
// away each time flickers. But once the camera travels, or an object does, one
// surface uncovers another, and 10 % is metres: a sphere coming out from behind
// another took over the dark of the gap beside it and wore it until the history
// had run out. The object's id does not tell the two apart, since the instances
// of a mesh share one, and so do the parts of a building that is one mesh.
//
// So there the texel's point has to lie on this surface: within 1 % of the view
// distance of its tangent plane. Measured across the plane and not along the ray,
// a floor seen at a flat angle keeps its history.

#ifndef THREEPP_SURFACE_PLANE_GLSL
#define THREEPP_SURFACE_PLANE_GLSL

// View space of last frame's camera, all three. P: where this pixel's surface was,
// Nv: its normal; T: the texel's point.
bool onSurfacePlane(vec3 T, vec3 P, vec3 Nv) {
    return abs(dot(T - P, Nv)) <= 0.01 * max(abs(P.z), 1e-3);
}

// The point a reverse-Z depth stands for at ndc.
vec3 viewPointAt(vec2 ndc, float depth) {
    const vec4 h = cam.projInverse * vec4(ndc, depth, 1.0);
    return h.xyz / h.w;
}

#endif// THREEPP_SURFACE_PLANE_GLSL
