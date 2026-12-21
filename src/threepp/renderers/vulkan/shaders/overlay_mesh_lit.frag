#version 460
#extension GL_GOOGLE_include_directive : enable

// Pair to overlay_mesh_lit.vert — Lambert shading for the lit split-screen
// pane. Deliberately a PREVIEW, not the deferred pipeline: one directional
// light, one hemisphere light and a flat ambient, no shadows, no GI, no fog. What it must get
// right is being recognizably the same scene under the same sun — a face
// toward the light reads brighter than a face away from it, which is exactly
// the claim the flat overlay fill could not make.
//
// Output conventions match overlay.frag: the swapchain is UNORM (no hardware
// sRGB write-out) and holds display-referred values, so tone-map with the
// renderer's own ToneMapping and exposure (the main view's curve, tonemap.glsl
// via odDisplay; none at all by default, as GL) then apply the linear→sRGB
// OETF here. The lights arrive in GL's units (1/pi of colour x intensity,
// OverlayPass::setPaneShading), so a surface reads as bright as in GL and in
// the deferred main view.

layout(push_constant) uniform Pc {
    mat4 mvp;
    vec4 nrm0;
    vec4 nrm1;// w = 1: a wireframe line, N not flipped
    vec4 nrm2;// w = 1: an unlit material (MeshBasicMaterial, ...), drawn in its colour
    vec4 color;
} pc;

// Constant across the pane — extracted from the scene once per record().
layout(set = 0, binding = 0) uniform PaneLightUbo {
    vec4 sunDir;  // xyz = world direction TOWARD the light, w = intensity (GL units)
    vec4 sunColor;// rgb, w = the renderer's ToneMapping (tonemap.glsl mode)
    vec4 ambient; // rgb = Σ AmbientLight color·intensity (GL units), w = exposure
    vec4 hemiSky;   // rgb = HemisphereLight sky color·intensity (0 without one)
    vec4 hemiGround;// rgb = its ground color·intensity
    vec4 hemiUp;    // xyz = world direction toward the sky
} lit;

layout(location = 0) in vec3 vNormal;

layout(location = 0) out vec4 outColor;

#include "overlay_display.glsl"

void main() {
    vec3 N = normalize(vNormal);
    // CULL_NONE pipeline: a back face (the inside of a box, the underside of a
    // double-sided ground plane) shades with the flipped normal, matching how
    // the raster G-buffer orients normals viewer-ward.
    // A mirrored mesh (nrm0.w) shows its front faces with the winding of back
    // ones. A wireframe (nrm1.w) keeps N: GL lights a line as front-facing.
    if (pc.nrm1.w == 0.0 && gl_FrontFacing == (pc.nrm0.w < 0.0)) N = -N;
    const float ndl = max(dot(N, normalize(lit.sunDir.xyz)), 0.0);
    // As GL lights a hemisphere: ground to sky by how far N faces its up.
    const vec3 hemi = mix(lit.hemiGround.rgb, lit.hemiSky.rgb, 0.5 * dot(N, lit.hemiUp.xyz) + 0.5);
    vec3 c = pc.nrm2.w != 0.0 ? pc.color.rgb
                              : pc.color.rgb * (lit.ambient.rgb + hemi + lit.sunColor.rgb * lit.sunDir.w * ndl);
    outColor = vec4(odDisplay(c, uint(lit.sunColor.w + 0.5), lit.ambient.w), pc.color.a);
}
