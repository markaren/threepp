#version 460
#extension GL_GOOGLE_include_directive : enable

// Lit split-screen pane sky. Samples the SAME equirect the deferred primary
// miss shows (Impl::envImage), along this pixel's view ray through the pane
// camera — so a preview pane's background is the scene's sky, not a flat
// clear. Only drawn when the scene's environment is a real texture: a solid
// background colour stays a verbatim loadOp clear, because the deferred
// path's solid-bg bypass restores that colour display-referred and the two
// views must agree on what "empty" looks like.
//
// Same output conventions as overlay_mesh_lit.frag: the renderer's tone map
// and exposure, then the linear→sRGB OETF (UNORM swapchain, display-referred values).
// The deferred sky goes through the full post chain (pre-exposure,
// auto-exposure, composite tone map), so under a driven exposure the pane
// sky can sit a stop off the main view — a preview, not a calibration.

layout(push_constant) uniform Pc {
    mat4 invVP; // inverse(proj · view), GL clip conventions
    vec4 rect;  // pane rect in framebuffer pixels: x, y, w, h (top-left origin)
    vec4 params;// .x = exposure (toneMappingExposure), .y = scene.backgroundIntensity,
                // .z = scene.backgroundBlurriness (invVP carries backgroundRotation),
                // .w = the renderer's ToneMapping (tonemap.glsl mode)
} pc;

layout(set = 0, binding = 0) uniform sampler2D envTex;

layout(location = 0) out vec4 outColor;

const float PI     = 3.14159265358979;
const float TWO_PI = 6.28318530717959;

#include "overlay_display.glsl"

void main() {
    // Pane-relative GL-style NDC (y up). gl_FragCoord is top-left origin,
    // which is also the rect's convention, so only y flips.
    vec2 ndc;
    ndc.x = ((gl_FragCoord.x - pc.rect.x) / pc.rect.z) * 2.0 - 1.0;
    ndc.y = -(((gl_FragCoord.y - pc.rect.y) / pc.rect.w) * 2.0 - 1.0);

    // View ray: unproject the near and far plane points and subtract. Works
    // for perspective and parallel pane cameras alike (under ortho the two
    // points differ by the constant view direction).
    const vec4 p0 = pc.invVP * vec4(ndc, -1.0, 1.0);
    const vec4 p1 = pc.invVP * vec4(ndc, 1.0, 1.0);
    const vec3 dir = normalize(p1.xyz / p1.w - p0.xyz / p0.w);

    // Equirect lookup — MUST match sampleEnvLod in the deferred shade
    // (Y-up convention) or the pane's sky rotates against the main view's.
    const float u = 0.5 + atan(dir.z, dir.x) / TWO_PI;
    const float v = 0.5 + asin(clamp(dir.y, -1.0, 1.0)) / PI;

    const float lod = pc.params.z * float(max(textureQueryLevels(envTex), 1) - 1);
    const vec3 c = textureLod(envTex, vec2(u, v), lod).rgb * pc.params.y;
    outColor = vec4(odDisplay(c, uint(pc.params.w + 0.5), pc.params.x), 1.0);
}
