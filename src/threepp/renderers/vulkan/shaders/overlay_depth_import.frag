#version 460

// The overlay pass's occluder depth when the ONLY overlay content is
// ParticleField billboards: the G-buffer's own depth, resampled to the
// display extent, instead of a second rasterization of the whole scene
// (overlay_depth.vert).
//
// The prepass exists so that hard-edged overlays — wireframes, lines, world
// sprites — are tested against UNJITTERED depth and do not shimmer with the
// TAA jitter. A field billboard is a soft alpha sprite that is already drawn
// outside the temporal filter; the jitter's half a render pixel at its
// intersection line is below what the eye resolves on a dust puff (and under
// BillboardRepr::softDistance the line is a fade anyway). Paying a full-scene
// depth pass at display resolution for that — 0.9 ms of GPU and 1.2 ms of
// CPU on a 15k-entry forest, for a few dozen sprites — was the fixed cost
// this replaces.
//
// And for EVERY overlay on a frame that draws virtualized geometry: the
// scene's own draw has no commands for the meshes drawn from cluster cuts,
// and their triangles at full resolution are what the cut saved. The G-buffer
// depth there is the cut's, up to its error off the mesh, at render scale and
// jittered, so a line lying on a surface would dip in and out of it: the depth
// is pushed back, away from the eye, by pushPx render pixels at its distance
// (the cut's error and a pixel and a half for the jitter and the resampling).
// A line on a surface stays on it; what is behind a surface by more than that
// stays hidden.
//
// NEAREST sampling (the sampler's filter): a bilinear depth would invent
// intermediate depths along every silhouette. With renderScale < 1 the
// G-buffer is smaller than the display, so a display pixel takes the depth
// of the render pixel under it. Written through gl_FragDepth with an
// always-pass test; under the MSAA overlay every covered sample takes the
// same value.

layout(set = 0, binding = 0) uniform sampler2D gbufDepth;

layout(push_constant) uniform ImportPush {
    vec4  depthRow;// the projection's depth terms (reverse-Z): proj[2][2], proj[3][2], proj[2][3], proj[3][3]
    float pixWorld;// world units a render pixel spans at distance 1 (perspective), or at any distance (orthographic)
    float pushPx;  // render pixels to push the depth back by; 0 = the G-buffer's depth as it is
    float pad0;
    float pad1;
} ip;

layout(location = 0) in vec2 vUv;

void main() {
    const float d = texture(gbufDepth, vUv).x;
    if (ip.pushPx <= 0.0 || d <= 0.0) {// as it is, or the sky (reverse-Z: the far plane is 0)
        gl_FragDepth = d;
        return;
    }
    // d = (a z + b) / (c z + e) of the view-space z (negative in front of the eye); a perspective has e = 0, an
    // orthographic camera c = 0 and e = 1.
    const float a = ip.depthRow.x, b = ip.depthRow.y, c = ip.depthRow.z, e = ip.depthRow.w;
    const float z    = (b - d * e) / (d * c - a);
    const float dist = abs(e) > 0.5 ? 1.0 : abs(z);
    const float zBack = z - ip.pushPx * ip.pixWorld * dist;
    gl_FragDepth = clamp((a * zBack + b) / (c * zBack + e), 0.0, 1.0);
}
