#version 460
#extension GL_GOOGLE_include_directive : enable

// Pair to ui.vert. Colours are display-referred, as the swapchain's are, so
// nothing is encoded here but a picture the sampler has decoded to linear.

layout(set = 0, binding = 0) uniform sampler2D glyphs;
layout(set = 0, binding = 1) uniform sampler2D image;

layout(location = 0) in vec2 vPixel;
layout(location = 1) flat in vec4 vRect;
layout(location = 2) flat in vec4 vClip;
layout(location = 3) flat in vec4 vRadii;
layout(location = 4) flat in vec4 vUv;
layout(location = 5) flat in vec4 vParams;
layout(location = 6) flat in vec4 vFill;
layout(location = 7) flat in vec4 vFill2;
layout(location = 8) flat in vec4 vBorder;
layout(location = 9) flat in uint vFlags;

layout(location = 0) out vec4 outColor;

vec4 sampleImage(vec2 uv) {
    vec4 s = texture(image, uv);
    if (vFlags != 0u) s.rgb = mix(1.055 * pow(max(s.rgb, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, s.rgb * 12.92, lessThanEqual(s.rgb, vec3(0.0031308)));
    return s;
}

#define UI_GLYPH(t) texelFetch(glyphs, t, 0).r
#define UI_IMAGE(t) sampleImage(t)
#include "../../../../shaders/ShaderChunk/ui_shapes.glsl"

void main() {
    outColor = uiShade(vPixel, vRect, vClip, vRadii, vUv, vParams, vFill, vFill2, vBorder);
}
