#version 460
#extension GL_GOOGLE_include_directive : enable

// The interface (threepp/ui): one instance of ui::Primitive is one quad. Pair
// to ui.frag; the shapes are in ui_shapes.glsl, shared with GLRenderer.

#define UI_GLYPH(t) 0.0
#define UI_IMAGE(t) vec4(0.0)
#include "../../../../shaders/ShaderChunk/ui_shapes.glsl"

layout(location = 0) in vec4 inRect;
layout(location = 1) in vec4 inClip;
layout(location = 2) in vec4 inRadii;
layout(location = 3) in vec4 inUv;
layout(location = 4) in vec4 inParams;
layout(location = 5) in uvec4 inColors;

layout(push_constant) uniform Pc {
    vec2 size;// of the draw list, pixels
} pc;

layout(location = 0) out vec2 vPixel;
layout(location = 1) flat out vec4 vRect;
layout(location = 2) flat out vec4 vClip;
layout(location = 3) flat out vec4 vRadii;
layout(location = 4) flat out vec4 vUv;
layout(location = 5) flat out vec4 vParams;
layout(location = 6) flat out vec4 vFill;
layout(location = 7) flat out vec4 vFill2;
layout(location = 8) flat out vec4 vBorder;
layout(location = 9) flat out uint vFlags;

void main() {
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    vPixel = uiCorner(corner, inRect, inClip, inParams);
    vRect = inRect;
    vClip = inClip;
    vRadii = inRadii;
    vUv = inUv;
    vParams = inParams;
    vFill = uiUnpack(inColors.x);
    vFill2 = uiUnpack(inColors.y);
    vBorder = uiUnpack(inColors.z);
    vFlags = inColors.w;
    gl_Position = vec4(vPixel / pc.size * 2.0 - 1.0, 0.0, 1.0);// both y down
}
