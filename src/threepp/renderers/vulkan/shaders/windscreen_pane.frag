#version 460
#extension GL_GOOGLE_include_directive : enable

// The windscreen's glass: a factor on the finished picture behind it
// (multiply blend: dst * src). Inside the rounded outline only; the corners
// the grid's trapezoid covers outside it stay clear.

#include "windscreen_common.glsl"

layout(location = 0) in vec2 vLocal;
layout(location = 0) out vec4 outColor;

void main() {
    const Pane  p  = panes[wp.pane];
    const float sd = paneOutline(p, vLocal);
    const float aa = max(fwidth(sd), 1e-6);
    const float in_ = clamp(0.5 - sd / aa, 0.0, 1.0);
    if (in_ <= 0.0) discard;
    outColor = vec4(mix(vec3(1.0), p.tint.rgb, in_), 1.0);
}
