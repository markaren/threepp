// The windscreen (threepp::Windscreen, WindscreenPass): what its pane and
// drop shaders share. Mirrors WindscreenPass::PaneGpu (std430) and the
// pane's shape functions in Windscreen.cpp (surfaceZ, outline).
//
// Pane-local frame: +x right as seen from the seat, +y up the glass, +z
// toward the seat; the outer face (the rain's side) faces -z.

struct Pane {
    mat4 model;      // pane local -> world
    mat4 invModel;   // world -> pane local
    mat4 viewProj;   // the unjittered view-projection (GL clip, y up, reverse-Z)
    mat4 invViewProj;
    vec4 eye;        // xyz: the camera, world
    vec4 shape;      // width, topWidth, height, cornerRadius (m)
    vec4 bend;       // x, y: 1/(2 R) across and along; z: contact angle (rad); w: drop blur (mip levels)
    vec4 tint;       // rgb: what the glass lets through
    vec4 cabin;      // rgb: what a drop's rim shows past the critical angle
    vec4 viewport;   // the view's rect in output pixels: x, y, w, h
    vec4 outSize;    // the backdrop: w, h, 1/w, 1/h
    vec4 misc;       // x: focal length in output pixels; y: the camera's aperture radius (m; 0 = no
                     // depth of field); z: its focus distance (m)
};

layout(std430, set = 0, binding = 2) readonly buffer Water {
    Pane panes[16];// WindscreenPass::kMaxPanes
    vec4 drops[];// two per drop: (x, y, radius, elongation), (dirX, dirY, speed, age)
};

layout(push_constant) uniform WindscreenPush {
    uint pane;
    uint first;// the pane's first drop
    uint film; // the film's first word in the water buffer (windscreen_film.frag)
    uint cells;// its columns | rows << 16
} wp;

const int kPaneCols = 48;
const int kPaneRows = 24;

float paneSurfaceZ(Pane p, vec2 xy) {
    return p.bend.x * xy.x * xy.x + p.bend.y * xy.y * xy.y;
}

// The glass's normal toward the seat, pane-local.
vec3 paneNormalIn(Pane p, vec2 xy) {
    return normalize(vec3(-2.0 * p.bend.x * xy.x, -2.0 * p.bend.y * xy.y, 1.0));
}

// Signed distance to the rounded trapezoid outline (negative inside).
float paneOutline(Pane p, vec2 xy) {
    const float hh = 0.5 * p.shape.z;
    const float t  = clamp((xy.y + hh) / max(p.shape.z, 1e-6), 0.0, 1.0);
    const float hw = 0.5 * mix(p.shape.x, p.shape.y, t);
    const float r  = min(p.shape.w, min(hw, hh));
    const vec2  q  = vec2(abs(xy.x) - hw + r, abs(xy.y) - hh + r);
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

vec4 paneClip(Pane p, vec3 world) {
    vec4 c = p.viewProj * vec4(world, 1.0);
    c.y    = -c.y;// threepp's GL-convention projection, Vulkan's y-down NDC
    return c;
}
