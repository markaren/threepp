// The swaying instances' shear this frame (instance_sway.comp), by entry
// (InstancedMesh::sway). Every vertex shader that draws scene geometry reads
// it: an entry that does not sway, or past the rows there are, is drawn where
// its model matrix puts it. Included by a shader of the raster set.
#ifndef THREEPP_SWAY_ROWS_GLSL
#define THREEPP_SWAY_ROWS_GLSL

struct SwayRow {
    vec4 foot; // world; w: 1 sheared
    vec4 shear;// sideways travel per metre above the foot: now (x, z), last frame (x, z)
};
layout(set = 0, binding = 6, std430) readonly buffer SwayRowBuf {
    SwayRow swayRows[];
};

bool swayOf(uint entry, out SwayRow row) {
    if (entry >= uint(swayRows.length()) || swayRows[entry].foot.w == 0.0) return false;
    row = swayRows[entry];
    return true;
}

// A world point sheared about the foot's height.
vec3 swayPoint(vec3 p, float footY, vec2 k) {
    p.xz += k * (p.y - footY);
    return p;
}

// A world normal under that shear (the inverse transpose).
vec3 swayNormal(vec3 n, vec2 k) {
    n.y -= dot(k, n.xz);
    return n;
}

#endif
