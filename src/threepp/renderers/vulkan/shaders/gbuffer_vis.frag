#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifdef CLUSTER_MODE
#extension GL_EXT_fragment_shader_barycentric : require
#endif

// gbuffer_vis.frag — which triangle a pixel shows, and nothing else (VisibilityPass).
//
// Where triangles are about as small as pixels, the G-buffer's pixel program runs several times for every pixel of the
// picture: for each triangle of a stack of leaves, and for whole blocks of 2x2 pixels where a triangle covers one of the
// four. This program is what runs instead; gbuffer.frag then runs once a pixel, for the triangle that was left
// (VIS_RESOLVE, gbuffer_triangle.glsl).
//
// Only a mesh fading between two levels of detail drops pixels here. A material with holes is not drawn by this pass.

#include "raster_camera_ubo.glsl"
#include "screen_door.glsl"

// x: the draw's record + 1, or a cluster's place in the visible list + 1 | kVisCluster
// y: the first of the triangle's three vertices
// z: the record's flags, for the fade
layout(location = 0) flat in uvec3 vTriangle;
layout(location = 0) out uvec2 outTriangle;

#ifdef CLUSTER_MODE
// A cluster's triangles share their vertices, so none has a number of its own to hand on; the three corners tell it as
// well, nine bits each (cluster_lists.glsl). gl_PrimitiveID would too: with it a pass over ten million triangles took
// three times as long, on an RTX 5080.
layout(location = 1) pervertexEXT in uint vCorner[3];
#endif

void main() {
    if ((vTriangle.z & kLodFadeActive) != 0u && !lodFadeKeeps(vTriangle.z)) discard;
#ifdef CLUSTER_MODE
    outTriangle = uvec2(vTriangle.x, vCorner[0] | vCorner[1] << 9u | vCorner[2] << 18u);
#else
    outTriangle = vTriangle.xy;
#endif
}
