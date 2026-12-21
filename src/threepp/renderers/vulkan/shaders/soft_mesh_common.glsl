// SoftMesh on the GPU (SoftMeshSolver.hpp): the buffers of one body, and what its passes share.
//
// A frame runs, for every step(dt) the application asked for and each of its substeps:
//   soft_mesh_fit   the rigid motion that fits each part best (what the damping leaves alone)
//   PREDICT         Verlet, and the held nodes moved with their frames
//   TETS, APPLY     the elastic sweep, `iterations` times: every tetrahedron writes the corrections of its four corners
//                   into its own slots, then every node gathers the ones that are its own. No two invocations write the
//                   same word, so no atomics are needed and a run repeats bit for bit.
//   COLLIDE, COMMIT the colliders and the other parts
// and then DEFORM and SKIN once, into the vertex buffers the mesh is drawn and traced from.
//
// The CPU solver (objects/SoftMesh.cpp) is these passes in C++. Change both.
#ifndef THREEPP_SOFT_MESH_COMMON_GLSL
#define THREEPP_SOFT_MESH_COMMON_GLSL

#extension GL_EXT_scalar_block_layout                    : require
#extension GL_EXT_buffer_reference                       : require
#extension GL_EXT_buffer_reference2                      : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, std430, buffer_reference_align = 16) buffer SoftVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer SoftVec4In { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer SoftUvec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SoftUint { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SoftFloat { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer SoftOut { float v[]; };

// StepData in objects/SoftMeshModel.hpp.
struct SoftStep {
    float h, was, mu, lambda;
    float gamma, damp, drag, density;
    vec3  gravity;
    uint  substeps;
    vec3  wind;
    uint  iterations;
    vec3  origin;
    float waveNumber;
    vec3  axis;
    float curvature0;
    vec3  side;
    float curvature1;
    float phase0, phase1;
    uint  frameBase, colliderBase, colliders, partContact;
    float cell, pad;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftSteps { SoftStep s[]; };

struct SoftCollider {
    vec3  a;
    float radius;
    vec3  b;
    float friction;
    int   shape, frame;
    vec2  pad;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftColliders { SoftCollider c[]; };

// SoftGlobals in SoftMeshSolver.cpp.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftGlobals {
    uint64_t rest, nodeStart, nodeTets, tets, dmInv, tetVolume, cells, skin, skinNormal, parts;// fixed
    uint64_t x, prev, carry, corr, rot, body, deform, moved;                                   // the device's own
    uint64_t info, steps, frames, colliders, placements;                                       // this frame's
    uint64_t outPos, outNrm;
    uint     nodes, tetCount, partCount, vertices;
    float    cell;
};

layout(push_constant, scalar) uniform SoftPc {
    uint64_t globals;
    uint     mode;
    uint     step;
    uint     substep;
    uint     flag;// TETS: the first sweep of a substep. PLACE_*: the placement
} pc;

const uint kPlaceNodes = 0u, kPlaceTets = 1u, kPredict = 2u, kTets = 3u, kApply = 4u, kCollide = 5u, kCommit = 6u,
           kDeform = 7u, kSkin = 8u;

vec3 quatRotate(vec4 q, vec3 v) {
    const vec3 t = cross(q.xyz, v) * 2.0;
    return v + t * q.w + cross(q.xyz, t);
}
vec4 quatMul(vec4 a, vec4 b) {
    return vec4(b.xyz * a.w + a.xyz * b.w + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// A frame's pose, `s` of the way through its step: the rows of a rigid matrix.
struct SoftPose { vec4 r0, r1, r2; };
SoftPose softPose(SoftGlobals G, uint frame, float s) {
    SoftVec4In f = SoftVec4In(G.frames);
    const uint i = frame * 6u;
    return SoftPose(mix(f.v[i], f.v[i + 3u], s), mix(f.v[i + 1u], f.v[i + 4u], s), mix(f.v[i + 2u], f.v[i + 5u], s));
}
vec3 poseDirection(SoftPose p, vec3 d) { return vec3(dot(p.r0.xyz, d), dot(p.r1.xyz, d), dot(p.r2.xyz, d)); }
vec3 posePoint(SoftPose p, vec3 x) { return poseDirection(p, x) + vec3(p.r0.w, p.r1.w, p.r2.w); }
vec3 poseLocal(SoftPose p, vec3 x) {
    const vec3 d = x - vec3(p.r0.w, p.r1.w, p.r2.w);
    return p.r0.xyz * d.x + p.r1.xyz * d.y + p.r2.xyz * d.z;
}

#endif
