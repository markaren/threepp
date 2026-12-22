// SoftMesh on the GPU (SoftMeshSolver.hpp): the buffers of one body, and what its passes share.
//
// A frame runs, for every step(dt) the application asked for and each of its substeps:
//   soft_mesh_fit   the rigid motion that fits each part best (what the damping leaves alone)
//   PREDICT         Verlet, and the held nodes moved with their frames
//   TETS, APPLY     the elastic sweep, `iterations` times: every tetrahedron writes the corrections of its four corners
//                   into its own slots, then every node gathers the ones that are its own. No two invocations write the
//                   same word, so no atomics are needed and a run repeats bit for bit.
//   BALLS, TOUCH    with partContact: where each part's balls are and the box round them (soft_mesh_fit), and how far each
//                   ball has to go to be out of the other parts and the colliders
//   COLLIDE, COMMIT each node's share of that, and the colliders against the node itself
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
    uint  frameBase, colliderBase, colliders, muscleBase, muscles, partContact;
    float roll, pad;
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

struct SoftMuscle {
    vec3  origin;
    float waveNumber;
    vec3  axis;
    float curvature0;
    vec3  side;
    float curvature1;
    float phase0, phase1, firm0, firm1;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftMuscles { SoftMuscle m[]; };

// SoftGlobals in SoftMeshSolver.cpp.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftGlobals {
    uint64_t rest, nodeStart, nodeTets, tets, dmInv, tetVolume, tetFirm, cells, skin, skinNormal, parts;// fixed
    uint64_t balls, ballOf, ballStart, nodeBalls;                                              // so are these
    uint64_t x, prev, carry, corr, rot, body, deform, moved, touch, reach;                     // the device's own
    uint64_t info, steps, frames, colliders, muscles, placements;                              // this frame's
    uint64_t outPos, outNrm;
    uint     nodes, tetCount, partCount, vertices, ballCount;
};

layout(push_constant, scalar) uniform SoftPc {
    uint64_t globals;
    uint     mode;
    uint     step;
    uint     substep;
    uint     flag;// TETS: the first sweep of a substep. PLACE_*: the placement
} pc;

const uint kPlaceNodes = 0u, kPlaceTets = 1u, kPredict = 2u, kTets = 3u, kApply = 4u, kCollide = 5u, kCommit = 6u,
           kDeform = 7u, kSkin = 8u, kFit = 9u, kBalls = 10u, kTouch = 11u;

vec3 quatRotate(vec4 q, vec3 v) {
    const vec3 t = cross(q.xyz, v) * 2.0;
    return v + t * q.w + cross(q.xyz, t);
}
vec4 quatMul(vec4 a, vec4 b) {
    return vec4(b.xyz * a.w + a.xyz * b.w + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// The edge of the cells a node's part is made of.
float cellOf(SoftGlobals G, uint node) { return uintBitsToFloat(SoftUvec4(G.parts).v[uint(SoftVec4In(G.rest).v[node].w)].z); }

// How much of what is at `at` in a cell is its corner k's (x fastest).
float shareOf(vec3 at, uint k) {
    const vec3 a = mix(vec3(1.0) - at, at, vec3(k & 1u, (k >> 1u) & 1u, k >> 2u));
    return a.x * a.y * a.z;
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
