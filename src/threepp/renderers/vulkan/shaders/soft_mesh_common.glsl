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
//                   A body that can be cut has soft_mesh_touch.comp in the place of these four.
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
    float roll, friction;
    uint  bladeBase, blades;
    vec2  pad;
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

// BladeData there.
struct SoftBlade {
    vec3  a;
    float height;
    vec3  b;
    float halfWide;
    vec3  back;
    float slope;
    vec3  a1;
    float friction;
    vec3  b1;
    float pad0;
    vec3  back1;
    float pad1;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftBlades { SoftBlade b[]; };

// SoftGlobals in SoftMeshSolver.cpp.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SoftGlobals {
    uint64_t rest, nodeStart, nodeTets, tets, dmInv, tetVolume, tetFirm, cells, skin, skinNormal, parts;// fixed
    uint64_t balls, ballOf, ballStart, nodeBalls, points;                                      // so are these
    uint64_t x, prev, carry, rot;                                                              // the device's own
    uint64_t corr, body, deform, moved, touch, reach, around, heads, links, pairs, sums;       // and for the moment
    uint64_t xWas, prevWas, carryWas, rotWas;                                                  // from before the cage changed
    uint64_t info, steps, frames, colliders, muscles, placements, blades, nodeWas, cellWas;    // this frame's
    uint64_t outPos, outNrm, outPos2, outNrm2, outPrev, outPrev2;                              // 0: not wanted
    uint     nodes, tetCount, partCount, vertices, ballCount, outer, cellCount, pointCount, slots, pairRoom;
};

layout(push_constant, scalar) uniform SoftPc {
    uint64_t globals;
    uint     mode;
    uint     step;
    uint     substep;
    uint     flag;// TETS: the first sweep of a substep. PLACE_*: the placement. SKIN: into outPrev
} pc;

const uint kPlaceNodes = 0u, kPlaceTets = 1u, kPredict = 2u, kTets = 3u, kApply = 4u, kCollide = 5u, kCommit = 6u,
           kDeform = 7u, kSkin = 8u, kFit = 9u, kBalls = 10u, kTouch = 11u, kCarryNodes = 12u, kCarryTets = 13u,
           kBox = 14u, kClear = 15u, kInsert = 16u, kLook = 17u, kPoints = 18u, kPairs = 19u, kSettle = 20u;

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

// How far p is outside a collider, in its own coordinates; n is the way out.
float outside(SoftCollider c, vec3 p, out vec3 n) {
    if (c.shape == 0) {// Plane
        n = c.b;
        return dot(p - c.a, c.b);
    }
    if (c.shape == 3) {// Box
        const vec3  q = p - c.a, d = abs(q) - c.b, o = max(d, vec3(0.0));
        const vec3  s = mix(vec3(1.0), vec3(-1.0), lessThan(q, vec3(0.0)));
        const float l = length(o);
        if (l > 0.0) {
            n = o * s / l;
            return l - c.radius;
        }
        if (d.x >= d.y && d.x >= d.z) { n = vec3(s.x, 0.0, 0.0); return d.x - c.radius; }
        if (d.y >= d.z)               { n = vec3(0.0, s.y, 0.0); return d.y - c.radius; }
        n = vec3(0.0, 0.0, s.z);
        return d.z - c.radius;
    }
    vec3 q = c.a;
    if (c.shape == 2) {// Capsule
        const vec3 e = c.b - c.a;
        q = c.a + e * clamp(dot(p - c.a, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
    }
    const vec3  d = p - q;
    const float l = length(d);
    n = l > 1e-9 ? d / l : vec3(0.0, 1.0, 0.0);
    return l - c.radius;
}

#endif
