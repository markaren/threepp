// The push constants of every depth-of-field dispatch (DofPass::Push).
#ifndef DOF_PC_GLSL
#define DOF_PC_GLSL

layout(push_constant) uniform Pc {
    uint  fullW, fullH;            // the colour's extent
    uint  halfW, halfH;            // half of it, rounded up
    uint  depthW, depthH;          // the depth's extent (dof_layers.glsl)
    float depthShiftX, depthShiftY;// where this frame's jitter moved the depth
    float cocScale;                // f²/(N·(S−f)) · pxPerSensorHeight · 0.5: a far point's radius (full-res px)
    float focusDist;               // S (m)
    float maxCoc;                  // the largest radius (full-res px)
    float exposure;                // what the tone mapping will multiply the colour by: the layers hold that
    uint  step;                    // dof_down: the source level; dof_tile: 0 along x, 1 along y; dof_sparks: 0 adds up, 1 takes
} pc;

// How near the picture's edge a bilinear fetch may be, in texels. At half a texel
// it still reads the one past the edge, times 0: nothing was written there, and
// 0 · NaN is NaN.
const float kEdge = 0.5 + 1.0 / 128.0;

#endif
