// The cloud + height-fog block (GpuCloudUbo, VulkanGpuLayouts.hpp): the far
// cloud layer (VulkanRenderer::setClouds) and the near-field heterogeneous
// height fog (scene.heightFog) ride one scalar UBO, since they share wind and
// timeSec. The deferred shade, cloud_shadow.comp, froxel_inject.comp,
// froxel_integrate.comp, particle_light.comp and cloud_march.comp (the one
// reader of `epoch`) bind it at 58 of the deferred set; splat_common.glsl
// defines CLOUD_UBO_BINDING 19 before the include.

#ifndef CLOUD_UBO_GLSL
#define CLOUD_UBO_GLSL

#ifndef CLOUD_UBO_BINDING
#define CLOUD_UBO_BINDING 58
#endif

layout(set = 0, binding = CLOUD_UBO_BINDING, scalar) uniform CloudUbo {
    float enabled;      // 1.0 = far cloud march active
    float coverage;     // 0 = clear sky .. 1 = overcast
    float density;      // density multiplier
    float bottomY;      // mean cloud base (world Y, m)
    float topY;         // mean cloud top (world Y, m)
    float evolveSpeed;  // shape churn rate
    float timeSec;      // wall-clock seconds (wind scroll + evolution)
    float heteroActive; // 1.0 = heterogeneous near-field froxels (height fog on)
    vec3  wind;         // m/s drift (xz used, y ignored)
    float hfDensity;    // height-fog σ_t at baseY (0 = height fog off)
    float hfBaseY;      // height-fog base world Y
    float hfFalloff;    // height-fog exponential height scale (m)
    float hfNoiseAmount;// 0 = smooth analytic .. 1 = fully noise-modulated
    float shadowActive; // 1.0 = cloud shadow map valid this frame
    float epoch;        // cloud_march's history generation
    float hfAir;        // uniform air σ_t under the height fog (0 = none; only with hfDensity > 0)
} clouds;

// Base and crown heights drift over a couple of kilometres by up to this share of
// the layer's thickness, up and down: at one height for all, a camera level with
// either saw every cloud to the horizon cut off along one ruled line. bottomY and
// topY are the means, so a march spans cloudShellBottom()..cloudShellTop().
const float kCloudHeightDrift = 0.12;
float cloudShellBottom() { return clouds.bottomY - kCloudHeightDrift * max(clouds.topY - clouds.bottomY, 1.0); }
float cloudShellTop()    { return clouds.topY    + kCloudHeightDrift * max(clouds.topY - clouds.bottomY, 1.0); }

#endif// CLOUD_UBO_GLSL
