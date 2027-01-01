// The bright points the blur draws one by one (dof_sparks.comp finds them,
// dof_spark.vert / .frag draw them).
#ifndef DOF_SPARKS_GLSL
#define DOF_SPARKS_GLSL

struct Spark {
    vec2  pos;   // half-res px
    float radius;// of its disc, half-res px
    float near;  // 1 in front of the focus plane, 0 behind it
    vec4  light; // the colour summed over its half-res pixels
};

// The buffer's head: a VkDrawIndirectCommand, then the area the discs found would
// cover, by how clearly they stand out (dof_sparks). It has room for one spark to
// kSparkPx half-res pixels covered: no more than that is drawn.
const int   kSparkBins  = 48;
const float kSparkPx    = 64.0;// the smallest's (3 px of radius) is no less
const float kDiscLayers = 40.0;// how many times the discs drawn may cover the picture: DofPass.hpp's

#endif
