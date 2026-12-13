// The cloud panorama's layout, shared by the pass that writes it (cloud_sky.comp)
// and the shade, which reads it for rays that leave the scene: reflections, and the
// sky past glass.
//
// The sky over the horizon, azimuth across and elevation up, rows crowded toward the
// horizon where clouds are small (elevation = 90 degrees x v^2). Seven levels, each
// half the size of the last, side by side in one image: a rough surface reads a
// blurred one. Every level has a border of one texel that repeats its neighbours
// (around the azimuth) or its edge, so a linear tap is whole everywhere.

#ifndef CLOUD_SKY_MAP_GLSL
#define CLOUD_SKY_MAP_GLSL

const ivec2 kCloudSkySize   = ivec2(512, 128);// level 0, without its border
const ivec2 kCloudSkyAtlas  = ivec2(520, 196);// KEEP IN SYNC with VulkanCorePipelines.cpp (cloudSky)
const int   kCloudSkyLevels = 7;

ivec2 cloudSkyLevelSize(int level) { return kCloudSkySize >> level; }
// The level's corner in the image, its border included: level 0 on top, the rest in
// a row under it.
ivec2 cloudSkyLevelOrigin(int level) {
    if (level == 0) return ivec2(0);
    return ivec2(kCloudSkySize.x - (kCloudSkySize.x >> (level - 1)) + 2 * (level - 1), kCloudSkySize.y + 2);
}

#endif// CLOUD_SKY_MAP_GLSL
