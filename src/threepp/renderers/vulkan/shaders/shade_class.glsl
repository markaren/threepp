// The shade's pixel classes (kShadeClass*, vulkan_shared.h): the rules shade_sort.comp sorts by and the lists it
// writes, shared with the kernels that draw from them.
//
// Needs from the includer: deferred_shade_00_common.glsl.

#ifndef THREEPP_SHADE_CLASS_GLSL
#define THREEPP_SHADE_CLASS_GLSL

// The sort's buffer. Each class has a list (and the fast mode's metals have two, kShadeListMetal) with an entry for each
// workgroup that draws it: x | y << 16 of an 8x8 tile that is all the class's own, drawn in place as a dispatch over the view
// would draw it, so that what neighbours read and write stays together; or, with kShadeListPacked, which 64 of the packed
// pixels, for its pixels in the other tiles.
// First the indirect dispatch that draws each list, and the frame's light points, which are drawn beside the sort
// (emitter_points.comp). Then the lists; the packed pixels, x | y << 16, every block of the view with a room of its own; each
// tile's classes, for the sort itself; and a float for each pixel of the view, where its own ray meets the traced surfaces
// (shadeMet).
layout(buffer_reference, scalar) buffer ShadeSortBuf {
    uvec4 args[kShadeListCount];// xyz: the dispatch, w: the entries
    uvec4 points[kEmPointSets * kEmSetPoints];
    uint  entries[];
};

uvec2 shadeTiles(uvec2 view) { return (view + 7u) / 8u; }
uvec2 shadeBlocks(uvec2 view) { return (view + kShadePackBlock - 1u) / kShadePackBlock; }

// Where a list's i-th entry is. A list is never longer than the tiles and one more a block.
uint shadeListSlot(uint list, uvec2 view, uint i) {
    const uvec2 t = shadeTiles(view), b = shadeBlocks(view);
    return (list - 1u) * (t.x * t.y + b.x * b.y) + i;
}
// The first pixel of a pack.
uint shadePackSlot(uvec2 view, uint pack) { return shadeListSlot(kShadeListCount, view, pack * 64u); }
// A tile's six words: its pixels' classes a bit at a time, the lowest first, each of the three over two words.
uint shadeTileSlot(uvec2 view, uvec2 tile) {
    const uvec2 b = shadeBlocks(view);
    return shadePackSlot(view, b.x * b.y * kShadePackGroups) + 6u * (tile.y * shadeTiles(view).x + tile.x);
}
uint shadeMetSlot(uvec2 view, uvec2 px) { return shadeTileSlot(view, uvec2(0u, shadeTiles(view).y)) + px.y * view.x + px.x; }

// Takes `n` entries at the end of a list and has its dispatch reach them. Returns the first.
uint shadeListTake(ShadeSortBuf buf, uint list, uint n) {
    const uint first = atomicAdd(buf.args[list].w, n);
    atomicMax(buf.args[list].y, (first + n + kShadeListColumns - 1u) / kShadeListColumns);
    return first;
}

// THE FAST MODE's water in two steps: what its first kernel leaves (gWaterLeft), for the second (kShadeKernelWaterHits).
// It is on the list no class has, in the tiles' words the sort is done with: a tile's first two are the pixels left of it,
// a bit each, its third how many, and the last word of the i-th tile is the list's i-th entry.
uint shadeLeftSlot(uvec2 view, uint i) { return shadeTileSlot(view, uvec2(0u)) + 6u * i + 5u; }
void shadeLeave(ivec2 px) {
    ShadeSortBuf dst  = ShadeSortBuf(packUint2x32(pc.sortAddr));
    const uvec2  view = uvec2(pc.width, pc.height);
    const uvec2  tile = uvec2(px) / 8u;
    const uint   at   = shadeTileSlot(view, tile);
    const uint   bit  = (uint(px.y) & 7u) * 8u + (uint(px.x) & 7u);
    atomicOr(dst.entries[at + (bit >> 5u)], 1u << (bit & 31u));
    if (atomicAdd(dst.entries[at + 2u], 1u) == 0u) {
        dst.entries[shadeLeftSlot(view, shadeListTake(dst, kShadeClassAll, 1u))] = tile.x | (tile.y << 16u);
    }
}

// The pixel this thread stands for: its own place over the view or in the tile drawn, or its pixel of the pack. Where there
// is none, past the list's end or the pack's: outside the view, where the prologue returns.
ivec2 shadeThreadPixel() {
    if (pc.sortAddr == uvec2(0u)) return ivec2(gl_GlobalInvocationID.xy);
    ShadeSortBuf src = ShadeSortBuf(packUint2x32(pc.sortAddr));
    const uvec2 view = uvec2(pc.width, pc.height);
    const uint  at   = gl_WorkGroupID.y * kShadeListColumns + gl_WorkGroupID.x;
    if (at >= src.args[pc.sortClass].w) return ivec2(view);
    if (kFast && kShadeClass == kShadeClassWater && pc.sortClass == kShadeClassAll) {
        const uint  t    = src.entries[shadeLeftSlot(view, at)];
        const uvec2 tile = uvec2(t & 0xFFFFu, t >> 16u);
        const uint  left = src.entries[shadeTileSlot(view, tile) + (gl_LocalInvocationIndex >> 5u)];
        return (left >> (gl_LocalInvocationIndex & 31u) & 1u) != 0u ? ivec2(tile * 8u + gl_LocalInvocationID.xy) : ivec2(view);
    }
    const uint e = src.entries[shadeListSlot(pc.sortClass, view, at)];
    if ((e & kShadeListPacked) == 0u) return ivec2(uvec2(e & 0xFFFFu, e >> 16u) * 8u + gl_LocalInvocationID.xy);
    const uint p = src.entries[shadePackSlot(view, e & ~kShadeListPacked) + gl_LocalInvocationIndex];
    return ivec2(p & 0xFFFFu, p >> 16u);
}

// What the sort found on the pixel's own ray, with virtualized geometry: how far along it the traced surface lies, or a
// kShadeMet*. A view drawn without lists has nothing: each pixel casts it.
float shadeMet(ivec2 px) {
    if (pc.sortAddr == uvec2(0u)) return kShadeMetOther;
    return uintBitsToFloat(ShadeSortBuf(packUint2x32(pc.sortAddr)).entries[shadeMetSlot(uvec2(pc.width, pc.height), uvec2(px))]);
}

// A plain surface whose traced reflection has weight zero (reflBlend, deferred_shade_08_prologue_specular.glsl: a
// dielectric's fades out by roughness 0.70, which specular antialiasing only raises, a metal's never does). The
// roughness and the metalness are the G-buffer's. A hair above 0.70, where the smoothstep is 1 whatever the rounding.
bool shadeMatte(float roughness, float metalness) { return roughness >= 0.701 && metalness <= 0.02; }

uint shadePlainClass(float roughness, float metalness) {
    return shadeMatte(roughness, metalness) ? kShadeClassMatte : kShadeClassGlossy;
}

// THE FAST MODE's mirrors: the share of a surface's reflection that its own ray brings there, the one mirror ray at every
// roughness. None from roughness 0.25 on: steel of 0.3 had the hard lines of chrome. Nor of a dielectric that reflects
// less than a twelfth of the light: a floor seen from above. What has any is of the glossy class, whose kernel traces;
// every other plain surface is of the matte one.
float mirrorSharp(float roughness) { return 1.0 - smoothstep(0.08, 0.25, roughness); }
float mirrorShare(float roughness, float metalness, float NdotV) {
    const float fresnel = 0.04 + 0.96 * pow(1.0 - clamp(NdotV, 0.0, 1.0), 5.0);
    return mirrorSharp(roughness) * mix(smoothstep(0.08, 0.2, fresnel), 1.0, clamp(metalness, 0.0, 1.0));
}

#endif
