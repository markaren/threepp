#ifndef LEAF_SIDE_GLSL
#define LEAF_SIDE_GLSL

// How far it must be clear behind a leaf for the probes to be asked for the light on its far side. They answer for a point a
// quarter of a cell off the surface (probeBiasLength). With something nearer than that behind the leaf, that point is
// past it, and the light there is not the leaf's: behind a leaf fallen on a terrain, which is a thin sheet, it is the
// sky under the terrain, and the litter lit what stood on it two to three times as much as a path trace has it.
//
// The includer includes probe_common.glsl. The ray is its own to trace (shadowVis), and not one to trace with the probes
// off (0).
float leafSideReach(vec3 P) {
    return PROBE_GRID_OFF ? 0.0 : probeBiasLength(probeGrid.cSpacing[probeWindowAt(P)].xyz);
}

#endif// LEAF_SIDE_GLSL
