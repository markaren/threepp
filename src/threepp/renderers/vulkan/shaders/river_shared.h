// The river's constants, for river_kernel.h and what surrounds it, in C++ and in GLSL.

#ifndef RIVER_SHARED_H
#define RIVER_SHARED_H

// A cell's flags
#define RV_ACTIVE 1
#define RV_SINK 2
#define RV_UGATE 4// the cell's low x face is in a gate
#define RV_WGATE 8// its low z face
#define RV_GATE_SHIFT 4
#define RV_GATE_MASK 7
#define RV_INFLOW_SHIFT 8// the inflow's number + 1
#define RV_INFLOW_MASK 255

#define RV_DRY 1.0e-4f  // m: less than this does not move
#define RV_SHOWN 0.012f // m: less than this is drawn as wet ground
#define RV_NONE -1.0e9f // no height
#define RV_FALL 0.06f   // m: water this far over what is below it is falling, not flowing

#endif
