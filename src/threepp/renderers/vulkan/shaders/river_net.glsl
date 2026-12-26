// The net of light under running water, as river_net.comp lays it out: how much of the
// sun arrives at each cell of a square about the camera, at a few depths, 1 being the
// light through still water. Read by riverSunCaustic (deferred_shade_60).
// The last layer is what the net is lit by: how much of the sun reaches the water over
// each cell, past the trees and the banks. Read by riverSunIn, for the shafts.
#ifndef RIVER_NET_GLSL
#define RIVER_NET_GLSL

const int   kRiverNetSide   = 512;// = kRiverNetSide in DeferredShade.cpp, as the next
const int   kRiverNetDepths = 6;
const float kRiverNetDepth[kRiverNetDepths] = float[](0.08, 0.2, 0.42, 0.8, 1.5, 3.0);// m
const int   kRiverNetSunIn  = kRiverNetDepths;// the layer of the light that comes in
const int   kRiverNetRays   = 2;  // a cell's side
const float kRiverNetOne    = 64.0;// a ray's light, in the map's whole numbers

// The cells lie on the water, not on the bed: a point under it is looked up where the
// sun would come in to it through still water. So a line of light keeps its cell from
// one depth to the next, and a point between two depths can take from both.
layout(buffer_reference, scalar) buffer RiverNetBuf {
    vec3  toSun;// in the air
    float cell; // m
    vec2  from; // the world's x and z of the map's corner
    uint  light[];
};

#endif// RIVER_NET_GLSL
