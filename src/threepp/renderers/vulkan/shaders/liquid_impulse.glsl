// THE WATER'S IMPULSE ON THE SOLIDS over a step: what the grid's faces beside them give up (liquid_push.comp) and what
// the particles they turn back give up (liquid_g2p.comp), read and cleared by liquid_body.comp. Six sums a slot (an
// impulse, and its turn about the solid's pivot), one slot a body and one for the box's walls and every other solid.
// 64-bit fixed point in two words added with 32-bit atomics: any order, the same sums. The unit is one particle's mass
// times a metre a second (8 particles a cell at rest, so 125 h^3 kg), and for the turn that times a metre.
//
// Included after liquid_common.glsl.

const int   kImpStatic = 4;           // the slot after the bodies' (kLiquidMaxBodies)
const float kImpFixed  = 16777216.0;  // 2^24 a unit

layout(buffer_reference, std430, buffer_reference_align = 4) buffer ImpBuf { uint w[]; };

void impAdd(uint64_t sums, int at, float v) {
    if (!(abs(v) < 1e9)) return;// a NaN or a runaway: no solid takes it
    const int64_t q = int64_t(roundEven(v * kImpFixed));
    if (q == 0l) return;
    const uint lo = uint(q), hi = uint(q >> 32);
    ImpBuf     S   = ImpBuf(sums);
    const uint old = atomicAdd(S.w[2 * at], lo);
    const uint up  = hi + (old + lo < old ? 1u : 0u);// the high word and the low word's carry
    if (up != 0u) atomicAdd(S.w[2 * at + 1], up);
}

float impRead(uint64_t sums, int at) {
    ImpBuf S = ImpBuf(sums);
    return float(packInt2x32(ivec2(int(S.w[2 * at]), int(S.w[2 * at + 1])))) / kImpFixed;
}

// The point slot's turn is taken about: a body's pivot (its centre of mass for one the water moves, its carrier's for
// one it carries), the box's middle for the rest.
vec3 impPivot(int slot) {
    if (slot >= kImpStatic) return gBox + 0.5 * vec3(gRes) * gH;
    const LBody B = G.bodies[slot];
    if (bodyFree(B)) return Vec4Buf(G.bodyState).v[bodySlot(B)].xyz;
    return bodyCarried(B) ? Vec4Buf(G.bodyState).v[carrierSlot(B)].xyz : B.pivot.xyz;
}

// Impulse J into slot's solid at world point x.
void impSolid(uint64_t sums, int slot, vec3 J, vec3 x) {
    const vec3 T = cross(x - impPivot(slot), J);
    for (int k = 0; k < 3; ++k) {
        impAdd(sums, 6 * slot + k, J[k]);
        impAdd(sums, 6 * slot + 3 + k, T[k]);
    }
}
