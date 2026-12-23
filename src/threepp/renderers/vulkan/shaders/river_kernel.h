// The river's equations (objects/River.hpp), written once: river.comp includes this file as GLSL, and RiverCpu.hpp
// includes it inside a struct as C++, for the renderers that have no compute. Only what both languages share is used:
// int, float, vec2, vec4, and literals with an f.
//
// The shallow-water equations on a staggered grid: a depth in every cell, u on its low x side, w on its low z side. A
// face between a wet and a dry cell, or beside a cell outside the river, is closed and holds exactly 0. The river never
// comes within two cells of the grid's edge, so a neighbour's index needs no check.
//
// Whoever includes it has river_shared.h and these ready:
//   rvBed, rvRough, rvFlags, rvHide(c)     the site: the bed (m), Manning's n, the RV_ bits, where a dry vertex hides
//   rvInflow(c)                            m/s of water let into the cell
//   rvSinkLevel(c)                         m, of a RV_SINK cell
//   rvOpening(c)                           m, of the gate the cell's flags name
//   rvH, rvFoam(c)                         the depth (m) and the foam (0..1) as the pass finds them
//   rvU, rvW(c)                            the faces' velocities (m/s)
//   rvU2, rvW2(c)                          the same, carried along (rvCarryU, rvCarryW)
//   rvQx, rvQz(c)                          the faces' flux (m^2/s)
//   rvSheet(c)                             free-falling water over the cell: height, climb rate, u, w
//   rvNx, rvDx, rvDt, rvG                  cells along x, a cell's side, the substep, gravity
//   rvFoamLife, rvFoamRate                 seconds, and how readily it is made

float rvVanLeer(float a, float b) {
    return a * b > 0.0f ? 2.0f * a * b / (a + b) : 0.0f;
}

// What a value loses in a substep as the flow carries it past: second order where it is smooth, upwind where it is not.
// m2 to p2 are the value two cells back to two cells ahead, v the flow in cells a substep.
float rvPassed(float m2, float m1, float c, float p1, float p2, float v) {
    if (v > 0.0f) {
        float d = c - m1;
        return v * (d + 0.5f * (1.0f - v) * (rvVanLeer(d, p1 - c) - rvVanLeer(m1 - m2, d)));
    }
    float d = p1 - c;
    return v * (d - 0.5f * (1.0f + v) * (rvVanLeer(d, p2 - p1) - rvVanLeer(c - m1, d)));
}

bool rvActive(int c) {
    return (rvFlags(c) & RV_ACTIVE) != 0;
}

// b is the cell the pass is at: a tile can lie along the grid's edge, where nothing is active and there is no a
bool rvOpen(int a, int b) {
    return rvActive(b) && rvActive(a) && (rvH(a) > RV_DRY || rvH(b) > RV_DRY);
}

// Water drags along a wall it runs past, but is not stopped by it
float rvBeside(float n, float own) {
    return n == 0.0f ? 0.6f * own : n;
}

// The velocity of the face between cells a and b. Where the water has just reached it, dry ground on one side, it comes in
// as fast as it ran up to it, and not from rest.
float rvReached(int a, int b, float low, float own, float high) {
    if (own != 0.0f || (rvH(a) > RV_DRY && rvH(b) > RV_DRY)) return own;
    return low > 0.0f ? low : min(high, 0.0f);
}

// ---- 1. the velocities carried along the flow -------------------------------------------------------------------------

// The velocities move with the water, and momentum is kept (Stelling & Duinmeijer 2003): through each side of the box
// around a face goes a flux, with the velocity it has upstream, and is shared by the water that is in the box. Carried at
// the velocity itself, a thin fast jet would set the whole depth of a pool it runs into moving as fast as it is.

// The depth that moves through the face between a and b, as rvPush has it
float rvMoving(int a, int b, float opening) {
    float top = max(rvBed(a), rvBed(b));
    float ha  = max(0.0f, rvBed(a) + rvH(a) - top);
    float hb  = max(0.0f, rvBed(b) + rvH(b) - top);
    float h   = min(ha, hb) > RV_DRY ? 0.5f * (ha + hb) : max(ha, hb);
    return max(min(h, opening), RV_DRY);
}

// What one side adds to the face's velocity `own` when the flux q goes through it, up the axis, into the depth h: the
// side lies between `low` and `high`, one of which is the face's own, with `lower` and `higher` beyond.
float rvThrough(float q, float h, float lower, float low, float high, float higher, float own) {
    float v = clamp(q * rvDt / (h * rvDx), -1.0f, 1.0f);
    float carried = v > 0.0f ? low + 0.5f * (1.0f - v) * rvVanLeer(low - lower, high - low)
                             : high - 0.5f * (1.0f + v) * rvVanLeer(high - low, higher - high);
    return v * (carried - own);
}

float rvCarryU(int c) {
    if (!rvOpen(c - 1, c)) return 0.0f;
    float h  = rvMoving(c - 1, c, (rvFlags(c) & RV_UGATE) != 0 ? rvOpening(c) : 1.0e9f);
    float u  = rvReached(c - 1, c, rvU(c - 1), rvU(c), rvU(c + 1));
    float l1 = rvU(c - 1), r1 = rvU(c + 1);
    float b1 = rvBeside(rvU(c - rvNx), u), t1 = rvBeside(rvU(c + rvNx), u);
    return u + rvThrough(0.5f * (rvQx(c - 1) + rvQx(c)), h, rvU(c - 2), l1, u, r1, u) -
           rvThrough(0.5f * (rvQx(c) + rvQx(c + 1)), h, l1, u, r1, rvU(c + 2), u) +
           rvThrough(0.5f * (rvQz(c - 1) + rvQz(c)), h, rvBeside(rvU(c - 2 * rvNx), u), b1, u, t1, u) -
           rvThrough(0.5f * (rvQz(c - 1 + rvNx) + rvQz(c + rvNx)), h, b1, u, t1, rvBeside(rvU(c + 2 * rvNx), u), u);
}

float rvCarryW(int c) {
    if (!rvOpen(c - rvNx, c)) return 0.0f;
    float h  = rvMoving(c - rvNx, c, (rvFlags(c) & RV_WGATE) != 0 ? rvOpening(c) : 1.0e9f);
    float w  = rvReached(c - rvNx, c, rvW(c - rvNx), rvW(c), rvW(c + rvNx));
    float b1 = rvW(c - rvNx), t1 = rvW(c + rvNx);
    float l1 = rvBeside(rvW(c - 1), w), r1 = rvBeside(rvW(c + 1), w);
    return w + rvThrough(0.5f * (rvQz(c - rvNx) + rvQz(c)), h, rvW(c - 2 * rvNx), b1, w, t1, w) -
           rvThrough(0.5f * (rvQz(c) + rvQz(c + rvNx)), h, b1, w, t1, rvW(c + 2 * rvNx), w) +
           rvThrough(0.5f * (rvQx(c - rvNx) + rvQx(c)), h, rvBeside(rvW(c - 2), w), l1, w, r1, w) -
           rvThrough(0.5f * (rvQx(c - rvNx + 1) + rvQx(c + 1)), h, l1, w, r1, rvBeside(rvW(c + 2), w), w);
}

// ---- 2. gravity, a gate and the bed's friction ------------------------------------------------------------------------

// The face between cells a and b (a on the low side), with the velocity v0 carried there: its new velocity, and the
// depth of water that moves with it. Both levels are first raised to the higher of the two beds (Audusse et al. 2004):
// water over a ledge is driven by its own depth at the lip and not by the drop behind it, and still water stays still
// however the bed lies under it.
vec2 rvPush(int a, int b, float v0, float opening) {
    if (!rvOpen(a, b)) return vec2(0.0f, 0.0f);
    float top = max(rvBed(a), rvBed(b));
    float ha  = max(0.0f, rvBed(a) + rvH(a) - top);
    float hb  = max(0.0f, rvBed(b) + rvH(b) - top);
    if (ha <= RV_DRY && hb <= RV_DRY) return vec2(0.0f, 0.0f);
    float v  = v0 - rvG * rvDt * (hb - ha) / rvDx;
    float up = min(v > 0.0f ? ha : (v < 0.0f ? hb : max(ha, hb)), opening);
    if (up <= RV_DRY) return vec2(0.0f, 0.0f);
    float n = 0.5f * (rvRough(a) + rvRough(b));
    v /= 1.0f + rvDt * rvG * n * n * abs(v) / pow(max(up, 1.0e-3f), 1.3333333f);// Manning, implicit
    float most = 0.9f * rvDx / rvDt;
    return vec2(clamp(v, -most, most), up);
}

vec2 rvPushU(int c) {
    return rvPush(c - 1, c, rvU2(c), (rvFlags(c) & RV_UGATE) != 0 ? rvOpening(c) : 1.0e9f);
}

vec2 rvPushW(int c) {
    return rvPush(c - rvNx, c, rvW2(c), (rvFlags(c) & RV_WGATE) != 0 ? rvOpening(c) : 1.0e9f);
}

// ---- 3. the depth and the foam ----------------------------------------------------------------------------------------

// The share of what it is asked for that a cell can give
float rvGives(int c) {
    float asked = rvDt / rvDx * (max(0.0f, rvQx(c + 1)) + max(0.0f, -rvQx(c)) + max(0.0f, rvQz(c + rvNx)) + max(0.0f, -rvQz(c)));
    return asked > rvH(c) ? rvH(c) / asked : 1.0f;
}

float rvTaken(float q, float low, float high) {
    return q > 0.0f ? q * low : q * high;
}

// Whether a gate stands between two neighbouring cells
bool rvGated(int a, int b) {
    int low = a < b ? a : b, high = a < b ? b : a;
    return (rvFlags(high) & (high - low == 1 ? RV_UGATE : RV_WGATE)) != 0;
}

float rvLevelNear(int c, int n, float here) {
    return rvActive(n) && rvH(n) > RV_SHOWN && !rvGated(c, n) ? rvBed(n) + rvH(n) : here;
}

bool rvFalling(int c) {
    return rvSheet(c).x > RV_NONE;
}

// The new depth and foam
vec2 rvMove(int c) {
    if (!rvActive(c)) return vec2(0.0f, 0.0f);
    float k   = rvDt / rvDx;
    float own = rvGives(c);
    float fl  = rvTaken(rvQx(c), rvGives(c - 1), own);
    float fr  = rvTaken(rvQx(c + 1), own, rvGives(c + 1));
    float fb  = rvTaken(rvQz(c), rvGives(c - rvNx), own);
    float ft  = rvTaken(rvQz(c + rvNx), own, rvGives(c + rvNx));
    float h   = max(0.0f, rvH(c) + k * (fl - fr + fb - ft) + rvDt * rvInflow(c));
    if ((rvFlags(c) & RV_SINK) != 0) h = min(h, max(0.0f, rvSinkLevel(c) - rvBed(c)));

    float foam = rvFoam(c);
    if (h <= RV_SHOWN) return vec2(h, foam * exp(-rvDt / 0.4f));

    float ul = rvU(c), ur = rvU(c + 1), wb = rvW(c), wt = rvW(c + rvNx);
    float u  = 0.5f * (ul + ur), w = 0.5f * (wb + wt);
    foam -= rvPassed(rvFoam(c - 2), rvFoam(c - 1), foam, rvFoam(c + 1), rvFoam(c + 2), u * k) +
            rvPassed(rvFoam(c - 2 * rvNx), rvFoam(c - rvNx), foam, rvFoam(c + rvNx), rvFoam(c + 2 * rvNx), w * k);

    // White where the water piles up, stands steep, or shoots along shallower than its own waves are fast
    float here   = rvBed(c) + h;
    float gx     = (rvLevelNear(c, c + 1, here) - rvLevelNear(c, c - 1, here)) / (2.0f * rvDx);
    float gz     = (rvLevelNear(c, c + rvNx, here) - rvLevelNear(c, c - rvNx, here)) / (2.0f * rvDx);
    float slope  = sqrt(gx * gx + gz * gz);
    float speed  = sqrt(u * u + w * w);
    float froude = speed / sqrt(rvG * max(h, 1.0e-3f));
    float piling = max(0.0f, -(ur - ul + wt - wb) / rvDx);
    float rate   = 0.08f * max(0.0f, piling - 1.5f) + 0.5f * max(0.0f, slope - 0.35f) + 0.12f * max(0.0f, froude - 1.5f) * clamp(speed - 1.0f, 0.0f, 1.0f);
    rate = min(1.5f, rate) * clamp((h - RV_SHOWN) / 0.04f, 0.0f, 1.0f);// a film on a sloping shore makes none
    // and where falling water lands, and under it
    if (rvFalling(c) || rvFalling(c - 1) || rvFalling(c + 1) || rvFalling(c - rvNx) || rvFalling(c + rvNx)) rate += 4.0f;
    foam = (foam + (1.0f - foam) * min(1.0f, rvDt * rate * rvFoamRate)) * exp(-rvDt / rvFoamLife);
    return vec2(h, max(0.0f, foam));
}

// ---- 4. once a frame: falls, and the surface as it is drawn -----------------------------------------------------------

vec2 rvVelocity(int c) {
    return vec2(0.5f * (rvU(c) + rvU(c + 1)), 0.5f * (rvW(c) + rvW(c + rvNx)));
}

bool rvWet(int c) {
    return rvActive(c) && rvH(c) > RV_SHOWN;
}

// Water that has left a ledge, as a parabola over the cells below: each frame a cell takes what flies in from the cells
// upstream of it one cell further on. So a fall is drawn standing clear of the rock behind it, as far out as the water at
// its lip is fast, though the depths below know only of a step in the bed.
vec4 rvFlight(int c, int n, vec4 best) {
    if (rvGated(c, n)) return best;// it comes out under the gate
    // the height and climb rate over n, and the velocity it moves on with
    vec4 from = rvSheet(n);
    if (from.x <= RV_NONE) {
        if (!rvWet(n)) return best;
        vec2 v = rvVelocity(n);
        from = vec4(rvBed(n) + rvH(n), 0.0f, v.x, v.y);
    }
    int   step = c - n;
    float x    = step == 1 ? 1.0f : (step == -1 ? -1.0f : 0.0f);
    float z    = step == rvNx ? 1.0f : (step == -rvNx ? -1.0f : 0.0f);
    float toward = from.z * x + from.w * z, all = abs(from.z) + abs(from.w);
    if (toward <= 0.15f || toward < 0.35f * all) return best;
    float t = min(rvDx / all, 0.5f);
    float y = from.x + from.y * t - 0.5f * rvG * t * t;
    return y > best.x ? vec4(y, from.y - rvG * t, from.z, from.w) : best;
}

vec4 rvFall(int c) {
    vec4 none = vec4(RV_NONE, 0.0f, 0.0f, 0.0f);
    if (!rvActive(c)) return none;
    vec4 best = rvFlight(c, c - 1, none);
    best = rvFlight(c, c + 1, best);
    best = rvFlight(c, c - rvNx, best);
    best = rvFlight(c, c + rvNx, best);
    return best.x > rvBed(c) + rvH(c) + RV_FALL ? best : none;
}

// rvBeyond, rvDrawn and rvLook have no early return, and no loop over the neighbours: with one or the other in them,
// NVIDIA's driver (621.47) made passes that never ended.

int rvHigher(int a, int b) {
    return a < b ? b : a;
}

// How deep the water has to be to be drawn: a film running down a slope is wet ground, but where it stands still it goes
// right to its edge, however gently the shore rises.
float rvShown(int c) {
    vec2 v = rvVelocity(c);
    return min(RV_SHOWN, 0.001f + 0.1f * (abs(v.x) + abs(v.y)));
}

// The height of the water in the neighbour of c that lies `x` and `z` from it: RV_NONE if there is none, if a gate stands
// between, or if the ground of c lies lower than that water, which then ends at an edge and does not go on into the air.
float rvBeyond(int c, int x, int z) {
    int   n     = c + x + z;
    int   gates = x != 0 ? RV_UGATE : 0;
    gates       = gates & (rvFlags(rvHigher(c, c + x)) | rvFlags(rvHigher(n, n - x)));
    int   other = z != 0 ? RV_WGATE : 0;
    gates       = gates | (other & (rvFlags(rvHigher(c, c + z)) | rvFlags(rvHigher(n, n - z))));
    float there = rvBed(n) + rvH(n);
    bool  wet   = rvH(n) > rvShown(n);
    bool  shore = there < rvBed(c) + RV_FALL;
    bool  open  = gates == 0;
    bool  on    = wet && shore;
    bool  joins = on && open;
    float none  = RV_NONE;
    return joins ? there : none;
}

// The height the surface is drawn at over a cell, RV_NONE where there is no water: next to the water its level carries
// on flat, so its edge is where a level surface meets the shore.
float rvDrawn(int c) {
    float here  = rvBed(c) + rvH(c), none = RV_NONE;
    bool  wet   = rvH(c) > rvShown(c);
    float own   = wet ? here : none;
    float level = max(rvSheet(c).x, own);
    if (level <= RV_NONE) {
        level = max(rvBeyond(c, -1, -rvNx), rvBeyond(c, 0, -rvNx));
        level = max(level, rvBeyond(c, 1, -rvNx));
        level = max(level, rvBeyond(c, -1, 0));
        level = max(level, rvBeyond(c, 1, 0));
        level = max(level, rvBeyond(c, -1, rvNx));
        level = max(level, rvBeyond(c, 0, rvNx));
        level = max(level, rvBeyond(c, 1, rvNx));
    }
    return level;
}

// Whether a gate parts the surface between two neighbouring cells: it is there, or they are the wall it slides in
bool rvParted(int a, int b) {
    int  high   = rvHigher(a, b);
    int  along  = abs(a - b) == 1 ? rvNx : 1;
    int  bit    = abs(a - b) == 1 ? RV_UGATE : RV_WGATE;
    int  beside = rvFlags(high - along) | rvFlags(high + along);
    bool wall   = max(rvH(a), rvH(b)) <= RV_DRY;
    int  gates  = wall ? beside | rvFlags(high) : rvFlags(high);
    return (gates & bit) != 0;
}

// How far a vertex moves toward the gate between its cell a and the next one b, in cells, from the heights rvDrawn gave the
// two: onto the gate's own plane where it holds the water up, so that the step from one side to the other stands inside it.
float rvToGate(int a, int b, float atA, float atB) {
    float step = rvParted(a, b) ? abs(atA - atB) - 0.05f : 0.0f;
    return 0.5f * clamp(step / 0.1f, 0.0f, 1.0f);
}

// The drawn surface's slope at cell c along one axis, `step` cells apart, from the heights rvDrawn gave it and its two
// neighbours
float rvTilt(int c, int step, float low, float here, float high) {
    if (low <= RV_NONE || rvParted(c - step, c)) low = here;
    if (high <= RV_NONE || rvParted(c, c + step)) high = here;
    return (high - low) / (2.0f * rvDx);
}

// What the drawn surface carries over a cell: its foam, its depth, its velocity. Falling water is clear where it leaves the
// ledge, whitens as it goes, and is as thin as its speed makes it; close over the water it falls into, the two are one
// white. What it lands beside is as white as the fall is there.
vec4 rvLook(int c) {
    vec4  fall    = rvSheet(c);
    vec2  v       = rvVelocity(c);
    float under   = rvFoam(c) * clamp(1.0f - 2.0f * (fall.x - rvBed(c) - rvH(c)), 0.0f, 1.0f);
    float beside  = min(min(rvSheet(c - 1).y, rvSheet(c + 1).y), min(rvSheet(c - rvNx).y, rvSheet(c + rvNx).y));
    float corner  = min(min(rvSheet(c - rvNx - 1).y, rvSheet(c - rvNx + 1).y), min(rvSheet(c + rvNx - 1).y, rvSheet(c + rvNx + 1).y));
    vec4  falling = vec4(min(0.9f, max(0.08f - 0.11f * fall.y, under)), 0.05f, fall.z, fall.w);
    vec4  flowing = vec4(max(rvFoam(c), min(0.9f, -0.11f * min(beside, corner))), rvH(c), v.x, v.y);
    vec4  dry     = vec4(0.0f, 0.0f, 0.0f, 0.0f);
    bool  wet     = rvH(c) > rvShown(c);
    bool  falls   = fall.x > RV_NONE;
    vec4  water   = wet ? flowing : dry;
    return falls ? falling : water;
}

// How fast the cell's fastest wave runs, m/s
float rvFastest(int c) {
    vec2 v = rvVelocity(c);
    return sqrt(v.x * v.x + v.y * v.y) + sqrt(rvG * rvH(c));
}
