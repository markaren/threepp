// THE FAST MODE's fine shade: how much of the light round a pixel its very surroundings let by, 0 to 1, told from the depth
// picture (VulkanRenderer::setFastMode).
//
// The light all round is found at every fourth pixel. The gap between two logs, the groove between two boards, the foot of a
// blade of grass are narrower than that: no ray leaves from there, or one does in this frame and none in the next, and the
// gap was lit as the log in front of it, with a dotted rim that twinkled.
//
// So that light is kept as it would be without its very surroundings: fast_light.comp divides by this number what a ray has
// found, and each pixel multiplies by its own (rtaoGather). What the rays see farther off is theirs alone. A ray from deep in
// a gap says little of the light outside it, so it counts by the square of this number, which is what its noise is divided by.
//
// Along four lines through the pixel, by the angle at which it sees what the picture shows on either side of it. On a plane, however
// it lies, that is half a turn; on a ridge it is more; in a gap less, and the light that comes in between two walls an angle w
// apart is the square of the sine of w / 2. The surface's normal has no say: a round log is flat faces whose normals are not
// theirs, and the edge of a board in the groove beside it faces another way than all that is around. The lines reach four
// pixels: where a gap is wider, rays leave from inside it.
//
// What stands within kOpenReach pixels' width in front shuts out the light. What stands farther off does so as far as it is
// wide: a wall of boards from the rock a hand behind it, seen through the gap between two of them, but a hand held over the
// ground not from the ground beside it, nor a picket fence from the lawn. So there the lines are followed farther, as long as
// they meet it, and it is taken to go on for kOpenOn times as far as that.
//
// Near walls are not black, they send light on: gtaoMultiBounce stands between this number and the light, here and there.

#ifndef THREEPP_FAST_OPEN_GLSL
#define THREEPP_FAST_OPEN_GLSL

const ivec2 kOpenWay[4] = ivec2[](ivec2(1, 0), ivec2(1, 1), ivec2(0, 1), ivec2(-1, 1));
const int   kOpenSteps  = 3;// at one pixel, two and four,
const float kOpenEach[3] = float[](1.0, 0.8, 0.5);// and what is met there counts so much: the shade fades out and has no rim
const float kOpenReach  = 20.0;// (wholly, and less and less up to twice that)
const int   kOpenFar    = 6;// the lines beyond that: to thirty-two pixels
const float kOpenOn     = 4.0;
const float kOpenLeast  = 0.1;// nothing is divided by less

// The points four pixels show, in view space, those of a 2x2 block side by side in textureGather's order; is: false where one shows none.
// (Chosen by that and never mixed by a number: a driver may work out x + a (y - x), which of a small y beside a large x leaves nothing.)
struct Points { vec4 x, y, z; bvec4 is; };
const vec4 kGatherX = vec4(0.0, 1.0, 1.0, 0.0), kGatherY = vec4(1.0, 1.0, 0.0, 0.0);
Points openPoints(ivec2 q) {
    const vec2 size = vec2(float(pc.width), float(pc.height));
    const vec4 x = float(q.x) + kGatherX, y = float(q.y) + kGatherY;
    const vec4 d = textureGather(gbufDepthTex, (vec2(q) + 1.0) / vec2(textureSize(gbufDepthTex, 0)));
    Points p;
    p.is = greaterThan(vec4(greaterThan(d, vec4(0.0))) * vec4(greaterThanEqual(min(x, y), vec4(0.0))) * vec4(lessThan(max(x - size.x, y - size.y), vec4(0.0))), vec4(0.0));
    // (cam.projInverse is any projection's here, a parallel one's too: these are all the numbers it has.)
    const mat4 m   = cam.projInverse;
    const vec4 at  = mix(vec4(1.0), d, p.is), by = 1.0 / (m[2][3] * at + m[3][3]);
    p.x = (m[0][0] * ((x + 0.5) * (2.0 / size.x) - 1.0) + m[3][0]) * by;
    p.y = (m[1][1] * (1.0 - (y + 0.5) * (2.0 / size.y)) + m[3][1]) * by;
    p.z = (m[2][2] * at + m[3][2]) * by;
    return p;
}
Points openFrom(Points a, Points p) { return Points(a.x - p.x, a.y - p.y, a.z - p.z, a.is); }
vec4 openDot(Points a, Points b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Of the 2x2 block of pixels whose first is q: (0, 0), (1, 0), (0, 1), (1, 1). What the four look at on their way is again such a
// block, and one read brings it.
vec4 fineOpen(ivec2 q) {
    const ivec2  size = ivec2(int(pc.width), int(pc.height));
    const Points p    = openPoints(q);
    if (!any(p.is)) return vec4(1.0);
    const bool eye = cam.projInverse[2][3] != 0.0;
    Points V = Points(vec4(0.0), vec4(0.0), vec4(1.0), p.is);
    if (eye) {
        const vec4 l = -inversesqrt(openDot(p, p));
        V = Points(p.x * l, p.y * l, p.z * l, p.is);
    }
    const vec4 wide = abs(cam.projInverse[1][1]) * 2.0 / float(size.y) * (eye ? abs(p.z) : vec4(1.0));// a pixel at this distance
    vec4 open[4];// along each line
    for (int i = 0; i < 4; ++i) {
        vec4 shut = vec4(0.0), ahead = vec4(0.0), last = vec4(0.0);
        vec4 front[kOpenSteps];// how far what is met stands in front, on the side where it does so less
        for (int k = 0; k < kOpenSteps; ++k) {
            const ivec2  o = kOpenWay[i] << k;
            const Points a = openFrom(openPoints(q + o), p), b = openFrom(openPoints(q - o), p);
            const vec4   la = inversesqrt(max(openDot(a, a), vec4(1e-12))), lb = inversesqrt(max(openDot(b, b), vec4(1e-12)));
            const vec4   fa = mix(vec4(-1e30), openDot(a, V), a.is), fb = mix(vec4(-1e30), openDot(b, V), b.is);// (the sky does not)
            front[k] = min(fa, fb);
            // Open to the eye, not away from it as on a ridge.
            const vec4  it     = vec4(a.is) * vec4(b.is) * vec4(greaterThan(fa * la + fb * lb, vec4(0.0))) * kOpenEach[k] * (0.5 + 0.5 * openDot(a, b) * la * lb);
            const bvec4 better = greaterThan(it, shut);
            shut  = mix(shut, it, better);
            ahead = mix(ahead, max(fa, fb), better);
            last  = mix(last, vec4(float(k)), better);
        }
        vec4 is = clamp(2.0 - ahead / (kOpenReach * wide), 0.0, 1.0);
        vec4 on = vec4(greaterThanEqual(shut, vec4(0.01))) * vec4(lessThan(is, vec4(1.0)));
        if (on != vec4(0.0)) {
            const vec4 far = on, least = 0.5 * ahead;
            for (int k = 1; k < kOpenFar && on != vec4(0.0); ++k) {
                vec4 low;
                if (k < kOpenSteps) {
                    low = front[k];
                } else {
                    const ivec2  o = kOpenWay[i] << k;
                    const Points a = openPoints(q + o), b = openPoints(q - o);
                    low = mix(vec4(-1e30), min(openDot(openFrom(a, p), V), openDot(openFrom(b, p), V)), greaterThan(vec4(a.is) * vec4(b.is), vec4(0.0)));
                }
                // (Those whose nearest wall was met farther out than this go on from there.)
                const vec4 here = on * vec4(greaterThan(vec4(float(k)), last)), ok = here * vec4(greaterThan(low, least));
                last = mix(last, vec4(float(k)), ok);
                on  -= here - ok;
            }
            const vec4 over = kOpenOn * exp2(last) * wide;
            is = mix(is, max(is, over * over / (over * over + ahead * ahead)), far);
        }
        open[i] = clamp(1.0 - shut * is * vec4(greaterThanEqual(shut, vec4(0.01))), 0.0, 1.0);
    }
    // From one line to the next it goes as their product's root: along a groove all is open, and a little beside that nothing.
    vec4 fine = 0.25 * (sqrt(open[0] * open[1]) + sqrt(open[1] * open[2]) + sqrt(open[2] * open[3]) + sqrt(open[3] * open[0]));
    fine = mix(vec4(1.0), fine, p.is).wzxy;
    if (q.x + 1 >= size.x) fine.yw = fine.xz;// (past the picture's edge: the one beside it)
    if (q.y + 1 >= size.y) fine.zw = fine.xy;
    return fine;
}

#endif// THREEPP_FAST_OPEN_GLSL
