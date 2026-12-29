// THE FAST MODE's light from the glowing surfaces at a point (fast_light.comp): all of it, and which way to ask whether it is seen.
//
// emissive_lights.glsl shares a number of samples out among the lamps, each with a ray of its own. Here there is one ray for every
// four pixels, so the light and the ray are parted: every lamp is summed, without noise as far as that goes, and the ray is sent to
// one point of one of them, drawn by what they give.
//
//   far from it   one point, with the area it shows from there
//   a ball        the disc it is seen as
//   beside it     each of its triangles as a whole (Lambert's formula for a polygon). A few points of a strip lamp find the part
//                 of it that is right above a wall now and then only, and the rock around it was covered in bright specks.
//                 Under a picture that is in many pieces the same of its few large parts, which have a list of their own.
//   of many       (more than kGlowWhole triangles) points even by their power, each of which stands for the patch round it.
//
// A list too long for a table of its lamps comes in groups (emIsGroup), and those far off are one lamp each.
//
// Beside what the surface gets of it the light is kept as a vector, each part the way it comes from: what a pixel beside this one
// gets, whose normal is another, is its product with that.

#ifndef FAST_GLOW_GLSL
#define FAST_GLOW_GLSL

const vec3  kGlowBright = vec3(0.25, 0.5, 0.25);// YCoCg's Y
const uint  kGlowWhole  = 32u; // a lamp of so many triangles at the most is summed over them where it is not one point,
const int   kGlowPoints = 32;  // one of more is taken at so many points, and at a quarter of them where it is nearly one,
const int   kGlowEdge   = 4;   // and the ray to one that is one point goes to one of so many of it.

vec3  gGlowE;    // what the surface gets, by colour (irradiance)
vec3  gGlowWay;  // all of it as a vector, by brightness
float gGlowSum;  // of the brightness of the parts so far, the draw among them,
float gGlowTurn;
uint  gGlowLamp; // and the one drawn: a lamp as one point,
int   gGlowTri;  // a triangle (< 0: none),
vec3  gGlowAt;   // or a point

// One more part of the light. True: the ray goes to this one, as far as the parts up to it say.
bool glowAdd(vec3 e, vec3 way) {
    gGlowE   += e;
    gGlowWay += way;
    const float y = dot(e, kGlowBright);
    gGlowSum += y;
    // The draw goes on inside the part it fell in, stretched to [0, 1) again.
    const float chance = y / max(gGlowSum, 1e-30);
    const bool  drawn  = gGlowTurn < chance;
    gGlowTurn = drawn ? gGlowTurn / chance : (gGlowTurn - chance) / max(1.0 - chance, 1e-6);
    return drawn;
}

// How much of a round lamp of this size (the sine of the half angle it is seen under) is over the horizon, times its cosine.
float glowOver(float cosN, float spread) {
    return cosN >= spread ? cosN : cosN <= -spread ? 0.0 : (cosN + spread) * (cosN + spread) / (4.0 * spread);
}

// The integral of the directions along the edge of a polygon from a to b, unit vectors: half their angle times the normal of
// their plane (angle over sine by Hill and Heitz 2016).
vec3 glowEdge(vec3 a, vec3 b) {
    const float x = dot(a, b), y = abs(x);
    const float v = (0.8543985 + (0.4965155 + 0.0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);
    return cross(a, b) * (PI * (x > 0.0 ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v));
}
// The same of the part of an edge that is over the horizon (ha, hb: its ends' heights). `into`, `out_`: where it crosses it.
vec3 glowCut(vec3 a, vec3 b, float ha, float hb, inout vec3 into, inout vec3 out_) {
    if (ha <= 0.0 && hb <= 0.0) return vec3(0.0);
    if (ha <= 0.0) into = a = mix(a, b, ha / (ha - hb));
    else if (hb <= 0.0) out_ = b = mix(a, b, ha / (ha - hb));
    return glowEdge(normalize(a), normalize(b));
}

// All of the triangles [first, first + count) as they are seen from P by a surface facing N.
void glowTriangles(vec3 P, vec3 N, uint first, uint count, float share) {
    for (uint i = first; i < first + count; ++i) {
        const EmTri t = emissiveTris[i];
        const vec3  a = t.v0.xyz - P, b = t.v1.xyz - P, c = t.v2.xyz - P;
        const float front = -dot(cross(b - a, c - a), a);
        const vec3  h = vec3(dot(N, a), dot(N, b), dot(N, c));
        if (emShownCos(t, front, false) <= 0.0 || max(h.x, max(h.y, h.z)) <= 0.0) continue;
        vec3 way;
        if (min(h.x, min(h.y, h.z)) >= 0.0) {
            const vec3 u = normalize(a), v = normalize(b), w = normalize(c);
            way = glowEdge(u, v) + glowEdge(v, w) + glowEdge(w, u);
        } else {
            vec3 into = a, out_ = a;
            way  = glowCut(a, b, h.x, h.y, into, out_) + glowCut(b, c, h.y, h.z, into, out_) + glowCut(c, a, h.z, h.x, into, out_);
            way += glowEdge(normalize(out_), normalize(into));
        }
        if (front > 0.0) way = -way;
        const float cosine = dot(N, way);
        if (!(cosine > 0.0)) continue;
        if (glowAdd(t.emission.rgb * (cosine * share), way * (dot(t.emission.rgb, kGlowBright) * share))) gGlowTri = int(i);
    }
}

// `points` of the triangles [lo0, hi0], even by their power (`power` in all, from cdf0 on in the running sum), turned by `shift`.
void glowPoints(vec3 P, vec3 N, uint lo0, uint hi0, float cdf0, float power, int points, vec2 shift, float share) {
    const uint cdfFirst = EM_CDF_FIRST;
    const int  iters    = findMSB(max(hi0 - lo0, 1u)) + 1;
    for (int i = 0; i < points; ++i) {
        const float x = (float(i) + shift.x) / float(points) * power, at = cdf0 + x;
        uint lo = lo0, hi = hi0;
        for (int it = 0; it < iters && lo < hi; ++it) {
            const uint mid = (lo + hi) >> 1u;
            if (EM_CDF(cdfFirst, mid) < at) lo = mid + 1u; else hi = mid;
        }
        const EmTri t = emissiveTris[lo];
        if (t.v2.w <= 0.0) continue;
        // What the place has left over on its triangle is the point's position there (emPickEval).
        const float su  = sqrt(fract((x - (t.v1.w - cdf0)) / t.v2.w)), r = fract(shift.y + float(i) * 0.5698402909);
        const vec3  to  = (1.0 - su) * t.v0.xyz + (su * (1.0 - r)) * t.v1.xyz + (su * r) * t.v2.xyz - P;
        const float d2  = max(dot(to, to), 1e-8);
        const vec3  L   = to * inversesqrt(d2), n = cross(t.v1.xyz - t.v0.xyz, t.v2.xyz - t.v0.xyz);
        const float cosN = dot(N, L), cosL = emShownCos(t, dot(-L, n) / max(length(n), 1e-20), false);
        if (cosN <= 0.0 || cosL <= 0.0) continue;
        const float patch_ = t.v0.w * cosL * power / (t.v2.w * float(points));// (as a disc: no brighter, however near)
        const vec3  le = t.emission.rgb * (patch_ / (d2 + patch_ / PI) * share);
        if (glowAdd(le * cosN, L * dot(le, kGlowBright))) {
            gGlowTri = -1;
            gGlowLamp = kEmNoLight;
            gGlowAt  = P + to;
        }
    }
}

// The solid angle of a triangle of unit vectors (Van Oosterom and Strackee).
float glowAngle(vec3 a, vec3 b, vec3 c) {
    return 2.0 * atan(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a));
}
// A direction even over it (Arvo 1995).
vec3 glowInside(vec3 a, vec3 b, vec3 c, vec2 xi) {
    const vec3  ab = normalize(cross(a, b)), bc = normalize(cross(b, c)), ca = normalize(cross(c, a));
    const float alpha = atan(length(cross(ab, ca)), -dot(ab, ca)), beta = atan(length(cross(bc, ab)), -dot(bc, ab)),
                gamma = atan(length(cross(ca, bc)), -dot(ca, bc));
    const float part = mix(PI, alpha + beta + gamma, xi.x), ca_ = cos(alpha), sa = sin(alpha);
    const float s  = sin(part) * ca_ - cos(part) * sa, co = cos(part) * ca_ + sin(part) * sa;
    const float k1 = co + ca_, k2 = s - sa * dot(a, b);
    const float q  = clamp((k2 + (k2 * co - k1 * s) * ca_) / ((k2 * s + k1 * co) * sa), -1.0, 1.0);
    const vec3  cp = q * a + sqrt(1.0 - q * q) * normalize(c - dot(c, a) * a);
    const float z  = 1.0 - xi.y * (1.0 - dot(cp, b));
    return z * b + sqrt(max(1.0 - z * z, 0.0)) * normalize(cp - dot(cp, b) * b);
}
// A point of triangle i, even over what is seen of it over the horizon.
vec3 glowPoint(uint i, vec3 P, vec3 N, vec2 xi) {
    const EmTri t = emissiveTris[i];
    vec3 v[3] = vec3[](t.v0.xyz - P, t.v1.xyz - P, t.v2.xyz - P), p[4];
    const vec3 h = vec3(dot(N, v[0]), dot(N, v[1]), dot(N, v[2]));
    int n = 0;
    for (int k = 0; k < 3 && n < 4; ++k) {
        const int j = k == 2 ? 0 : k + 1;
        if (h[k] > 0.0) p[n++] = v[k];
        if (n < 4 && (h[k] > 0.0) != (h[j] > 0.0)) p[n++] = mix(v[k], v[j], h[k] / (h[k] - h[j]));
    }
    if (n < 3) return P + (v[0] + v[1] + v[2]) / 3.0;
    vec3 a = normalize(p[0]), b = normalize(p[1]), c = normalize(p[2]), pb = p[1], pc_ = p[2];
    float angle = glowAngle(a, b, c);
    if (n == 4) {
        const vec3  d = normalize(p[3]);
        const float other = glowAngle(a, c, d), first = angle / max(angle + other, 1e-30);
        if (xi.x < first) xi.x /= first;
        else { xi.x = (xi.x - first) / max(1.0 - first, 1e-6); b = c; c = d; pb = p[2]; pc_ = p[3]; angle = other; }
    }
    // A thin one far off, whose angles' sum says nothing any more, by its area.
    const float su = sqrt(xi.x);
    vec3 to = (1.0 - su) * p[0] + (su * (1.0 - xi.y)) * pb + (su * xi.y) * pc_;
    if (angle > 3e-4) {
        const vec3  L = glowInside(a, b, c, xi), n_ = cross(v[1] - v[0], v[2] - v[0]);
        const float d = dot(n_, v[0]) / dot(n_, L);
        if (d > 0.0 && d < 1e6) to = L * d;// (not so for a NaN)
    }
    return P + to;
}

// The few parts of lamp l (buildAndUploadEmissiveTris): the first record and how many. `at`: where their list starts.
uvec2 glowParts(uint at, uint l) {
    const EmTri r = emissiveTris[at + (l >> 3u)];
    const vec4  p = (l & 4u) == 0u ? ((l & 2u) == 0u ? r.v0 : r.v1) : ((l & 2u) == 0u ? r.v2 : r.emission);
    return uvec2(((l & 1u) == 0u ? p.xy : p.zw) + 0.5);
}

// Record i, whose second one lies `other` behind it, as one lamp: its light at P, and what a surface there facing N takes of it.
vec3 glowAsOne(EmTri r, uint i, uint other, vec3 P, vec3 N, out float takes) {
    const vec3  toC = r.v0.xyz - P;
    const float d2  = max(dot(toC, toC), 1e-12), inv = inversesqrt(d2);
    takes = glowOver(dot(N, toC) * inv, clamp(emReach(r, N) * inv, 1e-4, 1.0));
    return r.emission.rgb * (emShownArea(emissiveTris[i + other], toC * inv) / max(d2, r.v0.w * r.v0.w));
}

// What a surface at P facing N gets of all the glowing surfaces (gGlowE, gGlowWay), and where to ask whether it is seen (`aim`; the
// ray may end `back` before it). xi: two numbers of [0, 1) for the points of the light, `ray`: three for the ray. False: no light.
bool glowGather(vec3 P, vec3 N, vec3 V, vec2 xi, vec3 ray, out vec3 aim, out float back) {
    gGlowE = gGlowWay = vec3(0.0);
    gGlowSum  = 0.0;
    gGlowTurn = ray.x;
    gGlowLamp = kEmNoLight;
    gGlowTri  = -1;
    aim  = P;
    back = 0.0;
    if (emGateBound(P) < 1.0) return false;
    const uint count = pc.emissiveCount, L = emLightCount();
    const EmTri head = emissiveTris[count];
    // The lamps' records, or theirs and their groups', and the second ones so far behind.
    const bool  grouped = L > uint(kEmissiveGateMaxLights);
    const uvec2 groups  = grouped ? emGroups() : uvec2(count + 1u, L);
    const uint  at = groups.x, n = groups.y;
    if (n == 0u) {
        glowPoints(P, N, 0u, count - 1u, 0.0, pc.emissiveTotalPower, kGlowPoints, xi, 1.0);
    } else {
        const bool few = L <= uint(kEmissiveCoverMaxLights);// (one record a lamp)
        const uint pictures = uint(head.v0.w + 0.5);// 0: no lamp is under a picture
        // (Less than the first is not seen: the range gate's exposure term.)
        const float least = head.v0.y > 0.0 ? 1.0 / head.v0.y : 0.0;
        float known = least;
        for (uint i = 0u, next; i < n; i = next) {
            const uint  l     = at + i;
            const EmTri r     = emissiveTris[l];
            const vec3  toC   = r.v0.xyz - P;
            const float d2    = max(dot(toC, toC), 1e-12);
            const vec3  dir   = toC * inversesqrt(d2);
            const float ratio = r.v0.w * inversesqrt(d2), cosN = dot(N, dir);
            next = i + 1u;
            if (grouped) {
                const bool  group = emIsGroup(r);
                const float off   = max(sqrt(d2) - r.v0.w, 0.0);
                if (group) next = uint(r.v2.x + 0.5);
                if (dot(N, toC) <= -emReach(r, N) || (group && r.emission.w < least * off * off)) continue;// all of it is under the horizon, or too weak
                if (group) {
                    float y = 0.0, takes;
                    vec3  e;
                    if (i == 0u || ratio <= kEmGroupWide) {
                        e = glowAsOne(r, l, n, P, N, takes);
                        y = dot(e, kGlowBright);
                    }
                    if (i == 0u) known = max(known, y * takes);
                    if (ratio > kEmGroupWide || ratio * ratio * y * takes > kEmGroupFine * max(known, gGlowSum)) {
                        next = i + 1u;// into it
                    } else if (glowAdd(e * takes, dir * y)) {
                        gGlowTri  = -1;
                        gGlowLamp = l;
                    }
                    continue;
                }
            }
            if (cosN <= -min(ratio, 1.0) || r.v2.w <= 0.0) continue;// all of it is under the horizon
            const uint first = uint(r.v2.x + 0.5), tris = max(uint(abs(r.v2.y) + 0.5), 1u);
            if (emIsBall(r)) {
                const float s2 = min(r.v2.z / (12.5663706 * d2), 1.0);// the sine of the half angle it is seen under, squared
                const vec3  e  = r.emission.rgb * (PI * s2);
                if (glowAdd(e * glowOver(cosN, sqrt(s2)), dir * dot(e, kGlowBright))) {
                    gGlowTri  = -1;
                    gGlowLamp = l;
                }
                continue;
            }
            // A lamp of few triangles among few lamps is no point even far off: its shape may be a sheet's.
            const float near = few ? (tris <= kGlowWhole ? 1.0 : step(kEmProxyMaxRatio, ratio)) : smoothstep(kEmProxyMaxRatio, 1.5 * kEmProxyMaxRatio, ratio);
            uvec2 whole = uvec2(first, tris);
            if (near < 1.0) {
                float shows;
                if (few) {
                    const float flat_ = length(r.v1.xyz);
                    shows = flat_ * emShownFlat(r, flat_ > 1e-12 ? dot(r.v1.xyz / flat_, -dir) : 0.0) + 0.25 * max(r.v2.z - flat_, 0.0);
                } else {
                    shows = emShownArea(emissiveTris[l + n], dir);
                }
                const vec3 e = r.emission.rgb * ((1.0 - near) * shows / max(d2, r.v0.w * r.v0.w));
                if (glowAdd(e * glowOver(cosN, clamp(ratio, 1e-4, 1.0)), dir * dot(e, kGlowBright))) {
                    gGlowTri  = -1;
                    gGlowLamp = l;
                }
            }
            if (near > 0.0) {
                if (tris > kGlowWhole && grouped) whole = uvec2(vec2(emissiveTris[l + n].v1.w, emissiveTris[l + n].emission.w) + 0.5);
                else if (tris > kGlowWhole && pictures != 0u) whole = glowParts((pictures >> 4u) + ((count + 1u) >> 1u), i);
                if (whole.y > 0u && whole.y <= kGlowWhole) glowTriangles(P, N, whole.x, whole.y, near);
                else glowPoints(P, N, first, first + tris - 1u, r.v1.w, r.v2.w, clamp(int(float(kGlowPoints) * ratio), kGlowPoints / 4, kGlowPoints), xi, near);
            }
        }
    }
    if (!(gGlowSum > 0.0 && gGlowSum < 1e30)) return false;
    if (gGlowTri >= 0) {
        aim = glowPoint(uint(gGlowTri), P, N, vec2(gGlowTurn, ray.y));
    } else if (gGlowLamp == kEmNoLight) {
        aim = gGlowAt;
    } else {
        EmPick pk;
        pk.N = N; pk.V = V; pk.a2 = 0.0; pk.f0 = 0.0;
        if (grouped) gGlowLamp = at + emLampOfGroup(pk, P, groups, gGlowLamp - at, gGlowTurn);// (of a group the ray goes to one lamp)
        // A lamp that is one point has its size and its shape in its shadows all the same. The shadow of a pipe under a strip light
        // is sharp one way and soft the other.
        const EmTri r = emissiveTris[gGlowLamp];
        aim  = r.v0.xyz;
        back = r.v0.w;
        if (emIsBall(r)) {
            const vec3  toC = aim - P, axis = normalize(toC);
            const vec3  t   = normalize(abs(axis.y) < 0.9 ? vec3(-axis.z, 0.0, axis.x) : vec3(0.0, axis.z, -axis.y));
            const float w   = sqrt(gGlowTurn * r.v2.z / 12.5663706), a = 6.2831853 * ray.y;
            aim += w * (cos(a) * t + sin(a) * cross(axis, t));
        } else {
            const uint first = uint(r.v2.x + 0.5), tris = max(uint(abs(r.v2.y) + 0.5), 1u);
            emPickEval(pk, P, first, first + tris - 1u, r.v1.w, r.v2.w, 0.0, 1.0, kGlowEdge, 0.0, vec3(0.0, ray.yz));
            if (gEmPickAt[kGlowEdge - 1].w > 0.0) {
                aim  = emPickAim(kGlowEdge, gGlowTurn);
                back = 0.0;
            }
        }
    }
    return true;
}

#ifdef GLOW_AT_HITS
// The same where a bounce ray lands (emissiveIrradiance), for a list too long for a table, of which a few samples by power find the
// lamp above them now and then.
vec3 glowAtHit(vec3 P, vec3 N, bool doShadows, inout uint seed) {
    vec3  aim;
    float back;
    if (!glowGather(P, N, N, vec2(rnd(seed), rnd(seed)), vec3(rnd(seed), rnd(seed), rnd(seed)), aim, back)) return vec3(0.0);
    const vec3  e = gGlowE * min(1.0, pc.fireflyClamp / max(max(gGlowE.r, max(gGlowE.g, gGlowE.b)), 1e-20)), from = P + N * SHADOW_EPS, to = aim - from;
    const float d = max(length(to), 1e-4), tMax = d - max(back, min(SHADOW_EPS + 1e-3 * d, 1e-2));
    return doShadows && tMax > 1e-3 && restirOccluded(from, to / d, tMax) ? vec3(0.0) : e;
}
#endif

#endif// FAST_GLOW_GLSL
