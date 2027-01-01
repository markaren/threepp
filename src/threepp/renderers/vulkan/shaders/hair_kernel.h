// How a strand of Hair moves and is drawn (objects/Hair.hpp), written once: hair.comp includes this file as GLSL, and
// Hair.cpp includes it inside a struct as C++, for the renderers that have no compute. Only what both languages share is
// used: int, float, vec3, vec4, and literals with an f.
//
// A strand is walked once from its root to its tip with the three points at hand that a ribbon needs: nothing is stored
// but what has to last until the next frame.
//
// Whoever includes it has these ready:
//   hrRest(n), hrNormal(n)            point n as it was combed: where (m), and the way out of the hair
//   hrBone(n, j), hrWeight(n, j)      its four bones and their weights
//   hrNow(b, r), hrWas(b, r)          row r of bone b's matrix, now and at the last step
//   hrThread(i)                       strand i: its radius, how it is turned to the light, how stiff it is to others
//   hrOff(n), hrSpeed(n), hrLead(n)   the point's own: how far off its bones it is, how fast that changes, and how fast
//                                     the bones moved it at the last step
//   hrKeep(n, off, speed, lead)       writes them
//   hrBall(j)                         a ball: its centre and its radius
//   hrPut(v, place, normal)           writes vertex v
//   F                                 the frame (HairModel.hpp: Frame)

vec3 hrCarried(int n, vec3 p, float w) {
    vec4 x = vec4(0.0f, 0.0f, 0.0f, 0.0f), y = x, z = x;
    for (int j = 0; j < 4; ++j) {
        float s = hrWeight(n, j);
        if (s > 0.0f) {
            int b = hrBone(n, j);
            x = x + hrNow(b, 0) * s;
            y = y + hrNow(b, 1) * s;
            z = z + hrNow(b, 2) * s;
        }
    }
    vec4 q = vec4(p.x, p.y, p.z, w);
    return vec3(dot(x, q), dot(y, q), dot(z, q));
}

vec3 hrCarriedBefore(int n, vec3 p) {
    vec4 x = vec4(0.0f, 0.0f, 0.0f, 0.0f), y = x, z = x;
    for (int j = 0; j < 4; ++j) {
        float s = hrWeight(n, j);
        if (s > 0.0f) {
            int b = hrBone(n, j);
            x = x + hrWas(b, 0) * s;
            y = y + hrWas(b, 1) * s;
            z = z + hrWas(b, 2) * s;
        }
    }
    vec4 q = vec4(p.x, p.y, p.z, 1.0f);
    return vec3(dot(x, q), dot(y, q), dot(z, q));
}

vec3 hrUnit(vec3 v) { return v * (1.0f / max(length(v), 1.0e-9f)); }

// Point n, `e` of the way to the tip: how far off `at`, where its bones have it, it is. They had it at `was`.
vec3 hrSwung(int n, float e, vec3 at, vec3 was, float own, bool fresh) {
    vec3 off = hrOff(n);
    if (F.steps == 0) return fresh ? vec3(0.0f, 0.0f, 0.0f) : off;
    vec3 lead = (at - was) * (1.0f / F.dt), speed = hrSpeed(n);
    if (fresh) {
        lead  = vec3(0.0f, 0.0f, 0.0f);
        off   = lead;
        speed = lead;
    } else {
        // Its bones set off: it stays behind, less so near the root
        vec3  jolt = lead - hrLead(n);
        float l    = length(jolt);
        speed      = speed - jolt * (min(l, 0.6f) / max(l, 1.0e-6f) * smoothstep(0.0f, 0.25f, e));
        float stiff = (F.root + (F.tip - F.root) * sqrt(e)) * own;
        vec3  air   = vec3(sin(F.time * 1.7f + at.y * 21.0f) + 0.6f * sin(F.time * 3.9f + at.x * 34.0f),
                           0.35f * sin(F.time * 2.3f + at.z * 27.0f),
                           sin(F.time * 1.3f + at.y * 17.0f + 2.0f) + 0.6f * sin(F.time * 3.1f + at.z * 31.0f)) * (F.breeze * e * own);
        float h = F.dt / float(F.steps), rest = exp(-F.damping * h);
        for (int s = 0; s < F.steps; ++s) {
            speed = (speed + (air - off * (stiff * stiff)) * h) * rest;
            off   = off + speed * h;
        }
        // It goes the easier the less far off it is, and no further than it may
        float cap = F.reach * e + 1.0e-5f;
        l         = length(off);
        if (l > cap * 0.5f) {
            float f = cap * (0.5f + 0.5f * (1.0f - exp(-(l / cap - 0.5f) * 2.0f))) / l;
            off     = off * f;
            speed   = speed * f;
        }
    }
    hrKeep(n, off, speed, lead);
    return off;
}

// The two vertices at point k of strand i, which is at x, between a and b. `normal`: the way out of the hair.
void hrRibbon(int i, int k, vec3 a, vec3 x, vec3 b, vec3 normal, vec4 thread) {
    vec3  along = hrUnit(b - a), view = vec3(F.eye.x, F.eye.y, F.eye.z);
    float away  = 1.0f;
    if (F.eye.w > 0.0f) {
        view = view - x;
        away = max(length(view), 1.0e-6f);
        view = view * (1.0f / away);
    }
    vec3  side = cross(along, view);
    float l    = length(side);
    side       = l > 1.0e-4f ? side * (1.0f / l) : hrUnit(cross(along, vec3(0.3f, 0.9f, 0.2f)));

    // Thin at the root, thinner at the tip
    float e      = float(k) / float(F.points - 1);
    float radius = thread.x * F.scale * F.width * (min(1.0f, (1.0f - e) / 0.30f) * 0.85f + 0.15f) * (min(1.0f, e / 0.10f) * 0.6f + 0.4f);
    // Thinner than can be drawn: as many of them, at the least width, as cover the same. Each goes thin before it goes.
    float least = F.least * F.pixel * away * 0.5f;
    if (radius < least) {
        float share = radius / least, edge = 0.12f * (1.0f - share) * share;
        radius      = least * clamp(0.5f + 0.5f * (share - (float(i) + 0.5f) / float(F.count)) / edge, 0.0f, 1.0f);
    }

    // Lit as the surface of the hair is, each strand turned a little its own way, and never from behind
    vec3 n = normal + side * (thread.y * F.spread);
    n      = hrUnit(n - along * dot(n, along));
    float facing = dot(n, view);
    if (facing < 0.12f) n = hrUnit(n + view * (0.12f - facing));

    vec3 m = vec3(F.across[0].x * n.x + F.across[0].y * n.y + F.across[0].z * n.z,
                  F.across[1].x * n.x + F.across[1].y * n.y + F.across[1].z * n.z,
                  F.across[2].x * n.x + F.across[2].y * n.y + F.across[2].z * n.z);
    m      = hrUnit(m);
    for (int s = 0; s < 2; ++s) {
        vec3 p = x + side * (s == 0 ? -radius : radius);
        vec4 q = vec4(p.x, p.y, p.z, 1.0f);
        hrPut(2 * (i * F.points + k) + s, vec3(dot(F.local[0], q), dot(F.local[1], q), dot(F.local[2], q)), m);
    }
}

void hrStrand(int i) {
    vec4 thread = hrThread(i);
    bool sways = F.reach > 0.0f, fresh = i >= F.awake;
    vec3 a = vec3(0.0f, 0.0f, 0.0f), b = a, outward = a, restBefore = a;// the two points before this one, and what goes with the last
    for (int k = 0; k <= F.points; ++k) {
        vec3 c = b, normal = outward;
        if (k < F.points) {
            int  n    = i * F.points + k;
            vec3 rest = hrRest(n);
            c         = hrCarried(n, rest, 1.0f);
            normal    = hrUnit(hrCarried(n, hrNormal(n), 0.0f));
            if (sways) {
                vec3 was = F.steps > 0 ? hrCarriedBefore(n, rest) : c;
                if (k == 0) {
                    if (length(c - was) > 0.5f + 10.0f * F.dt) fresh = true;// the bones were put somewhere else
                } else {
                    vec3  at   = c, off = hrSwung(n, float(k) / float(F.points - 1), at, was, thread.z, fresh);
                    float deep = dot(off, normal);
                    c          = at + off;
                    if (deep < -F.press) c = c - normal * (deep + F.press);
                    for (int j = 0; j < F.balls; ++j) {
                        vec4  ball = hrBall(j);
                        vec3  r    = c - vec3(ball.x, ball.y, ball.z);
                        float l    = length(r);
                        if (l < ball.w) c = c + r * ((ball.w - l) / max(l, 1.0e-6f));
                    }
                    vec3 d = c - b;
                    c      = b + d * (length(rest - restBefore) * F.scale / max(length(d), 1.0e-7f));
                }
            }
            restBefore = rest;
        }
        if (k > 0) hrRibbon(i, k - 1, k > 1 ? a : b, b, c, outward, thread);
        a       = b;
        b       = c;
        outward = normal;
    }
}
