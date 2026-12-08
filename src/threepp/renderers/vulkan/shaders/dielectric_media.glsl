#ifndef DIELECTRIC_MEDIA_GLSL
#define DIELECTRIC_MEDIA_GLSL

// ── The media a ray is inside ───────────────────────────────────────────────
// The path tracer's paths (path_trace.comp) and the deferred shade's traces through glass (deferred_shade_40 and _50)
// keep a short stack, the innermost last: each the instance whose front face the ray came in through, with its ior and
// its Beer-Lambert. A surface between two dielectrics bends by the ratio of their iors (a glass's water meets the
// glass at 1.333 to 1.5, where the glass met air); a surface met while a medium entered after it is the innermost lies
// inside that one and is no interface at all: the ray goes straight through it and forgets that medium. So a liquid
// modelled a little into its vessel's wall (the way a liquid is modelled to touch its glass) meets the glass where the
// glass is, with no air between, and is entered and left by the glass's own faces. Taking every surface for one
// between air and its material, the film of air such a model leaves (or its overlap's faces) trapped the light inside
// the liquid by total internal reflection: water in a glass traced black where it met the glass, and in the deferred
// shade the water seen through its glass was bent at every face of the overlap and read as crumpled frost.

const int kMedia = 4;
struct Media {
    int   n;
    int   id[kMedia];
    float ior[kMedia];
    vec3  att[kMedia];
    float dist[kMedia];
};
// Crossing a dielectric's surface: the iors on the side the ray comes from (n1) and the side it goes to (n2), and
// what the crossing does to the media (push: entering; remove: the entry it leaves, -1 none). falseFace: the surface
// lies inside a medium entered after its own, and is no interface.
struct MediaCross {
    float n1, n2;
    bool  push, falseFace;
    int   remove;
};
MediaCross mediaCross(Media m, int id, float ior, bool entering) {
    MediaCross  c;
    c.push      = false;
    c.falseFace = false;
    c.remove    = -1;
    const float cur = m.n > 0 ? m.ior[max(m.n - 1, 0)] : 1.0;// the index clamped: folded to -1 it is invalid SPIR-V
    if (entering) {
        c.n1   = cur;
        c.n2   = ior;
        c.push = true;
        return c;
    }
    int k = -1;
    for (int j = m.n - 1; j >= 0; --j)
        if (m.id[j] == id) {
            k = j;
            break;
        }
    if (k < 0) {// leaving one it never entered (the camera inside it): to what surrounds it
        c.n1 = ior;
        c.n2 = cur;
    } else if (k == m.n - 1) {
        c.n1     = ior;
        c.n2     = k > 0 ? m.ior[max(k - 1, 0)] : 1.0;
        c.remove = k;
    } else {
        c.n1        = cur;
        c.n2        = cur;
        c.falseFace = true;
        c.remove    = k;
    }
    return c;
}
void mediaApply(inout Media m, MediaCross c, int id, float ior, vec3 att, float dist) {
    if (c.remove >= 0) {
        for (int j = c.remove; j + 1 < m.n; ++j) {
            m.id[j]   = m.id[j + 1];
            m.ior[j]  = m.ior[j + 1];
            m.att[j]  = m.att[j + 1];
            m.dist[j] = m.dist[j + 1];
        }
        m.n -= 1;
    }
    if (c.push) {
        if (m.n == kMedia) {// deeper than the stack: the outermost is forgotten
            for (int j = 0; j + 1 < kMedia; ++j) {
                m.id[j]   = m.id[j + 1];
                m.ior[j]  = m.ior[j + 1];
                m.att[j]  = m.att[j + 1];
                m.dist[j] = m.dist[j + 1];
            }
            m.n -= 1;
        }
        m.id[m.n]   = id;
        m.ior[m.n]  = ior;
        m.att[m.n]  = att;
        m.dist[m.n] = dist;
        m.n += 1;
    }
}
// The Fresnel ior and the refraction's eta for a crossing: the material's own against air (as a lone dielectric
// always was), the two media's ratio between two.
void mediaIors(MediaCross c, float ior, out float fIor, out float eta) {
    eta  = c.n1 / c.n2;
    fIor = (c.n1 == 1.0 || c.n2 == 1.0) ? ior : max(c.n1, c.n2) / min(c.n1, c.n2);
}

#endif
