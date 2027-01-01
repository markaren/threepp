// A constrained Delaunay triangulation of points in the plane: put points in, ask for edges between them, read the
// triangles and the regions the edges part. Side tests are exact, so nearly flat triangles do not break it.

#ifndef THREEPP_SOFTMESHTRIANGULATION_HPP
#define THREEPP_SOFTMESHTRIANGULATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <utility>
#include <vector>

namespace threepp::softmesh::cut {

    struct P2 {
        double x = 0, y = 0;
    };

    namespace exact {

        inline void twoSum(double a, double b, double& s, double& e) {
            s = a + b;
            const double bb = s - a;
            e = (a - (s - bb)) + (b - bb);
        }

        // The sign of the sum of a few doubles, without rounding (Shewchuk 1997, grow-expansion).
        template<std::size_t N>
        int signOfSum(const std::array<double, N>& terms) {
            double e[N];
            int    n = 0;
            for (const double t : terms) {
                double q = t;
                int    k = 0;
                for (int i = 0; i < n; ++i) {
                    double s, r;
                    twoSum(q, e[i], s, r);
                    if (r != 0.0) e[k++] = r;
                    q = s;
                }
                e[k++] = q;
                n = k;
            }
            for (int i = n - 1; i >= 0; --i) {
                if (e[i] != 0.0) return e[i] > 0.0 ? 1 : -1;
            }
            return 0;
        }

        // +1: a, b, c turn left.
        inline int turn(const P2& a, const P2& b, const P2& c) {
            const double l = (a.x - c.x) * (b.y - c.y), r = (a.y - c.y) * (b.x - c.x), d = l - r;
            if (std::abs(d) > 4e-16 * (std::abs(l) + std::abs(r))) return d > 0.0 ? 1 : -1;
            std::array<double, 12> t{};
            int                    k = 0;
            const auto             add = [&](double p, double q, double s) {
                const double m = p * q;
                t[k++] = s * std::fma(p, q, -m);
                t[k++] = s * m;
            };
            add(a.x, b.y, 1); add(a.y, b.x, -1);
            add(b.x, c.y, 1); add(b.y, c.x, -1);
            add(c.x, a.y, 1); add(c.y, a.x, -1);
            return signOfSum(t);
        }

    }// namespace exact

    class Triangulation {

    public:
        struct Tri {
            int  v[3];                       // counterclockwise
            int  n[3]{-1, -1, -1};           // across the edge from v[i] to v[i + 1]
            bool fixed[3]{false, false, false};
            int  region = -1;
        };
        std::vector<P2>  points;
        std::vector<Tri> tris;

        // Everything put in later has to lie well inside this box.
        Triangulation(P2 lo, P2 hi) {
            const double w = std::max({hi.x - lo.x, hi.y - lo.y, 1e-9});
            const P2     c{(lo.x + hi.x) / 2, (lo.y + hi.y) / 2};
            points = {{c.x - 40 * w, c.y - 23 * w}, {c.x + 41 * w, c.y - 24 * w}, {c.x + w, c.y + 43 * w}};
            tris.push_back({{0, 1, 2}});
            at_ = {0, 0, 0};
        }

        [[nodiscard]] bool outer(int v) const { return v < 3; }

        // The number of the point; of the one that is there already, if there is one.
        int insert(const P2& p) {
            int t = last_ < static_cast<int>(tris.size()) ? last_ : 0;
            for (int guard = 0, turn = 0;; ++guard) {
                const Tri& T = tris[t];
                bool       moved = false;
                for (int k = 0; k < 3 && !moved; ++k) {
                    const int i = (k + turn) % 3;
                    if (exact::turn(points[T.v[i]], points[T.v[(i + 1) % 3]], p) < 0 && T.n[i] >= 0) {
                        t     = T.n[i];
                        moved = true;
                    }
                }
                turn = guard % 3;
                if (!moved || guard > 200000) break;
            }
            last_ = t;
            int on = -1;
            for (int i = 0; i < 3; ++i) {
                const P2& q = points[tris[t].v[i]];
                if (q.x == p.x && q.y == p.y) return tris[t].v[i];
                if (exact::turn(q, points[tris[t].v[(i + 1) % 3]], p) == 0) on = i;
            }
            const int v = static_cast<int>(points.size());
            points.push_back(p);
            at_.push_back(t);
            if (on >= 0) {
                splitEdge(t, on, v);
            } else {
                splitTri(t, v);
            }
            return v;
        }

        // Makes the straight line from a to b an edge, or a row of edges where points lie on it or it meets another.
        // `along` gets the points passed, a and b included.
        void connect(int a, int b, std::vector<int>* along = nullptr) {
            if (along) along->push_back(a);
            int guard = 0;
            while (a != b && ++guard < 10000) {
                a = connectOne(a, b);
                if (along) along->push_back(a);
            }
        }

        // Numbers the regions between the fixed edges; returns how many.
        int regions() {
            int              n = 0;
            std::vector<int> open;
            for (std::size_t s = 0; s < tris.size(); ++s) {
                if (tris[s].region >= 0) continue;
                tris[s].region = n;
                open.push_back(static_cast<int>(s));
                while (!open.empty()) {
                    const int t = open.back();
                    open.pop_back();
                    for (int i = 0; i < 3; ++i) {
                        const int o = tris[t].n[i];
                        if (o < 0 || tris[t].fixed[i] || tris[o].region >= 0) continue;
                        tris[o].region = n;
                        open.push_back(o);
                    }
                }
                ++n;
            }
            return n;
        }

        // The triangle to the left of the edge from a to b, or -1.
        [[nodiscard]] int leftOf(int a, int b) const {
            int found = -1;
            around(a, [&](int t, int i) {
                if (tris[t].v[(i + 1) % 3] == b) found = t;
                return found < 0;
            });
            return found;
        }

    private:
        std::vector<int> at_;// a triangle each point is a corner of
        int              last_ = 0, deep_ = 0;

        // Every triangle round v, as (triangle, which corner v is), counterclockwise, until fn returns false.
        template<class Fn>
        void around(int v, Fn&& fn) const {
            const int first = at_[v];
            int       t = first;
            do {
                const int i = corner(t, v);
                if (!fn(t, i)) return;
                t = tris[t].n[(i + 2) % 3];
            } while (t >= 0 && t != first);
            if (t >= 0) return;
            // an outer corner: the other way round as well
            t = tris[first].n[corner(first, v)];
            while (t >= 0) {
                const int i = corner(t, v);
                if (!fn(t, i)) return;
                t = tris[t].n[i];
            }
        }

        [[nodiscard]] int corner(int t, int v) const { return tris[t].v[0] == v ? 0 : tris[t].v[1] == v ? 1 : 2; }

        void link(int t, int i, int o, int from) {// t's edge i now borders o, where o used to border `from`
            tris[t].n[i] = o;
            if (o < 0) return;
            for (int& n : tris[o].n) {
                if (n == from) {
                    n = t;
                    return;
                }
            }
        }

        void splitTri(int t, int v) {
            const Tri T = tris[t];
            const int a = static_cast<int>(tris.size()), b = a + 1;
            tris.push_back({});
            tris.push_back({});
            const int id[3] = {t, a, b};
            for (int i = 0; i < 3; ++i) {
                Tri& N = tris[id[i]];
                N = Tri{{T.v[i], T.v[(i + 1) % 3], v}};
                N.n[1]     = id[(i + 1) % 3];
                N.n[2]     = id[(i + 2) % 3];
                N.fixed[0] = T.fixed[i];
            }
            for (int i = 0; i < 3; ++i) {
                link(id[i], 0, T.n[i], t);
                at_[T.v[i]] = id[i];
            }
            at_[v] = t;
            settle({{T.v[0], T.v[1]}, {T.v[1], T.v[2]}, {T.v[2], T.v[0]}});
        }

        void splitEdge(int t, int i, int v) {
            const Tri  T = tris[t];
            const int  o = T.n[i];
            const int  a = T.v[i], b = T.v[(i + 1) % 3], c = T.v[(i + 2) % 3];
            const bool f = T.fixed[i];
            const int  t2 = static_cast<int>(tris.size());
            tris.push_back({});
            // t = (a v c), t2 = (v b c)
            tris[t]  = Tri{{a, v, c}};
            tris[t2] = Tri{{v, b, c}};
            tris[t].fixed[0] = tris[t2].fixed[0] = f;
            tris[t].n[1]     = t2;
            tris[t2].n[2]    = t;
            tris[t].n[2]     = T.n[(i + 2) % 3];// c a: still t's
            tris[t].fixed[2] = T.fixed[(i + 2) % 3];
            link(t2, 1, T.n[(i + 1) % 3], t);
            tris[t2].fixed[1] = T.fixed[(i + 1) % 3];
            at_[a] = at_[v] = at_[c] = t;
            at_[b] = t2;
            if (o < 0) {
                settle({{c, a}, {b, c}});
                return;
            }
            const Tri O = tris[o];
            int       j = 0;
            while (O.v[j] != b) ++j;// O's edge b a
            const int d  = O.v[(j + 2) % 3];
            const int o2 = static_cast<int>(tris.size());
            tris.push_back({});
            // o = (b v d), o2 = (v a d)
            tris[o]  = Tri{{b, v, d}};
            tris[o2] = Tri{{v, a, d}};
            tris[o].fixed[0] = tris[o2].fixed[0] = f;
            tris[o].n[0]  = t2;
            tris[t2].n[0] = o;
            tris[o2].n[0] = t;
            tris[t].n[0]  = o2;
            tris[o].n[1]  = o2;
            tris[o2].n[2] = o;
            tris[o].n[2]     = O.n[(j + 2) % 3];// d b: still o's
            tris[o].fixed[2] = O.fixed[(j + 2) % 3];
            link(o2, 1, O.n[(j + 1) % 3], o);
            tris[o2].fixed[1] = O.fixed[(j + 1) % 3];
            at_[d] = o;
            settle({{c, a}, {b, c}, {d, b}, {a, d}});
        }

        // Turns t's edge i the other way in the quadrilateral of the two triangles on it. The new edge is t's edge 1.
        void flip(int t, int i) {
            const int o = tris[t].n[i];
            const Tri T = tris[t], O = tris[o];
            int       j = 0;
            while (O.n[j] != t || O.v[j] != T.v[(i + 1) % 3]) ++j;
            const int a = T.v[i], b = T.v[(i + 1) % 3], c = T.v[(i + 2) % 3], d = O.v[(j + 2) % 3];
            // t = (a d c), o = (d b c)
            tris[t] = Tri{{a, d, c}};
            tris[o] = Tri{{d, b, c}};
            tris[t].n[1] = o;
            tris[o].n[2] = t;
            tris[t].n[2]     = T.n[(i + 2) % 3];
            tris[t].fixed[2] = T.fixed[(i + 2) % 3];
            link(t, 0, O.n[(j + 1) % 3], o);
            tris[t].fixed[0] = O.fixed[(j + 1) % 3];
            tris[o].n[0]     = O.n[(j + 2) % 3];
            tris[o].fixed[0] = O.fixed[(j + 2) % 3];
            link(o, 1, T.n[(i + 1) % 3], t);
            tris[o].fixed[1] = T.fixed[(i + 1) % 3];
            at_[a] = at_[d] = at_[c] = t;
            at_[b] = o;
        }

        [[nodiscard]] bool inCircle(const P2& a, const P2& b, const P2& c, const P2& d) const {
            const double ax = a.x - d.x, ay = a.y - d.y, bx = b.x - d.x, by = b.y - d.y, cx = c.x - d.x, cy = c.y - d.y;
            const double aa = ax * ax + ay * ay, bb = bx * bx + by * by, cc = cx * cx + cy * cy;
            const double det = aa * (bx * cy - by * cx) - bb * (ax * cy - ay * cx) + cc * (ax * by - ay * bx);
            const double sum = aa * (std::abs(bx * cy) + std::abs(by * cx)) + bb * (std::abs(ax * cy) + std::abs(ay * cx)) + cc * (std::abs(ax * by) + std::abs(ay * bx));
            return det > 1e-13 * sum;
        }

        [[nodiscard]] bool convex(int t, int i) const {
            const int o = tris[t].n[i];
            if (o < 0) return false;
            const int a = tris[t].v[i], b = tris[t].v[(i + 1) % 3], c = tris[t].v[(i + 2) % 3];
            int       d = -1;
            for (const int v : tris[o].v) {
                if (v != a && v != b) d = v;
            }
            return exact::turn(points[c], points[a], points[d]) > 0 && exact::turn(points[d], points[b], points[c]) > 0;
        }

        // Flips what is not Delaunay, from these edges (each as its left triangle has it) outwards.
        void settle(std::vector<std::pair<int, int>> open) {
            for (int guard = 0; !open.empty() && guard < 100000; ++guard) {
                const auto [a, b] = open.back();
                open.pop_back();
                const int q = leftOf(a, b);
                if (q < 0) continue;
                const int k = corner(q, a), o = tris[q].n[k];
                if (o < 0 || tris[q].fixed[k]) continue;
                const int c = tris[q].v[(k + 2) % 3];
                int       d = -1;
                for (const int v : tris[o].v) {
                    if (v != a && v != b) d = v;
                }
                if (!inCircle(points[a], points[b], points[c], points[d]) || !convex(q, k)) continue;
                flip(q, k);
                open.insert(open.end(), {{a, d}, {d, b}, {b, c}, {c, a}});
            }
        }

        // One step of connect(): from a to b, or to the first point on the way.
        int connectOne(int a, int b) {
            int  t = -1, i = -1, next = -1;
            around(a, [&](int q, int k) {
                const int p = tris[q].v[(k + 1) % 3], r = tris[q].v[(k + 2) % 3];
                for (const int e : {p, r}) {
                    if (e == b) next = b;
                }
                if (next >= 0) return false;
                const int sp = exact::turn(points[a], points[b], points[p]), sr = exact::turn(points[a], points[b], points[r]);
                const auto ahead = [&](int e) {
                    return (points[e].x - points[a].x) * (points[b].x - points[a].x) + (points[e].y - points[a].y) * (points[b].y - points[a].y) > 0;
                };
                if (sp == 0 && ahead(p)) next = p;
                else if (sr == 0 && ahead(r)) next = r;
                else if (sp < 0 && sr > 0) t = q, i = (k + 1) % 3;// the line leaves through the edge p r
                return next < 0 && t < 0;
            });
            if (next >= 0) {
                fix(a, next);
                return next;
            }
            if (t < 0) return b;// cannot be
            // the edges in the way, as pairs of points
            std::deque<std::pair<int, int>> cross;
            int                             q = t, k = i;
            for (;;) {
                const int p = tris[q].v[k], r = tris[q].v[(k + 1) % 3];
                if (tris[q].fixed[k]) {// another fixed line: both get a point where they meet
                    const P2 &A = points[a], &B = points[b], &C = points[p], &D = points[r];
                    const double den = (B.x - A.x) * (D.y - C.y) - (B.y - A.y) * (D.x - C.x);
                    const double s   = ((C.x - A.x) * (D.y - C.y) - (C.y - A.y) * (D.x - C.x)) / den;
                    const P2     X{A.x + (B.x - A.x) * s, A.y + (B.y - A.y) * s};
                    // Rounded, it may lie a hair beside the line, outside the triangles it is to split. Then it is so close to
                    // one end of it that the two meet there.
                    const P2&  E = points[tris[q].v[(k + 2) % 3]];
                    const int  o = tris[q].n[k];
                    const auto fits = [&](const P2& e) { return exact::turn(C, X, e) * exact::turn(C, D, e) > 0 && exact::turn(X, D, e) * exact::turn(C, D, e) > 0; };
                    bool       room = fits(E);
                    for (const int v : tris[o].v) {
                        if (v != p && v != r) room = room && fits(points[v]);
                    }
                    if (!room) {
                        const auto far = [&](const P2& e) { return (X.x - e.x) * (X.x - e.x) + (X.y - e.y) * (X.y - e.y); };
                        const int  w = far(C) < far(D) ? p : r;
                        if (++deep_ > 40) {// it goes round in circles: leave it out
                            --deep_;
                            ++given;
                            return b;
                        }
                        for (int guard = 0; a != w && guard < 1000; ++guard) a = connectOne(a, w);
                        --deep_;
                        return w;
                    }
                    const int v = static_cast<int>(points.size());
                    points.push_back(X);
                    at_.push_back(q);
                    splitEdge(q, k, v);
                    ++met;
                    int c = a;
                    if (++deep_ > 40) {
                        --deep_;
                        ++given;
                        return b;
                    }
                    for (int guard = 0; c != v && guard < 1000; ++guard) c = connectOne(c, v);
                    --deep_;
                    return v;
                }
                cross.emplace_back(p, r);
                const int o = tris[q].n[k];
                int       j = 0;
                while (tris[o].v[j] == p || tris[o].v[j] == r) ++j;
                const int d = tris[o].v[j];
                if (d == b) break;
                const int s = exact::turn(points[a], points[b], points[d]);
                if (s == 0) {// a point on the line: as far as that
                    b = d;
                    break;
                }
                q = o;
                // o = (r p d) in some rotation: p is on the right, r on the left
                k = s > 0 ? corner(o, p) : corner(o, d);
            }
            std::vector<std::pair<int, int>> made;
            for (int guard = 0; !cross.empty() && guard < 100000; ++guard) {
                const auto [p, r] = cross.front();
                cross.pop_front();
                const int e = leftOf(p, r);
                const int c = corner(e, p);
                if (!convex(e, c)) {
                    cross.emplace_back(p, r);
                    continue;
                }
                flip(e, c);
                const int u = tris[e].v[1], w = tris[e].v[2];// the new edge
                const int su = exact::turn(points[a], points[b], points[u]), sw = exact::turn(points[a], points[b], points[w]);
                if (su * sw < 0 && u != a && u != b && w != a && w != b) {
                    cross.emplace_back(su < 0 ? u : w, su < 0 ? w : u);
                } else {
                    made.emplace_back(u, w);
                }
            }
            fix(a, b);
            settle(std::move(made));
            return b;
        }

        void fix(int a, int b) {
            for (const auto& [u, w] : {std::pair{a, b}, std::pair{b, a}}) {
                const int t = leftOf(u, w);
                if (t >= 0) tris[t].fixed[corner(t, u)] = true;
            }
        }

    public:
        int met   = 0;// fixed lines that crossed another
        int given = 0;// and those given up
    };

}// namespace threepp::softmesh::cut

#endif//THREEPP_SOFTMESHTRIANGULATION_HPP
