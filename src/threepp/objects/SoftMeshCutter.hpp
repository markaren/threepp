// What parts a SoftMesh where a blade has gone, while it is being simulated.
//
// Every cell of the cage is filled with 4 x 4 x 4 samples, and a link joins each sample to its neighbours. Where the
// blade has gone is kept as a sheet in the body's undeformed shape. A link the sheet crosses is cut. A cell whose
// samples have come apart is there once for every group that still hangs together: a full, well shaped cell each time,
// with its share of the weight. Cells share their corners where a link still joins them (virtual node algorithm,
// Molino 2004; connectivity on a finer grid of links, Dick 2011 and Wu 2011).
//
// What is drawn is not the cells: the skin is split along the sheet, and the outline that gives is filled with a piece
// of the sheet, once for each side. So a face is as smooth as the way the blade went.
//
// It reads where the nodes are from Impl::x and leaves the new cage, the surface and the contact points in the Impl.

#ifndef THREEPP_SOFTMESHCUTTER_HPP
#define THREEPP_SOFTMESHCUTTER_HPP

#include "SoftMeshModel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace threepp::softmesh::cut {

    struct V3 {
        double x = 0, y = 0, z = 0;
        double& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
        double  operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    };
    inline V3     operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    inline V3     operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    inline V3     operator-(const V3& a) { return {-a.x, -a.y, -a.z}; }
    inline V3     operator*(const V3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
    inline V3&    operator+=(V3& a, const V3& b) { return a = a + b; }
    inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline V3     cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    inline double length(const V3& a) { return std::sqrt(dot(a, a)); }
    inline V3     unit(const V3& a) {
        const double l = length(a);
        return l > 1e-300 ? a * (1 / l) : V3{};
    }

    // A blade as it stands at one moment.
    struct Blade {
        V3     a, b;   // its edge, from end to end
        V3     back;   // unit: towards the spine
        double height = .08;
        double half   = .001;// half its thickness
        double slope  = .2;  // how fast it gets that thick behind the edge
    };

    // A cell of the cage, and the samples of it that still hang together.
    struct Group {
        int           cell = 0;
        std::uint64_t mask = 0;
        std::uint32_t node[8]{};
        int           part = 0;
    };

    struct Vert {
        V3            X;         // at rest
        V3            N;         // at rest
        float         u = 0, v = 0;
        float         r = 1, g = 1, b = 1;
        int           topo  = -1;// the same for what is one point
        int           sheet = -1;// on a cut face: which
        int           twin  = -1;// on a cut face: the same place on the other side
        signed char   side  = 0; // on a cut face: the side of the sheet its flesh is on
        unsigned char inner = 0; // 1: what a blade laid bare
    };
    struct Tri {
        int           v[3]{};
        int           part  = 0;
        unsigned char inner = 0;
    };

    // The way of a blade through one part, at rest: nu places along the edge, a row for every step it took.
    struct Sheet {
        int                 nu = 0, rows = 0;
        int                 part = 0;// the part it came into
        int                 blade = 0;
        std::vector<V3>     p;
        std::vector<char>   ok;
        std::vector<char>   owner;   // by number: that part, and the pieces made of it since
        bool                open = true;  // the surface is kept as it was without it, and split anew as it grows
        bool                asleep = false;// open, but its blade is out of it: it goes on when one comes back into the slit
        bool                turned = false;// its blade came back the other way round: b is where a was
        bool                past = false;// its last rows are beyond the flesh
        // Laid out flat: a place is `wide` metres from the next one along the edge, and S metres on the way it went.
        double              wide = 0;
        double              first = 0;// where the first place is along the edge, in metres from the middle of the blade, now
        std::vector<char>   on;       // by place: whether the blade was there when the last row was made
        std::vector<double> S;
        struct Cross {
            double t = 0;// from the end that comes first (by place)
            double u = 0, v = 0;
            bool   firstPlus = false;
            int    hits = 0, chords = 0;
            int    id[2]{-1, -1};// the points made of it: plus side, minus side
            V3     X;
            Cross* same = nullptr;// one so close to this that the two are one point
            Cross* root() { return same ? same->root() : this; }
        };
        std::unordered_map<int, Cross> cross;// by edge of the surface
        std::vector<int>               hit;  // triangles with an edge it crosses
        // what it makes of them: a vertex >= 0 is one of the surface as it was, the others are ~ their place in v
        std::vector<Vert> v;
        std::vector<Tri>  t;
        std::vector<V3>   n;      // by v: square to the sheet there, for those on it
        int               odd = 0;// places where the outline did not close by itself
    };

    struct Check {
        int    parts = 0, groups = 0, nodes = 0, tets = 0, tris = 0, innerTris = 0;
        int    openEdges = 0;// of the surface: 0 = every piece is closed
        int    mixed     = 0;// triangles whose corners hang on different pieces
        int    untied    = 0;// triangles that hang on nothing
        int    odd       = 0;
        int    aslant    = 0;
        int    shells    = 0;// pieces of the surface, and those smaller than half a cell
        int    specks    = 0;
        int    unlike    = 0;// pieces of the cage that have none of them, or more than one
        double mass = 0, volume = 0;// by the cage, by the surface (m^3)
        std::vector<double> partMass, partVolume;
    };

    // What it knows of the body. All of it can be copied.
    struct State {
        std::vector<Vert>  verts;// the surface
        std::vector<Tri>   tris;
        std::vector<Group> groups;
        std::vector<Sheet> sheets;
        double             h = 0, q = 0;// a cell, and from sample to sample (m)
        struct Cell {
            int           g[3]{};
            std::uint64_t inside = 0;
            std::uint64_t cut[3]{};// the link from a sample to the next along x, y, z
            bool          torn = false;
            float         volume[5]{}, firm[5]{}, z[8]{};
            std::array<F4, 15> inverse;
            std::uint8_t  corner[5][4]{};
            std::vector<int> groups;
        };
        struct Box {
            V3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            void add(const V3& p) {
                for (int i = 0; i < 3; ++i) lo[i] = std::min(lo[i], p[i]), hi[i] = std::max(hi[i], p[i]);
            }
            [[nodiscard]] bool has(const V3& p, double r = 0) const { return p.x >= lo.x - r && p.y >= lo.y - r && p.z >= lo.z - r && p.x <= hi.x + r && p.y <= hi.y + r && p.z <= hi.z + r; }
            [[nodiscard]] bool meets(const Box& b) const { return lo.x <= b.hi.x && lo.y <= b.hi.y && lo.z <= b.hi.z && b.lo.x <= hi.x && b.lo.y <= hi.y && b.lo.z <= hi.z; }
        };
        struct Edge {
            int a = 0, b = 0;// vertices; a comes first by place
            int t[2]{-1, -1};
        };
        // Where a place in the world is in the body at rest.
        struct Found {
            int    group = -1;
            V3     X;
            V3     M[3];// rows: rest per world
            double z = 0;
            [[nodiscard]] V3 along(const V3& d) const { return {dot(M[0], d), dot(M[1], d), dot(M[2], d)}; }
        };
        struct NearSheet {
            int    sheet = 0, point = 0;
            double d2 = 0;
        };
        struct Aslant {
            int  a = 0, b = 0;// samples
            bool neck = false;// the surface is in one there
        };

        V3                       o_;
        int                      n_[3]{};
        std::vector<Cell>        cells_;
        std::vector<int>         cellAt_;
        std::array<std::array<std::uint8_t, 64>, 8> nearest_{};// samples by their distance from each corner
        std::vector<Aslant>      aslant_;// samples joined aslant, where a cut left one nothing else to hang on
        bool                     dropped_ = false;// samples that went with a neighbour, since the last settle()
        std::function<Vector2(const Vector3&)> uvOf_;
        std::vector<float>       still_; // of each node: how far outside the surface it lies, without the cuts being made

        // The surface before the sheets that are open.
        std::vector<Vert> base_;
        std::vector<Tri>  baseTris_;
        int               basePoints_ = 0, points_ = 0;
        bool              prepared_   = false;
        std::vector<Edge> edges_;
        std::vector<int>  triEdge_;
        std::vector<Box>  baseBox_;
        std::vector<int>  aroundStart_, around_;// triangles by point
        std::vector<int>  hitBy_;               // triangles: the sheet that splits it, or -1
        std::vector<unsigned> stamp_;
        unsigned          mark_ = 0;
        std::vector<int>  sampleOf_;// by point: the sample it is tied to
        std::vector<V3>   probeOf_; // by point: a place in the flesh right beside it
        // The surface from before the last sheets that were closed: what it was split by then, and how it was.
        struct Before {
            std::vector<int>  sheets;
            std::vector<Vert> verts;
            std::vector<Tri>  tris;
            int               points = 0;
            std::vector<int>  sampleOf;
            std::vector<V3>   probeOf;
        };
        std::vector<Before> before_;

        // By cell, two more on every side.
        std::vector<std::vector<std::pair<int, int>>> sheetNear_;
        std::vector<std::vector<int>>                 triNear_, pointNear_;
        std::vector<char>                             fresh_;// a sheet grew there
        std::vector<int>                              freshList_;
        std::vector<std::vector<NearSheet>>           cornerNear_;// by corner of the cage

        // Groups by place, now.
        std::vector<Box> reach_, partReach_;
        std::vector<int> gridStart_, grid_;
        V3               gridLo_;
        int              gridN_[3]{};

        int  linksCut_ = 0;
        bool woke_     = false;// a blade came back to its cut in this step
        std::vector<std::pair<int, int>> bridge_;// samples the surface holds together, where links are cut
    };

    class Cutter: State {

    public:
        // Takes what `body` has of a cage and a geometry.
        Cutter(SoftMesh& body, SoftMesh::Impl& model, const std::function<Vector2(const Vector3&)>& uvOf);
        Cutter(const Cutter& other, SoftMesh::Impl& model): State(other), m_(model) {}

        // The blades go through the body over a step: parts what their edges pass. `moves` says how each part will move
        // meanwhile. True if the cage or the surface is not what it was.
        bool cut(const std::vector<BladeData>& blades, const std::vector<Move>& moves);

        // Whether a blade is in a cut, and whether one comes within `far` of the body (or is in a cut).
        [[nodiscard]] bool busy() const;
        [[nodiscard]] bool reaches(const std::vector<BladeData>& blades, double far) const;

        // The surface, as triangles of `verts`, for dress().
        [[nodiscard]] const std::vector<Vert>& vertices() const { return verts; }
        [[nodiscard]] const std::vector<Tri>&  triangles() const { return tris; }

        // For tests.
        [[nodiscard]] Check check() const;

    private:
        SoftMesh::Impl& m_;

        [[nodiscard]] int slot(int x, int y, int z) const { return x < -2 || y < -2 || z < -2 || x > n_[0] + 1 || y > n_[1] + 1 || z > n_[2] + 1 ? -1 : (x + 2) + (n_[0] + 4) * ((y + 2) + (n_[1] + 4) * (z + 2)); }
        [[nodiscard]] int cellAt(int x, int y, int z) const { return x < 0 || y < 0 || z < 0 || x >= n_[0] || y >= n_[1] || z >= n_[2] ? -1 : cellAt_[x + n_[0] * (y + n_[1] * z)]; }
        [[nodiscard]] V3  corner(const Cell& c) const { return o_ + V3{double(c.g[0]), double(c.g[1]), double(c.g[2])} * h; }
        [[nodiscard]] V3  place(int sample) const;
        [[nodiscard]] int groupOf(int sample) const;
        [[nodiscard]] bool there(int sample) const { return cells_[sample >> 6].inside >> (sample & 63) & 1; }
        void              cellRange(const Box& b, int lo[3], int hi[3]) const;

        [[nodiscard]] V3     warp(const Group& g, const V3& at, V3* J = nullptr) const;
        bool                 unwarp(const Group& g, const V3& world, V3& at, V3 M[3]) const;
        [[nodiscard]] double weigh(const Group& g, const V3& at, bool still) const;
        bool                 find(const V3& world, const std::vector<char>& parts, Found& out) const;
        void                 deform();
        void                 refresh();

        [[nodiscard]] bool quad(const Sheet& s, int i, int r) const;
        void               corners(const Sheet& s, int tri, int id[3]) const;
        [[nodiscard]] Box  bounds(const Sheet& s, int tri) const;
        [[nodiscard]] V3   sheetPoint(const Sheet& s, double u, double v) const;
        [[nodiscard]] double way(const Sheet& s, double u, double v) const;// its S there
        void               unflat(const Sheet& s, double x, double S, double& u, double& v) const;
        [[nodiscard]] V3   gridNormal(const Sheet& s, int i, int r, int reach) const;
        [[nodiscard]] V3   sheetNormal(const Sheet& s, double u, double v) const;
        bool               crosses(const Sheet& s, int tri, const V3& a, const V3& b, double& t, double& u, double& v, bool& aPlus) const;
        [[nodiscard]] bool blocked(V3 a, V3 b, const std::vector<char>& use, int only = -1, int except = -1) const;
        // A place in the flesh right under one of its surface, or false where it is too thin for that.
        bool               under(const V3& on, const V3& in, double depth, const std::vector<char>& use, int own, V3& probe) const;
        [[nodiscard]] int  tie(const V3& probe, const std::vector<char>& use) const;
        [[nodiscard]] std::vector<char> sheetsOf(int part) const;
        // The first of the surface of a part that lies along dir from X: how far (or 1e30), whether that is the way out, and how
        // squarely dir goes through it: 1 is straight, 0 along it.
        struct Ahead {
            double far   = 1e30;
            bool   out   = false;
            double slope = 0;
        };
        [[nodiscard]] Ahead ahead(const V3& X, const V3& dir, int part, double most) const;
        struct Where {
            bool  in      = false;// in the flesh
            bool  through = false;// not now, but on the way here
            Ahead ahead;
        };
        // z: how far outside the surface it is, by the cage. Well inside that is good enough.
        [[nodiscard]] Where where(const V3& X, double z, const V3& dir, const V3& went, int part) const;

        // A sheet goes on, or a new one begins in a part, along the way from `was` to `now` as that part sees it.
        bool follow(int si, const Blade& was, const Blade& now, const Move& move);
        bool enter(int part, int blade, const Blade& was, const Blade& now, const Move& move);
        enum class Slit { none, goesOn, cutThrough };// what a blade comes into: flesh, a slit that it can deepen, or a gap
        Slit wake(int part, int blade, const Blade& at);
        bool reopen(int si, int part);
        void lay(int si, int part);
        [[nodiscard]] Before now() const;
        [[nodiscard]] Blade held(int si, Blade b) const;
        // Whether the blade is out of what it was cutting.
        [[nodiscard]] bool left(const Sheet& s, const Blade& b) const;
        void lift();
        static void close(Sheet& s);
        void publish();
        void prepare();
        void refine();
        bool track(int si, const Blade& was, const Blade& now);
        void sweep(int si, int r, int i);
        void strip(int si, int r, int i);
        void cutLinks(int si, int r, int i);
        void cutEdges(int si, int r, int i);
        void nearby(int si, int r);
        void rebuild();
        void               bridges();
        [[nodiscard]] bool parted(const Aslant& a) const;
        [[nodiscard]] bool loose() const;
        void margins();
        void fill(int si);
        void               part(Sheet& s, int first, int last);
        void settle();
        void gather(bool sorted = true);
    };

}// namespace threepp::softmesh::cut

#endif//THREEPP_SOFTMESHCUTTER_HPP
