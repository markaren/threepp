// Solids for machinery: turned parts, bent tube, lofts, plates and folded panels, collected by material.
//
// A Solid is a closed mesh of polygons. Edges sharper than a few degrees can be broken with a bevel whose
// normals run from one face to the other, so that a single strip of faces reads as a rounded edge.
// Lengths are metres.

#ifndef THREEPP_VEHICLE_BODYKIT_HPP
#define THREEPP_VEHICLE_BODYKIT_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace threepp::vehicle::build {

    using Path = std::vector<Vector3>;
    using Outline = std::vector<Vector2>;

    inline Vector3 crossed(const Vector3& a, const Vector3& b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) {
        const float l = v.length();
        return l > 1e-9f ? v * (1.f / l) : otherwise;
    }
    inline Vector3 between(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }

    struct Solid {

        std::vector<Vector3> points;
        std::vector<std::vector<int>> faces;// counter-clockwise from outside
        std::vector<int> tags;              // one for each face, where they are not all alike

        [[nodiscard]] Solid moved(const Matrix4& m) const;
        [[nodiscard]] Solid moved(const Vector3& by) const;
        // The other side's twin: x to -x.
        [[nodiscard]] Solid mirrored() const;
        // With its faces outwards, whichever way round it was made.
        [[nodiscard]] Solid oriented() const;
    };

    // --- frames

    Matrix4 at(const Vector3& position);
    // At `position`, with y along `axis`, and z as near to `front` as that allows.
    Matrix4 along(const Vector3& position, const Vector3& axis, const Vector3& front = {0.f, 0.f, 1.f});
    Matrix4 turned(const Vector3& axis, float radians, const Vector3& about = {});

    // --- both sides of a car at once

    inline Vector3 other(const Vector3& p) { return {-p.x, p.y, p.z}; }
    // From the left end over the middle to the right one.
    Path across(const Path& left);
    // Rows that begin at x = 0, made whole.
    std::vector<Path> whole(const std::vector<Path>& half);

    // --- outlines

    Outline circle(float radius, int sides);
    Outline roundedRect(float width, float height, float radius, int steps = 3);

    // --- solids

    Solid box(const Vector3& centre, const Vector3& size);
    // The profile, points of (radius, y), turned about y. `ring` joins its ends: for a rim or a tyre.
    Solid revolved(const Outline& profile, int sides, bool ring = false);
    // About y, from y0 to y1.
    Solid cylinder(float radius, float y0, float y1, int sides = 20);
    // Sections of the same number of points, joined one to the next.
    Solid loft(const std::vector<Path>& sections, bool ring = false);
    // An outline in x and y, from z0 to z1.
    Solid extruded(const Outline& outline, float z0, float z1);
    // Points of a flat outline in space, made `thick` to both sides of it together.
    Solid plate(const Path& outline, float thick);
    // A section along a path: x of it to the side that `up` gives at the start, y at right angles to that.
    Solid swept(const Path& path, const Outline& section, bool ring = false, const Vector3& up = {0.f, 1.f, 0.f},
                const std::vector<float>& scale = {});
    Solid tube(const Path& path, float radius, int sides = 14);
    Solid tube(const Vector3& a, const Vector3& b, float radius, int sides = 14);
    // About y, in the plane y = 0.
    Solid torus(float radius, float wire, int around = 40, int sides = 10);
    // Along y from 0 to `length`, with its ends wound flat.
    Solid spring(float radius, float wire, float length, float turns, int around = 22, int sides = 8);
    // A sheet given by rows of points, `thick` on the side away from `out`, a direction from the middle of a
    // face. The faces listed in `holes` (row, column) are left out. Its faces are tagged with their column, the
    // inner skin with kInside and the edges with kEdge.
    constexpr int kInside = -1, kEdge = -2;
    Solid sheet(const std::vector<Path>& rows, float thick, const std::function<Vector3(const Vector3&)>& out,
                const std::vector<std::pair<int, int>>& holes = {});

    // --- curves

    // On a smooth curve through the points given, with `steps` from one to the next.
    Path eased(const Path& path, int steps, bool ring = false);
    // Sections of a loft with smooth curves through them, along it and, if `round` is set, about it too.
    std::vector<Path> eased(const std::vector<Path>& sections, int steps, int round = 0);

    // A sheet curved through a grid of points: smooth from row to row, and along a row between its `folds`, the
    // columns where it has an edge. A row that stops early ends the sheet there.
    class Skin {

    public:
        Skin(std::vector<Path> rows, std::vector<int> folds);

        [[nodiscard]] Vector3 at(float column, float row) const;
        // Square to it there, on the side that `out` is on.
        [[nodiscard]] Vector3 normal(float column, float row, const Vector3& out) const;
        [[nodiscard]] int rows() const { return static_cast<int>(rows_.size()); }
        [[nodiscard]] int columns(int row = 0) const { return static_cast<int>(rows_[row].size()); }

    private:
        std::vector<Path> rows_, slopes_;
        std::vector<int> folds_;
    };

    // --- paths

    // With its corners bent to `radius`.
    Path bent(const Path& path, float radius, int steps = 5);
    Path arc(const Vector3& centre, const Vector3& from, const Vector3& axis, float radians, int steps);

    // What a part is made of; each vehicle gives those that it has a material.
    enum class Slot : int {
        Paint,
        Trim,    // the painted stripes
        Frame,   // powder coat
        Plastic,
        Rubber,
        Rim,
        Ring,    // machined and anodised
        Steel,
        Chrome,
        Accent,  // reservoirs, caps: anodised in the accent colour
        Spring,
        Cast,
        Aluminium,
        Seat,
        Insert,  // of the seats
        Belt,
        Lens,
        Led,     // white
        TailLed,
        Reverse,
        Screen,  // the marks on the dials
        Needle,
        Hook,
        Grille,
        Hot,     // the exhaust
        Mast,    // painted steel that slides in painted steel
        Fork,    // forged, worn bare
        Tyre,    // polyurethane
        Signal,  // the yellow of safety devices
        Beacon,  // blue lamps
        Count
    };

    // Triangles by what they are made of.
    class Part {

    public:
        // What a face is made of, by its tag.
        using Choice = std::function<Slot(int tag)>;

        // `bevel` breaks its edges; below `crease` degrees two faces are one curved surface.
        void add(const Solid& solid, const Choice& slot, float bevel = 0.f, float crease = 38.f);
        void both(const Solid& solid, const Choice& slot, float bevel = 0.f, float crease = 38.f);
        void add(const Solid& solid, Slot slot, float bevel = 0.f, float crease = 38.f);
        void add(const Solid& solid, Slot slot, const Matrix4& m, float bevel = 0.f, float crease = 38.f);
        // The same on both sides of the car.
        void both(const Solid& solid, Slot slot, float bevel = 0.f, float crease = 38.f);
        void merge(const Part& other);
        [[nodiscard]] Part mirrored() const;
        [[nodiscard]] Part moved(const Matrix4& m) const;

        // Hexagon head and washer on a face.
        void bolt(const Vector3& position, const Vector3& normal, float across = 0.009f, Slot slot = Slot::Steel);

        // One geometry for each slot in use, about `origin`.
        [[nodiscard]] std::map<Slot, std::shared_ptr<BufferGeometry>> build(const Vector3& origin = {}) const;

        [[nodiscard]] std::size_t triangles() const;

    private:
        struct Corner {
            Vector3 position, normal;
        };
        std::map<Slot, std::vector<Corner>> corners_;

        void face(std::vector<Corner>& out, const std::vector<Corner>& polygon, const Vector3& normal);
    };

}// namespace threepp::vehicle::build

#endif//THREEPP_VEHICLE_BODYKIT_HPP
