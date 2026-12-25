#include "threepp/extras/vegetation/LooseLitter.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    constexpr float kGravity = 9.81f, kStep = 1.f / 240.f;
    constexpr size_t kMost = 1024;// on the move at once
    constexpr float kCell = 0.1f; // of the grid the resting pieces are found by (m)
    constexpr int kBlock = 4;     // cells a side of the squares the wind is asked about
    constexpr float kReach = 0.14f;// no piece goes farther out from its middle (m)
    constexpr int kPoints = 16;    // of a piece that touch the ground: eight round its rim, the lowest and the highest of each quarter

    // How a kind of piece behaves. falls: flat, in still air (m/s). holds: the wind that takes the loosest (m/s). gives: how
    // much of its speed a paw or the like can give it; what is heavy is shoved and does not fly.
    struct Nature {
        float falls, loft, holds, gives;
    };
    Nature natureOf(Litter kind) {
        switch (kind) {
            case Litter::OakLeaf: return {1.35f, 0.0050f, 1.7f, 1.f};
            case Litter::BirchLeaf: return {1.00f, 0.0032f, 1.3f, 1.f};
            case Litter::HazelLeaf: return {1.10f, 0.0046f, 1.5f, 1.f};
            case Litter::AspenLeaf: return {1.05f, 0.0040f, 1.4f, 1.f};
            case Litter::Cone: return {9.f, 0.0180f, 16.f, 0.30f};
            case Litter::Twig: return {6.f, 0.0040f, 10.f, 0.20f};
            default: return {4.f, 0.0040f, 7.f, 0.45f};
        }
    }

    Vector3 turned(const Quaternion& q, const Vector3& v) {
        const Vector3 u{q.x, q.y, q.z}, t = Vector3().crossVectors(u, v) * 2.f;
        return v + t * q.w + Vector3().crossVectors(u, t);
    }
    Vector3 back(const Quaternion& q, const Vector3& v) { return turned(Quaternion(-q.x, -q.y, -q.z, q.w), v); }

    // One geometry's worth of pieces, before their scale.
    struct Shape {
        std::shared_ptr<ScatterField> field;
        Litter kind;
        bool falls;
        Nature nature;
        Vector2 size;
        Vector3 middle;
        std::array<Vector3, kPoints> points;// from the middle
        float inertia;                      // for its mass (m2)
    };

    struct Piece {
        std::uint32_t shape, place;
        float holds;      // the wind it lies against (m/s)
        std::uint32_t row;// in its cell while it rests, else ~0
        std::uint32_t cell;
    };

    struct Moving {
        std::uint32_t piece;
        float scale;
        Vector3 x, v, w;
        Quaternion q;
        std::array<float, kPoints> sunk;// how deep each point may be in the bed: it lay among others when it was taken
        float quiet = 0.f, grounded = 0.f;
    };

    struct Ball {
        Vector3 from, to, speed;
        float radius;
    };

}// namespace

struct LooseLitter::Impl {

    LitterBed& bed;
    math::Rng dice;
    Air wind;
    std::vector<Shape> shapes;
    std::vector<Piece> pieces;
    std::vector<Moving> moving;
    std::vector<Ball> balls;
    Vector2 low;
    int nx, nz;
    std::vector<std::vector<std::uint32_t>> cells;
    std::vector<std::uint32_t> found;

    Impl(LitterBed& b, std::uint64_t seed): bed(b), dice(seed), low(b.low()) {
        const Vector2 high = b.high();
        nx = std::max(1, static_cast<int>(std::ceil((high.x - low.x) / kCell)));
        nz = std::max(1, static_cast<int>(std::ceil((high.y - low.y) / kCell)));
        cells.resize(static_cast<size_t>(nx) * nz);
    }

    // Those beyond the bed are in the cells along its border.
    [[nodiscard]] int column(float x) const { return std::clamp(static_cast<int>(std::floor((x - low.x) / kCell)), 0, nx - 1); }
    [[nodiscard]] int rank(float z) const { return std::clamp(static_cast<int>(std::floor((z - low.y) / kCell)), 0, nz - 1); }

    [[nodiscard]] const Matrix4& where(const Piece& p) const { return shapes[p.shape].field->places()[p.place].at; }

    void rest(std::uint32_t i) {
        Piece& p = pieces[i];
        const auto& e = where(p).elements;
        p.cell = static_cast<std::uint32_t>(rank(e[14]) * nx + column(e[12]));
        p.row = static_cast<std::uint32_t>(cells[p.cell].size());
        cells[p.cell].push_back(i);
    }

    // Takes a resting piece up from the bed. Null when there are too many on their way.
    Moving* wake(std::uint32_t i) {
        Piece& p = pieces[i];
        if (p.row == ~0u || moving.size() >= kMost) return nullptr;
        auto& cell = cells[p.cell];
        cell[p.row] = cell.back();
        pieces[cell.back()].row = p.row;
        cell.pop_back();
        p.row = ~0u;

        const Shape& s = shapes[p.shape];
        const Matrix4& at = where(p);
        bed.take(at, s.size, s.nature.loft);
        Moving& m = moving.emplace_back();
        m.piece = i;
        Vector3 foot, scale;
        at.decompose(foot, m.q, scale);
        m.scale = scale.x;
        m.x = foot + turned(m.q, s.middle * m.scale);
        for (size_t k = 0; k < kPoints; ++k) {
            const Vector3 q = m.x + turned(m.q, s.points[k] * m.scale);
            m.sunk[k] = std::max(bed.height(q.x, q.z) - q.y, 0.f);
        }
        return &m;
    }

    [[nodiscard]] bool covered(const Piece& p) const {
        const Shape& s = shapes[p.shape];
        const Vector3 middle = Vector3(s.middle).applyMatrix4(where(p));
        return bed.height(middle.x, middle.z) > middle.y + 2.2f * s.nature.loft + 0.004f;
    }

    // The point of a piece nearest to `p`, as if it were a flat ellipse.
    static Vector3 nearest(const Shape& s, const Vector3& x, const Quaternion& q, float scale, const Vector3& p) {
        Vector3 l = back(q, p - x);
        const float hx = 0.5f * s.size.x * scale, hz = 0.5f * s.size.y * scale, out = std::hypot(l.x / hx, l.z / hz);
        if (out > 1.f) l.x /= out, l.z /= out;
        l.y = 0.f;
        return x + turned(q, l);
    }

    // What a ball draws along with it.
    [[nodiscard]] static Vector3 drawn(const Ball& b, const Vector3& p) {
        const Vector3 way = b.to - b.from;
        const float t = std::clamp((p - b.from).dot(way) / std::max(way.lengthSq(), 1e-12f), 0.f, 1.f), d = (p - b.from - way * t).length() / (2.2f * b.radius);
        return b.speed * (0.55f * std::exp(-d * d));
    }

    template<class F>
    void near(const Vector3& a, const Vector3& b, float reach, F&& each) {
        const int i0 = column(std::min(a.x, b.x) - reach), i1 = column(std::max(a.x, b.x) + reach), j0 = rank(std::min(a.z, b.z) - reach), j1 = rank(std::max(a.z, b.z) + reach);
        found.clear();
        for (int j = j0; j <= j1; ++j) {
            for (int i = i0; i <= i1; ++i) {
                const auto& cell = cells[static_cast<size_t>(j) * nx + i];
                found.insert(found.end(), cell.begin(), cell.end());
            }
        }
        for (const std::uint32_t i : found) each(i);
    }

    // The air has got under a piece: it comes up on one side.
    void lift(std::uint32_t i, const Vector3& air) {
        Moving* m = wake(i);
        if (!m) return;
        const float speed = air.length();
        const Vector3 way = air / std::max(speed, 1e-4f);
        m->v = air * dice.nextFloat(0.25f, 0.5f) + Vector3{0.f, speed * dice.nextFloat(0.15f, 0.45f), 0.f};
        m->w = Vector3{way.z, 0.f, -way.x} * (std::min(speed, 3.f) * dice.nextFloat(1.5f, 6.f)) + Vector3{0.f, dice.nextFloat(-4.f, 4.f), 0.f};
    }

    void reach(float dt) {
        for (const Ball& b : balls) {
            const float speed = b.speed.length();
            if (speed < 0.1f) continue;
            const float wide = 4.f * b.radius;// of what it draws along
            const int stops = 1 + static_cast<int>((b.to - b.from).length() / (0.5f * b.radius));
            near(b.from, b.to, kReach + wide, [&](std::uint32_t i) {
                const Piece& p = pieces[i];
                const Shape& s = shapes[p.shape];
                Vector3 foot, scale;
                Quaternion q;
                where(p).decompose(foot, q, scale);
                const Vector3 x = foot + turned(q, s.middle * scale.x);
                float d = std::numeric_limits<float>::max();
                for (int k = 0; k <= stops; ++k) {
                    const Vector3 c = b.from + (b.to - b.from) * (static_cast<float>(k) / static_cast<float>(stops));
                    d = std::min(d, nearest(s, x, q, scale.x, c).distanceTo(c));
                }
                if (d < b.radius) wake(i);
                else if (const Vector3 air = drawn(b, x); air.length() > 0.45f * p.holds && dice.nextFloat() < 1.f - std::exp(-12.f * dt) && !covered(p)) lift(i, air);
            });
        }
        if (!wind) return;
        for (int j = 0; j < nz; j += kBlock) {
            for (int i = 0; i < nx; i += kBlock) {
                const float x = low.x + (static_cast<float>(i) + 0.5f * kBlock) * kCell, z = low.y + (static_cast<float>(j) + 0.5f * kBlock) * kCell;
                const Vector3 air = wind({x, bed.height(x, z) + 0.02f, z});
                const float speed = air.length();
                if (speed < 1.f) continue;
                near({low.x + (static_cast<float>(i) + 0.5f) * kCell, 0.f, low.y + (static_cast<float>(j) + 0.5f) * kCell}, {low.x + (static_cast<float>(i + kBlock) - 0.5f) * kCell, 0.f, low.y + (static_cast<float>(j + kBlock) - 0.5f) * kCell}, 0.f, [&](std::uint32_t k) {
                    const Piece& p = pieces[k];
                    const float over = speed / p.holds - 1.f;
                    if (over > 0.f && dice.nextFloat() < 1.f - std::exp(-5.f * over * dt) && !covered(p)) lift(k, air);
                });
            }
        }
    }

    // True when it has come to rest.
    bool go(Moving& m, float dt, int steps) {
        const Shape& s = shapes[pieces[m.piece].shape];
        const float h = dt / static_cast<float>(steps), inertia = s.inertia * m.scale * m.scale, length = 0.5f * (s.size.x + s.size.y) * m.scale;
        const float drag = kGravity / (s.nature.falls * s.nature.falls);// of the plate across the air, for its mass (1/m)
        Vector3 air = wind ? wind(m.x) : Vector3();
        std::array<const Ball*, 16> close;
        size_t n = 0;
        for (const Ball& b : balls) {
            air += drawn(b, m.x);
            if (n < close.size() && ((b.from + b.to) * 0.5f).distanceTo(m.x) < 0.5f * (b.to - b.from).length() + b.radius + kReach + m.v.length() * dt) close[n++] = &b;
        }

        bool ground = false, touched = false;
        for (int step = 0; step < steps; ++step) {
            // ---- the air: hard to push through flat, easy edge on, and hardest near the edge that goes first
            const Vector3 up = turned(m.q, {0.f, 1.f, 0.f}), u = m.v - air;
            const float speed = u.length(), across = u.dot(up);
            const float slow = drag * speed * across / (1.f + drag * speed * h);
            const Vector3 along = u - up * across;
            m.v += (up * -slow - along * (0.07f * drag * speed) - Vector3{0.f, kGravity, 0.f}) * h;
            if (speed > 1e-3f) m.w += Vector3().crossVectors(along * (0.20f * length / speed), up * -slow) * (h / inertia);
            // Turning over stirs the air, spinning like a disc hardly does.
            const float spin = m.w.dot(up);
            m.w = up * (spin / (1.f + 1.5f * h)) + (m.w - up * spin) / (1.f + (0.12f * drag * length * m.w.length() + 0.4f * drag * speed) * h);

            // ---- on its way
            const Vector3 x0 = m.x;
            const Quaternion q0 = m.q;
            const auto turn = [&](const Vector3& by) {
                const Quaternion d(0.5f * by.x, 0.5f * by.y, 0.5f * by.z, 0.f);
                Quaternion e;
                e.multiplyQuaternions(d, m.q);
                m.q.set(m.q.x + e.x, m.q.y + e.y, m.q.z + e.z, m.q.w + e.w);
                m.q.normalize();
            };
            m.x += m.v * h;
            turn(m.w * h);

            // Moves the point p of it by c along n, and it follows.
            const auto shift = [&](const Vector3& p, const Vector3& way, float c) {
                const Vector3 arm = Vector3().crossVectors(p - m.x, way);
                const float by = c / (1.f + arm.lengthSq() / inertia);
                m.x += way * by;
                turn(arm * (by / inertia));
                return by;
            };

            // ---- what pushes it
            bool pushed = false;
            float fastest = 0.f;
            for (size_t k = 0; k < n; ++k) {
                const Ball& b = *close[k];
                const Vector3 c = b.from + (b.to - b.from) * (static_cast<float>(step + 1) / static_cast<float>(steps));
                const Vector3 p = nearest(s, m.x, m.q, m.scale, c), off = p - c;
                const float d = off.length();
                if (d >= b.radius) continue;
                const Vector3 out = d > 1e-5f ? off / d : up;
                shift(p, out, std::min(b.radius - d, 0.01f));
                // It is taken along by what rubs on it.
                const Vector3 before = x0 + turned(q0, back(m.q, p - m.x)), rub = (b.to - b.from) / static_cast<float>(steps) - (p - before), flat = rub - out * rub.dot(out);
                if (const float r = flat.length(); r > 1e-7f) shift(p, flat / r, std::min(0.5f * r, 0.8f * (b.radius - d)));
                pushed = touched = true;
                fastest = std::max(fastest, b.speed.length());
            }

            // ---- the bed under it
            bool lies = false;
            for (int round = 0; round < 2; ++round) {
                for (size_t k = 0; k < kPoints; ++k) {
                    const Vector3 p = m.x + turned(m.q, s.points[k] * m.scale);
                    // Among the pile, never in the ground.
                    const float deep = bed.height(p.x, p.z) - std::min(m.sunk[k], bed.depth(p.x, p.z)) - p.y;
                    if (deep <= 0.f) continue;
                    const float by = shift(p, {0.f, 1.f, 0.f}, deep);
                    Vector3 slid = p - (x0 + turned(q0, s.points[k] * m.scale));
                    slid.y = 0.f;
                    if (const float r = slid.length(); r > 1e-7f) shift(p, slid / -r, std::min(r, 0.9f * by));
                    lies = true;
                }
            }

            m.v = (m.x - x0) / h;
            Quaternion d;
            d.multiplyQuaternions(m.q, Quaternion(-q0.x, -q0.y, -q0.z, q0.w));
            m.w = Vector3{d.x, d.y, d.z} * ((d.w < 0.f ? -2.f : 2.f) / h);
            if (lies) {
                if (!pushed) m.v.y = std::min(m.v.y, 0.15f);
                m.v *= 1.f / (1.f + 3.f * h);
                m.w *= 1.f / (1.f + 12.f * h);
                ground = true;
            }
            if (pushed) {
                m.v.clampLength(0.f, s.nature.gives * (0.4f + 1.2f * fastest));
                m.w.clampLength(0.f, 70.f * s.nature.gives * s.nature.gives);
            }
            m.v.clampLength(0.f, 12.f);
            m.w.clampLength(0.f, 70.f);
        }
        for (float& sunk : m.sunk) sunk = std::max(sunk - 0.12f * dt, 0.f);

        m.grounded = ground ? m.grounded + dt : 0.f;
        // The longer it lies there, the less it takes to be still.
        const float ease = 1.f + 2.f * m.grounded;
        const bool still = ground && !touched && m.v.length() < 0.025f * ease && m.w.length() * length < 0.025f * ease;
        m.quiet = still ? m.quiet + dt : 0.f;
        return m.quiet > 0.12f;
    }

    [[nodiscard]] Matrix4 pose(const Moving& m) const {
        Matrix4 at;
        at.compose(m.x - turned(m.q, shapes[pieces[m.piece].shape].middle * m.scale), m.q, {m.scale, m.scale, m.scale});
        return at;
    }

    void update(float dt) {
        dt = std::min(dt, 0.1f);
        if (dt <= 0.f) {
            balls.clear();
            return;
        }
        for (Ball& b : balls) b.speed = (b.to - b.from) / dt;
        reach(dt);
        const int steps = std::max(1, static_cast<int>(std::ceil(dt / kStep - 1e-3f)));
        for (size_t i = 0; i < moving.size();) {
            Moving& m = moving[i];
            const bool rests = go(m, dt, steps);
            const Piece& p = pieces[m.piece];
            const Shape& s = shapes[p.shape];
            s.field->move(p.place, pose(m));
            if (!rests) {
                ++i;
                continue;
            }
            bed.lay(where(p), s.size, s.nature.loft);
            rest(m.piece);
            m = moving.back();
            moving.pop_back();
        }
        balls.clear();
    }
};

LooseLitter::LooseLitter(LitterBed& bed, std::uint64_t seed)
    : pimpl_(std::make_unique<Impl>(bed, seed)) {}

LooseLitter::~LooseLitter() = default;

void LooseLitter::add(const std::shared_ptr<ScatterField>& field, Litter kind, bool falls) {

    if (kind == Litter::Needles || kind == Litter::Crumbs || field->places().empty()) return;
    Shape s{field, kind, falls && isLeaf(kind), natureOf(kind), litterSize(kind), {}, {}, 0.f};
    const auto& at = field->meshes().front()->geometry()->getAttribute<float>("position")->array();
    const auto vertex = [&](size_t i) { return Vector3{at[3 * i], at[3 * i + 1], at[3 * i + 2]}; };
    const auto most = [&](const Vector3& way) {
        size_t best = 0;
        for (size_t i = 1; i < at.size() / 3; ++i) {
            if (vertex(i).dot(way) > vertex(best).dot(way)) best = i;
        }
        return vertex(best);
    };
    for (size_t k = 0; k < 8; ++k) {
        const float a = 0.25f * math::PI * static_cast<float>(k);
        s.points[k] = most({std::cos(a), 0.f, std::sin(a)});
        s.middle += s.points[k] / 8.f;
    }
    for (size_t k = 0; k < 8; ++k) {
        const float side = k < 4 ? -1.f : 1.f;
        s.points[8 + k] = s.middle;
        bool any = false;
        for (size_t i = 0; i < at.size() / 3; ++i) {
            const Vector3 v = vertex(i);
            if ((v.x > s.middle.x) != ((k & 1u) != 0) || (v.z > s.middle.z) != ((k & 2u) != 0) || (any && side * v.y <= side * s.points[8 + k].y)) continue;
            s.points[8 + k] = v;
            any = true;
        }
    }
    for (size_t k = 0; k < kPoints; ++k) {
        s.points[k] -= s.middle;
        if (k < 8) s.inertia += 0.35f * s.points[k].lengthSq() / 8.f;
    }
    const auto shape = static_cast<std::uint32_t>(pimpl_->shapes.size());
    pimpl_->shapes.push_back(s);
    for (size_t i = 0; i < field->places().size(); ++i) {
        const float loose = pimpl_->dice.nextFloat();
        pimpl_->pieces.push_back({shape, static_cast<std::uint32_t>(i), s.nature.holds * (1.f + 1.8f * loose), 0u, 0u});
        pimpl_->rest(static_cast<std::uint32_t>(pimpl_->pieces.size() - 1));
    }
}

void LooseLitter::push(const Vector3& from, const Vector3& to, float radius) { pimpl_->balls.push_back({from, to, {}, radius}); }

void LooseLitter::air(Air wind) { pimpl_->wind = std::move(wind); }

bool LooseLitter::fall(const Vector3& from, const std::function<bool(const Vector3&)>& unseen) {

    Impl& all = *pimpl_;
    if (all.pieces.empty()) return false;
    for (int tries = 0; tries < 200; ++tries) {
        const auto i = static_cast<std::uint32_t>(all.dice.nextInt(0, static_cast<int>(all.pieces.size()) - 1));
        const Piece& p = all.pieces[i];
        if (p.row == ~0u || !all.shapes[p.shape].falls) continue;
        const auto& e = all.where(p).elements;
        if (!(unseen && unseen({e[12], e[13], e[14]})) && !all.covered(p)) continue;
        Moving* m = all.wake(i);
        if (!m) return false;
        m->x = from;
        m->sunk.fill(0.f);
        const Vector3 axis{all.dice.nextFloat(-1.f, 1.f), all.dice.nextFloat(0.2f, 1.f), all.dice.nextFloat(-1.f, 1.f)};
        m->q.setFromAxisAngle(Vector3(axis).normalize(), all.dice.nextFloat(0.f, 6.28f));
        m->w = Vector3{all.dice.nextFloat(-3.f, 3.f), all.dice.nextFloat(-3.f, 3.f), all.dice.nextFloat(-3.f, 3.f)};
        const Shape& s = all.shapes[p.shape];
        s.field->move(p.place, all.pose(*m), true);
        s.field->paint(p.place, litterColor(s.kind, all.dice.nextFloat(0.f, 0.3f), all.dice.nextFloat()));
        return true;
    }
    return false;
}

void LooseLitter::update(float dt) { pimpl_->update(dt); }

size_t LooseLitter::size() const { return pimpl_->pieces.size(); }

size_t LooseLitter::moving() const { return pimpl_->moving.size(); }
