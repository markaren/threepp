// VulkanGridSmoke_test — what the grid smoke solver (ParticleField::GridSmoke,
// src/threepp/renderers/vulkan/SmokeGrid.cpp) must do, measured on its own state
// (VulkanRenderer::readGridSmoke) rather than judged from a picture.
//
//   A  projection   the velocity left after the pressure projection has no more
//                   divergence than the pressure solve itself left behind, and
//                   the solve converges as its iterations rise
//   B  sealed box   with dissipation off, a box walled on every side keeps its smoke
//   C  walls        smoke on one side of a wall never reaches the other: a thick
//                   wall, a wall thinner than a cell, and a thick wall in a wind
//                   faster than a cell per step
//   D  symmetry     a source on the box's centre line makes a mirror-symmetric plume,
//                   until the plume's own instability takes over
//   E  still        a still collider and a still box in still air move nothing
//   F  resolution   a plume rises the same at 64^3, 96^3 and 128^3, and in cells
//                   that are not cubes
//   G  burn books   in still air the fuel a cell burns matches the oxygen it used,
//                   the heat it gained and the soot it made
//   H  ignition     fuel below the ignition temperature does not burn, and where
//      and oxygen   the air runs out the fire stops with fuel left over
//   I  expansion    a fire's projected velocity keeps the divergence its burn
//                   released, to the pressure solve's residual
//   J  fire light   a burning field's glow, summed per octant of its box on the
//                   device and read back for its lights, matches the same sum
//                   on the host from the solver's state; the light sits over
//                   the burner; a fire with no glow or no light adds none; and
//                   glow lying on a solid floor is not feathered away there
//   K  force        a source's push leaves the air with the momentum it was given
//   L  sleep        an empty field in still air runs nothing and wakes on the
//                   state it would have had, bit for bit; a field in eddies does
//                   not sleep, a paused one holds still; a reset one sleeps again
//   M  two grids    the gas the burn releases in the smoke's cells is what the
//                   air's cells give off
//
// Every case prints its numbers before its verdict, so a failure says by how much.
// An argument runs only the cases it names: `VulkanGridSmoke_test BD`.
// The host recomputes each quantity with the solver's own stencils and boundary
// rules (shaders/smoke_common.glsl: faceVel, cellVel, pressureAt, solidCell).
//
// The resolutions the cases name are the AIR grid's, the one most of them are
// about; the smoke grid has twice as many cells per axis.
//
// Plain exit-code program (not Catch2), like the other Vulkan tests here. Exits 42
// (CTest "Skipped") when no Vulkan device is available.

#include "threepp/threepp.hpp"

#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::kSkipCode;

    constexpr double kDt            = 1.0 / 60.0;
    constexpr int    kStepsPerFrame = 6;// 0.1 s of solver time per rendered frame

    int failures = 0;

    void check(bool ok, const std::string& what) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    using vktest::setEnv;

    using State = VulkanRenderer::GridSmokeState;

    // The solver's state as its shaders see it: the same neighbour rules, on the host.
    struct View {
        const State& s;
        int          n;        // smoke cells per axis
        int          m;        // air cells per axis
        Vector3      lo;       // world minimum of the box
        Vector3      cell;     // smoke cell size per axis (m)
        Vector3      airCell;  // air cell size per axis (m)
        bool         floor;    // GridSmoke::solidFloor
        bool         hasSolids;// any collider or box (the shaders skip the mask otherwise)

        // A smoke cell's index, and an air cell's.
        [[nodiscard]] size_t id(int i, int j, int k) const {
            return size_t(i) + size_t(n) * (size_t(j) + size_t(n) * size_t(k));
        }
        [[nodiscard]] size_t fid(int i, int j, int k) const {
            return size_t(i) + size_t(m) * (size_t(j) + size_t(m) * size_t(k));
        }
        // Is (i, j, k) an air cell of the grid?
        [[nodiscard]] bool in(int i, int j, int k) const {
            return i >= 0 && j >= 0 && k >= 0 && i < m && j < m && k < m;
        }
        // Is the air cell solid?
        [[nodiscard]] bool solid(int i, int j, int k) const {
            if (j < 0 && floor) return true;
            if (!in(i, j, k) || !hasSolids) return false;
            return s.solid[fid(i, j, k)] > 0.5f;
        }
        // The air cell a smoke cell lies in, along one axis; and whether that smoke cell is solid.
        [[nodiscard]] int airOf(int i) const { return ((2 * i + 1) * m) / (2 * n); }
        [[nodiscard]] bool solidSmoke(int i, int j, int k) const { return solid(airOf(i), airOf(j), airOf(k)); }
        // A smoke cell's centre.
        [[nodiscard]] Vector3 world(int i, int j, int k) const {
            return {lo.x + (float(i) + 0.5f) * cell.x, lo.y + (float(j) + 0.5f) * cell.y,
                    lo.z + (float(k) + 0.5f) * cell.z};
        }
        // A solid cell's velocity (the floor's is 0).
        [[nodiscard]] Vector3 solidVel(int i, int j, int k) const {
            if (!in(i, j, k)) return {};
            const size_t c = fid(i, j, k) * 3u;
            return {s.solidVelocity[c], s.solidVelocity[c + 1], s.solidVelocity[c + 2]};
        }
        // The stored face: velocity entry (i, j, k) of m + 1 per axis, component `axis`.
        [[nodiscard]] float stored(int axis, int i, int j, int k) const {
            const size_t f = size_t(m) + 1u;
            return s.velocity[(size_t(i) + f * (size_t(j) + f * size_t(k))) * 3u + size_t(axis)];
        }
        // faceVel: the face at the min side of cell (i, j, k) on `axis`; a solid's face moves with the solid.
        [[nodiscard]] float face(int axis, int i, int j, int k) const {
            const int  bi = i - (axis == 0), bj = j - (axis == 1), bk = k - (axis == 2);
            const bool a = solid(bi, bj, bk), b = solid(i, j, k);
            if (a || b) {
                const Vector3 sa = a ? solidVel(bi, bj, bk) : Vector3(), sb = b ? solidVel(i, j, k) : Vector3();
                const Vector3 sv = (a && b) ? (sa + sb) * 0.5f : (a ? sa : sb);
                return sv[axis];
            }
            return stored(axis, i, j, k);
        }
        // cellVel: the mean of a cell's two faces on each axis; a solid cell moves with its solid, beyond an open
        // face the edge cell's.
        [[nodiscard]] Vector3 vel(int i, int j, int k) const {
            if (solid(i, j, k)) return solidVel(i, j, k);
            i = std::clamp(i, 0, m - 1);
            j = std::clamp(j, 0, m - 1);
            k = std::clamp(k, 0, m - 1);
            return {0.5f * (stored(0, i, j, k) + stored(0, i + 1, j, k)),
                    0.5f * (stored(1, i, j, k) + stored(1, i, j + 1, k)),
                    0.5f * (stored(2, i, j, k) + stored(2, i, j, k + 1))};
        }
        // pressureAt: a solid is a zero-gradient wall, the open boundary is p = 0.
        [[nodiscard]] float pressure(int i, int j, int k, float centre) const {
            if (solid(i, j, k)) return centre;
            if (!in(i, j, k)) return 0.f;
            return s.pressure[fid(i, j, k)];
        }
        // smoke_diverge.comp's divergence, of the velocity as it stands now: what the six faces carry out.
        [[nodiscard]] float divergence(int i, int j, int k) const {
            return (face(0, i + 1, j, k) - face(0, i, j, k)) / airCell.x +
                   (face(1, i, j + 1, k) - face(1, i, j, k)) / airCell.y +
                   (face(2, i, j, k + 1) - face(2, i, j, k)) / airCell.z;
        }
        // What smoke_jacobi.comp's fixed point leaves: L p - div, with L its 7-point Laplacian.
        [[nodiscard]] float solveResidual(int i, int j, int k) const {
            const float  pc = s.pressure[fid(i, j, k)];
            const double wx = 1.0 / (airCell.x * airCell.x), wy = 1.0 / (airCell.y * airCell.y),
                         wz = 1.0 / (airCell.z * airCell.z);
            const double lap = wx * (pressure(i + 1, j, k, pc) + pressure(i - 1, j, k, pc) - 2.0 * pc) +
                               wy * (pressure(i, j + 1, k, pc) + pressure(i, j - 1, k, pc) - 2.0 * pc) +
                               wz * (pressure(i, j, k + 1, pc) + pressure(i, j, k - 1, pc) - 2.0 * pc);
            return float(lap - s.divergence[fid(i, j, k)]);
        }
        [[nodiscard]] double cellVolume() const { return double(cell.x) * cell.y * cell.z; }
        [[nodiscard]] double airCellVolume() const { return double(airCell.x) * airCell.y * airCell.z; }
    };

    struct Rig {
        Canvas&            canvas;
        VulkanRenderer&    renderer;
        Scene&             scene;
        PerspectiveCamera& camera;
    };

    // One field in the scene, stepped kStepsPerFrame fixed steps per rendered frame.
    class Sim {
    public:
        Sim(Rig& rig, const Vector3& center, const Vector3& half, std::uint32_t res)
            : rig_(rig), center_(center), half_(half), res_(res) {
            field_ = ParticleField::createGridSmoke(center, half, 2u * res);// `res` is the air grid's
            auto& gs            = field_->gridSmoke();
            gs.stepDt           = float(kDt);
            gs.maxStepsPerFrame = kStepsPerFrame;
            rig_.scene.add(field_);
        }
        // The renderer keys a field's device state by its address and sweeps a dead one only after the frame's live
        // fields are registered, so the next case's field could land on this address and inherit this solver. One
        // frame without it, after it is gone, sweeps it first.
        ~Sim() {
            rig_.scene.remove(*field_);
            field_.reset();
            render();
        }
        Sim(const Sim&)            = delete;
        Sim& operator=(const Sim&) = delete;

        ParticleField::GridSmoke& gs() { return field_->gridSmoke(); }
        ParticleField&            field() { return *field_; }

        // Render `frames` frames with the clock held still: no step is owed, so the solver's state stays as it is
        // and every frame writes the same volumes from it.
        void hold(int frames) {
            for (int i = 0; i < frames; ++i) render();
        }

        // Run until `steps` solver steps have been taken (a multiple of kStepsPerFrame).
        void runTo(int steps) {
            if (frame_ < 0) {// the first frame only starts the clock
                gs().time = 0.0;
                render();
                frame_ = 0;
            }
            while (frame_ * kStepsPerFrame < steps) {
                ++frame_;
                // Half a step past the boundary, so the owed count never rounds down to one step short.
                gs().time = (double(frame_ * kStepsPerFrame) + 0.5) * kDt;
                render();
            }
        }
        void runToSeconds(double t) { runTo(int(std::lround(t / kDt))); }

        // Exactly one solver step on from where runTo left the clock (a later runTo would be a step out).
        void stepOnce() {
            gs().time = (double(frame_ * kStepsPerFrame) + 1.5) * kDt;
            render();
        }

        bool read(State& out) {
            if (!rig_.renderer.readGridSmoke(*field_, out)) return false;
            return out.resolution == 2u * res_ && out.flowResolution == res_;
        }
        [[nodiscard]] View view(const State& s) {
            const float   m = float(res_), n = 2.f * m;
            const Vector3 side(2.f * half_.x, 2.f * half_.y, 2.f * half_.z);
            return View{s,
                        int(2u * res_),
                        int(res_),
                        Vector3(center_.x - half_.x, center_.y - half_.y, center_.z - half_.z),
                        Vector3(side.x / n, side.y / n, side.z / n),
                        Vector3(side.x / m, side.y / m, side.z / m),
                        gs().solidFloor,
                        !gs().colliders.empty() || !gs().boxes.empty()};
        }

    private:
        void render() {
            rig_.canvas.animateOnce([&] { rig_.renderer.render(rig_.scene, rig_.camera); });
        }

        Rig&                           rig_;
        Vector3                        center_, half_;
        std::uint32_t                  res_;
        std::shared_ptr<ParticleField> field_;
        int                            frame_ = -1;
    };

    // A buoyant plume rising from a soft ball near the floor. noise = 0, so nothing in it is random.
    ParticleField::GridSmoke::Source plumeSource(const Vector3& at, float radius) {
        ParticleField::GridSmoke::Source s;
        s.position      = at;
        s.radius        = radius;
        s.density       = 4.f;
        s.temperature   = 3.f;
        s.velocity      = Vector3(0.f, 1.5f, 0.f);
        s.velocityBlend = 4.f;
        s.noise         = 0.f;
        return s;
    }

    double rms(const std::vector<double>& v) {
        double a = 0.0;
        for (double x : v) a += x * x;
        return v.empty() ? 0.0 : std::sqrt(a / double(v.size()));
    }

    // Total smoke (density x volume) over the open cells that `keep` accepts.
    double smokeIn(const View& v, const std::function<bool(const Vector3&)>& keep) {
        double sum = 0.0;
        for (int k = 0; k < v.n; ++k)
            for (int j = 0; j < v.n; ++j)
                for (int i = 0; i < v.n; ++i) {
                    if (v.solidSmoke(i, j, k)) continue;
                    if (keep && !keep(v.world(i, j, k))) continue;
                    sum += v.s.density[v.id(i, j, k)];
                }
        return sum * v.cellVolume();
    }

    // ── A: the projection ────────────────────────────────────────────────────
    // After the projection the velocity's divergence is div_before - G.p, measured with the
    // solver's own divergence stencil. On a discretisation where the divergence of the
    // gradient IS the Laplacian the solve inverts, that equals minus the solve's residual
    // (L p - div_before), so the velocity keeps no divergence the solve did not leave.
    // When the two disagree, more iterations do not help: the solve converges to a
    // pressure whose gradient does not cancel the divergence.
    void caseProjection(Rig& rig) {
        std::printf("\n== A  projection: a buoyant plume, 1 s, 64^3, 2 m box ==\n");
        std::printf("  RMS over the open cells (1/s); 'interior' = 3+ cells from every face of the box\n");
        std::printf("  %6s  %11s  %11s  %11s  %11s  %9s  %15s\n", "iters", "div before", "solve resid", "div after",
                    "fp16 floor", "after/res", "interior a/b");
        struct Row {
            std::uint32_t iters;
            double        before, resid, after, floor;
        };
        std::vector<Row> rows;
        for (std::uint32_t iters : {8u, 24u, 80u, 200u}) {
            Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
            auto& gs              = sim.gs();
            gs.solidFloor         = true;
            gs.pressureIterations = iters;
            gs.sources.push_back(plumeSource(Vector3(0.f, 0.25f, 0.f), 0.2f));
            sim.runToSeconds(1.0);
            State st;
            if (!sim.read(st)) {
                check(false, "A: the solver state reads back");
                return;
            }
            const View          v = sim.view(st);
            std::vector<double> before, resid, after, floor, inBefore, inAfter;
            for (int k = 0; k < v.m; ++k)
                for (int j = 0; j < v.m; ++j)
                    for (int i = 0; i < v.m; ++i) {
                        if (v.solid(i, j, k)) continue;
                        const double b = st.divergence[v.fid(i, j, k)];
                        const double a = v.divergence(i, j, k);
                        before.push_back(b);
                        resid.push_back(v.solveResidual(i, j, k));
                        after.push_back(a);
                        // What rounding the stored faces to fp16 alone puts into the six-face difference.
                        const Vector3 u = v.vel(i, j, k);
                        floor.push_back(u.length() * std::ldexp(1.0, -11) * std::sqrt(6.0) / v.airCell.x);
                        if (std::min({i, j, k, v.m - 1 - i, v.m - 1 - j, v.m - 1 - k}) >= 3) {
                            inBefore.push_back(b);
                            inAfter.push_back(a);
                        }
                    }
            Row r{iters, rms(before), rms(resid), rms(after), rms(floor)};
            rows.push_back(r);
            std::printf("  %6u  %11.4f  %11.4f  %11.4f  %11.4f  %9.2f  %15.3f\n", r.iters, r.before, r.resid, r.after,
                        r.floor, r.after / std::max(r.resid + r.floor, 1e-12),
                        rms(inAfter) / std::max(rms(inBefore), 1e-12));
        }
        check(rows.back().resid < rows.front().resid,
              "A: the pressure solve's residual falls as its iterations rise (8 -> 200)");
        bool consistent = true;
        for (const Row& r : rows) consistent = consistent && r.after <= 1.25 * r.resid + 2.0 * r.floor;
        check(consistent, "A: the projected velocity keeps no more divergence than the solve left "
                          "(div after <= 1.25 x solve residual + 2 x fp16 floor, every iteration count)");
        check(rows.back().after < 0.5 * rows.front().after,
              "A: more iterations leave less divergence in the velocity (200 vs 8: under half)");
    }

    // 0.1 m walls (3.2 cells) inside the 2 m box centred at (0, 1, 0) on the four sides and the top; with the solid
    // floor as the sixth, the air inside is sealed in.
    void sealBox(ParticleField::GridSmoke& gs) {
        gs.solidFloor   = true;
        const auto wall = [&](Vector3 mn, Vector3 mx) {
            ParticleField::GridSmoke::Box b;
            b.min = mn;
            b.max = mx;
            gs.boxes.push_back(b);
        };
        wall({-1.2f, -0.2f, -1.2f}, {-0.9f, 2.2f, 1.2f});
        wall({0.9f, -0.2f, -1.2f}, {1.2f, 2.2f, 1.2f});
        wall({-1.2f, -0.2f, -1.2f}, {1.2f, 2.2f, -0.9f});
        wall({-1.2f, -0.2f, 0.9f}, {1.2f, 2.2f, 1.2f});
        wall({-1.2f, 1.9f, -1.2f}, {1.2f, 2.2f, 1.2f});
    }

    // ── B: a sealed box keeps its smoke ──────────────────────────────────────
    void caseSealedBox(Rig& rig) {
        std::printf("\n== B  sealed box: walls on all six sides, dissipation off, 64^3 ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs        = sim.gs();
        gs.dissipation  = 0.f;
        gs.boundaryFade = 0.f;
        sealBox(gs);
        gs.sources.push_back(plumeSource(Vector3(0.f, 0.3f, 0.f), 0.2f));

        sim.runToSeconds(0.5);
        gs.sources.clear();// emission stops; from here the total may only move by the scheme's error
        // Carried in advective form (d rho/dt = -u . grad rho), the total changes at the density-weighted
        // divergence of the velocity: d/dt sum(rho) = sum(rho div u). This is that rate for the stored velocity.
        const auto weightedDiv = [&](const State& s) {
            const View v = sim.view(s);
            double     rd = 0.0, r = 0.0;
            for (int k = 0; k < v.n; ++k)
                for (int j = 0; j < v.n; ++j)
                    for (int i = 0; i < v.n; ++i) {
                        if (v.solidSmoke(i, j, k)) continue;
                        const double d = s.density[v.id(i, j, k)];
                        rd += d * v.divergence(v.airOf(i), v.airOf(j), v.airOf(k));
                        r += d;
                    }
            return rd / std::max(r, 1e-12);
        };
        State st;
        if (!sim.read(st)) {
            check(false, "B: the solver state reads back");
            return;
        }
        const double m0 = smokeIn(sim.view(st), nullptr);
        std::printf("  t = 0.5 s  total %.5f (source off)                 density-weighted div u %+.3f /s\n", m0,
                    weightedDiv(st));
        double worst = 0.0, prev = m0;
        for (double t : {1.5, 2.5, 3.5}) {
            sim.runToSeconds(t);
            if (!sim.read(st)) return;
            const double m = smokeIn(sim.view(st), nullptr);
            worst          = std::max(worst, std::abs(m - m0) / m0);
            std::printf("  t = %.1f s  total %.5f  (%+6.2f %%, %+.3f /s)  density-weighted div u %+.3f /s\n", t, m,
                        100.0 * (m - m0) / m0, std::log(m / prev), weightedDiv(st));
            prev = m;
        }
        check(worst <= 0.05, "B: the sealed box's total smoke stays within 5 % over 3 s");
    }

    // ── C: walls keep their two sides apart ──────────────────────────────────
    // A wall across the whole box centred at x = `at`; the source is on the -x side and blows at it.
    // Returns the smoke beyond the wall (one cell clear of it) over the smoke before it.
    double leakThrough(Rig& rig, float at, float thickness, float windX, const char* label) {
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs      = sim.gs();
        gs.solidFloor = true;
        gs.wind       = Vector3(windX, 0.f, 0.f);
        ParticleField::GridSmoke::Box b;
        b.min = Vector3(at - 0.5f * thickness, -0.2f, -1.2f);
        b.max = Vector3(at + 0.5f * thickness, 2.2f, 1.2f);
        gs.boxes.push_back(b);
        auto s     = plumeSource(Vector3(-0.5f, 0.4f, 0.f), 0.25f);
        s.velocity = Vector3(2.f, 0.5f, 0.f);
        gs.sources.push_back(s);
        sim.runToSeconds(3.0);
        State st;
        if (!sim.read(st)) return 1.0;
        const View v = sim.view(st);
        // How many cells the solver made solid along the x axis through the box's middle.
        int solidCells = 0;
        for (int i = 0; i < v.m; ++i) solidCells += v.solid(i, v.m / 2, v.m / 2) ? 1 : 0;
        const float  clear = 0.5f * thickness + v.airCell.x;
        const double far   = smokeIn(v, [&](const Vector3& w) { return w.x > at + clear; });
        const double near  = smokeIn(v, [&](const Vector3& w) { return w.x < at - clear; });
        const double ratio = far / std::max(near, 1e-12);
        std::printf("  %-44s  %d solid cells  near %.4f  far %.6f  far/near %.2e\n", label, solidCells, near, far,
                    ratio);
        return ratio;
    }

    void caseWalls(Rig& rig) {
        std::printf("\n== C  walls: a wall across the box, the source blowing at it, 3 s, 64^3 (cell 3.1 cm) ==\n");
        const float  cell  = 2.f / 64.f;
        const double thick = leakThrough(rig, 0.f, 0.10f, 0.f, "0.10 m wall");
        // Centred on a cell centre, so the solid mask (a cell within half a cell of the wall) takes one cell only.
        const double thin  = leakThrough(rig, 0.5f * cell, 0.016f, 0.f, "0.016 m wall on a cell centre");
        const double windy = leakThrough(rig, 0.f, 0.10f, 3.f, "0.10 m wall, wind 3 m/s (1.6 cells a step)");
        check(thick <= 1e-3, "C: a 0.10 m wall keeps the far side clear (far/near <= 1e-3)");
        check(thin <= 1e-3, "C: a wall one cell thick keeps the far side clear (far/near <= 1e-3)");
        check(windy <= 1e-3, "C: a 0.10 m wall keeps the far side clear in a wind of 1.6 cells a step");
    }

    // ── D: a symmetric set-up stays symmetric ────────────────────────────────
    // What this catches is a stencil or an index that favours one side, which tips the plume from the first steps:
    // at 0.1 s the two sides may differ by rounding alone. A buoyant plume is itself unstable: as its cap rolls up,
    // any rounding difference between the two sides (fp16 storage turns one into a whole 2^-10 step) grows ten- to
    // sixteen-fold each half second whatever the interpolation's precision, as a real plume's would, and it reads
    // larger across the smoke grid's fine edges. So the 1 % bar holds through 0.7 s, and later times are printed only.
    void caseSymmetry(Rig& rig) {
        std::printf("\n== D  symmetry: a plume on the box's centre line, noise off, 64^3 ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs      = sim.gs();
        gs.solidFloor = true;
        gs.sources.push_back(plumeSource(Vector3(0.f, 0.3f, 0.f), 0.2f));
        double worst = 0.0, first = 0.0;
        for (double t : {0.1, 0.5, 0.7, 1.0, 1.5}) {
            sim.runToSeconds(t);
            State st;
            if (!sim.read(st)) {
                check(false, "D: the solver state reads back");
                return;
            }
            const View v    = sim.view(st);
            float      peak = 0.f;
            for (float d : st.density) peak = std::max(peak, d);
            double ax = 0.0, az = 0.0, vx = 0.0, vpeak = 0.0;
            for (int k = 0; k < v.n; ++k)
                for (int j = 0; j < v.n; ++j)
                    for (int i = 0; i < v.n; ++i) {
                        const float d = st.density[v.id(i, j, k)];
                        ax = std::max(ax, double(std::abs(d - st.density[v.id(v.n - 1 - i, j, k)])));
                        az = std::max(az, double(std::abs(d - st.density[v.id(i, j, v.n - 1 - k)])));
                    }
            for (int k = 0; k < v.m; ++k)
                for (int j = 0; j < v.m; ++j)
                    for (int i = 0; i < v.m; ++i) {
                        // The x velocity mirrors with a sign.
                        const float u  = v.vel(i, j, k).x;
                        const float um = v.vel(v.m - 1 - i, j, k).x;
                        vx             = std::max(vx, double(std::abs(u + um)));
                        vpeak          = std::max(vpeak, double(v.vel(i, j, k).length()));
                    }
            const double rel = std::max(ax, az) / std::max(double(peak), 1e-12);
            if (t < 0.2) first = rel;
            if (t < 0.8) worst = std::max(worst, rel);
            std::printf("  t = %.1f s  peak %.3f  density asym x %.2e z %.2e (rel %.2e)  u_x asym %.2e of %.2f m/s%s\n",
                        t, peak, ax, az, rel, vx, vpeak, t > 0.8 ? "  (the plume's own instability)" : "");
        }
        check(first <= 0.002, "D: no side is favoured from the start (0.2 % of the peak density at 0.1 s)");
        check(worst <= 0.01, "D: the plume stays mirror-symmetric to 1 % of its peak density through 0.7 s");
    }

    // ── E: still solids in still air move nothing ────────────────────────────
    void caseStill(Rig& rig) {
        std::printf("\n== E  still: a resting cloud beside a still sphere and a still block, no buoyancy, 64^3 ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs        = sim.gs();
        gs.solidFloor   = true;
        gs.buoyancy     = 0.f;
        gs.weight       = 0.f;
        gs.dissipation  = 0.f;
        gs.boundaryFade = 0.f;
        ParticleField::GridSmoke::Collider ball;
        ball.a = ball.b = Vector3(0.25f, 0.8f, 0.f);
        ball.radius     = 0.25f;
        gs.colliders.push_back(ball);
        ParticleField::GridSmoke::Box block;
        block.min = Vector3(-0.3f, 0.f, -0.6f);
        block.max = Vector3(0.3f, 0.4f, -0.3f);
        gs.boxes.push_back(block);
        // A source that only adds smoke: no heat, no pull on the air.
        ParticleField::GridSmoke::Source s;
        s.position      = Vector3(-0.2f, 0.7f, -0.1f);
        s.radius        = 0.35f;
        s.density       = 4.f;
        s.temperature   = 0.f;
        s.velocityBlend = 0.f;
        s.noise         = 0.f;
        gs.sources.push_back(s);
        sim.runToSeconds(0.5);
        gs.sources.clear();

        const auto summary = [&](const State& st, double& total, Vector3& centroid, double& vmax) {
            const View v = sim.view(st);
            total        = 0.0;
            vmax         = 0.0;
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (int k = 0; k < v.n; ++k)
                for (int j = 0; j < v.n; ++j)
                    for (int i = 0; i < v.n; ++i) {
                        if (v.solidSmoke(i, j, k)) continue;
                        const double  d = st.density[v.id(i, j, k)];
                        const Vector3 w = v.world(i, j, k);
                        total += d;
                        cx += d * w.x;
                        cy += d * w.y;
                        cz += d * w.z;
                    }
            for (int k = 0; k < v.m; ++k)
                for (int j = 0; j < v.m; ++j)
                    for (int i = 0; i < v.m; ++i)
                        if (!v.solid(i, j, k)) vmax = std::max(vmax, double(v.vel(i, j, k).length()));
            centroid.set(float(cx / total), float(cy / total), float(cz / total));
            total *= v.cellVolume();
        };
        State st;
        if (!sim.read(st)) {
            check(false, "E: the solver state reads back");
            return;
        }
        double  m0, v0;
        Vector3 c0;
        summary(st, m0, c0, v0);
        sim.runToSeconds(1.5);
        if (!sim.read(st)) return;
        double  m1, v1;
        Vector3 c1;
        summary(st, m1, c1, v1);
        const float cell  = 2.f / 64.f;
        const float shift = c1.distanceTo(c0);
        std::printf("  t = 0.5 s  total %.5f  max |v| %.2e m/s\n", m0, v0);
        std::printf("  t = 1.5 s  total %.5f (%+.3f %%)  max |v| %.2e m/s  centroid moved %.4f cells\n", m1,
                    100.0 * (m1 - m0) / m0, v1, shift / cell);
        check(std::max(v0, v1) <= 1e-3, "E: no air moves (max |v| <= 1 mm/s)");
        check(std::abs(m1 - m0) / m0 <= 0.005, "E: the resting cloud keeps its smoke (within 0.5 %)");
        check(shift <= 0.25f * cell, "E: the resting cloud does not drift (centroid within a quarter cell)");
    }

    // ── F: the plume does not depend on the grid ─────────────────────────────
    struct Plume {
        double total, centroid, top;
    };

    Plume plumeAt(Rig& rig, const Vector3& half, std::uint32_t res, double seconds) {
        // The floor at y = 0 whatever the box's height, so the plumes start in the same place.
        Sim  sim(rig, Vector3(0.f, half.y, 0.f), half, res);
        auto& gs      = sim.gs();
        gs.solidFloor = true;
        gs.sources.push_back(plumeSource(Vector3(0.f, 0.3f, 0.f), 0.25f));
        sim.runToSeconds(seconds);
        State st;
        if (!sim.read(st)) return {0.0, 0.0, 0.0};
        const View          v = sim.view(st);
        std::vector<double> layer(v.n, 0.0);// smoke per metre of height
        double              total = 0.0, my = 0.0;
        for (int k = 0; k < v.n; ++k)
            for (int j = 0; j < v.n; ++j)
                for (int i = 0; i < v.n; ++i) {
                    const double d = st.density[v.id(i, j, k)] * v.cellVolume();
                    total += d;
                    my += d * v.world(i, j, k).y;
                    layer[j] += d / v.cell.y;
                }
        const double peak = *std::max_element(layer.begin(), layer.end());
        double       top  = 0.0;
        for (int j = 0; j < v.n; ++j)
            if (layer[j] >= 0.02 * peak) top = v.world(0, j, 0).y + 0.5 * v.cell.y;
        return {total, my / std::max(total, 1e-12), top};
    }

    void caseResolution(Rig& rig) {
        std::printf("\n== F  resolution: the same plume at 1 s in a 3 m box ==\n");
        const Vector3 cube(1.5f, 1.5f, 1.5f), tall(1.5f, 2.25f, 1.5f);
        struct Run {
            const char*   label;
            Vector3       half;
            std::uint32_t res;
            Plume         p{};
        };
        std::vector<Run> runs = {{"64^3, cubic 4.7 cm cells", cube, 64},
                                 {"96^3, cubic 3.1 cm cells", cube, 96},
                                 {"128^3, cubic 2.3 cm cells", cube, 128},
                                 {"96^3, 3.1 x 4.7 x 3.1 cm cells", tall, 96}};
        for (Run& r : runs) {
            r.p = plumeAt(rig, r.half, r.res, 1.0);
            std::printf("  %-32s  total %.4f  centroid %.3f m  top %.3f m\n", r.label, r.p.total, r.p.centroid,
                        r.p.top);
        }
        const Plume& ref   = runs[2].p;
        const auto   close = [](double a, double b, double tol) { return std::abs(a - b) <= tol * std::abs(b); };
        bool         res   = true;
        for (int i = 0; i < 2; ++i)
            res = res && close(runs[i].p.total, ref.total, 0.10) && close(runs[i].p.centroid, ref.centroid, 0.10) &&
                  close(runs[i].p.top, ref.top, 0.10);
        check(res, "F: 64^3 and 96^3 match 128^3 to 10 % (total smoke, centroid height, plume top)");
        const Plume& c = runs[1].p;
        const Plume& t = runs[3].p;
        check(close(t.total, c.total, 0.10) && close(t.centroid, c.centroid, 0.10) && close(t.top, c.top, 0.10),
              "F: cells 1.5x taller than wide give the same plume as cubic cells to 10 %");
    }

    // ── G, H: the burn, in still air ─────────────────────────────────────────
    // Nothing moves in these two: no buoyancy, no source pulls the air and nothing expands, so the velocity stays
    // exactly zero (case E), the advection is the identity and every cell is a closed room of its own. A first phase
    // lays fuel, heat and smoke into fresh air with the ignition out of reach; then the sources stop, the ignition
    // comes down to kIgnite and the cells that are hot enough burn. Cooling, dissipation and the boundary fade are
    // off, so whatever the fuel lost, the burn must account for, cell by cell.
    constexpr float  kIgnite        = 0.3f;
    constexpr double kLayDown       = 0.3;// s of sources
    constexpr double kBurn          = 0.5;// s of burning after them
    constexpr int    kBurnSteps     = int(kBurn / kDt + 0.5);
    constexpr float  kOxygenPerFuel = 2.5f;// a cell of fresh air burns 0.4 of fuel

    void stillAir(ParticleField::GridSmoke& gs) {
        gs.buoyancy            = 0.f;
        gs.weight              = 0.f;
        gs.dissipation         = 0.f;
        gs.cooling             = 0.f;
        gs.boundaryFade        = 0.f;
        gs.expansion           = 0.f;
        gs.ignitionTemperature = 1e9f;// nothing burns while the sources lay it down
        // Most of a cell's fuel goes in its first few steps, so the tail fp16 rounds is short.
        gs.burnRate      = 30.f;
        gs.heatRelease   = 2.f;
        gs.sootYield     = 0.5f;
        gs.oxygenPerFuel = kOxygenPerFuel;
        sealBox(gs);
    }

    // A source that only adds: no pull on the air, no noise.
    ParticleField::GridSmoke::Source stillSource(const Vector3& at, float radius, float density, float temperature,
                                                 float fuel) {
        ParticleField::GridSmoke::Source s;
        s.position      = at;
        s.radius        = radius;
        s.density       = density;
        s.temperature   = temperature;
        s.fuel          = fuel;
        s.velocityBlend = 0.f;
        s.noise         = 0.f;
        return s;
    }

    // One fp16 step (ulp) of x: what a stored value can be off by after one rounding is half of it.
    double ulp16(double x) {
        x = std::abs(x);
        if (x < std::ldexp(1.0, -14)) return std::ldexp(1.0, -24);// subnormal
        return std::ldexp(1.0, int(std::floor(std::log2(x))) - 10);
    }

    // ── G: the burn keeps its books ──────────────────────────────────────────
    void caseBurnBooks(Rig& rig) {
        std::printf("\n== G  the burn's books: a sealed box of still air, fuel laid into it hot, then lit, 64^3 ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs = sim.gs();
        stillAir(gs);
        // Lean: at most 0.36 of fuel where a cell's fresh air can burn 0.4, so a cell that is hot enough burns all of
        // it; at most 1.2 of temperature, so the cells further than half the radius out stay below kIgnite.
        gs.sources.push_back(stillSource(Vector3(0.f, 0.8f, 0.f), 0.35f, 0.5f, 4.f, 1.2f));
        sim.runToSeconds(kLayDown);
        State s0, s1;
        if (!sim.read(s0)) {
            check(false, "G: the solver state reads back");
            return;
        }
        gs.sources.clear();
        gs.ignitionTemperature = kIgnite;
        sim.runToSeconds(kLayDown + kBurn);
        if (!sim.read(s1)) return;

        const View v = sim.view(s1);
        double     burned = 0.0, oxygen = 0.0, heat = 0.0, soot = 0.0, worst = 0.0;
        int        lit = 0, fuelled = 0;
        for (int k = 0; k < v.n; ++k)
            for (int j = 0; j < v.n; ++j)
                for (int i = 0; i < v.n; ++i) {
                    if (v.solidSmoke(i, j, k)) continue;
                    const size_t c  = v.id(i, j, k);
                    const double f0 = s0.fuel[c];
                    const double b  = f0 - s1.fuel[c];
                    const double dO = double(s1.oxygenDeficit[c]) - s0.oxygenDeficit[c];
                    const double dT = double(s1.temperature[c]) - s0.temperature[c];
                    const double dS = double(s1.density[c]) - s0.density[c];
                    burned += b;
                    oxygen += dO;
                    heat += dT;
                    soot += dS;
                    fuelled += f0 > 0.0 ? 1 : 0;
                    lit += b > 0.0 ? 1 : 0;
                    // Every step of the burn rounds each channel it changes to fp16, the fuel included: a cell's books
                    // may be off by half a step of the channel and of its fuel (times the yield) per step.
                    const auto bound = [&](double a0, double a1, double yield) {
                        return 0.5 * kBurnSteps * (ulp16(std::max(std::abs(a0), std::abs(a1))) + yield * ulp16(f0));
                    };
                    worst = std::max({worst,
                                      std::abs(dO - b * gs.oxygenPerFuel) /
                                              bound(s0.oxygenDeficit[c], s1.oxygenDeficit[c], gs.oxygenPerFuel),
                                      std::abs(dT - b * gs.heatRelease) /
                                              bound(s0.temperature[c], s1.temperature[c], gs.heatRelease),
                                      std::abs(dS - b * gs.sootYield) / bound(s0.density[c], s1.density[c], gs.sootYield)});
                }
        const double vol  = v.cellVolume();
        const double rO   = oxygen / gs.oxygenPerFuel, rT = heat / gs.heatRelease, rS = soot / gs.sootYield;
        double       laid = 0.0;
        for (float x : s0.fuel) laid += x;
        std::printf("  %d cells hold fuel, %d of them burned; fuel burned %.6f (of %.6f laid down)\n", fuelled, lit,
                    burned * vol, laid * vol);
        std::printf("  oxygen used / oxygenPerFuel %.6f (%+.3f %%)  heat / heatRelease %.6f (%+.3f %%)  "
                    "soot / sootYield %.6f (%+.3f %%)\n",
                    rO * vol, 100.0 * (rO - burned) / burned, rT * vol, 100.0 * (rT - burned) / burned, rS * vol,
                    100.0 * (rS - burned) / burned);
        std::printf("  worst cell: off by %.2f of its fp16 bound\n", worst);
        check(lit > 500 && burned > 0.0, "G: the hot cells burn");
        check(worst <= 1.0, "G: in every cell, oxygen used, heat and soot made match the fuel burned (x oxygenPerFuel, "
                            "heatRelease, sootYield) to the fp16 rounding of its steps");
        // Over the box the roundings do not cancel: a store may round toward zero (the stored sums here come out
        // 0.5 to 1.3 % short), and a cell's last steps add less than a step of fp16 and are dropped.
        const auto near = [&](double x) { return std::abs(x - burned) <= 0.02 * burned; };
        check(near(rO) && near(rT) && near(rS),
              "G: and over the box, to 2 %");
    }

    // ── H: ignition, and the air running out ─────────────────────────────────
    void caseBurnLimits(Rig& rig) {
        std::printf("\n== H  ignition and oxygen: a sealed box of still air, a cold fuel cloud and a hot rich one, "
                    "64^3 ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs = sim.gs();
        stillAir(gs);
        // Cold: fuel with no heat. Rich and hot: up to 0.9 of fuel where the air can burn 0.4.
        gs.sources.push_back(stillSource(Vector3(0.45f, 0.8f, 0.f), 0.3f, 0.f, 0.f, 2.f));
        gs.sources.push_back(stillSource(Vector3(-0.45f, 0.8f, 0.f), 0.3f, 0.f, 4.f, 3.f));
        sim.runToSeconds(kLayDown);
        State s0, s1, s2;
        if (!sim.read(s0)) {
            check(false, "H: the solver state reads back");
            return;
        }
        gs.sources.clear();
        gs.ignitionTemperature = kIgnite;
        sim.runToSeconds(kLayDown + kBurn);
        if (!sim.read(s1)) return;
        sim.runToSeconds(kLayDown + 2.0 * kBurn);
        if (!sim.read(s2)) return;

        const View v           = sim.view(s1);
        int        cold        = 0, coldMoved = 0, rich = 0, moved = 0;
        double     minUsed     = 1.0, worstLeft = 0.0, left = 0.0;
        const auto sameScalars = [](const State& a, const State& b, size_t c) {
            return a.fuel[c] == b.fuel[c] && a.oxygenDeficit[c] == b.oxygenDeficit[c] &&
                   a.temperature[c] == b.temperature[c] && a.density[c] == b.density[c];
        };
        for (int k = 0; k < v.n; ++k)
            for (int j = 0; j < v.n; ++j)
                for (int i = 0; i < v.n; ++i) {
                    if (v.solidSmoke(i, j, k)) continue;
                    const size_t c = v.id(i, j, k);
                    moved += sameScalars(s1, s2, c) ? 0 : 1;
                    const float f0 = s0.fuel[c];
                    if (f0 <= 0.f) continue;
                    if (s0.temperature[c] <= kIgnite) {
                        ++cold;
                        coldMoved += sameScalars(s0, s1, c) ? 0 : 1;
                    } else if (f0 >= 1.f / kOxygenPerFuel + 0.05f) {
                        ++rich;
                        minUsed = std::min(minUsed, double(s1.oxygenDeficit[c]));
                        // All the oxygen there was burned the share of the fuel it could; the rest is left.
                        const double expect = f0 - (1.0 - s0.oxygenDeficit[c]) / kOxygenPerFuel;
                        worstLeft           = std::max(worstLeft, std::abs(double(s1.fuel[c]) - expect));
                        left += s1.fuel[c];
                    }
                }
        std::printf("  below the ignition: %d cells with fuel, %d of them changed\n", cold, coldMoved);
        std::printf("  rich and lit: %d cells, oxygen used >= %.5f, fuel left %.5f (worst cell %.5f from fuel - "
                    "1/oxygenPerFuel)\n",
                    rich, minUsed, left * v.cellVolume(), worstLeft);
        std::printf("  the next %.1f s: %d cells changed\n", kBurn, moved);
        check(cold > 200 && coldMoved == 0, "H: fuel below the ignition temperature does not burn (no such cell changes)");
        check(rich > 100 && minUsed >= 0.995 && worstLeft <= 0.01,
              "H: where the air runs out the fire stops with the fuel it could not burn left over (oxygen used "
              ">= 99.5 %, fuel left within 0.01 of fuel - 1/oxygenPerFuel)");
        check(moved == 0, "H: and once it has stopped nothing burns: another 0.5 s changes no cell");
    }

    // ── I: the flame's gas leaves it ─────────────────────────────────────────
    // The burn releases gas (GridSmoke::expansion) and the projection must leave it there: div u = E in a burning
    // cell where it leaves div u = 0 elsewhere. As in A, measured with the solver's own stencil: after the projection
    // div u - E = -(L p - (div_before - E)), minus the solve's residual, so the velocity keeps the expansion to that
    // residual (and fp16's rounding of the faces).
    void caseExpansion(Rig& rig) {
        std::printf("\n== I  expansion: an open fire, 1 s, 64^3, 2 m box, 200 pressure sweeps ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 64);
        auto& gs              = sim.gs();
        gs.solidFloor         = true;
        gs.pressureIterations = 200;
        gs.expansion          = 2.f;
        // A fuel source hot enough to light itself.
        ParticleField::GridSmoke::Source s = plumeSource(Vector3(0.f, 0.3f, 0.f), 0.2f);
        s.density                          = 0.f;
        s.temperature                      = 4.f;
        s.fuel                             = 3.f;
        s.velocity                         = Vector3(0.f, 1.f, 0.f);
        s.velocityBlend                    = 2.f;
        gs.sources.push_back(s);
        sim.runToSeconds(1.0);
        State st;
        if (!sim.read(st)) {
            check(false, "I: the solver state reads back");
            return;
        }
        const View          v = sim.view(st);
        std::vector<double> errAll, resAll, floorAll, errLit, resLit, floorLit, eLit;
        double              eMax = 0.0;
        for (int k = 0; k < v.m; ++k)
            for (int j = 0; j < v.m; ++j)
                for (int i = 0; i < v.m; ++i) {
                    if (v.solid(i, j, k)) continue;
                    const double E   = st.expansion[v.fid(i, j, k)];
                    const double err = v.divergence(i, j, k) - E;
                    const double res = v.solveResidual(i, j, k);
                    const double fl  = v.vel(i, j, k).length() * std::ldexp(1.0, -11) * std::sqrt(6.0) / v.airCell.x;
                    errAll.push_back(err);
                    resAll.push_back(res);
                    floorAll.push_back(fl);
                    if (E > 0.0) {
                        errLit.push_back(err);
                        resLit.push_back(res);
                        floorLit.push_back(fl);
                        eLit.push_back(E);
                        eMax = std::max(eMax, E);
                    }
                }
        std::printf("  %zu burning cells: expansion RMS %.4f /s, max %.4f /s\n", eLit.size(), rms(eLit), eMax);
        std::printf("  %-14s  %11s  %11s  %11s\n", "RMS (1/s)", "div u - E", "solve resid", "fp16 floor");
        std::printf("  %-14s  %11.5f  %11.5f  %11.5f\n", "burning cells", rms(errLit), rms(resLit), rms(floorLit));
        std::printf("  %-14s  %11.5f  %11.5f  %11.5f\n", "all open cells", rms(errAll), rms(resAll), rms(floorAll));
        check(eLit.size() > 50 && rms(eLit) > 0.1, "I: the fire burns and releases gas");
        check(rms(errLit) <= 1.25 * rms(resLit) + 2.0 * rms(floorLit) &&
                      rms(errAll) <= 1.25 * rms(resAll) + 2.0 * rms(floorAll),
              "I: the projected velocity's divergence is the expansion to the solve's residual (div u - E <= 1.25 x "
              "solve residual + 2 x fp16 floor, burning cells and all cells)");
        check(rms(errLit) <= 0.05 * rms(eLit), "I: the burning cells keep their expansion (div u within 5 % of E)");
    }

    // ── J: the fire's light ──────────────────────────────────────────────────
    // A burning field throws its glow on its surroundings as point lights: the glow summed per octant of its box on
    // the device (smoke_glow.comp) and read back a couple of frames late (VulkanRenderer::readGridSmokeLight). The sum
    // must be the one the host makes from the solver's own state (readGridSmoke) through the emission the march
    // draws: sigma as the write pass stores it (Q20.12 of density x GridSmoke::sigma, truncated), the march's feather
    // at the box's faces (none at a solid floor, density_feather.glsl), the glow's fade from 700 to 1000 K and the
    // visible blackbody (blackbody.glsl's flameRGB), times the cells' volume. The clock is held still for a few
    // frames first, so the sum that comes back is of the state readGridSmoke reads.
    //
    // The tolerance. The device reads the temperature as the r16f the write pass stored, which the host reproduces
    // by rounding its kelvin to the nearest half. A device that rounds toward zero instead stores up to one step less
    // (1 K below 2048 K, 2 K above), all of it in one direction, and flameRGB moves by 23587 / T^2 per kelvin: 1 %
    // in a 1500 K cell, 0.6 % in a 2000 K one, and the sum is the hot cells'; float sums in another order add 1e-5.
    // So 1 % for an octant's sum, and a tenth of a cell for its centroid.
    constexpr double kLum[3] = {0.2126, 0.7152, 0.0722};

    // blackbody.glsl's flameRGB, in double: the colour fit times Planck's red radiance, normalised to 2000 K and
    // stopping at kFlameMaxK (3000 K).
    void flame(double T, double out[3]) {
        const double Tc = std::clamp(T, 500.0, 3000.0);
        const double s  = Tc * 0.001;
        const double u  = std::max(s - 2.09, 0.0);
        const double m  = std::exp(23587.0 * (0.0005 - 1.0 / Tc));
        out[0] = m;
        out[1] = std::clamp(0.22394 * s - 0.18818, 0.0, 1.0) * m;
        out[2] = std::clamp(u * (0.17759 + 0.01179 * u), 0.0, 1.0) * m;
    }

    double smooth(double e0, double e1, double x) {
        const double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    }

    // x rounded to the nearest binary16 (ties to even): what an r16f store keeps of a positive normal value.
    float nearestHalf(float x) {
        if (!(x > 0.f)) return 0.f;
        int e = 0;
        std::frexp(x, &e);// x = m 2^e, m in [0.5, 1): the half's step there is 2^(e - 11)
        const double step = std::ldexp(1.0, e - 11);
        return float(std::nearbyint(double(x) / step) * step);
    }

    struct OctantSum {
        double rgb[3]{}, lum = 0.0, at[3]{};// at: luminance-weighted world position
    };

    // The host's sum, octant by octant, of the glow as the march draws it over a floor that is solid (its face not
    // feathered) or open (feathered like the others).
    std::array<OctantSum, 8> hostGlow(const View& v, const State& st, const ParticleField::GridSmoke& gs,
                                      float emissiveIntensity, bool solidFloor) {
        const float              sigFixed = std::max(gs.sigma, 0.f) * 4096.f;// SmokeGrid::plan's phys1.w
        const int                h        = v.n / 2;
        std::array<OctantSum, 8> sum{};
        for (int k = 0; k < v.n; ++k)
            for (int j = 0; j < v.n; ++j)
                for (int i = 0; i < v.n; ++i) {
                    const size_t c = v.id(i, j, k);
                    // smoke_write.comp's kelvin, as its r16f store keeps it.
                    const float K = nearestHalf(std::clamp(gs.kAmbientKelvin + gs.temperatureScale * st.temperature[c],
                                                           0.f, 60000.f));
                    if (!(K > 700.f)) continue;
                    const float  q       = std::clamp(st.density[c] * sigFixed, 0.f, 4.0e9f);
                    const double sig     = double(std::uint32_t(q)) / 4096.0;
                    const int    cell[3] = {i, j, k};
                    double       fw      = 1.0;
                    for (int a = 0; a < 3; ++a) {
                        const double t = (cell[a] + 0.5) / v.n;
                        if (!(solidFloor && a == 1)) fw *= smooth(0.0, 0.045, t);
                        fw *= smooth(0.0, 0.045, 1.0 - t);
                    }
                    double bb[3];
                    flame(K, bb);
                    const double w = sig * fw * smooth(700.0, 1000.0, K) * double(emissiveIntensity) * v.cellVolume();
                    const int    o = (i >= h ? 1 : 0) | (j >= h ? 2 : 0) | (k >= h ? 4 : 0);
                    OctantSum&   e = sum[o];
                    double       l = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        e.rgb[a] += w * bb[a];
                        l += kLum[a] * w * bb[a];
                    }
                    e.lum += l;
                    const Vector3 p = v.world(i, j, k);
                    e.at[0] += l * p.x;
                    e.at[1] += l * p.y;
                    e.at[2] += l * p.z;
                }
        return sum;
    }

    void caseFireLight(Rig& rig) {
        std::printf("\n== J  fire light: a fire burning off-centre in a 2 m box, 1 s, 64^3, its glow summed per octant ==\n");
        const Vector3 centre(0.2f, 1.f, -0.1f);
        Sim           sim(rig, centre, Vector3(1.f, 1.f, 1.f), 64);
        auto&         gs = sim.gs();
        gs.solidFloor    = true;
        gs.expansion     = 2.f;
        // A fuel source hot enough to light itself, in the box's upper-x, lower-y, lower-z octant.
        const Vector3 burner(0.45f, 0.25f, -0.4f);
        ParticleField::GridSmoke::Source s = plumeSource(burner, 0.2f);
        s.density                          = 0.f;
        s.temperature                      = 4.f;
        s.fuel                             = 3.f;
        s.velocity                         = Vector3(0.f, 1.f, 0.f);
        s.velocityBlend                    = 2.f;
        gs.sources.push_back(s);
        auto& dr             = sim.field().densityRepr();
        dr.emissiveIntensity = 10.f;
        sim.runToSeconds(1.0);
        sim.hold(4);

        VulkanRenderer::GridSmokeLight light;
        State                          st;
        if (!rig.renderer.readGridSmokeLight(sim.field(), light) || !sim.read(st)) {
            check(false, "J: the fire's light and the solver state read back");
            return;
        }

        const View v    = sim.view(st);
        const auto host = hostGlow(v, st, gs, dr.emissiveIntensity, true);

        double totalHost = 0.0, totalDev = 0.0, worst = 0.0, worstAt = 0.0, glowAt[3] = {0.0, 0.0, 0.0};
        for (const OctantSum& o : host) totalHost += o.rgb[0];
        for (const auto& o : light.octants) totalDev += o.intensity.x;
        std::printf("  %-6s  %-31s  %-31s  %-23s  %-6s  %s\n", "octant", "intensity, device (W/sr rgb)",
                    "intensity, host", "centroid, device (m)", "spread", "light");
        for (int i = 0; i < 8; ++i) {
            const auto&      d = light.octants[i];
            const OctantSum& e = host[i];
            const double     dev[3] = {d.intensity.x, d.intensity.y, d.intensity.z};
            std::printf("  %6d  %9.4f %9.4f %9.4f    %9.4f %9.4f %9.4f    %6.3f %6.3f %6.3f  %6.3f  %s\n", i, dev[0],
                        dev[1], dev[2], e.rgb[0], e.rgb[1], e.rgb[2], d.centroid.x, d.centroid.y, d.centroid.z,
                        d.spread, d.lit ? "yes" : "-");
            // Each channel within 1 % of the host's, or within 1 % of the whole fire's for an octant too dim to say.
            for (int a = 0; a < 3; ++a)
                worst = std::max(worst, std::abs(dev[a] - e.rgb[a]) / std::max(e.rgb[a], 0.01 * totalHost));
            if (e.lum > 0.01 * (totalHost * kLum[0])) {
                const Vector3 c(float(e.at[0] / e.lum), float(e.at[1] / e.lum), float(e.at[2] / e.lum));
                worstAt = std::max(worstAt, double(c.distanceTo(d.centroid) / v.cell.x));
            }
            const double l = kLum[0] * dev[0] + kLum[1] * dev[1] + kLum[2] * dev[2];
            for (int a = 0; a < 3; ++a) glowAt[a] += l * double(d.centroid[a]);
        }
        double lumDev = 0.0;
        for (const auto& o : light.octants) lumDev += kLum[0] * o.intensity.x + kLum[1] * o.intensity.y + kLum[2] * o.intensity.z;
        const Vector3 glow(float(glowAt[0] / std::max(lumDev, 1e-30)), float(glowAt[1] / std::max(lumDev, 1e-30)),
                           float(glowAt[2] / std::max(lumDev, 1e-30)));
        const float across = std::hypot(glow.x - burner.x, glow.z - burner.z);
        std::printf("  red: device %.4f, host %.4f W/sr (%+.3f %%); worst channel %.3f %% off, worst centroid %.3f "
                    "cells off\n",
                    totalDev, totalHost, 100.0 * (totalDev - totalHost) / std::max(totalHost, 1e-30), 100.0 * worst,
                    worstAt);
        std::printf("  the glow's centre (%.3f, %.3f, %.3f) m: %.3f m across from the burner, %.3f m above it; %u "
                    "light(s)\n",
                    glow.x, glow.y, glow.z, across, glow.y - burner.y, light.lights);
        check(totalHost > 0.0 && light.lights > 0, "J: the fire glows, and its glow comes back as lights");
        check(worst <= 0.01, "J: the device's octant sums are the host's from the solver's state, to 1 % per channel");
        check(worstAt <= 0.1, "J: and their centroids are the host's, to a tenth of a cell");
        check(across <= 0.25f && glow.y > burner.y,
              "J: the light sits over the burner (the glow's centre within 0.25 m across, and above it)");

        // No glow, no light: at once, from the frame the intensity drops.
        dr.emissiveIntensity = 0.f;
        sim.hold(1);
        VulkanRenderer::GridSmokeLight off;
        const bool                     dark = !rig.renderer.readGridSmokeLight(sim.field(), off) || off.lights == 0;
        dr.emissiveIntensity                = 10.f;
        sim.hold(4);
        VulkanRenderer::GridSmokeLight back;
        const bool                     lit = rig.renderer.readGridSmokeLight(sim.field(), back) && back.lights > 0;
        gs.lightScale                      = 0.f;
        sim.hold(1);
        VulkanRenderer::GridSmokeLight unlit;
        const bool                     none = !rig.renderer.readGridSmokeLight(sim.field(), unlit) || unlit.lights == 0;
        std::printf("  emissiveIntensity 0: %u light(s); back to 10: %u; lightScale 0: %u\n", dark ? 0u : off.lights,
                    back.lights, none ? 0u : unlit.lights);
        check(dark && lit, "J: with emissiveIntensity 0 the fire adds no light (and with it back, it does again)");
        check(none, "J: with lightScale 0 the fire adds no light");
    }

    // The fire above rises clear of the floor, so its sums hardly know whether the floor's face is feathered. Here
    // hot soot lies ON the floor: a source half sunk in it, in air nothing moves (no buoyancy, no weight), so the glow
    // is the source's own shape. On the solid floor the sums take that face whole; with the floor then opened and the
    // clock still, which changes only what is drawn, the same smoke is feathered there as at the other faces.
    void caseFloorGlow(Rig& rig) {
        std::printf("\n== J  glow on the floor: hot soot half sunk in the floor of a 2 m box, 0.5 s, 32^3 ==\n");
        Sim   sim(rig, Vector3(0.2f, 1.f, -0.1f), Vector3(1.f, 1.f, 1.f), 32);
        auto& gs      = sim.gs();
        gs.solidFloor = true;
        gs.buoyancy   = 0.f;
        gs.weight     = 0.f;
        ParticleField::GridSmoke::Source s = plumeSource(Vector3(0.45f, 0.f, -0.4f), 0.3f);
        s.temperature                      = 7.f;// about 2000 K at its heart, as a flame's: the tolerance above
        s.velocity                         = Vector3(0.f, 0.f, 0.f);
        s.velocityBlend                    = 0.f;
        gs.sources.push_back(s);
        auto& dr             = sim.field().densityRepr();
        dr.emissiveIntensity = 10.f;
        sim.runToSeconds(0.5);
        sim.hold(4);

        State                          st;
        VulkanRenderer::GridSmokeLight solid, open;
        const bool                     read = rig.renderer.readGridSmokeLight(sim.field(), solid) && sim.read(st);
        gs.solidFloor                       = false;
        sim.hold(4);
        if (!read || !rig.renderer.readGridSmokeLight(sim.field(), open)) {
            check(false, "J: the floor's glow and the solver state read back");
            return;
        }

        const View v = sim.view(st);
        double     total[2]{}, worst[2]{};// the solid floor, the open one
        for (const bool isOpen : {false, true}) {
            const auto  host  = hostGlow(v, st, gs, dr.emissiveIntensity, !isOpen);
            const auto& light = isOpen ? open : solid;
            for (const OctantSum& o : host) total[isOpen] += o.rgb[0];
            for (int i = 0; i < 8; ++i) {
                const double dev[3] = {light.octants[i].intensity.x, light.octants[i].intensity.y,
                                       light.octants[i].intensity.z};
                for (int a = 0; a < 3; ++a)
                    worst[isOpen] = std::max(worst[isOpen], std::abs(dev[a] - host[i].rgb[a]) /
                                                                    std::max(host[i].rgb[a], 0.01 * total[isOpen]));
            }
        }
        const double share = (total[0] - total[1]) / std::max(total[0], 1e-30);
        std::printf("  red, host: floor solid %.4g, open %.4g W/sr (a feather at the floor takes %.1f %%); device "
                    "worst channel off %.3f %% and %.3f %%\n",
                    total[0], total[1], 100.0 * share, 100.0 * worst[0], 100.0 * worst[1]);
        check(share >= 0.05, "J: the floor holds enough of this glow that a feather there shows in the sums");
        check(worst[0] <= 0.01, "J: on a solid floor the glow is summed with the floor's face whole (to 1 %)");
        check(worst[1] <= 0.01, "J: with the floor open its face is feathered like the others (to 1 %)");
    }

    // ── K: a source's force is the momentum the air gets ─────────────────────
    // A push in still air with every face of the box open: the projection's pressure is zero outside, so its
    // gradient sums to nothing over the box (each line of faces telescopes to the two outside values) and it only
    // moves momentum around. With nothing else acting on the air (no buoyancy, confinement, eddies or drag) the
    // air's momentum is then the force times the time it has pushed, while the jet is still inside the box. That
    // is what makes `force` a fan: a pull (`velocity`) gives the air whatever the relaxation leaves it.
    void caseRotorWake(Rig& rig);

    void caseForce(Rig& rig) {
        std::printf("\n== K  force: a 2 N push down in still, open air, 64^3 ==\n");
        Sim   sim(rig, Vector3(0.f, 0.f, 0.f), Vector3(1.5f, 1.5f, 1.5f), 64);
        auto& gs        = sim.gs();
        gs.solidFloor   = false;
        gs.buoyancy     = 0.f;
        gs.weight       = 0.f;
        gs.vorticity    = 0.f;
        gs.turbulence   = 0.f;
        gs.damping      = 0.f;
        gs.dissipation  = 0.f;
        gs.cooling      = 0.f;
        gs.boundaryFade = 0.f;
        gs.maxSpeed     = 100.f;
        ParticleField::GridSmoke::Source s;
        s.position      = Vector3(0.f, 0.7f, 0.f);
        s.radius        = 0.25f;// 5.3 cells
        s.density       = 0.f;
        s.temperature   = 0.f;
        s.velocityBlend = 0.f;
        s.noise         = 0.f;
        s.force         = Vector3(0.f, -2.f, 0.f);
        gs.sources.push_back(s);
        // The air's momentum on each axis: every face carries the air of one cell's volume.
        const auto momentum = [&](const State& st, double p[3], double& vmax) {
            const View v = sim.view(st);
            p[0] = p[1] = p[2] = vmax = 0.0;
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < v.m + (a == 2); ++k)
                    for (int j = 0; j < v.m + (a == 1); ++j)
                        for (int i = 0; i < v.m + (a == 0); ++i) {
                            const double u = v.stored(a, i, j, k);
                            p[a] += u;
                            vmax = std::max(vmax, std::abs(u));
                        }
            const double rhoV = double(ParticleField::GridSmoke::kAirDensity) * v.airCellVolume();
            for (int a = 0; a < 3; ++a) p[a] *= rhoV;
        };
        // Early, while the jet is slow, nothing but the push and the projection has touched the momentum. Later
        // the advection, which does not keep momentum exactly (a semi-Lagrangian MacCormack step), drifts it a few
        // per cent as the jet speeds past two cells a step.
        double early = 0.0, sideways = 0.0, late = 0.0, vmax = 0.0;
        for (int steps : {6, 18}) {
            sim.runTo(steps);
            State st;
            if (!sim.read(st)) {
                check(false, "K: the solver state reads back");
                return;
            }
            double p[3];
            momentum(st, p, vmax);
            const double impulse = double(s.force.y) * steps * kDt;
            const double err     = (p[1] - impulse) / std::abs(impulse);
            std::printf("  after %2d steps (%.2f s): momentum (%.4f, %.4f, %.4f) kg m/s, force x time %.4f (%+.2f %%), "
                        "fastest face %.2f m/s\n",
                        steps, steps * kDt, p[0], p[1], p[2], impulse, 100.0 * err, vmax);
            if (steps == 6) early = std::abs(err);
            else late = std::abs(err);
            sideways = std::max(sideways, std::max(std::abs(p[0]), std::abs(p[2])) / std::abs(impulse));
        }
        check(early <= 0.01, "K: the push gives the air the force times the time it pushed (to 1 % at 0.1 s)");
        check(late <= 0.06, "K: and the advection leaves it within 6 % by 0.3 s, the jet at 7 m/s");
        check(sideways <= 0.01, "K: none of it goes sideways (under 1 % of it on each other axis)");
        caseRotorWake(rig);
    }

    // A rotor as a push: an M350 rotor's hover thrust (17.9 N, the 21 in prop, R 0.267 m) on a ball of 1.7 R. The
    // weight is heaviest at the ball's centre, so a ball drives its air like a disc about 0.6 of its radius: at 1.7 R
    // the wake leaves at momentum theory's far-wake speed, 2 v_i = 2 sqrt(T / (2 rho pi R^2)) (ParticleField.hpp,
    // A SOURCE). Measured on the axis 2 R and 4 R below the centre, 0.5 s on, the jet's front well clear of the box.
    void caseRotorWake(Rig& rig) {
        const float R = 0.2667f, T = 17.9f;
        const float vi = std::sqrt(T / (2.f * ParticleField::GridSmoke::kAirDensity * 3.14159265f * R * R));
        std::printf("  a rotor: %.1f N on a ball of 1.7 R (R %.3f m) in a 6 m box, 128^3; momentum theory's far wake "
                    "2 v_i = %.2f m/s\n", T, R, 2.f * vi);
        Sim   sim(rig, Vector3(0.f, 0.f, 0.f), Vector3(3.f, 3.f, 3.f), 128);
        auto& gs      = sim.gs();
        gs.solidFloor = false;
        gs.buoyancy = gs.weight = gs.vorticity = gs.turbulence = gs.damping = gs.dissipation = gs.cooling = 0.f;
        gs.boundaryFade = 0.f;
        gs.maxSpeed     = 100.f;
        ParticleField::GridSmoke::Source s;
        s.position      = Vector3(0.f, 1.5f, 0.f);
        s.radius        = 1.7f * R;
        s.density       = 0.f;
        s.temperature   = 0.f;
        s.velocityBlend = 0.f;
        s.noise         = 0.f;
        s.force         = Vector3(0.f, -T, 0.f);
        gs.sources.push_back(s);
        sim.runTo(30);
        State st;
        if (!sim.read(st)) {
            check(false, "K: the rotor's solver state reads back");
            return;
        }
        const View v = sim.view(st);
        // The downward speed of the faces round the axis at a height, the mean of a 3 x 3 patch.
        const auto wake = [&](float below) {
            const int c = v.m / 2, j = int(std::lround((s.position.y - below - v.lo.y) / v.airCell.y));
            double    sum = 0.0;
            for (int dk = -1; dk <= 1; ++dk)
                for (int di = -1; di <= 1; ++di) sum -= v.stored(1, c + di, j, c + dk);
            return sum / 9.0;
        };
        const double w2 = wake(2.f * R), w4 = wake(4.f * R);
        std::printf("  after 30 steps (0.50 s): the wake on the axis %.2f m/s 2 R below, %.2f m/s 4 R below\n", w2, w4);
        check(std::abs(w2 - 2.0 * vi) <= 0.1 * 2.0 * vi && std::abs(w4 - 2.0 * vi) <= 0.1 * 2.0 * vi,
              "K: a rotor's thrust pushed on a ball of 1.7 R leaves at momentum theory's far-wake speed (to 10 %)");
    }

    // ── L: an empty field sleeps, and wakes exactly ──────────────────────────
    // A field with no source in still air runs no steps and binds no volume (SmokeGrid::plan, THE EMPTY FIELD
    // SLEEPS): its solver never runs, so its state does not read back. Its clock runs on, so when its first source
    // comes it takes the steps it would have taken, from the state it would have had. Its twin is kept awake by a
    // source that never reaches the box, whose every step must leave the empty grid empty; then both get the same
    // source and their states must agree bit for bit. Twice: a solid floor in still air (a campfire's field), and an
    // open box in a wind (the lightning film's: the wind is outside air, nothing to the solver). A floor in a wind
    // does not sleep (it drags the wind into a boundary layer, smoke or no smoke), nor does a field in eddies;
    // paused, a field never runs, and its smoke holds still while it is paused; a reset field with no source
    // sleeps again and wakes on its next source.
    void caseSleep(Rig& rig) {
        std::printf("\n== L  sleep: an empty field in still air runs nothing, and wakes as it would have, 48^3 ==\n");
        const Vector3           c(0.f, 1.f, 0.f), h(1.f, 1.f, 1.f);
        constexpr std::uint32_t res = 48;
        const auto              plume = plumeSource(Vector3(0.f, 0.3f, 0.f), 0.2f);
        const auto              density = [](const State& s) {
            double sum = 0.0;
            for (float x : s.density) sum += x;
            return sum;
        };
        // What an empty grid does not hold: any scalar, and any velocity but the wind (a face the box does not have
        // reads 0, the others the wind: the readback adds it to the stored air).
        const auto held = [](const State& s, const Vector3& wind) {
            double sum = 0.0;
            for (const auto* v : {&s.density, &s.temperature, &s.fuel, &s.oxygenDeficit, &s.expansion, &s.pressure,
                                  &s.divergence})
                for (float x : *v) sum += std::abs(double(x));
            for (size_t i = 0; i < s.velocity.size(); ++i) {
                const float v = s.velocity[i], w = wind[int(i % 3u)];
                if (v != 0.f && v != w) sum += std::abs(double(v) - double(w));
            }
            return sum;
        };
        struct Air {
            const char* name;
            bool        floor;
            Vector3     wind;
        };
        for (const Air& air : {Air{"a solid floor in still air", true, Vector3()},
                               Air{"an open box in a wind", false, Vector3(1.6f, 0.f, -0.4f)}}) {
            std::printf("  -- %s\n", air.name);
            Sim a(rig, c, h, res), b(rig, c, h, res);
            for (Sim* s : {&a, &b}) {
                s->gs().solidFloor = air.floor;
                s->gs().wind       = air.wind;
            }
            b.gs().sources.push_back(plumeSource(Vector3(0.f, 50.f, 0.f), 0.2f));// far above the box
            // Both clocks together: frame f is half a step past f * kStepsPerFrame steps.
            int        f     = 0;
            const auto frame = [&] {
                a.gs().time = b.gs().time = (double(f * kStepsPerFrame) + 0.5) * kDt;
                rig.canvas.animateOnce([&] { rig.renderer.render(rig.scene, rig.camera); });
                ++f;
            };
            for (int i = 0; i < 6; ++i) frame();
            State      sa, sb;
            const bool aRan = a.read(sa), bRan = b.read(sb);
            std::printf("  after %d steps empty: the sleeper %s, its twin holds %.3g\n", (f - 1) * kStepsPerFrame,
                        aRan ? "RAN" : "never ran", bRan ? held(sb, air.wind) : -1.0);
            check(!aRan, std::string("L: the empty field never ran its solver (") + air.name + ")");
            check(bRan && held(sb, air.wind) == 0.0,
                  std::string("L: the twin's steps keep its empty grid empty (") + air.name + ")");

            a.gs().sources = {plume};
            b.gs().sources = {plume};
            for (int i = 0; i < 5; ++i) frame();
            if (!a.read(sa) || !b.read(sb)) {
                check(false, "L: both states read back once the source is on");
                return;
            }
            size_t     differ = 0, n = 0;
            const auto cmp    = [&](const std::vector<float>& x, const std::vector<float>& y) {
                n += x.size();
                if (x.size() != y.size()) {
                    differ += std::max(x.size(), y.size());
                    return;
                }
                for (size_t i = 0; i < x.size(); ++i) differ += x[i] != y[i] ? 1u : 0u;
            };
            cmp(sa.velocity, sb.velocity);
            cmp(sa.density, sb.density);
            cmp(sa.temperature, sb.temperature);
            cmp(sa.fuel, sb.fuel);
            cmp(sa.oxygenDeficit, sb.oxygenDeficit);
            cmp(sa.expansion, sb.expansion);
            cmp(sa.pressure, sb.pressure);
            cmp(sa.divergence, sb.divergence);
            std::printf("  %d steps after the source: smoke %.4f (twin %.4f), %zu of %zu values differ\n",
                        4 * kStepsPerFrame, density(sa), density(sb), differ, n);
            check(density(sa) > 0.0 && differ == 0,
                  std::string("L: woken, its state is its awake twin's, bit for bit (") + air.name + ")");

            // Reset with no source: it sleeps again (nothing reads back), and its next source wakes it.
            a.gs().sources.clear();
            a.field().resetGridSmoke();
            frame();
            frame();
            const bool slept = !a.read(sa);
            a.gs().sources = {plume};
            frame();
            frame();
            const bool woke = a.read(sa) && density(sa) > 0.0;
            std::printf("  reset with no source: %s; a source again: %s\n", slept ? "asleep" : "RAN", woke ? "smoke" : "NONE");
            check(slept && woke, "L: a reset field with no source sleeps, and its next source wakes it");
        }
        for (const Air& air : {Air{"a solid floor in a wind", true, Vector3(1.6f, 0.f, -0.4f)},
                               Air{"eddies", false, Vector3()}}) {
            // The floor drags the wind (its boundary layer), eddies stir the air: the empty air moves, and the smoke
            // will meet it, so no sleep.
            Sim e(rig, c, h, res);
            e.gs().solidFloor = air.floor;
            e.gs().wind       = air.wind;
            if (!air.floor) {
                e.gs().turbulence      = 0.8f;
                e.gs().turbulenceScale = 0.6f;
            }
            e.runTo(4 * kStepsPerFrame);
            State        se;
            const double moved = e.read(se) ? held(se, air.wind) : -1.0;
            std::printf("  %s, empty: %s (%.3g)\n", air.name, moved > 0.0 ? "awake, its air moves" : "ASLEEP or still", moved);
            check(moved > 0.0, std::string("L: an empty field does not sleep where its air moves (") + air.name + ")");
        }
        {
            Sim p(rig, c, h, res);
            p.gs().turbulence      = 0.8f;
            p.gs().turbulenceScale = 0.6f;
            p.gs().paused          = true;
            p.runTo(4 * kStepsPerFrame);
            State s0, s1, s2;
            check(!p.read(s0), "L: paused, the empty field in eddies never runs");
            p.gs().paused  = false;
            p.gs().sources = {plume};
            p.runTo(8 * kStepsPerFrame);
            p.gs().sources.clear();
            p.gs().paused = true;
            const bool r0 = p.read(s0);
            p.runTo(12 * kStepsPerFrame);
            const bool r1 = p.read(s1);
            p.gs().paused = false;
            p.runTo(14 * kStepsPerFrame);
            const bool r2 = p.read(s2);
            const bool held = r0 && r1 && density(s0) > 0.0 && s0.velocity == s1.velocity && s0.density == s1.density &&
                              s0.temperature == s1.temperature;
            const bool moves = r2 && s2.density != s1.density;
            std::printf("  paused with smoke %.4f over 4 frames: %s; resumed: %s\n", r0 ? density(s0) : -1.0,
                        held ? "held" : "CHANGED", moves ? "moves" : "STILL");
            check(held, "L: paused, the smoke holds still while the clock runs on");
            check(moves, "L: resumed, it moves again");
        }
    }

    // ── M: the two grids agree ───────────────────────────────────────────────
    // The smoke is solved on twice the cells per axis the air is. What the burn releases in an air cell's eight
    // smoke cells is what that air cell gives off: it takes their mean, so no gas is made or lost between the grids.
    // One burning step from still air: the advection is then the identity, and what a smoke cell's fuel lost is that
    // step's burn. The box is open, so the gas has somewhere to go.
    void caseGrids(Rig& rig) {
        std::printf("\n== M  two grids: one step's burn on the smoke grid (64^3), its gas on the air grid (32^3) ==\n");
        Sim  sim(rig, Vector3(0.f, 1.f, 0.f), Vector3(1.f, 1.f, 1.f), 32);
        auto& gs = sim.gs();
        stillAir(gs);
        gs.boxes.clear();
        gs.sources.push_back(stillSource(Vector3(0.f, 0.8f, 0.f), 0.35f, 0.5f, 4.f, 1.2f));
        sim.runToSeconds(kLayDown);
        State s0, s1;
        if (!sim.read(s0)) {
            check(false, "M: the solver state reads back");
            return;
        }
        gs.sources.clear();
        gs.ignitionTemperature = kIgnite;
        gs.expansion           = 2.f;
        sim.stepOnce();
        if (!sim.read(s1)) {
            check(false, "M: the solver state reads back after the step");
            return;
        }

        const View   v       = sim.view(s1);
        const double perFuel = double(gs.expansion) / kDt;
        double       worst = 0.0, released = 0.0, given = 0.0;
        int          lit = 0;
        for (int k = 0; k < v.m; ++k)
            for (int j = 0; j < v.m; ++j)
                for (int i = 0; i < v.m; ++i) {
                    double mean = 0.0, fuelStep = 0.0;
                    for (int o = 0; o < 8; ++o) {
                        const size_t c = v.id(2 * i + (o & 1), 2 * j + ((o >> 1) & 1), 2 * k + ((o >> 2) & 1));
                        mean += (double(s0.fuel[c]) - s1.fuel[c]) * perFuel / 8.0;
                        fuelStep = std::max(fuelStep, ulp16(s0.fuel[c]));
                    }
                    const double e = s1.expansion[v.fid(i, j, k)];
                    released += mean * v.airCellVolume();
                    given += e * v.airCellVolume();
                    if (mean <= 0.0 && e <= 0.0) continue;
                    ++lit;
                    // The fuel's own rounding, times what it releases, and a couple of fp16 steps of the stores.
                    worst = std::max(worst, std::abs(e - mean) / (fuelStep * perFuel + 2.0 * ulp16(std::max(e, mean))));
                }
        std::printf("  %d air cells give off gas: %.6f m^3/s against %.6f from their smoke cells' burn (%+.3f %%); "
                    "worst cell %.2f of its fp16 bound\n",
                    lit, given, released, 100.0 * (given - released) / std::max(released, 1e-12), worst);
        check(lit > 50 && released > 0.0, "M: the hot cells burn and release gas");
        check(worst <= 1.0 && std::abs(given - released) <= 0.01 * released,
              "M: every air cell gives off the mean of what its eight smoke cells released (to fp16 rounding, the "
              "box's total to 1 %)");
    }

}// namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanGridSmoke_test", 96, 96);
    if (!gpu) return kSkipCode;
    VulkanRenderer& renderer = *gpu.renderer;
    renderer.setRenderScale(1.f);
    renderer.setDlss(false);
    renderer.setFsr(false);
    renderer.setAutoExposure(false);

    Scene scene;
    scene.add(AmbientLight::create(0xffffff, 1.f));
    auto camera = PerspectiveCamera::create(60.f, 1.f, 0.1f, 100.f);
    camera->position.set(0.f, 1.5f, 7.f);
    camera->lookAt(Vector3(0.f, 1.2f, 0.f));
    Rig rig{*gpu.canvas, renderer, scene, *camera};

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    // An argument picks cases by letter ("BD" runs B and D); none runs them all.
    const std::string only = argc > 1 ? argv[1] : "";
    const auto        want = [&](char c) { return only.empty() || only.find(c) != std::string::npos; };
    if (want('A')) caseProjection(rig);
    if (want('B')) caseSealedBox(rig);
    if (want('C')) caseWalls(rig);
    if (want('D')) caseSymmetry(rig);
    if (want('E')) caseStill(rig);
    if (want('F')) caseResolution(rig);
    if (want('G')) caseBurnBooks(rig);
    if (want('H')) caseBurnLimits(rig);
    if (want('I')) caseExpansion(rig);
    if (want('J')) {
        caseFireLight(rig);
        caseFloorGlow(rig);
    }
    if (want('K')) caseForce(rig);
    if (want('L')) caseSleep(rig);
    if (want('M')) caseGrids(rig);

    std::printf("\n");
    if (vulkan::validationActive()) {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        check(errs == 0, "the solver provokes no validation errors (" + std::to_string(errs) + ")");
    } else {
        std::printf("[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): the zero-error check did not run\n");
    }
    std::printf("\n%s: %d check(s) failed\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
