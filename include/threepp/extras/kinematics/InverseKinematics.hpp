// Inverse kinematics for a Robot, by damped least squares.
//
// Each iteration takes a Gauss-Newton step on the tool pose, along the exact
// Jacobian of the chain. The step is damped by the error that is left
// (Levenberg-Marquardt): far from the goal, or past the edge of the workspace,
// it is short and safe, and close to the goal it is nearly a plain Newton step.
// A joint the step would push through its limit is taken out and the step is
// solved again without it, so the joints that can still move do the work of the
// one that cannot. A redundant arm additionally gets a null-space pull toward a
// rest posture, which is what keeps a 7-DOF elbow in a comfortable
// configuration rather than wherever the pseudo-inverse happens to leave it.
//
// There are two ways to call it, told apart by dt:
//
//   solve(q, target)      Find a posture that puts the tool there. A descent
//                         from q can end in a corner of the joint limits, so one
//                         that fails is tried again from other postures (see
//                         IkOptions::restarts). The answer may be far from q.
//   solve(q, target, dt)  One control step from where the arm is. No joint moves
//                         faster than its limit and the solver never starts
//                         over, so the arm cannot jump to another configuration.
//
// Only the joints between the robot's root and the tool are solved for. A
// gripper's finger joints keep their slots in the joint vector but are never
// touched, so closing the hand can never be mistaken for a way to reach further.
//
// It knows nothing of collisions, accelerations or forces.
//
// The chain is copied out of the Robot and evaluated here in double precision.
// No SVD or eigensolver is required, so this has no external dependencies.
// Header-only.

#ifndef THREEPP_KINEMATICS_INVERSEKINEMATICS_HPP
#define THREEPP_KINEMATICS_INVERSEKINEMATICS_HPP

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Robot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    // How much of the tool pose the solve is required to reproduce.
    enum class IkTask {
        Position, // 3-DOF: reach the point, any orientation
        AxisAlign,// 5-DOF: reach the point AND aim the tool axis; spin about
                  //        that axis is left free, which is what a drill, a
                  //        suction cup or a symmetric two-finger grasp wants
        Pose      // 6-DOF: reproduce the full target transform
    };

    struct IkOptions {

        IkTask task = IkTask::Position;

        // The link the solver drives; empty for the robot's end effector. Each
        // solver keeps its own, so one Robot can carry several: a leg each on a
        // quadruped, an arm each on a torso. Read at construction.
        std::string toolLink;

        // Tool link -> tool centre point. The solve drives the TCP, so a tool of
        // any length or mounting is described here rather than in the URDF.
        Matrix4 toolOffset;

        // AxisAlign only. toolAxis is in the TOOL frame (+Z is the URDF
        // convention for an approach direction); targetAxis is in WORLD space.
        Vector3 toolAxis{0.f, 0.f, 1.f};
        Vector3 targetAxis{0.f, -1.f, 0.f};

        // Iterations per attempt. Every call takes at least one step, so a target
        // that creeps by less than the tolerance is still followed smoothly.
        int maxIterations = 100;
        float positionTolerance = 1e-5f;   // metres
        float orientationTolerance = 1e-5f;// radians

        // How many other starting postures to try when the solve from q does not
        // converge. They are spread over the joint ranges and are the same ones
        // every time, so a solve repeats exactly. If none of them converges, the
        // answer is the one found from q. Never used when a dt is given.
        int restarts = 20;

        // The damping that remains when the error is gone. It decides how hard
        // the arm works to follow a target through a singularity: more is
        // calmer, less is more exact. Must be > 0.
        float damping = 0.005f;

        // Weight on the orientation rows relative to the position rows. Below 1
        // the solver prefers to reach the point and only then straighten up,
        // which reads as natural motion; at 1 it fights position error to hold
        // the tool angle.
        float orientationWeight = 0.3f;

        // Null-space rest-posture pull: the share of the way to restPose that one
        // iteration goes. Zero disables it. Only does anything on a redundant
        // arm, where the null space is non-empty. A control loop makes about one
        // pull per call, so the faster the loop, the smaller this should be.
        // restPose is indexed by global DOF, like every other joint vector.
        float restPoseGain = 0.f;
        std::vector<float> restPose;

        // Damping used for the null-space PROJECTION, as opposed to the task
        // step. It has to be small: (I - J^+ J) built at a heavier damping leaks
        // O(lambda^2) of the posture bias straight into the tool pose.
        float nullSpaceDamping = 1e-3f;

        // A joint speed cap in rad/s or m/s, for running slower than the robot
        // can. With a dt, each joint is held to the lower of this and its own
        // limit (Robot::getJointSpeedLimit, from the URDF); zero leaves only its
        // own. When a joint would go too fast the tool is sent a shorter way
        // along the straight line to the target, so it falls behind on its path
        // rather than off it.
        float maxJointSpeed = 0.f;

        // Chain DOFs (global indices) the solver must leave where they are.
        // A robot whose two arms share a torso needs this: solving one arm
        // through the waist moves the other arm's hand, so a bimanual caller
        // locks the shared joints and solves each arm over its own. Read at
        // construction, like the chain itself.
        std::vector<size_t> lockedDofs;
    };

    struct IkResult {
        int iterations = 0;          // over all attempts
        int restarts = 0;            // other starting postures tried
        float positionError = 0.f;   // metres
        float orientationError = 0.f;// radians
        bool converged = false;
    };

    namespace detail {

        using IkVector = std::array<double, 3>;

        inline double ikDot(const IkVector& a, const IkVector& b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        inline IkVector ikCross(const IkVector& a, const IkVector& b) {
            return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        }

        inline IkVector ikUnit(const IkVector& a) {
            const double n = std::sqrt(ikDot(a, a));
            return n > 0.0 ? IkVector{a[0] / n, a[1] / n, a[2] / n} : a;
        }

        inline IkVector ikVector(const Vector3& v) {
            return {v.x, v.y, v.z};
        }

        // A transform in double precision: the columns of its 3x3 part, and the
        // origin.
        struct IkFrame {

            std::array<IkVector, 3> axes{IkVector{1, 0, 0}, IkVector{0, 1, 0}, IkVector{0, 0, 1}};
            IkVector origin{};

            static IkFrame from(const Matrix4& m) {
                const auto& e = m.elements;
                IkFrame f;
                for (int c = 0; c < 3; ++c) {
                    for (int r = 0; r < 3; ++r) f.axes[c][r] = e[c * 4 + r];
                    f.origin[c] = e[12 + c];
                }
                return f;
            }

            static IkFrame rotationAbout(const IkVector& a, double angle) {
                const double c = std::cos(angle), s = std::sin(angle), t = 1.0 - c;
                IkFrame f;
                f.axes[0] = {t * a[0] * a[0] + c, t * a[0] * a[1] + s * a[2], t * a[0] * a[2] - s * a[1]};
                f.axes[1] = {t * a[0] * a[1] - s * a[2], t * a[1] * a[1] + c, t * a[1] * a[2] + s * a[0]};
                f.axes[2] = {t * a[0] * a[2] + s * a[1], t * a[1] * a[2] - s * a[0], t * a[2] * a[2] + c};
                return f;
            }

            [[nodiscard]] IkVector direction(const IkVector& v) const {
                IkVector r{};
                for (int i = 0; i < 3; ++i) r[i] = axes[0][i] * v[0] + axes[1][i] * v[1] + axes[2][i] * v[2];
                return r;
            }

            [[nodiscard]] IkFrame operator*(const IkFrame& b) const {
                IkFrame r;
                for (int c = 0; c < 3; ++c) r.axes[c] = direction(b.axes[c]);
                r.origin = direction(b.origin);
                for (int i = 0; i < 3; ++i) r.origin[i] += origin[i];
                return r;
            }

            // The rotation alone, with any scale divided out.
            [[nodiscard]] std::array<IkVector, 3> rotation() const {
                return {ikUnit(axes[0]), ikUnit(axes[1]), ikUnit(axes[2])};
            }
        };

        // The rotation vector (axis * angle) that carries `from` onto `to`, the
        // shorter way round. It goes through a quaternion because that keeps the
        // axis well defined all the way to a half turn, where both ways round are
        // equally short and either will do.
        inline IkVector ikRotationBetween(const std::array<IkVector, 3>& from, const std::array<IkVector, 3>& to) {

            double m[3][3];// to * from^T
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    m[r][c] = to[0][r] * from[0][c] + to[1][r] * from[1][c] + to[2][r] * from[2][c];
                }
            }

            double w;
            IkVector v{};
            if (const double trace = m[0][0] + m[1][1] + m[2][2]; trace > 0.0) {
                w = trace + 1.0;
                v = {m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]};
            } else {
                int i = m[1][1] > m[0][0] ? 1 : 0;
                if (m[2][2] > m[i][i]) i = 2;
                const int j = (i + 1) % 3, k = (i + 2) % 3;
                w = m[k][j] - m[j][k];
                v[i] = 1.0 + m[i][i] - m[j][j] - m[k][k];
                v[j] = m[j][i] + m[i][j];
                v[k] = m[k][i] + m[i][k];
            }

            const double n = std::sqrt(ikDot(v, v));
            if (n == 0.0) return {};
            const double s = 2.0 * std::atan2(n, std::abs(w)) / (w < 0.0 ? -n : n);
            return {v[0] * s, v[1] * s, v[2] * s};
        }

        // Solve the first n rows of the symmetric positive-definite system
        // A x = b by Cholesky. J J^T + lambda^2 I is positive definite for any
        // lambda > 0, so this cannot fail on a well-formed call; it returns false
        // rather than producing noise if a caller sets damping to zero and then
        // hits a singularity.
        inline bool ikCholeskySolve(const double (&A)[6][6], const double (&b)[6], int n, double (&x)[6]) {
            double L[6][6] = {{0}};
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double sum = A[i][j];
                    for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
                    if (i == j) {
                        if (!(sum > 1e-20)) return false;
                        L[i][i] = std::sqrt(sum);
                    } else {
                        L[i][j] = sum / L[j][j];
                    }
                }
            }
            double y[6];
            for (int i = 0; i < n; ++i) {
                double sum = b[i];
                for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
                y[i] = sum / L[i][i];
            }
            for (int i = n - 1; i >= 0; --i) {
                double sum = y[i];
                for (int k = i + 1; k < n; ++k) sum -= L[k][i] * x[k];
                x[i] = sum / L[i][i];
            }
            return true;
        }

    }// namespace detail

    // Holds a NON-owning reference to its Robot; the Robot must outlive the
    // solver. The chain, the joint limits and the speed limits are read at
    // construction, so a Robot that is re-parsed or re-articulated needs a fresh
    // solver. One that has only moved does not.
    class IkSolver {

    public:
        explicit IkSolver(const Robot& robot, IkOptions options = {})
            : robot_(&robot), options_(std::move(options)) {

            detail::IkFrame fixed;// what lies between one moving joint and the next
            for (const auto& step : robot.chainTo(options_.toolLink.empty() ? robot.endEffectorLink()
                                                                            : options_.toolLink)) {
                fixed = fixed * detail::IkFrame::from(step.origin);

                const int dof = robot.jointDof(step.index);
                if (dof < 0) continue;

                const auto& info = robot.jointInfos().at(step.index);
                Joint joint;
                joint.dof = static_cast<size_t>(dof);
                joint.prismatic = info.type == Robot::JointType::Prismatic;
                joint.locked = std::ranges::find(options_.lockedDofs, joint.dof) != options_.lockedDofs.end();
                joint.origin = fixed;
                joint.axis = detail::ikUnit(detail::ikVector(info.axis));
                if (info.range) {
                    joint.min = info.range->min;
                    joint.max = info.range->max;
                }
                if (info.maxSpeed) joint.maxSpeed = *info.maxSpeed;

                joints_.push_back(joint);
                if (!joint.locked) dofs_.push_back(joint.dof);
                fixed = {};
            }
            toolLink_ = fixed;
        }

        // The tool centre point for a given pose, in the robot's parent frame.
        // Call robot.updateMatrix() first if the robot itself has moved — this
        // composes against the robot's local matrix.
        [[nodiscard]] Matrix4 toolTransform(const std::vector<float>& q) const {
            const auto f = forward(read(q), detail::IkFrame::from(*robot_->matrix), tool(), nullptr);
            Matrix4 m;
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 3; ++r) m.elements[c * 4 + r] = static_cast<float>(f.axes[c][r]);
                m.elements[12 + c] = static_cast<float>(f.origin[c]);
            }
            return m;
        }

        // Move `q` so that it puts the tool at `target`. `q` is a full joint
        // vector indexed by global DOF; only solvedDofs() are modified. With a
        // `dt` in seconds this is one control step, held to the joint speed
        // limits; without one it is a search for a posture. See the top of the
        // file.
        IkResult solve(std::vector<float>& q, const Vector3& target, float dt = 0.f) const {
            Goal goal;
            goal.task = options_.task == IkTask::Pose ? IkTask::Position : options_.task;
            goal.position = detail::ikVector(target);
            return solve(q, goal, dt);
        }

        // Pose-task overload: reach the full target transform.
        IkResult solve(std::vector<float>& q, const Matrix4& target, float dt = 0.f) const {
            const auto f = detail::IkFrame::from(target);
            Goal goal;
            goal.task = options_.task;
            goal.position = f.origin;
            goal.rotation = f.rotation();
            return solve(q, goal, dt);
        }

        [[nodiscard]] const IkOptions& options() const { return options_; }
        IkOptions& options() { return options_; }

        // The DOF indices this solver is allowed to move.
        [[nodiscard]] const std::vector<size_t>& solvedDofs() const { return dofs_; }

    private:
        static constexpr double kUnlimited = std::numeric_limits<double>::infinity();

        // How much of the squared error is added to the damping.
        static constexpr double kErrorDamping = 0.5;

        // A descent whose squared error has not fallen to this share of what it
        // was this many iterations ago has found a bottom that is not the goal.
        static constexpr int kStallWindow = 10;
        static constexpr double kStallRatio = 0.95;

        // Within this many tolerances of the goal the rest-posture pull lets go.
        static constexpr double kSettled = 100.0;

        // A step this close to the speed limit is scaled to it without solving again.
        static constexpr double kNearEnough = 0.95;

        // A joint on the chain that moves, whether or not it is solved for.
        struct Joint {
            size_t dof = 0;
            bool prismatic = false;
            bool locked = false;
            detail::IkFrame origin;// at zero, in the moving frame of the joint before
            detail::IkVector axis{};
            double min = -kUnlimited;
            double max = kUnlimited;
            double maxSpeed = kUnlimited;
        };

        struct Goal {
            IkTask task = IkTask::Position;
            detail::IkVector position{};
            std::array<detail::IkVector, 3> rotation{};// Pose
            detail::IkVector axis{};                   // AxisAlign
        };

        // What is left to close: position first, then orientation as a rotation
        // vector. Unweighted.
        struct Error {
            std::array<double, 6> e{};
            double position = 0.0;
            double orientation = 0.0;
        };

        // d(tool pose)/d(joint), in the same order.
        using Column = std::array<double, 6>;

        // One per call to solve(), so that a solver can be shared by threads.
        struct Workspace {
            detail::IkFrame base, tool;
            Goal goal;
            double dt = 0.0;
            bool posture = true;// whether the rest-posture pull is on
            int iterations = 0;
            std::vector<Column> jacobian;
            std::vector<char> pinned;
            std::vector<double> start, best, step, pull;
        };

        [[nodiscard]] detail::IkFrame tool() const {
            return toolLink_ * detail::IkFrame::from(options_.toolOffset);
        }

        // The fastest a joint may go, in its own units per second.
        [[nodiscard]] double speedLimit(const Joint& joint) const {
            return options_.maxJointSpeed > 0.f ? std::min<double>(options_.maxJointSpeed, joint.maxSpeed)
                                                : joint.maxSpeed;
        }

        // The joint values along the chain. A value past the end of `q` reads as
        // zero and one outside the joint's range as the limit, as they do in
        // Robot::computeEndEffectorTransform().
        [[nodiscard]] std::vector<double> read(const std::vector<float>& q) const {
            std::vector<double> x(joints_.size());
            for (size_t k = 0; k < joints_.size(); ++k) {
                const auto& j = joints_[k];
                x[k] = std::clamp(j.dof < q.size() ? static_cast<double>(q[j.dof]) : 0.0, j.min, j.max);
            }
            return x;
        }

        // The tool for a chain standing on `base`, and its Jacobian if asked for.
        detail::IkFrame forward(const std::vector<double>& x, const detail::IkFrame& base,
                                const detail::IkFrame& tool, std::vector<Column>* jacobian) const {
            using namespace detail;

            auto f = base;
            for (size_t k = 0; k < joints_.size(); ++k) {
                const auto& j = joints_[k];
                f = f * j.origin;
                const auto axis = f.direction(j.axis);
                if (j.prismatic) {
                    if (jacobian) (*jacobian)[k] = {axis[0], axis[1], axis[2], 0.0, 0.0, 0.0};
                    for (int i = 0; i < 3; ++i) f.origin[i] += axis[i] * x[k];
                } else {
                    if (jacobian) {// where the joint is, until the tool is known
                        const auto a = ikUnit(axis);
                        (*jacobian)[k] = {f.origin[0], f.origin[1], f.origin[2], a[0], a[1], a[2]};
                    }
                    f = f * IkFrame::rotationAbout(j.axis, x[k]);
                }
            }
            f = f * tool;

            if (jacobian) {
                for (size_t k = 0; k < joints_.size(); ++k) {
                    if (joints_[k].prismatic) continue;
                    auto& c = (*jacobian)[k];
                    const auto v = ikCross({c[3], c[4], c[5]},
                                           {f.origin[0] - c[0], f.origin[1] - c[1], f.origin[2] - c[2]});
                    for (int i = 0; i < 3; ++i) c[i] = v[i];
                }
            }
            return f;
        }

        [[nodiscard]] Error measure(const std::vector<double>& x, Workspace& w, bool withJacobian) const {
            using namespace detail;

            const auto f = forward(x, w.base, w.tool, withJacobian ? &w.jacobian : nullptr);

            IkVector turn{};
            if (w.goal.task == IkTask::Pose) {

                turn = ikRotationBetween(f.rotation(), w.goal.rotation);

            } else if (w.goal.task == IkTask::AxisAlign) {

                // The full angle between the axes, along the axis of the
                // correction — NOT sin(angle) via the cross product alone.
                // The cross product vanishes for anti-parallel axes as well as
                // parallel ones, which makes "tool pointing exactly backwards"
                // a fixed point: a solve can converge, report zero error, and
                // leave the tool inverted. Taking the angle from atan2 makes
                // that configuration the maximum error instead.
                const auto a = ikUnit(f.direction(ikVector(options_.toolAxis)));
                const auto& t = w.goal.axis;

                auto axis = ikCross(a, t);
                const double sn = std::sqrt(ikDot(axis, axis));
                const double angle = std::atan2(sn, ikDot(a, t));
                if (sn < 1e-9 && angle > 1.0) {
                    // Exactly anti-parallel: every perpendicular is an equally
                    // good way out, so take one.
                    axis = ikCross(a, std::abs(a[0]) > 0.9 ? IkVector{0, 1, 0} : IkVector{1, 0, 0});
                }
                axis = ikUnit(axis);
                turn = {axis[0] * angle, axis[1] * angle, axis[2] * angle};

                // Spin about the tool axis is not a way to turn the tool.
                if (withJacobian) {
                    for (auto& c : w.jacobian) {
                        const double spin = ikDot(a, {c[3], c[4], c[5]});
                        for (int i = 0; i < 3; ++i) c[3 + i] -= spin * a[i];
                    }
                }
            }

            Error r;
            for (int i = 0; i < 3; ++i) {
                r.e[i] = w.goal.position[i] - f.origin[i];
                r.e[3 + i] = turn[i];
            }
            r.position = std::sqrt(r.e[0] * r.e[0] + r.e[1] * r.e[1] + r.e[2] * r.e[2]);
            r.orientation = std::sqrt(ikDot(turn, turn));
            return r;
        }

        [[nodiscard]] bool reached(const Error& r) const {
            return r.position < options_.positionTolerance && r.orientation < options_.orientationTolerance;
        }

        // Go downhill from `x` until the goal is reached or the error stops
        // falling, and leave the best posture found in `x`.
        bool descend(std::vector<double>& x, Workspace& w) const {
            using namespace detail;

            const size_t n = joints_.size();
            const int rows = w.goal.task == IkTask::Position ? 3 : 6;
            const double ow = options_.orientationWeight;

            w.start = w.best = x;
            double best = kUnlimited;   // the least squared error so far
            double earlier = kUnlimited;// and what it was a stall window ago

            for (int it = 0;; ++it) {

                auto r = measure(x, w, true);

                double cost = 0.0;
                for (int i = 0; i < rows; ++i) cost += r.e[i] * r.e[i] * (i < 3 ? 1.0 : ow * ow);
                if (cost < best) {
                    best = cost;
                    w.best = x;
                }

                // Not before the first step: see IkOptions::maxIterations.
                if (it > 0 && reached(r)) return true;
                if (it >= options_.maxIterations) break;
                if (it % kStallWindow == 0) {
                    if (best > kStallRatio * earlier) break;
                    earlier = best;
                }
                ++w.iterations;

                // The rest-posture pull keeps out of the tool's way to first
                // order only, so the last of the error is closed without it.
                const bool pulling = w.posture && options_.restPoseGain != 0.f && !options_.restPose.empty() &&
                                     (it == 0 || r.position > kSettled * options_.positionTolerance ||
                                      r.orientation > kSettled * options_.orientationTolerance);

                double b[6];// the weighted error
                for (int i = 0; i < 6; ++i) b[i] = r.e[i] * (i < 3 ? 1.0 : ow);
                for (auto& c : w.jacobian) {
                    for (int i = 3; i < 6; ++i) c[i] *= ow;
                }

                // Solves (J J^T + lambda2 I) y = v over the joints not pinned.
                double y[6];
                const auto solveNormal = [&](double lambda2, const double (&v)[6]) {
                    double A[6][6];
                    for (int i = 0; i < rows; ++i) {
                        for (int j = 0; j <= i; ++j) {
                            double s = i == j ? lambda2 : 0.0;
                            for (size_t k = 0; k < n; ++k) {
                                if (!w.pinned[k]) s += w.jacobian[k][i] * w.jacobian[k][j];
                            }
                            A[i][j] = A[j][i] = s;
                        }
                    }
                    return ikCholeskySolve(A, v, rows, y);
                };
                // Row k of J^T y: what y asks of joint k.
                const auto along = [&](size_t k) {
                    double s = 0.0;
                    for (int i = 0; i < rows; ++i) s += w.jacobian[k][i] * y[i];
                    return s;
                };

                // The task step. A joint standing at a limit that the step would
                // push through is pinned, and the step solved again for the
                // others. Each round pins at least one, so this ends.
                const double lambda2 = static_cast<double>(options_.damping) * options_.damping + kErrorDamping * cost;
                for (size_t k = 0; k < n; ++k) w.pinned[k] = joints_[k].locked;
                bool solved = true;
                for (bool again = true; again && solved;) {
                    again = false;
                    solved = solveNormal(lambda2, b);
                    for (size_t k = 0; solved && k < n; ++k) {
                        w.step[k] = w.pinned[k] ? 0.0 : along(k);
                        if ((w.step[k] > 0.0 && x[k] >= joints_[k].max) ||
                            (w.step[k] < 0.0 && x[k] <= joints_[k].min)) {
                            w.pinned[k] = again = true;
                        }
                    }
                }
                if (!solved) break;

                if (pulling) pullToRest(x, w, rows, solveNormal, along);

                for (size_t k = 0; k < n; ++k) {
                    if (!w.pinned[k]) x[k] = std::clamp(x[k] + w.step[k], joints_[k].min, joints_[k].max);
                }
            }

            x = w.best;
            return reached(measure(x, w, false));
        }

        // Add to w.step the rest-posture pull, projected through (I - J^+ J) so
        // that it does not move the tool. It gets only the room the task leaves:
        // it takes no joint into a limit or past what its speed allows.
        template<class SolveNormal, class Along>
        void pullToRest(const std::vector<double>& x, Workspace& w, int rows,
                        const SolveNormal& solveNormal, const Along& along) const {

            double Jv[6]{};
            for (size_t k = 0; k < joints_.size(); ++k) {
                const size_t d = joints_[k].dof;
                const double rest = d < options_.restPose.size() ? options_.restPose[d] : 0.0;
                w.pull[k] = w.pinned[k] ? 0.0 : options_.restPoseGain * (rest - x[k]);
                for (int i = 0; i < rows; ++i) Jv[i] += w.jacobian[k][i] * w.pull[k];
            }

            // A failure here means the projector is degenerate — at a singularity
            // the safe answer is no posture bias at all, not an unprojected one
            // that would fight the tool.
            if (!solveNormal(static_cast<double>(options_.nullSpaceDamping) * options_.nullSpaceDamping, Jv)) return;

            double room = 1.0;
            for (size_t k = 0; k < joints_.size(); ++k) {
                if (w.pinned[k]) continue;
                w.pull[k] -= along(k);
                const double reach = w.dt > 0.0 ? speedLimit(joints_[k]) * w.dt : kUnlimited;
                const double up = std::min(joints_[k].max, w.start[k] + reach) - x[k] - w.step[k];
                const double down = std::max(joints_[k].min, w.start[k] - reach) - x[k] - w.step[k];
                if (w.pull[k] > 0.0) room = std::min(room, std::max(up, 0.0) / w.pull[k]);
                if (w.pull[k] < 0.0) room = std::min(room, std::min(down, 0.0) / w.pull[k]);
            }
            for (size_t k = 0; k < joints_.size(); ++k) {
                if (!w.pinned[k]) w.step[k] += room * w.pull[k];
            }
        }

        // Starting posture number `attempt` (from 1): points that fill the joint
        // ranges evenly however many are taken, by adding powers of the
        // generalised golden ratio. A joint without limits is spread over one
        // turn about where it stands, a slide without limits is left there.
        void scatter(std::vector<double>& x, int attempt) const {
            const auto d = static_cast<double>(dofs_.size());
            double ratio = 2.0;
            for (int i = 0; i < 40; ++i) ratio = std::pow(1.0 + ratio, 1.0 / (d + 1.0));

            double stride = 1.0;
            for (size_t k = 0; k < joints_.size(); ++k) {
                const auto& j = joints_[k];
                if (j.locked) continue;
                stride /= ratio;
                const double u = std::fmod(0.5 + attempt * stride, 1.0);
                if (std::isfinite(j.max - j.min)) {
                    x[k] = j.min + u * (j.max - j.min);
                } else if (!j.prismatic) {
                    x[k] = std::clamp(x[k] + (u - 0.5) * 2.0 * math::PI, j.min, j.max);
                }
            }
        }

        // The share of the move from `q` to `x` that the speed limits allow in
        // one step; over 1 when there is speed to spare.
        [[nodiscard]] double allowed(const std::vector<float>& q, const std::vector<double>& x, double dt) const {
            double share = kUnlimited;
            for (size_t k = 0; k < joints_.size(); ++k) {
                const auto& j = joints_[k];
                const double move = j.locked ? 0.0 : std::abs(x[k] - q[j.dof]);
                if (move > 0.0) share = std::min(share, speedLimit(j) * dt / move);
            }
            return share;
        }

        // Hold a control step to the speed limits: `x`, which puts the tool at
        // the goal, becomes a posture that puts it on the straight line there, as
        // far along as the limits let it get.
        void slowDown(const std::vector<float>& q, const std::vector<double>& start,
                      std::vector<double>& x, Workspace& w) const {
            using namespace detail;

            double share = allowed(q, x, w.dt);
            if (share >= 1.0) return;

            // The tool comes before the posture when there is not speed for both.
            // The pull alone never asks for too much, see pullToRest().
            const auto whole = w.goal;
            w.posture = false;
            const auto from = forward(start, w.base, w.tool, nullptr);
            const auto left = measure(start, w, false);
            const IkVector turn{left.e[3], left.e[4], left.e[5]};

            // How far the joints go for a given way along the line is not quite
            // proportional, so the first guess is corrected once or twice.
            double along = 1.0;
            for (int round = 0; round < 3 && (share < kNearEnough || (along < 1.0 && share > 1.0 / kNearEnough)); ++round) {
                along = std::min(1.0, along * share);
                for (int i = 0; i < 3; ++i) w.goal.position[i] = from.origin[i] + along * left.e[i];
                const auto part = IkFrame::rotationAbout(ikUnit(turn), along * left.orientation);
                if (whole.task == IkTask::Pose) w.goal.rotation = (part * from).rotation();
                if (whole.task == IkTask::AxisAlign) {
                    w.goal.axis = ikUnit(part.direction(from.direction(ikVector(options_.toolAxis))));
                }

                // A limit can stand in the way of the line. The posture at the
                // end of it is still good, so head for that one.
                auto nearer = start;
                if (!descend(nearer, w)) break;
                x = nearer;
                share = allowed(q, x, w.dt);
            }
            w.goal = whole;
            w.posture = true;

            // What is left over is small, unless the line was given up.
            if (share < 1.0) {
                for (size_t k = 0; k < joints_.size(); ++k) {
                    if (!joints_[k].locked) x[k] = q[joints_[k].dof] + share * (x[k] - q[joints_[k].dof]);
                }
            }
        }

        IkResult solve(std::vector<float>& q, const Goal& goal, float dt) const {

            IkResult result;
            if (dofs_.empty()) return result;

            // q is indexed by global DOF and written at every solved one.
            const size_t needed = *std::ranges::max_element(dofs_) + 1;
            if (q.size() < needed) {
                throw std::invalid_argument(
                        "IkSolver::solve: the joint vector has " + std::to_string(q.size()) +
                        " entries, and the chain reaches DOF " + std::to_string(needed - 1));
            }

            // Solved about the robot's own origin, along its parent's axes. Far
            // out in a large world the errors are then still differences of small
            // numbers.
            const size_t n = joints_.size();
            Workspace w;
            w.base = detail::IkFrame::from(*robot_->matrix);
            w.tool = tool();
            w.goal = goal;
            w.goal.axis = detail::ikUnit(detail::ikVector(options_.targetAxis));
            for (int i = 0; i < 3; ++i) w.goal.position[i] -= w.base.origin[i];
            w.base.origin = {};
            w.dt = dt;
            w.jacobian.resize(n);
            w.pinned.resize(n);
            w.step.resize(n);
            w.pull.resize(n);

            const auto start = read(q);
            auto x = start;
            if (!descend(x, w) && !(dt > 0.f)) {
                while (result.restarts < options_.restarts) {
                    auto other = start;
                    scatter(other, ++result.restarts);
                    if (descend(other, w)) {
                        x = other;
                        break;
                    }
                }
            }
            if (dt > 0.f) slowDown(q, start, x, w);
            for (size_t k = 0; k < n; ++k) {
                if (!joints_[k].locked) q[joints_[k].dof] = static_cast<float>(x[k]);
            }

            // Report the error actually left on the table, after the limits.
            result.iterations = w.iterations;
            const auto r = measure(read(q), w, false);
            result.positionError = static_cast<float>(r.position);
            result.orientationError = static_cast<float>(r.orientation);
            result.converged = reached(r);
            return result;
        }

        const Robot* robot_;
        IkOptions options_;
        std::vector<Joint> joints_;// root to tool
        detail::IkFrame toolLink_; // in the moving frame of the last joint
        std::vector<size_t> dofs_;
    };

}// namespace threepp

#endif//THREEPP_KINEMATICS_INVERSEKINEMATICS_HPP
