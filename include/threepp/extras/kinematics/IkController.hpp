// Moves a Robot toward its goals, one control step at a time, inside its limits.
//
// Where IkSolver answers "which posture puts the tool there", this answers "how
// should every joint move right now": it keeps the joint speeds from one step to
// the next, and at each one finds the motion that serves the goals best while
//
//   - no joint leaves its range or exceeds its speed or its acceleration, and one
//     that nears its limit has room left to stop;
//   - no part of the robot comes closer than `clearance` to another part or to an
//     obstacle, and one that approaches has room left to stop.
//
// There can be several goals at once, weighed against each other, and the robot's
// base can be free to move as well: a quadruped with a goal for each foot and one
// for its body leans and crouches over feet that stay put.
//
//   IkController arm(*robot);
//   auto& hand = arm.addGoal("fr3_hand_tcp");// starts out as where it is now
//   arm.addObstacle(ConvexShape::box({.3f, .4f, .2f}), cratePose);
//   arm.addObstacle(shelf);// a shared_ptr to a DistanceField: any shape at all
//   ...
//   hand.target = ...;// where it should be when this step ends
//   arm.step(dt);
//   robot->setJointValues(arm.jointValues());
//
// A tool that is far from its target heads straight for it. When a joint cannot
// keep up, or something is near, it slows down as a whole and stays on its line;
// only when it is up against something does it leave the line and slide. This looks
// one step ahead and no further: it goes round what it can slide past, and comes to
// rest in front of what it cannot.
//
// It is kinematics. Forces, balance and contact are not in it, and neither is a
// limit on jerk.
//
// How a step is found. The goals are linearised about the posture and solved by
// damped least squares, with the closing speed taken from how far the joints still
// have to go and how hard they can brake. When that breaks no limit it is the
// answer. Otherwise a quadratic program finds the motion nearest to it that the
// joint ranges and the obstacles allow, and a second one the most of that which the
// speeds and accelerations allow. Header-only, no dependencies.

#ifndef THREEPP_KINEMATICS_IKCONTROLLER_HPP
#define THREEPP_KINEMATICS_IKCONTROLLER_HPP

#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/extras/kinematics/ConvexDistance.hpp"
#include "threepp/extras/kinematics/InverseKinematics.hpp"
#include "threepp/extras/kinematics/QuadraticProgram.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Robot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    struct IkControllerOptions {

        // rad/s^2, or m/s^2 for a slide. A URDF does not say what its joints can do,
        // so this is a guess to replace: it is about right for a collaborative arm.
        // jointAccelerations, indexed by global DOF, gives each joint its own.
        float maxJointAcceleration = 10.f;
        std::vector<float> jointAccelerations;

        // A cap for running slower than the robot can; see IkOptions::maxJointSpeed.
        float maxJointSpeed = 0.f;

        // What the robot keeps between its own parts and between itself and the
        // obstacles, in metres. Two of its own parts that are closer than this when
        // it starts are not pushed apart: they come no closer.
        float clearance = 0.02f;

        // Whether the base moves too, and how fast it may: m/s and rad/s, and the
        // same per second. Without it the robot stands where it is.
        bool freeBase = false;
        float maxBaseSpeed = 1.f;
        float maxBaseAcceleration = 10.f;

        // Orientation against position, as IkOptions::orientationWeight.
        float orientationWeight = 0.3f;

        // More is calmer near a singularity, less is more exact. Must be > 0.
        float damping = 0.002f;

        // A posture to drift toward with whatever the goals leave over, indexed by
        // global DOF, and how fast: the share of the way left that goes per second.
        std::vector<float> restPose;
        float restPoseRate = 1.f;

        // Joints that stay where they are, as IkOptions::lockedDofs.
        std::vector<size_t> lockedDofs;

        // When a goal counts as reached.
        float positionTolerance = 1e-4f;   // metres
        float orientationTolerance = 1e-3f;// radians
    };

    // Something for the robot to do. Made by IkController::addGoal().
    struct IkGoal {

        // Where the link should be when the step ends, in the robot's parent frame.
        // A Position goal reads only the position of it, an AxisAlign goal the
        // position and targetAxis.
        Matrix4 target;
        Vector3 targetAxis;

        // Against the other goals. A goal a thousand times heavier than the rest is
        // met first, for all the eye can tell.
        float weight = 1.f;

        // What was left after the last step.
        float positionError = 0.f;   // metres
        float orientationError = 0.f;// radians
    };

    struct IkStep {
        // Every goal is within the tolerances.
        bool reached = false;
        // The closest the robot came to itself or to an obstacle, in metres;
        // infinite when nothing was near.
        float clearance = std::numeric_limits<float>::infinity();
        // The links that were, or the link and an empty name for an obstacle.
        std::pair<std::string, std::string> closest;
    };

    // Holds a NON-owning reference to its Robot, which must outlive it, and only
    // reads it: the caller passes the joint values on.
    class IkController {

    public:
        explicit IkController(const Robot& robot, IkControllerOptions options = {})
            : robot_(&robot), options_(std::move(options)) {

            readJoints();
            readShapes();
            reset();
            findPairs();
        }

        // Follow the link's own frame, or a point fixed to it by `offset`. The goal
        // starts out as where that is now. `axis` is the link's axis that an
        // AxisAlign goal aims.
        IkGoal& addGoal(const std::string& link, IkTask task = IkTask::Pose, float weight = 1.f,
                        const Matrix4& offset = {}, const Vector3& axis = {0.f, 0.f, 1.f}) {
            auto g = std::make_unique<Goal>();
            auto fixed = detail::IkFrame();
            g->body = locate(link, fixed);
            g->offset = fixed * detail::IkFrame::from(offset);
            g->task = task;
            g->axis = detail::ikUnit(detail::ikVector(axis));
            g->weight = weight;

            const auto f = bodies_[g->body] * g->offset;
            store(f, g->target);
            const auto a = f.direction(g->axis);
            g->targetAxis.set(static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2]));
            g->before = read(*g);

            goals_.push_back(std::move(g));
            findVariables();
            return *goals_.back();
        }

        void removeGoal(const IkGoal& goal) {
            std::erase_if(goals_, [&](const auto& g) { return g.get() == &goal; });
            findVariables();
        }

        // Something to keep clear of, in the robot's parent frame. The pose may turn
        // and move the shape, not scale it.
        size_t addObstacle(ConvexShape shape, const Matrix4& pose = {}) {
            Obstacle o;
            o.solid = Solid(std::move(shape));
            o.now = o.before = detail::IkFrame::from(pose);
            o.guess.resize(shapes_.size());
            o.allowed.resize(shapes_.size());
            o.present = true;
            const auto gone = std::ranges::find_if(obstacles_, [](const auto& other) { return !other.present; });
            if (gone != obstacles_.end()) {
                *gone = std::move(o);
                return static_cast<size_t>(gone - obstacles_.begin());
            }
            obstacles_.push_back(std::move(o));
            return obstacles_.size() - 1;
        }

        // Something of any shape to keep clear of: a shelf, a room, a scan. The field
        // is shared, so one can serve several controllers. The robot is kept clear of
        // it as the field has it: near a sharp edge that is up to half a cell off, so
        // the cells should be smaller than the clearance. What lies outside the field
        // is not seen.
        size_t addObstacle(std::shared_ptr<const DistanceField> field, const Matrix4& pose = {}) {
            if (!field || field->empty()) throw std::invalid_argument("IkController::addObstacle: an empty field");
            for (auto& s : shapes_) {
                if (s.feelers.empty()) s.feelers = spread(s.solid);
            }
            const auto id = addObstacle(ConvexShape(), pose);
            obstacles_[id].field = std::move(field);
            return id;
        }

        // Where the obstacle will be when the next step ends. The robot sees it
        // coming: its speed is the way it has moved since the step before.
        void moveObstacle(size_t obstacle, const Matrix4& pose) {
            obstacles_.at(obstacle).now = detail::IkFrame::from(pose);
        }

        void removeObstacle(size_t obstacle) {
            obstacles_.at(obstacle).present = false;
        }

        // Let two links, or a link and an obstacle, come as close as they like: the
        // fingers and what they are to pick up, a foot and the floor.
        void allowContact(const std::string& a, const std::string& b) {
            std::erase_if(pairs_, [&](const Pair& p) {
                const auto &x = shapes_[p.a].link, &y = shapes_[p.b].link;
                return (x == a && y == b) || (x == b && y == a);
            });
        }

        void allowContact(const std::string& link, size_t obstacle) {
            auto& o = obstacles_.at(obstacle);
            for (size_t i = 0; i < shapes_.size(); ++i) {
                if (shapes_[i].link == link) o.allowed[i] = true;
            }
        }

        // Take the posture and the place of the robot as they are, at rest. The
        // goals stay as they are.
        void reset() {
            const auto values = robot_->jointValues();
            for (auto& j : joints_) {
                j.value = j.dof < values.size() ? std::clamp<double>(values[j.dof], j.min, j.max) : 0.0;
                j.speed = 0.0;
            }
            base_ = detail::IkFrame::from(*robot_->matrix);
            baseSpeed_ = {};
            place();
            for (auto& p : pairs_) p.clearance = std::clamp<double>(gap(p).distance, 0.0, options_.clearance);
        }

        // Set a joint that no goal moves, such as a gripper's.
        void setJointValue(size_t dof, float value) {
            for (auto& j : joints_) {
                if (j.dof == dof) j.value = std::clamp<double>(value, j.min, j.max);
            }
            place();
        }

        // One control step of `dt` seconds. A long one is taken in pieces, with the
        // targets and the obstacles moving evenly from where they were, so that a
        // loop at 60 Hz follows its path as closely as a faster one. Throws
        // std::invalid_argument, with nothing moved, when a target is not finite.
        IkStep step(float dt) {
            if (!(dt > 0.f)) throw std::invalid_argument("IkController::step: dt must be positive");
            for (const auto& g : goals_) {
                if (!isFinite(*g)) throw std::invalid_argument("IkController::step: a goal's target is not finite");
            }

            IkStep result;
            const int pieces = std::max(1, static_cast<int>(std::ceil(dt / kLongestStep - 1e-3)));
            for (int left = pieces; left > 0; --left) advance(static_cast<double>(dt) / pieces, 1.0 / left, result);
            report(result);
            return result;
        }

        // Indexed by global DOF, as Robot::setJointValues() takes them.
        [[nodiscard]] std::vector<float> jointValues() const {
            std::vector<float> q(joints_.size());
            for (const auto& j : joints_) q[j.dof] = static_cast<float>(j.value);
            return q;
        }

        [[nodiscard]] std::vector<float> jointSpeeds() const {
            std::vector<float> v(joints_.size());
            for (const auto& j : joints_) v[j.dof] = static_cast<float>(j.speed);
            return v;
        }

        // Where the base is, in the robot's parent frame: the robot's own matrix
        // unless the base is free.
        [[nodiscard]] Matrix4 basePose() const {
            Matrix4 m;
            store(base_, m);
            return m;
        }

        [[nodiscard]] const IkControllerOptions& options() const { return options_; }

    private:
        static constexpr double kUnlimited = std::numeric_limits<double>::infinity();

        static constexpr double kLongestStep = 0.004;// seconds

        // Braking is planned at this share of what the joints can do. The rest is
        // for what the plan leaves out: the arm's own change of shape as it moves.
        static constexpr double kBraking = 0.8;

        // And at this share when it is to keep clear of something: the joints have
        // other things to do at the same time.
        static constexpr double kEvading = 0.3;

        // How far from the clearance two things start to matter to each other.
        static constexpr double kSight = 0.25;

        // Closer to the clearance than this, the corners beside the nearest point are
        // watched as well.
        static constexpr double kCorners = 0.1;

        // How far apart the points are that a link is felt over with, and at how many
        // places at most it is then kept clear.
        static constexpr double kFeelers = 0.03;
        static constexpr size_t kPlaces = 12;

        // What lies this many seconds ahead counts as standing in the way.
        static constexpr double kSoon = 0.05;

        // How sharply a tool's path bends as the joints turn, in metres per rad^2:
        // of the order of the arm's own size.
        static constexpr double kCurvature = 0.5;

        // Joint motion against tool motion when something has to give.
        static constexpr double kJointWeight = 1e-3;

        // What going slower costs against leaving the line, when it helps.
        static constexpr double kPaceWeight = 1e-3;

        struct Joint {
            size_t dof = 0;
            size_t parent = 0;// the body it hangs on; it moves body (its index + 1)
            bool prismatic = false;
            bool locked = false;
            detail::IkFrame origin;// at zero, in the parent body
            detail::IkVector axis{};
            double min = -kUnlimited;
            double max = kUnlimited;
            double maxSpeed = kUnlimited;
            double maxAcceleration = 0.0;

            double value = 0.0;
            double speed = 0.0;
        };

        // A shape and the ball round it.
        struct Solid {
            ConvexShape shape;
            detail::IkVector centre{};
            double reach = 0.0;

            Solid() = default;
            explicit Solid(ConvexShape s): shape(std::move(s)) {
                Vector3 lo(1e30f, 1e30f, 1e30f), hi(-1e30f, -1e30f, -1e30f);
                for (const auto& p : shape.points) {
                    lo.min(p);
                    hi.max(p);
                }
                const Vector3 c = (lo + hi) * .5f;
                centre = detail::ikVector(c);
                for (const auto& p : shape.points) reach = std::max(reach, static_cast<double>(p.distanceTo(c)));
                reach += shape.radius;
            }

            [[nodiscard]] detail::IkVector at(const detail::IkFrame& f) const {
                auto r = f.direction(centre);
                for (int i = 0; i < 3; ++i) r[i] += f.origin[i];
                return r;
            }
        };

        struct LinkShape {
            std::string link;
            size_t body = 0;
            Solid solid;
            std::vector<detail::IkVector> feelers;// points all over its surface, for fields
        };

        struct Pair {
            size_t a, b;
            double clearance = 0.0;
            detail::IkVector guess{};
        };

        struct Obstacle {
            Solid solid;
            std::shared_ptr<const DistanceField> field;// in place of the solid
            detail::IkFrame now, before;        // where it is to be and where it was
            detail::IkFrame next;               // and at the end of this piece
            std::vector<detail::IkVector> guess;// per link shape
            std::vector<char> allowed;
            bool present = false;
        };

        struct Place {
            detail::IkVector position{};
            std::array<detail::IkVector, 3> rotation{};
            detail::IkVector axis{};
        };

        struct Goal: IkGoal {
            size_t body = 0;
            detail::IkFrame offset;// in the body
            IkTask task = IkTask::Pose;
            detail::IkVector axis{};
            Place before;// the target the step before
        };

        using Twist = std::array<double, 6>;// position first, then rotation

        // Take the next `dt` seconds, in which the targets and the obstacles come
        // `share` of the way from where they were to where they are to be.
        void advance(double dt, double share, IkStep& result);

        // How it went, seen from where the robot is now.
        void report(IkStep& result) const {
            result.reached = true;
            for (const auto& g : goals_) {
                const auto e = difference(*g, bodies_[g->body] * g->offset, read(*g));
                g->positionError = static_cast<float>(std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]));
                g->orientationError = static_cast<float>(std::sqrt(e[3] * e[3] + e[4] * e[4] + e[5] * e[5]));
                result.reached = result.reached && g->positionError < options_.positionTolerance &&
                                 g->orientationError < options_.orientationTolerance;
            }
        }

        // Whether what the goal reads of its target is finite.
        [[nodiscard]] static bool isFinite(const Goal& g) {
            const auto& m = g.target.elements;
            const auto all = [&](int from) {
                return std::isfinite(m[from]) && std::isfinite(m[from + 1]) && std::isfinite(m[from + 2]);
            };
            if (!all(12)) return false;
            if (g.task == IkTask::Pose) return all(0) && all(4) && all(8);
            const auto& a = g.targetAxis;
            return g.task != IkTask::AxisAlign || (std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z));
        }

        // `share` of the way from one frame to another.
        static detail::IkFrame between(const detail::IkFrame& from, const detail::IkFrame& to, double share) {
            using namespace detail;
            if (share >= 1.0) return to;
            const auto turn = ikRotationBetween(from.rotation(), to.rotation());
            const auto part = IkFrame::rotationAbout(ikUnit(turn), share * std::sqrt(ikDot(turn, turn)));
            IkFrame f;
            for (int c = 0; c < 3; ++c) {
                f.axes[c] = part.direction(from.axes[c]);
                f.origin[c] = from.origin[c] + share * (to.origin[c] - from.origin[c]);
            }
            return f;
        }

        static void store(const detail::IkFrame& f, Matrix4& m) {
            m.identity();
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 3; ++r) m.elements[c * 4 + r] = static_cast<float>(f.axes[c][r]);
                m.elements[12 + c] = static_cast<float>(f.origin[c]);
            }
        }

        static Place read(const IkGoal& g) {
            const auto f = detail::IkFrame::from(g.target);
            return {f.origin, f.rotation(), detail::ikUnit(detail::ikVector(g.targetAxis))};
        }

        // The fastest one may go toward something `distance` away and still stop
        // there, braking at `a` from the next step on: the v that leaves v^2 / 2a
        // after moving v dt. For a short distance that is all of it in one step.
        static double approach(double distance, double a, double dt) {
            if (distance <= 0.0 || a <= 0.0) return 0.0;
            if (!std::isfinite(distance)) return kUnlimited;
            // a (sqrt(dt^2 + 2 d / a) - dt), written so as not to cancel.
            return 2.0 * distance / (dt + std::sqrt(dt * dt + 2.0 * distance / a));
        }

        void readJoints() {
            const auto& infos = robot_->jointInfos();

            // Parents before children: in the order of how many joints carry them.
            std::vector<std::pair<size_t, std::vector<Robot::ChainJoint>>> found;
            for (size_t i = 0; i < infos.size(); ++i) {
                if (robot_->jointDof(i) < 0) continue;
                auto chain = robot_->chainTo(infos[i].child);
                const auto moving = std::ranges::count_if(chain, [&](const auto& c) {
                    return robot_->jointDof(c.index) >= 0;
                });
                found.emplace_back(static_cast<size_t>(moving), std::move(chain));
            }
            std::ranges::stable_sort(found, {}, [](const auto& f) { return f.first; });

            for (const auto& [depth, chain] : found) {
                const auto index = chain.back().index;
                const auto& info = infos.at(index);

                Joint j;
                j.dof = static_cast<size_t>(robot_->jointDof(index));
                for (const auto& c : chain) {
                    j.origin = j.origin * detail::IkFrame::from(c.origin);
                    if (c.index != index && robot_->jointDof(c.index) >= 0) {
                        j.parent = bodyOf(c.index);
                        j.origin = {};
                    }
                }
                j.prismatic = info.type == Robot::JointType::Prismatic;
                j.locked = std::ranges::find(options_.lockedDofs, j.dof) != options_.lockedDofs.end();
                j.axis = detail::ikUnit(detail::ikVector(info.axis));
                if (info.range) {
                    j.min = info.range->min;
                    j.max = info.range->max;
                }
                if (info.maxSpeed) j.maxSpeed = *info.maxSpeed;
                if (options_.maxJointSpeed > 0.f) j.maxSpeed = std::min<double>(j.maxSpeed, options_.maxJointSpeed);
                j.maxAcceleration = j.dof < options_.jointAccelerations.size() ? options_.jointAccelerations[j.dof]
                                                                              : options_.maxJointAcceleration;
                joints_.push_back(j);
            }

            // Which joints carry which bodies.
            const size_t n = joints_.size();
            carries_.assign((n + 1) * n, 0);
            for (size_t k = 0; k < n; ++k) {
                for (size_t i = 0; i < n; ++i) carries_[(k + 1) * n + i] = carries_[joints_[k].parent * n + i];
                carries_[(k + 1) * n + k] = 1;
            }
            bodies_.resize(n + 1);
            pivots_.resize(n);
            axes_.resize(n);
        }

        // The body that a joint, given by its place in jointInfos(), moves.
        [[nodiscard]] size_t bodyOf(size_t jointIndex) const {
            const auto dof = static_cast<size_t>(robot_->jointDof(jointIndex));
            const auto j = std::ranges::find(joints_, dof, &Joint::dof);
            return static_cast<size_t>(j - joints_.begin()) + 1;
        }

        // The body a link is part of, and where in it.
        size_t locate(const std::string& link, detail::IkFrame& inBody) const {
            size_t body = 0;
            for (const auto& c : robot_->chainTo(link)) {
                inBody = inBody * detail::IkFrame::from(c.origin);
                if (robot_->jointDof(c.index) >= 0) {
                    body = bodyOf(c.index);
                    inBody = {};
                }
            }
            return body;
        }

        // One hull per link, of its collision meshes; of what there is to see when
        // the robot has none.
        void readShapes() {
            for (const bool colliders : {true, false}) {
                std::vector<Vector3> points;
                gather(*robot_, 0, {}, "", colliders, false, points);
                addShape("", 0, points);
                if (!shapes_.empty()) return;
            }
        }

        void addShape(const std::string& link, size_t body, const std::vector<Vector3>& points) {
            if (!points.empty()) shapes_.push_back({link, body, Solid(ConvexShape::hull(points)), {}});
        }

        void gather(const Object3D& node, size_t body, const Matrix4& inBody, const std::string& link,
                    bool colliders, bool inCollider, std::vector<Vector3>& points) {

            if (const auto mesh = dynamic_cast<const Mesh*>(&node); mesh && inCollider == colliders && mesh->geometry()) {
                if (const auto position = mesh->geometry()->getAttribute<float>("position")) {
                    for (int i = 0; i < static_cast<int>(position->count()); ++i) {
                        points.emplace_back(position->getX(i), position->getY(i), position->getZ(i));
                        points.back().applyMatrix4(inBody);
                    }
                }
            }

            for (const auto* child : node.children) {
                const bool collider = inCollider || child->userData.contains("collider");

                const auto& nodes = robot_->jointNodes();
                const auto joint = std::ranges::find_if(nodes, [&](const auto& j) { return j.get() == child; });
                if (joint != nodes.end()) {
                    const auto index = static_cast<size_t>(joint - nodes.begin());
                    if (robot_->jointDof(index) >= 0) {
                        std::vector<Vector3> own;
                        const auto next = bodyOf(index);
                        gather(*child, next, {}, "", colliders, collider, own);
                        addShape(robot_->jointInfos().at(index).child, next, own);
                        continue;
                    }
                }

                auto m = inBody;
                m.multiply(Matrix4().compose(child->position, child->quaternion, child->scale));
                const auto& links = robot_->links();
                if (std::ranges::any_of(links, [&](const auto& l) { return l.get() == child; })) {
                    std::vector<Vector3> own;
                    gather(*child, body, m, child->name, colliders, collider, own);
                    addShape(child->name, body, own);
                } else {
                    gather(*child, body, m, link, colliders, collider, points);
                }
            }
        }

        // The pairs of links worth watching: not two that a joint holds together,
        // and not two that touch in nearly every posture, which is a matter of how
        // they were modelled.
        void findPairs() {
            constexpr int postures = 200;
            constexpr int tooOften = 190;

            for (size_t a = 0; a < shapes_.size(); ++a) {
                for (size_t b = a + 1; b < shapes_.size(); ++b) {
                    const auto p = shapes_[a].body, q = shapes_[b].body;
                    if (p == q) continue;
                    if (p > 0 && joints_[p - 1].parent == q) continue;
                    if (q > 0 && joints_[q - 1].parent == p) continue;
                    pairs_.push_back({a, b});
                }
            }

            std::vector<int> touching(pairs_.size());
            for (int i = 0; i < postures; ++i) {
                double stride = 0.5;
                for (auto& j : joints_) {
                    stride = std::fmod(stride + (i + 1) * std::sqrt(2.0 + 3.0 * static_cast<double>(j.dof)), 1.0);
                    const double lo = std::max(j.min, -3.0), hi = std::min(j.max, 3.0);
                    j.value = lo + stride * (hi - lo);
                }
                place();
                for (size_t k = 0; k < pairs_.size(); ++k) touching[k] += gap(pairs_[k]).distance < options_.clearance;
            }
            size_t k = 0;
            std::erase_if(pairs_, [&](const Pair&) { return touching[k++] >= tooOften; });
            reset();
        }

        detail::ConvexGap gap(Pair& p) const {
            const auto &a = shapes_[p.a], &b = shapes_[p.b];
            return detail::convexDistance(a.solid.shape, bodies_[a.body], b.solid.shape, bodies_[b.body], p.guess);
        }

        // Where the joint values put everything.
        void place() {
            bodies_[0] = base_;
            for (size_t k = 0; k < joints_.size(); ++k) {
                const auto& j = joints_[k];
                auto f = bodies_[j.parent] * j.origin;
                pivots_[k] = f.origin;
                axes_[k] = f.direction(j.axis);
                if (j.prismatic) {
                    for (int i = 0; i < 3; ++i) f.origin[i] += axes_[k][i] * j.value;
                } else {
                    axes_[k] = detail::ikUnit(axes_[k]);
                    f = f * detail::IkFrame::rotationAbout(j.axis, j.value);
                }
                bodies_[k + 1] = f;
            }
        }

        // The joints some goal depends on are the ones to solve for, and then the
        // six ways the base can move.
        void findVariables() {
            variables_.clear();
            for (size_t k = 0; k < joints_.size(); ++k) {
                if (!joints_[k].locked && std::ranges::any_of(goals_, [&](const auto& g) {
                        return carries(k, g->body);
                    })) {
                    variables_.push_back(k);
                }
            }
        }

        [[nodiscard]] bool carries(size_t joint, size_t body) const {
            return carries_[body * joints_.size() + joint] != 0;
        }

        // Whether both bodies go along with variable `i`, as they do with the base.
        [[nodiscard]] bool carriesBoth(size_t i, size_t bodyA, size_t bodyB) const {
            return i >= variables_.size() || (carries(variables_[i], bodyA) && carries(variables_[i], bodyB));
        }

        [[nodiscard]] size_t variableCount() const {
            return variables_.size() + (options_.freeBase ? 6 : 0);
        }

        // How a point of a body moves with variable `i`, and how the body turns.
        [[nodiscard]] Twist motion(size_t i, size_t body, const detail::IkVector& point) const {
            using namespace detail;
            if (i < variables_.size()) {
                const auto k = variables_[i];
                if (!carries(k, body)) return {};
                const auto& a = axes_[k];
                if (joints_[k].prismatic) return {a[0], a[1], a[2], 0.0, 0.0, 0.0};
                const auto v = ikCross(a, ikMinus(point, pivots_[k]));
                return {v[0], v[1], v[2], a[0], a[1], a[2]};
            }
            Twist t{};
            const auto axis = i - variables_.size();
            if (axis < 3) {
                t[axis] = 1.0;
                return t;
            }
            IkVector a{};
            a[axis - 3] = 1.0;
            const auto v = ikCross(a, ikMinus(point, base_.origin));
            return {v[0], v[1], v[2], a[0], a[1], a[2]};
        }

        // What it takes to get from a tool at `f` to `to`.
        static Twist difference(const Goal& g, const detail::IkFrame& f, const Place& to) {
            using namespace detail;
            IkVector turn{};
            if (g.task == IkTask::Pose) turn = ikRotationBetween(f.rotation(), to.rotation);
            if (g.task == IkTask::AxisAlign) turn = between(ikUnit(f.direction(g.axis)), to.axis);
            return {to.position[0] - f.origin[0], to.position[1] - f.origin[1], to.position[2] - f.origin[2],
                    turn[0], turn[1], turn[2]};
        }

        // The rotation vector from one direction to another; see IkSolver::measure()
        // for why it is the whole angle.
        static detail::IkVector between(const detail::IkVector& a, const detail::IkVector& t) {
            using namespace detail;
            auto axis = ikCross(a, t);
            const double sn = std::sqrt(ikDot(axis, axis));
            const double angle = std::atan2(sn, ikDot(a, t));
            if (sn < 1e-9 && angle > 1.0) {
                axis = ikCross(a, std::abs(a[0]) > 0.9 ? IkVector{0, 1, 0} : IkVector{1, 0, 0});
            }
            axis = ikUnit(axis);
            return {axis[0] * angle, axis[1] * angle, axis[2] * angle};
        }

        // Something the robot must not run into becomes a guard: how the gap opens
        // with each variable, and the least it may open by per second. False when
        // nothing the robot moves makes a difference to it.
        bool watch(const detail::ConvexGap& gap, size_t bodyA, size_t bodyB, bool fixedB,
                   const detail::IkVector& speedB, double clearance, double dt) {
            using namespace detail;
            const size_t n = variableCount();
            const size_t first = opens_.size();
            opens_.resize(first + n);
            double* opens = opens_.data() + first;
            double brake = 0.0, most = 0.0;
            for (size_t i = 0; i < n; ++i) {
                // What carries both solids does not change the gap between them. The two
                // points say so only when they lie along the normal, and those of solids
                // that touch or overlap do not: a closed gripper would drive the arm.
                if (!fixedB && carriesBoth(i, bodyA, bodyB)) {
                    opens[i] = 0.0;
                    continue;
                }
                const auto a = motion(i, bodyA, gap.onFirst);
                double s = a[0] * gap.normal[0] + a[1] * gap.normal[1] + a[2] * gap.normal[2];
                if (!fixedB) {
                    const auto b = motion(i, bodyB, gap.onSecond);
                    s -= b[0] * gap.normal[0] + b[1] * gap.normal[1] + b[2] * gap.normal[2];
                }
                if (std::abs(s) < 1e-9) s = 0.0;
                opens[i] = s;
                if (s == 0.0) continue;
                brake += std::abs(s) * acceleration_[i];
                most += std::abs(s) * top_[i];
            }

            const double room = gap.distance - clearance;
            const double able = kEvading * brake;
            const double least = (room >= 0.0 ? -approach(room, able, dt) : approach(-room, able, dt)) +
                                 ikDot(gap.normal, speedB);
            if (brake <= 0.0 || least <= -most) {
                opens_.resize(first);
            } else {
                least_.push_back(least);
                room_.push_back(std::max(0.0, room));
            }
            return brake > 0.0;
        }

        // Two solids that turn against each other are soon nearest somewhere else, and
        // the corner that takes over may be coming in faster than there is room to
        // stop. So the corners of `solid` on the side of the other one are watched
        // too, each for its own distance to it.
        //
        // `matters(p, distance)` is asked first whether a corner at `p`, no nearer
        // than `distance`, is fast enough for it.
        template<class Matters, class Watch>
        void watchCorners(const ConvexShape& solid, const detail::IkFrame& frame, const ConvexShape& other,
                          const detail::IkFrame& otherFrame, const detail::IkVector& toward,
                          const detail::IkVector& nearest, const Matters& matters, const Watch& watchCorner) {
            using namespace detail;
            const auto side = ikUnit(ikCross(toward, std::abs(toward[0]) > 0.7 ? IkVector{0, 1, 0} : IkVector{1, 0, 0}));
            const auto up = ikCross(toward, side);
            corner_.points.resize(1);
            corner_.radius = solid.radius;
            for (int k = 0; k < 4; ++k) {
                const auto& lean = k < 2 ? side : up;
                const double sign = k % 2 ? -0.7 : 0.7;
                const auto p = convexSupport(solid, frame, {toward[0] + sign * lean[0], toward[1] + sign * lean[1],
                                                            toward[2] + sign * lean[2]});
                // All of the other solid is beyond the plane through its nearest point.
                if (!matters(p, ikDot(toward, ikMinus(nearest, p)) - solid.radius)) continue;
                IkFrame at;
                at.origin = p;
                IkVector guess{-toward[0], -toward[1], -toward[2]};
                watchCorner(convexDistance(corner_, at, other, otherFrame, guess));
            }
        }

        // Whether a point of body A can be closing in on body B, or on something that
        // moves at `speedB`, faster than it may with `room` to go.
        [[nodiscard]] bool fast(const detail::IkVector& p, double room, const detail::IkVector& normal, size_t bodyA,
                                size_t bodyB, bool fixedB, const detail::IkVector& speedB, double dt) const {
            using namespace detail;
            IkVector v{-speedB[0], -speedB[1], -speedB[2]};
            double gain = 0.0, brake = 0.0;
            for (size_t i = 0; i < variableCount(); ++i) {
                auto m = motion(i, bodyA, p);
                if (!fixedB) {
                    const auto b = motion(i, bodyB, p);
                    for (int r = 0; r < 3; ++r) m[r] -= b[r];
                }
                const IkVector d{m[0], m[1], m[2]};
                for (int r = 0; r < 3; ++r) v[r] += d[r] * speed_[i];
                gain += std::sqrt(ikDot(d, d)) * acceleration_[i] * dt;
                brake += std::abs(ikDot(d, normal)) * acceleration_[i];
            }
            return std::sqrt(ikDot(v, v)) + gain > 0.5 * approach(room, kEvading * brake, dt);
        }

        // The same gap, seen from the other solid.
        static detail::ConvexGap swapped(const detail::ConvexGap& g) {
            return {g.distance, {-g.normal[0], -g.normal[1], -g.normal[2]}, g.onSecond, g.onFirst};
        }

        // Points spread over a solid's surface, about kFeelers apart.
        static std::vector<detail::IkVector> spread(const Solid& solid) {
            using namespace detail;
            Vector3 lo(1e30f, 1e30f, 1e30f), hi(-1e30f, -1e30f, -1e30f);
            for (const auto& p : solid.shape.points) {
                lo.min(p);
                hi.max(p);
            }
            const float r = solid.shape.radius + 0.5f * static_cast<float>(kFeelers);
            lo -= r;
            hi += r;

            // The nodes of a grid just outside it, each moved to the nearest place on it.
            std::vector<IkVector> found;
            ConvexShape node = ConvexShape::sphere(0.f);
            for (double x = lo.x; x < hi.x + kFeelers; x += kFeelers) {
                for (double y = lo.y; y < hi.y + kFeelers; y += kFeelers) {
                    for (double z = lo.z; z < hi.z + kFeelers; z += kFeelers) {
                        IkFrame at;
                        at.origin = {x, y, z};
                        IkVector guess{};
                        const auto g = convexDistance(node, at, solid.shape, {}, guess);
                        if (g.distance <= 0.0 || g.distance > 0.9 * kFeelers) continue;
                        if (std::ranges::all_of(found, [&](const IkVector& f) {
                                const auto d = ikMinus(f, g.onSecond);
                                return ikDot(d, d) > 0.25 * kFeelers * kFeelers;
                            })) found.push_back(g.onSecond);
                    }
                }
            }
            return found;
        }

        // A link against a field. The field tells how far one point is from anything,
        // so the link's surface is felt over, and from each of the nearest places the
        // nearest one is walked to: from a point of the link to the surface the field
        // puts in front of it, from there to the nearest point of the link, and again.
        // There may be several such places, a shelf above and one below, and each that
        // is a place of its own is passed on: the nearest, and whichever others
        // `matters(p, distance, normal)` says are fast enough for their distance.
        template<class Matters, class Found>
        void feel(const LinkShape& s, const Obstacle& o, double sight, const Matters& matters, const Found& found) {
            using namespace detail;
            const auto& body = bodies_[s.body];
            const auto& f = *o.field;

            // In and out of the field's own frame, which is turned but not scaled.
            const auto into = [&](const IkVector& p) {
                const auto d = ikMinus(p, o.before.origin);
                return Vector3(static_cast<float>(ikDot(o.before.axes[0], d)), static_cast<float>(ikDot(o.before.axes[1], d)),
                               static_cast<float>(ikDot(o.before.axes[2], d)));
            };
            if (f.distance(into(s.solid.at(body))) - s.solid.reach > sight) return;

            // The nearest, and what is as near as corners are watched from.
            touches_.clear();
            Touch nearest{sight, {}};
            for (const auto& feeler : s.feelers) {
                auto p = body.direction(feeler);
                for (int i = 0; i < 3; ++i) p[i] += body.origin[i];
                const double d = f.distance(into(p));
                if (d < nearest.distance) nearest = {d, p};
                if (d < options_.clearance + kCorners) touches_.push_back({d, p});
            }
            if (nearest.distance >= sight) return;
            if (touches_.empty()) touches_.push_back(nearest);
            std::ranges::sort(touches_, {}, &Touch::distance);

            corner_.points.assign(1, Vector3());
            corner_.radius = 0.f;
            places_.clear();
            for (const auto& touch : touches_) {
                if (places_.size() == kPlaces) break;

                // The same place again, or the same wall a little further along.
                const auto known = [&](const ConvexGap& g) {
                    return std::ranges::any_of(places_, [&](const ConvexGap& p) {
                        const auto d = ikMinus(p.onFirst, g.onFirst);
                        const double alike = ikDot(p.normal, g.normal);
                        return ikDot(d, d) < (alike > 0.9 ? 4.0 : 0.25) * kFeelers * kFeelers;
                    });
                };
                auto best = gapAt(f, o, into, touch.at);
                if (known(best)) continue;
                if (!places_.empty() && !matters(touch.at, touch.distance, best.normal)) continue;

                IkVector guess{};
                for (int round = 0; round < 4; ++round) {
                    IkFrame at;
                    at.origin = best.onSecond;
                    const auto g = convexDistance(corner_, at, s.solid.shape, body, guess);
                    if (g.distance <= 0.0) break;
                    const auto next = gapAt(f, o, into, g.onSecond);
                    if (next.distance > best.distance - 1e-5) break;
                    best = next;
                }
                if (!known(best)) places_.push_back(best);
            }
            for (const auto& p : places_) found(p);
        }

        // What a field has to say about one point.
        template<class Into>
        static detail::ConvexGap gapAt(const DistanceField& f, const Obstacle& o, const Into& into, const detail::IkVector& p) {
            using namespace detail;
            const auto local = into(p);
            ConvexGap g;
            g.distance = f.distance(local);
            g.normal = ikUnit(o.before.direction(ikVector(f.gradient(local))));
            g.onFirst = p;
            for (int i = 0; i < 3; ++i) g.onSecond[i] = p[i] - g.distance * g.normal[i];
            return g;
        }

        // Everything near enough to matter.
        void lookAround(double dt, IkStep& result) {
            using namespace detail;
            opens_.clear();
            least_.clear();
            room_.clear();

            const auto note = [&](double distance, const std::string& a, const std::string& b) {
                if (distance < result.clearance) {
                    result.clearance = static_cast<float>(distance);
                    result.closest = {a, b};
                }
            };
            const double sight = options_.clearance + kSight;

            for (auto& p : pairs_) {
                const auto &a = shapes_[p.a], &b = shapes_[p.b];
                const auto d = ikMinus(a.solid.at(bodies_[a.body]), b.solid.at(bodies_[b.body]));
                const double near = sight + a.solid.reach + b.solid.reach;
                if (ikDot(d, d) > near * near) continue;
                const auto g = gap(p);
                if (g.distance > sight) continue;
                if (!watch(g, a.body, b.body, false, {}, p.clearance, dt)) continue;
                note(g.distance, a.link, b.link);
                if (g.distance > options_.clearance + kCorners) continue;

                const auto &fa = bodies_[a.body], &fb = bodies_[b.body];
                const IkVector back{-g.normal[0], -g.normal[1], -g.normal[2]};
                const auto matters = [&](const IkVector& at, double distance) {
                    return fast(at, distance - p.clearance, g.normal, a.body, b.body, false, {}, dt);
                };
                watchCorners(a.solid.shape, fa, b.solid.shape, fb, back, g.onSecond, matters, [&](const ConvexGap& c) {
                    watch(c, a.body, b.body, false, {}, p.clearance, dt);
                });
                watchCorners(b.solid.shape, fb, a.solid.shape, fa, g.normal, g.onFirst, matters, [&](const ConvexGap& c) {
                    watch(swapped(c), a.body, b.body, false, {}, p.clearance, dt);
                });
            }

            for (auto& o : obstacles_) {
                if (!o.present) continue;
                const auto centre = o.solid.at(o.before);
                for (size_t i = 0; i < shapes_.size(); ++i) {
                    const auto& s = shapes_[i];
                    if (o.allowed[i]) continue;

                    // How fast a point of the obstacle is itself moving.
                    const auto speedAt = [&](const IkVector& p) {
                        const auto r = ikMinus(p, o.before.origin);
                        auto to = o.next.direction({ikDot(o.before.axes[0], r), ikDot(o.before.axes[1], r), ikDot(o.before.axes[2], r)});
                        for (int k = 0; k < 3; ++k) to[k] = (to[k] + o.next.origin[k] - p[k]) / dt;
                        return to;
                    };
                    const auto watchMoving = [&](const ConvexGap& c) {
                        return watch(c, s.body, 0, true, speedAt(c.onSecond), options_.clearance, dt);
                    };
                    if (o.field) {
                        feel(s, o, sight, [&](const IkVector& at, double distance, const IkVector& normal) {
                            return fast(at, distance - options_.clearance, normal, s.body, 0, true, speedAt(at), dt);
                        }, [&](const ConvexGap& c) {
                            note(c.distance, s.link, "");
                            watchMoving(c);
                        });
                        continue;
                    }

                    const auto d = ikMinus(s.solid.at(bodies_[s.body]), centre);
                    const double near = sight + s.solid.reach + o.solid.reach;
                    if (ikDot(d, d) > near * near) continue;
                    const auto g = convexDistance(s.solid.shape, bodies_[s.body], o.solid.shape, o.before, o.guess[i]);
                    if (g.distance > sight) continue;
                    note(g.distance, s.link, "");
                    if (!watchMoving(g) || g.distance > options_.clearance + kCorners) continue;

                    const auto& f = bodies_[s.body];
                    const IkVector back{-g.normal[0], -g.normal[1], -g.normal[2]};
                    const auto matters = [&](const IkVector& at, double distance) {
                        return fast(at, distance - options_.clearance, g.normal, s.body, 0, true, speedAt(at), dt);
                    };
                    watchCorners(s.solid.shape, f, o.solid.shape, o.before, back, g.onSecond, matters, watchMoving);
                    watchCorners(o.solid.shape, o.before, s.solid.shape, f, g.normal, g.onFirst, matters, [&](const ConvexGap& c) {
                        watchMoving(swapped(c));
                    });
                }
            }
        }

        // H x with H = J'J + w^2, over the goals' weighted rows.
        void weigh(const std::vector<double>& x, double w2, std::vector<double>& out) const {
            const size_t n = variableCount();
            out.assign(n, 0.0);
            for (size_t i = 0; i < n; ++i) {
                for (size_t k = 0; k < n; ++k) out[i] += normal_[i * n + k] * x[k];
                out[i] += w2 * x[i];
            }
        }

        // The damping that the part of `errors` left over after the joints move by
        // `move` calls for.
        [[nodiscard]] double bend(const std::vector<Twist>& errors, const std::vector<double>& move) const {
            double sum = 0.0;
            for (size_t index = 0; index < goals_.size(); ++index) {
                auto e = errors.empty() ? Twist{} : errors[index];
                for (size_t i = 0; i < move.size(); ++i) {
                    const auto& c = columns_[index * move.size() + i];
                    for (int r = 0; r < 6; ++r) e[r] -= c[r] * move[i];
                }
                double s = 0.0;
                for (const double v : e) s += v * v;
                sum += std::sqrt(s * std::max(0.0, static_cast<double>(goals_[index]->weight)));
            }
            return kCurvature * sum;
        }

        // The least-squares motion for the right-hand side `g`, with damping.
        void unconstrained(const std::vector<double>& g, double w2, std::vector<double>& x) {
            const size_t n = variableCount();
            program_.reset(n);
            program_.H = normal_;
            for (size_t i = 0; i < n; ++i) program_.H[i * n + i] += w2;
            program_.g = g;
            program_.solve(x);
        }

        // The motion inside the limits that comes nearest to a share of `want`, as
        // large a share as can be had: `cost` is what lowering it costs against
        // leaving the line, and `w2` what moving a joint differently does.
        void follow(const std::vector<double>& want, double w2, const std::vector<double>& lo,
                    const std::vector<double>& hi, double cost, std::vector<double>& x) {
            const size_t n = variableCount();
            const size_t s = n, m = n + 1 + (least_.empty() ? 0 : 1);
            std::vector<double> g;
            weigh(want, w2, g);
            double size = 0.0;
            for (size_t i = 0; i < n; ++i) size += want[i] * g[i];
            cost = cost * size + 1e-12;

            program_.reset(m);
            for (size_t i = 0; i < n; ++i) {
                for (size_t k = 0; k < n; ++k) program_.H[i * m + k] = normal_[i * n + k];
                program_.H[i * m + i] += w2;
                program_.H[s * m + i] = program_.H[i * m + s] = -g[i];
                program_.lower[i] = lo[i];
                program_.upper[i] = hi[i];
            }
            program_.H[s * m + s] = size + cost;
            program_.g[s] = cost;
            program_.lower[s] = 0.0;
            program_.upper[s] = 1.0;
            if (!least_.empty()) addGuards(n + 1);
            program_.solve(x);
            x.resize(n);
            for (size_t i = 0; i < n; ++i) x[i] = std::clamp(x[i], lo[i], hi[i]);
        }

        // How much of `v` can be had by slowing down alone.
        [[nodiscard]] double shareWithin(const std::vector<double>& v, const std::vector<double>& lo,
                                     const std::vector<double>& hi) const {
            double share = 1.0;
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] > hi[i]) share = std::min(share, std::max(0.0, hi[i]) / v[i]);
                if (v[i] < lo[i]) share = std::min(share, std::min(0.0, lo[i]) / v[i]);
            }
            for (size_t k = 0; k < least_.size(); ++k) {
                double s = 0.0;
                for (size_t i = 0; i < v.size(); ++i) s += opens_[k * v.size() + i] * v[i];
                if (s < least_[k]) share = std::min(share, s < 0.0 ? std::min(0.0, least_[k]) / s : 0.0);
            }
            return share;
        }

        // The guards as rows of the program, all softened by one more variable at
        // `slack`: meeting them comes before any goal, but two that cannot both be
        // met must not leave the robot without an answer.
        void addGuards(size_t slack) {
            const size_t n = variableCount();
            double heaviest = 1.0;
            for (size_t i = 0; i < n; ++i) heaviest = std::max(heaviest, normal_[i * n + i]);
            program_.H[slack * program_.size() + slack] = 1e6 * heaviest;
            program_.lower[slack] = 0.0;
            for (size_t k = 0; k < least_.size(); ++k) {
                auto* row = program_.addRow(least_[k]);
                std::copy_n(opens_.data() + k * n, n, row);
                row[slack] = 1.0;
            }
        }

        [[nodiscard]] bool allowed(const std::vector<double>& v, const std::vector<double>& lo,
                                   const std::vector<double>& hi) const {
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] < lo[i] - 1e-9 || v[i] > hi[i] + 1e-9) return false;
            }
            for (size_t k = 0; k < least_.size(); ++k) {
                double s = 0.0;
                for (size_t i = 0; i < v.size(); ++i) s += opens_[k * v.size() + i] * v[i];
                if (s < least_[k] - 1e-9) return false;
            }
            return true;
        }

        const Robot* robot_;
        IkControllerOptions options_;

        std::vector<Joint> joints_;// parents first
        std::vector<char> carries_;// [body][joint]
        std::vector<LinkShape> shapes_;
        std::vector<Pair> pairs_;
        std::vector<Obstacle> obstacles_;
        std::vector<std::unique_ptr<Goal>> goals_;

        detail::IkFrame base_;
        std::array<double, 6> baseSpeed_{};

        // Where things are, from place(): body 0 is the base, body k + 1 what joint
        // k moves.
        std::vector<detail::IkFrame> bodies_;
        std::vector<detail::IkVector> pivots_, axes_;

        // The step being worked out.
        std::vector<size_t> variables_;// into joints_
        std::vector<Twist> columns_;   // the goals' weighted Jacobians, [goal][variable]
        std::vector<Twist> errors_;    // and what each is behind by, weighted alike
        std::vector<double> normal_;   // J'J
        std::vector<double> speed_, top_, acceleration_;
        std::vector<double> opens_;        // the guards, [guard][variable]
        std::vector<double> least_, room_; // [guard]; what is left up to the clearance
        ConvexShape corner_;// one point, for watchCorners() and feel()
        struct Touch {
            double distance;
            detail::IkVector at;
        };
        std::vector<Touch> touches_;
        std::vector<detail::ConvexGap> places_;
        QuadraticProgram program_;
    };

    inline void IkController::advance(double dt, double share, IkStep& result) {

        using namespace detail;

        for (auto& o : obstacles_) o.next = between(o.before, o.now, share);

        const size_t joints = variables_.size();
        const size_t n = variableCount();

        speed_.resize(n);
        top_.resize(n);
        acceleration_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const bool joint = i < joints;
            speed_[i] = joint ? joints_[variables_[i]].speed : baseSpeed_[i - joints];
            top_[i] = joint ? joints_[variables_[i]].maxSpeed : options_.maxBaseSpeed;
            acceleration_[i] = joint ? joints_[variables_[i]].maxAcceleration : options_.maxBaseAcceleration;
        }

        // ---- what the goals ask for: to make up what they are behind by, and to
        // move as their targets do
        normal_.assign(n * n, 0.0);
        std::vector<double> behind(n), ahead(n);
        columns_.assign(goals_.size() * n, {});
        errors_.assign(goals_.size(), {});
        for (size_t index = 0; index < goals_.size(); ++index) {
            const auto& g = goals_[index];
            auto* columns = columns_.data() + index * n;
            const auto f = bodies_[g->body] * g->offset;
            const auto now = read(*g);
            auto e = difference(*g, f, g->before);

            Twist m{};
            IkVector turn{};
            if (g->task == IkTask::Pose) turn = ikRotationBetween(g->before.rotation, now.rotation);
            if (g->task == IkTask::AxisAlign) turn = between(g->before.axis, now.axis);
            const auto part = IkFrame::rotationAbout(ikUnit(turn), share * std::sqrt(ikDot(turn, turn)));
            for (int r = 0; r < 3; ++r) {
                const double way = share * (now.position[r] - g->before.position[r]);
                m[r] = way / dt;
                m[3 + r] = share * turn[r] / dt;
                g->before.position[r] += way;
                g->before.rotation[r] = part.direction(g->before.rotation[r]);
            }
            g->before.axis = part.direction(g->before.axis);
            if (share >= 1.0) g->before = now;

            const double w = std::sqrt(std::max(0.0, static_cast<double>(g->weight)));
            const double ow = g->task == IkTask::Position ? 0.0 : w * options_.orientationWeight;
            const auto a = ikUnit(f.direction(g->axis));
            for (size_t i = 0; i < n; ++i) {
                auto c = motion(i, g->body, f.origin);
                if (g->task == IkTask::AxisAlign) {// spin about the axis is no way to turn it
                    const double spin = ikDot(a, {c[3], c[4], c[5]});
                    for (int r = 0; r < 3; ++r) c[3 + r] -= spin * a[r];
                }
                for (int r = 0; r < 6; ++r) c[r] *= r < 3 ? w : ow;
                columns[i] = c;
            }
            for (int r = 0; r < 6; ++r) {
                e[r] *= r < 3 ? w : ow;
                m[r] *= r < 3 ? w : ow;
            }
            errors_[index] = e;
            for (size_t i = 0; i < n; ++i) {
                for (size_t k = 0; k <= i; ++k) {
                    double s = 0.0;
                    for (int r = 0; r < 6; ++r) s += columns[i][r] * columns[k][r];
                    normal_[i * n + k] += s;
                    if (k != i) normal_[k * n + i] += s;
                }
                for (int r = 0; r < 6; ++r) {
                    behind[i] += columns[i][r] * e[r];
                    ahead[i] += columns[i][r] * m[r];
                }
            }
        }

        // An error that no motion closes, because the target is out of reach, bends
        // the problem: the step that ignores it overshoots, and the arm rocks to and
        // fro. Damping to match takes that out, and leaves alone what can be closed.
        double damping2 = static_cast<double>(options_.damping) * options_.damping;
        std::vector<double> left, want;
        unconstrained(behind, damping2, left);
        damping2 += bend(errors_, left);
        unconstrained(behind, damping2, left);
        unconstrained(ahead, damping2, want);

        // One rate for all that is left, so that it is made up along a line: as
        // fast as the joint with the longest way to brake can stop from.
        double a = kUnlimited;
        for (size_t i = 0; i < n; ++i) {
            if (left[i] != 0.0) a = std::min(a, kBraking * acceleration_[i] / std::abs(left[i]));
        }
        const double rate = std::isfinite(a) ? approach(1.0, a, dt) : 0.0;
        double pace = 1.0;
        for (size_t i = 0; i < n; ++i) {
            want[i] += rate * left[i];
            if (std::abs(want[i]) > top_[i]) pace = std::min(pace, top_[i] / std::abs(want[i]));
        }
        for (auto& v : want) v *= pace;

        // ---- the rest posture, with what does not move a goal and is left of the
        // joints' speed
        constexpr double joint2 = kJointWeight * kJointWeight;
        std::vector<double> drift(n);
        if (!options_.restPose.empty() && options_.restPoseRate > 0.f) {
            std::vector<double> g, cancel;
            for (size_t i = 0; i < joints; ++i) {
                const auto& j = joints_[variables_[i]];
                if (j.dof >= options_.restPose.size()) continue;
                const double way = options_.restPose[j.dof] - j.value;
                const double v = std::min(options_.restPoseRate * std::abs(way), approach(std::abs(way), kBraking * acceleration_[i], dt));
                drift[i] = std::copysign(std::min(v, 0.5 * top_[i]), way);
            }
            weigh(drift, 0.0, g);
            unconstrained(g, joint2, cancel);
            double room = 1.0;
            for (size_t i = 0; i < n; ++i) {
                drift[i] -= cancel[i];
                if (drift[i] > 0.0) room = std::min(room, (top_[i] - want[i]) / drift[i]);
                if (drift[i] < 0.0) room = std::min(room, (-top_[i] - want[i]) / drift[i]);
            }
            for (size_t i = 0; i < n; ++i) {
                drift[i] *= std::max(0.0, room);
                want[i] += drift[i];
            }
        }

        // ---- the limits
        std::vector<double> lo(n), hi(n), lower(n), upper(n);
        for (size_t i = 0; i < n; ++i) {
            hi[i] = top_[i];
            lo[i] = -top_[i];
            if (i < joints) {
                const auto& j = joints_[variables_[i]];
                hi[i] = std::min(hi[i], approach(j.max - j.value, kBraking * acceleration_[i], dt));
                lo[i] = std::max(lo[i], -approach(j.value - j.min, kBraking * acceleration_[i], dt));
            }
            // Where the two disagree the acceleration stands.
            const double up = speed_[i] + acceleration_[i] * dt, down = speed_[i] - acceleration_[i] * dt;
            upper[i] = std::max(down, std::min(hi[i], up));
            lower[i] = std::min(up, std::max(lo[i], down));
        }
        lookAround(dt, result);

        // ---- the nearest motion that the ranges and the obstacles allow
        std::vector<double> x;
        if (!allowed(want, lo, hi)) {

            // With room left, go slower on the line. With none, going slower gets
            // nowhere, and it is time to leave the line and slide.
            const double share = std::max(1e-3, shareWithin(want, lo, hi));
            const double cost = kPaceWeight / (share * share);
            follow(want, joint2, lo, hi, cost, x);

            // Something that stands between the tool and its target leaves an error
            // that no motion closes too, and the same rocking against it. How much of
            // it counts is how far beyond the surface the tool would soon be.
            double beyond = 0.0;
            for (size_t k = 0; k < least_.size(); ++k) {
                double opens = 0.0, way = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    opens += opens_[k * n + i] * x[i];
                    way -= opens_[k * n + i] * want[i] * kSoon;
                }
                if (opens < least_[k] + 1e-6) beyond = std::max(beyond, way - room_[k]);
            }
            if (beyond > 0.0 && rate * pace > 0.0) {
                std::vector<double> lost(n);
                for (size_t i = 0; i < n; ++i) lost[i] = (x[i] - want[i]) / (rate * pace);
                if (const double more = std::min(bend({}, lost), kCurvature * beyond); more > damping2) {
                    damping2 += more;
                    unconstrained(behind, damping2, left);
                    unconstrained(ahead, damping2, want);
                    for (size_t i = 0; i < n; ++i) want[i] = pace * (want[i] + rate * left[i]) + drift[i];
                    follow(want, damping2, lo, hi, cost, x);
                }
            }
            want = x;
        }

        // ---- and the most of it that the joints can do from how they move now
        if (!allowed(want, lower, upper)) {
            follow(want, joint2, lower, upper, kPaceWeight, x);
            want = x;
        }

        // ---- move
        for (size_t i = 0; i < joints; ++i) {
            auto& j = joints_[variables_[i]];
            const double to = std::clamp(j.value + want[i] * dt, j.min, j.max);
            j.speed = (to - j.value) / dt;
            j.value = to;
        }
        if (options_.freeBase) {
            for (int i = 0; i < 6; ++i) baseSpeed_[i] = want[joints + i];
            for (int i = 0; i < 3; ++i) base_.origin[i] += baseSpeed_[i] * dt;
            const IkVector w{baseSpeed_[3], baseSpeed_[4], baseSpeed_[5]};
            const auto turn = IkFrame::rotationAbout(ikUnit(w), std::sqrt(ikDot(w, w)) * dt);
            for (auto& axis : base_.axes) axis = turn.direction(axis);
            // Rounding adds up over an hour at 1 kHz: keep the axes square.
            base_.axes[0] = ikUnit(base_.axes[0]);
            base_.axes[2] = ikUnit(ikCross(base_.axes[0], base_.axes[1]));
            base_.axes[1] = ikCross(base_.axes[2], base_.axes[0]);
        }
        for (auto& o : obstacles_) o.before = o.next;
        place();
    }

}// namespace threepp

#endif//THREEPP_KINEMATICS_IKCONTROLLER_HPP
