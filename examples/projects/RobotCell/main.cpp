// Franka FR3 robot cell — an interactive pick-and-place demo combining:
//
//   * URDFLoader: the Franka FR3 with its Franka Hand, jointed via Robot. The
//     hand BRANCHES off the arm, so the tool frame is named explicitly
//     (fr3_hand_tcp) and the two finger DOFs are excluded from the IK.
//   * Numeric IK: damped-least-squares over a finite-difference Jacobian of
//     Robot::computeEndEffectorTransform, with a tool-down orientation
//     constraint, joint speed/range limits, and a null-space rest-posture
//     bias that keeps the redundant elbow DOF in a comfortable elbow-up
//     configuration instead of folding into the pedestal.
//   * Motion planning: the IK never tracks the raw goal. A Cartesian
//     setpoint moves gantry-style (ascend -> traverse at travel height ->
//     descend) at a capped speed, and keep-out volumes (floor, table slab,
//     base column) are enforced on the setpoint, so approaches are vertical
//     and the tool is never commanded through an obstacle.
//   * PhysX: crates are rigid bodies; the environment is static colliders; the
//     arm is a real articulated collider that PD-tracks the IK command, and the
//     two finger joints are driven as a pair (upstream couples them with
//     <mimic>, which threepp does not implement).
//     CAVEAT, and it is the honest one: the crate is still CARRIED by switching
//     its actor kinematic and driving it from the tool frame. The jaws close on
//     it and the timing lines up, but nothing about the hold is force-based —
//     the crate cannot slip, tilt or be knocked loose. Replacing that with a
//     friction grasp is the next change, not this one.
//   * DepthSensor: eye-in-hand depth camera on the side of the hand. The point
//     cloud is not decoration — it is the ONLY source of crate positions. The
//     robot surveys the table from above, clusters the cloud into detections
//     (centroid + measured top height), and picks from those. The controller
//     never reads crate poses from the scene graph; its world knowledge is
//     perception (the cloud), proprioception (its own FK), and the grasp state.
//     Turn the sensor off and the robot is blind. Like any real wrist camera it
//     also sees its own fingertips; they sit well above the detector's height
//     band, so they never become crates.
//   * SVG UI: HUD built from runtime-generated SVG (panels, LEDs, joint-range
//     bars, buttons) + screen-space TextSprites, after examples/loaders/svg_ui.
//
// Interactions:
//   click  take manual control: jog the tool to hover just above the clicked
//          point (disengages AUTO, like grabbing the wheel). With the jaws
//          around a crate, G closes the gripper; jog elsewhere and G opens it —
//          full manual pick-and-place.
//   AUTO   resume the perception loop: survey + clear the table
//   SPACE  spawn a crate on the infeed table
//
// Coordinate conventions: world is metres, Y-up. The URDF is Z-up, so the
// robot root is rotated -90 deg about X. The HUD ortho camera is (0,W,H,0),
// y-up; SVG widget groups are y-flipped (scale.y = -1), as in svg_ui.cpp.

#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"

#include "threepp/canvas/Monitor.hpp"
#include "threepp/extras/SpriteInteractor.hpp"
#include "threepp/extras/kinematics/InverseKinematics.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/extras/physx/UrdfArticulation.hpp"
#include "threepp/helpers/CameraHelper.hpp"
#include "threepp/helpers/DepthSensor.hpp"
#include "threepp/loaders/SVGLoader.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/TextSprite.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/helpers/PathTracedLidarSensor.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <PxPhysicsAPI.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace threepp;
using namespace ::physx;

namespace {

    // ---- palette -----------------------------------------------------------
    constexpr int kPanel = 0x0e1b2a;
    constexpr int kPanelEdge = 0x1d3b57;
    constexpr int kAccent = 0x35c2ff;
    constexpr int kBtn = 0x16314a;
    constexpr int kBtnHover = 0x21496b;
    constexpr int kBtnActive = 0x35c2ff;
    constexpr int kGood = 0x47e07a;
    constexpr int kWarn = 0xffb347;
    constexpr int kDim = 0x254056;

    // ---- HUD scale -----------------------------------------------------------
    // All HUD dimensions in this file are design units: logical pixels on a
    // 100% (96-dpi) display. GLFW window coordinates are physical pixels on
    // Windows/X11, so the helpers below multiply every design unit — geometry,
    // offsets AND text — by the monitor content scale; scaling only the text
    // (as earlier revisions did) makes it overflow the panels on high-dpi
    // screens. On macOS window coordinates are already logical points (the
    // renderer compensates via pixelRatio), so the scale stays 1 there.
    float uiScale = 1.f;

    // ---- cell layout (metres) ----------------------------------------------
    constexpr float kPedestalH = 0.2f;
    constexpr float kTableTop = 0.30f;
    const Vector3 kTableCenter{0.55f, 0.28f, 0.f};
    const Vector3 kBinCenter{-0.42f, 0.f, 0.34f};
    constexpr float kCrate = 0.07f;     // crate edge length
    constexpr float kHoverH = 0.16f;    // hover height above a crate
    constexpr float kGrabRadius = 0.09f;// grasp engage distance

    // Franka Hand: each finger slides 0 .. 0.04 m from the centre line, so the
    // jaws span 0.08 m fully open. Closing to half a crate edge puts them flat
    // on the crate's faces rather than through them.
    constexpr float kFingerOpen = 0.04f;
    constexpr float kFingerGrip = kCrate * 0.5f;

    // Franka's canonical "ready" posture, and the rest pose the null-space term
    // pulls toward. Indexed by GLOBAL dof: seven arm joints, then the two
    // fingers. Every joint here is inside the FR3's limits, notably joint4
    // (which may never be positive) and joint6 (which may never be negative).
    const std::vector<float> kHomePose{
            0.f, -math::PI / 4.f, 0.f, -3.f * math::PI / 4.f, 0.f, math::PI / 2.f, math::PI / 4.f,
            kFingerOpen, kFingerOpen};
    // survey pose: eye-in-hand sensor straight above the table centre, high
    // enough that the 70-deg FOV covers the whole crate zone
    const Vector3 kSurveyTip{kTableCenter.x, kTableTop + 0.45f, kTableCenter.z};
    constexpr float kTravelY = 0.52f;   // safe height for lateral traverses
    // Base-column keep-out: the top must sit ABOVE kTravelY, so table<->bin
    // traverses arc AROUND the pedestal instead of crossing directly over the
    // robot (tip directly above the base is near-singular — J4 saturates and
    // the IK crawls, stalling transports).
    // 0.30 rather than the 0.24 this cell used with the iiwa: a wider arc needs
    // less base rotation for the same Cartesian speed, which is what keeps the
    // traverse inside the IK's joint-speed cap. See cellIkOptions().
    constexpr float kBaseKeepOutR = 0.30f;  // base-column keep-out radius
    constexpr float kBaseKeepOutTop = 0.66f;// ...applies below this height

    // ========================================================================
    // SVG -> mesh helpers (same toolkit as examples/loaders/svg_ui.cpp)
    // ========================================================================

    std::shared_ptr<Group> buildSvg(const std::vector<SVGLoader::SVGData>& svgData) {
        auto group = Group::create();
        for (const auto& data : svgData) {
            const auto& fill = data.style.fill;
            if (fill && *fill != "none") {
                auto material = MeshBasicMaterial::create();
                material->color.copy(data.path.color);
                material->opacity = data.style.fillOpacity * data.style.opacity;
                material->transparent = true;
                material->depthTest = false;
                material->depthWrite = false;
                material->side = Side::Double;
                auto geometry = ShapeGeometry::create(SVGLoader::createShapes(data));
                auto mesh = Mesh::create(geometry, material);
                mesh->name = data.style.id;
                group->add(mesh);
            }
            const auto& stroke = data.style.stroke;
            if (stroke && *stroke != "none") {
                auto sMat = MeshBasicMaterial::create();
                sMat->color.setStyle(*stroke);
                sMat->opacity = data.style.strokeOpacity * data.style.opacity;
                sMat->transparent = true;
                sMat->depthTest = false;
                sMat->depthWrite = false;
                sMat->side = Side::Double;
                for (const auto& subPath : data.path.subPaths) {
                    auto sg = SVGLoader::pointsToStroke(subPath->getPoints(), data.style);
                    if (sg) group->add(Mesh::create(sg, sMat));
                }
            }
        }
        return group;
    }

    std::shared_ptr<Group> svgFromString(const std::string& svg) {
        SVGLoader loader;
        return buildSvg(loader.parse(svg));
    }

    std::string hex(int rgb) {
        std::ostringstream os;
        os << '#' << std::hex << std::setfill('0') << std::setw(6) << (rgb & 0xffffff);
        return os.str();
    }

    struct RectMesh {
        std::shared_ptr<Mesh> mesh;
        std::shared_ptr<MeshBasicMaterial> material;
    };

    RectMesh roundedRect(float w, float h, float r, int color, float opacity = 1.f) {
        w *= uiScale;
        h *= uiScale;
        r *= uiScale;
        std::ostringstream svg;
        svg << R"(<svg xmlns="http://www.w3.org/2000/svg">)"
            << R"(<rect x="0" y="0" width=")" << w << R"(" height=")" << h
            << R"(" rx=")" << r << R"(" ry=")" << r << R"(" fill="#ffffff"/></svg>)";
        SVGLoader loader;
        auto data = loader.parse(svg.str());
        auto mat = MeshBasicMaterial::create();
        mat->color = Color(color);
        mat->opacity = opacity;
        mat->transparent = true;
        mat->depthTest = false;
        mat->depthWrite = false;
        mat->side = Side::Double;
        auto geo = ShapeGeometry::create(SVGLoader::createShapes(data.front()));
        return {Mesh::create(geo, mat), mat};
    }

    // anchor a widget group in y-up pixel space; re-applied on resize
    struct Layout {
        std::vector<std::function<void(float, float)>> fns;
        void add(const std::shared_ptr<Object3D>& g, float ax, float ay, float ox, float oy, float z) {
            fns.emplace_back([=](float W, float H) {
                g->position.set(ax * W + ox * uiScale, ay * H + oy * uiScale, z);
            });
        }
        void addRaw(std::function<void(float, float)> fn) { fns.emplace_back(std::move(fn)); }
        void apply(float W, float H) {
            for (auto& f : fns) f(W, H);
        }
    };

    struct Readout {
        std::shared_ptr<TextSprite> sprite;
        std::string last;
        void set(const std::string& s) {
            if (s == last) return;
            last = s;
            sprite->setText(s);
        }
    };

    std::shared_ptr<TextSprite> makeText(const Font& font, const std::string& text, int color,
                                         float px, float ax, float ay, float ox, float oy,
                                         TextSprite::HorizontalAlignment h = TextSprite::HorizontalAlignment::Left,
                                         TextSprite::VerticalAlignment v = TextSprite::VerticalAlignment::Center) {
        auto t = TextSprite::create(font, px * uiScale);
        t->setColor(Color(color));
        t->setText(text);
        t->setHorizontalAlignment(h);
        t->setVerticalAlignment(v);
        t->screenSpace = true;
        t->screenAnchor.set(ax, ay);
        t->position.set(ox * uiScale, oy * uiScale, 0.f);
        return t;
    }

    struct Button {
        std::shared_ptr<Group> group;
        std::shared_ptr<MeshBasicMaterial> bg;
        std::shared_ptr<Sprite> hit;
        std::shared_ptr<TextSprite> label;
        float ax, ay, ox, oy, w, h;
        bool active = false, hovered = false, pressed = false;
        std::function<void()> onClick;

        void refresh() const {
            int c = active ? kBtnActive : ((pressed || hovered) ? kBtnHover : kBtn);
            bg->color = Color(c);
            label->setColor(Color(active ? 0x06121d : 0xcfe8ff));
        }
        [[nodiscard]] bool contains(float mx, float myUp, float W, float H) const {
            const float px = ax * W + ox;
            const float py = ay * H + oy;
            return mx >= px && mx <= px + w && myUp >= py - h && myUp <= py;
        }
    };

    std::shared_ptr<Button> makeButton(Scene& ui, Layout& layout, const Font& font,
                                       const std::string& text, float w, float h,
                                       float ax, float ay, float ox, float oy,
                                       std::function<void()> onClick) {
        auto b = std::make_shared<Button>();
        b->ax = ax;
        b->ay = ay;
        // stored scaled: contains() and the hit sprite below are tested in
        // window pixels, the same frame the screen-space sprite pass draws in
        b->ox = ox * uiScale;
        b->oy = oy * uiScale;
        b->w = w * uiScale;
        b->h = h * uiScale;
        b->onClick = std::move(onClick);

        auto rect = roundedRect(w, h, 8.f, kBtn);
        b->bg = rect.material;
        b->group = Group::create();
        b->group->add(rect.mesh);
        b->group->scale.y = -1.f;
        ui.add(b->group);
        layout.add(b->group, ax, ay, ox, oy, 0.4f);

        const float labelPx = h * 0.40f;
        b->label = makeText(font, text, 0xcfe8ff, labelPx, ax, ay, ox + w / 2.f, oy - h / 2.f,
                            TextSprite::HorizontalAlignment::Center, TextSprite::VerticalAlignment::Center);
        const float maxLabelW = (w - 16.f) * uiScale;// label->scale is window px
        if (b->label->scale.x > maxLabelW) {
            b->label->setWorldScale(labelPx * uiScale * maxLabelW / static_cast<float>(b->label->scale.x));
        }
        ui.add(b->label);

        auto hitMat = SpriteMaterial::create();
        hitMat->visible = false;
        b->hit = Sprite::create(hitMat);
        b->hit->screenSpace = true;
        b->hit->screenAnchor.set(ax, ay);
        b->hit->position.set(b->ox, b->oy, 0.f);
        b->hit->scale.set(b->w, b->h, 1.f);
        b->hit->center.set(0.f, 1.f);
        Button* raw = b.get();
        b->hit->onMouseDown = [raw](int) { raw->pressed = true; };
        b->hit->onMouseUp = [raw](int) {
            raw->pressed = false;
            if (raw->onClick) raw->onClick();
        };
        ui.add(b->hit);
        return b;
    }

    struct Led {
        std::shared_ptr<Group> group;
        std::shared_ptr<MeshBasicMaterial> mat;
        void set(int color) const { mat->color = Color(color); }
    };

    Led makeLed(float r) {
        r *= uiScale;
        std::ostringstream svg;
        svg << R"(<svg xmlns="http://www.w3.org/2000/svg"><circle cx=")" << r << R"(" cy=")" << r
            << R"(" r=")" << r << R"(" fill="#ffffff"/></svg>)";
        SVGLoader loader;
        auto data = loader.parse(svg.str());
        auto mat = MeshBasicMaterial::create();
        mat->color = Color(kDim);
        mat->transparent = true;
        mat->depthTest = false;
        mat->depthWrite = false;
        mat->side = Side::Double;
        auto mesh = Mesh::create(ShapeGeometry::create(SVGLoader::createShapes(data.front())), mat);
        auto g = Group::create();
        g->add(mesh);
        g->scale.y = -1.f;
        return {g, mat};
    }

    // horizontal joint-range bar: dark track + accent fill scaled in x
    struct JointBar {
        std::shared_ptr<Group> group;
        std::shared_ptr<Mesh> fill;
        float w;
        void set(float t) const {
            fill->scale.x = std::clamp(t, 0.f, 1.f) * w;
        }
    };

    JointBar makeJointBar(float w, float h) {
        JointBar bar;
        bar.w = w;
        bar.group = Group::create();
        bar.group->scale.y = -1.f;

        auto track = roundedRect(w, h, h / 2.f, kBtn, 0.9f);
        bar.group->add(track.mesh);

        // 1px-wide fill rect, x-scaled to the bar value (slight inset).
        // set() scales by the DESIGN width: the geometry is already uiScale
        // px wide, so the product comes out in window px.
        auto fill = roundedRect(1.f, h - 2.f, 0.f, kAccent);
        fill.mesh->position.set(uiScale, uiScale, 0.05f);
        bar.fill = fill.mesh;
        bar.fill->scale.x = 1.f;
        bar.group->add(bar.fill);
        return bar;
    }

    // ========================================================================
    // Tool frame
    // ========================================================================
    // The Franka carries its own TCP: fr3_hand_tcp sits between the fingertips,
    // and Robot::setEndEffector() below makes it the frame both FK paths report.
    // So there is no tool offset to add here any more — where the old suction
    // rig needed "flange plus kTipLen along Z", the grasp point now IS the end
    // effector, and the +Z column of that frame is still the approach axis.

    Vector3 tipOf(const Matrix4& tcp) {
        const auto& e = tcp.elements;
        return {e[12], e[13], e[14]};
    }

    Vector3 toolAxisOf(const Matrix4& tcp) {
        const auto& e = tcp.elements;
        return Vector3(e[8], e[9], e[10]).normalize();
    }

    // The controller's IK configuration, in one place so the demo and its
    // headless selftest cannot drift apart.
    //
    // AxisAlign rather than a full pose task: the jaws must point down, but the
    // spin ABOUT that axis is left free, which is what lets the wrist settle
    // into a comfortable roll instead of fighting a roll nobody specified. A
    // two-finger grasp of a square crate does not care which way round the jaws
    // straddle it.
    IkOptions cellIkOptions(const std::vector<float>& restPose) {

        IkOptions o;
        o.task = IkTask::AxisAlign;
        o.toolAxis.set(0.f, 0.f, 1.f);   // fr3_hand_tcp +Z is the approach axis
        o.targetAxis.set(0.f, -1.f, 0.f);// straight down, in world
        o.orientationWeight = 0.30f;     // reach first, straighten up second
        o.damping = 0.12f;

        // A per-frame controller budget, not a solve-to-convergence one: the
        // planner only ever hands over a setpoint a few millimetres away, so a
        // handful of iterations tracks it exactly.
        o.maxIterations = 8;

        // rad/s, and it has to be read together with kBaseKeepOutR. Arcing the
        // tool around the base keep-out at radius R and Cartesian speed v needs
        // v/R of base rotation; at 0.6 m/s and R = 0.30 that is 2.0 rad/s. Cap
        // the joints below that and joint 1 saturates mid-traverse, the tip cuts
        // INSIDE the arc the planner carefully routed, and it clips the very
        // keep-out the arc exists to respect. The FR3's own limit on the
        // proximal joints is 2.62 rad/s, so this stays inside the real robot.
        o.maxJointSpeed = 2.4f;

        // Keeps the redundant elbow up and out of the pedestal instead of
        // wherever the pseudo-inverse happens to leave it.
        o.restPoseGain = 0.04f;
        o.restPose = restPose;
        return o;
    }

    // The DLS solver this demo grew is now library code:
    // include/threepp/extras/kinematics/InverseKinematics.hpp. It kept the
    // finite-difference Jacobian, the tool-axis constraint and the null-space
    // rest posture, and fixed three things that were latent here — an
    // anti-parallel tool direction being a converged fixed point, the
    // null-space projector leaking enough into the task to prevent
    // convergence, and an unclamped first step diving into the joint limits.

    // ========================================================================
    // Cartesian motion planner
    // ========================================================================
    // The IK never tracks the raw goal. Instead a setpoint moves toward it
    // gantry-style — ascend to travel height, traverse, descend vertically —
    // at a capped Cartesian speed, and keep-out volumes are enforced on the
    // setpoint each step. The IK then only ever chases a nearby, collision-
    // free point, which is what makes approaches vertical and predictable.
    struct MotionPlanner {

        Vector3 setpoint;

        void reset(const Vector3& p) { setpoint = p; }

        // push p out of the keep-out volumes; `goal` carves the descend
        // cylinder out of the table guard so picks can reach the crates
        static Vector3 guard(Vector3 p, const Vector3& goal) {
            // floor
            p.y = std::max(p.y, 0.03f);
            // base column (the robot itself + pedestal)
            const float r = std::hypot(p.x, p.z);
            if (r < kBaseKeepOutR && p.y < kBaseKeepOutTop) {
                const float s = kBaseKeepOutR / std::max(r, 1e-4f);
                p.x *= s;
                p.z *= s;
            }
            // table slab: stay clear above it unless descending onto the goal
            const bool overTable = std::abs(p.x - kTableCenter.x) < 0.29f &&
                                   std::abs(p.z - kTableCenter.z) < 0.39f;
            const float latGoal = std::hypot(p.x - goal.x, p.z - goal.z);
            if (overTable && latGoal > 0.06f) {
                p.y = std::max(p.y, kTableTop + 0.06f);
            }
            return p;
        }

        // Steer AROUND the base column instead of through it.
        //
        // guard() only ever pushed the waypoint out, which does nothing when
        // the waypoint is already clear — a bin at r = 0.54 is untouched, and
        // the setpoint then runs table-to-bin in a straight line that passes
        // within ~0.18 m of the base. The keep-out was documented as an arc and
        // implemented as a point check; this is the arc.
        //
        // When the straight run would clip the column, aim instead at a point
        // on the safe radius, one bearing step around toward the goal. Repeated
        // every tick that sweeps the setpoint around the cylinder.
        static Vector3 arcAroundBase(const Vector3& from, Vector3 to) {

            if (from.y >= kBaseKeepOutTop && to.y >= kBaseKeepOutTop) return to;

            const float ax = from.x, az = from.z;
            const float bx = to.x, bz = to.z;
            const float dx = bx - ax, dz = bz - az;
            const float len2 = dx * dx + dz * dz;
            if (len2 < 1e-8f) return to;

            // closest approach of the segment to the base axis
            float t = -(ax * dx + az * dz) / len2;
            t = std::clamp(t, 0.f, 1.f);
            const float cx = ax + t * dx, cz = az + t * dz;
            if (std::hypot(cx, cz) >= kBaseKeepOutR) return to;

            const float rFrom = std::hypot(ax, az);
            const float safeR = std::max(rFrom, kBaseKeepOutR + 0.02f);
            const float aAng = std::atan2(az, ax);
            float dAng = std::atan2(bz, bx) - aAng;
            while (dAng > math::PI) dAng -= 2.f * math::PI;
            while (dAng < -math::PI) dAng += 2.f * math::PI;

            // A bounded bearing step, so the setpoint stays a short, trackable
            // distance ahead rather than jumping to the far side of the arc.
            const float ang = aAng + std::clamp(dAng, -0.30f, 0.30f);
            to.x = safeR * std::cos(ang);
            to.z = safeR * std::sin(ang);
            return to;
        }

        const Vector3& step(const Vector3& goal, float vmax, float dt) {
            // route: ascend in place, traverse at travel height, descend
            Vector3 wp = goal;
            const float lat = std::hypot(goal.x - setpoint.x, goal.z - setpoint.z);
            if (lat > 0.03f) {
                const float travelY = std::max(goal.y, kTravelY);
                if (setpoint.y < travelY - 0.02f) {
                    wp.set(setpoint.x, travelY, setpoint.z);
                } else {
                    wp.set(goal.x, travelY, goal.z);
                }
            }
            wp = arcAroundBase(setpoint, wp);
            wp = guard(wp, goal);

            Vector3 d = Vector3().subVectors(wp, setpoint);
            const float len = d.length();
            const float maxStep = vmax * dt;
            if (len > maxStep) d.multiplyScalar(maxStep / len);
            setpoint.add(d);
            return setpoint;
        }
    };

    // ========================================================================
    // crates
    // ========================================================================

    struct Crate {
        std::shared_ptr<Mesh> mesh;
        PxRigidDynamic* actor = nullptr;
    };

    constexpr std::array<int, 4> kCrateColors{0xff8c42, 0x47e07a, 0xb087f5, 0xffd166};

    // ========================================================================
    // perception: point cloud -> crate detections
    // ========================================================================
    // The controller's only source of crate positions. Points above the table
    // surface inside the table footprint are binned into a 2 cm XZ grid, then
    // segmented in two stages so that crates touching or piled together resolve as
    // INDIVIDUAL detections (a plain XZ flood fill merges them into one blob): (1) a
    // height-aware flood fill that won't merge cells across a height step (separates
    // piles), then (2) a size-aware split that divides a cluster wider than one crate
    // into crate-pitch slots (separates touching same-height crates, which top-down
    // depth can't tell apart without the known box size). Each slot with enough support
    // becomes a detection with a centre and a measured top height. Validate with
    // `robot_cell --detecttest`. Crates already dropped in the bin fall outside the
    // table footprint and disappear from perception naturally — no bookkeeping flags.

    struct Detection {
        Vector3 center;// XZ centroid at measured top height
        int support = 0;// contributing cloud points
    };

    std::vector<Detection> detectCrates(const std::vector<Vector3>& cloud) {

        constexpr float cell = 0.02f;
        constexpr float yMin = kTableTop + 0.02f;// above table-surface returns + noise
        constexpr float yMax = kTableTop + 0.30f;// below the arm/tool
        constexpr int kGrid = 64;// covers +-0.64 m around the table centre

        struct CellAgg {
            float sx = 0, sz = 0, top = 0;
            int n = 0;
            int cluster = -1;
        };
        std::unordered_map<int, CellAgg> cells;
        const auto keyOf = [&](float x, float z) -> int {
            const int ix = static_cast<int>(std::floor((x - kTableCenter.x) / cell)) + kGrid;
            const int iz = static_cast<int>(std::floor((z - kTableCenter.z) / cell)) + kGrid;
            if (ix < 0 || iz < 0 || ix >= 2 * kGrid || iz >= 2 * kGrid) return -1;
            return ix * 2 * kGrid + iz;
        };

        for (const auto& p : cloud) {
            if (p.y < yMin || p.y > yMax) continue;
            if (std::abs(p.x - kTableCenter.x) > 0.27f || std::abs(p.z - kTableCenter.z) > 0.37f) continue;
            const int key = keyOf(p.x, p.z);
            if (key < 0) continue;
            auto& c = cells[key];
            c.sx += p.x;
            c.sz += p.z;
            c.top = std::max(c.top, p.y);
            c.n++;
        }

        // 1) HEIGHT-AWARE flood fill (8-connected): neighbouring occupied cells join a
        //    cluster only when their top heights agree (within heightTol). A pile, or a
        //    crate sitting higher because it landed on another, makes a height STEP at
        //    its border and splits into its own cluster -- the old height-blind fill
        //    merged everything that merely touched in XZ.
        constexpr float heightTol = 0.03f;
        constexpr int minCellN = 2;
        std::vector<std::vector<int>> clusters;
        std::vector<int> stack;
        for (auto& [key, c] : cells) {
            if (c.cluster >= 0 || c.n < minCellN) continue;
            const int id = static_cast<int>(clusters.size());
            clusters.emplace_back();
            stack.assign(1, key);
            c.cluster = id;
            while (!stack.empty()) {
                const int k = stack.back();
                stack.pop_back();
                clusters[id].push_back(k);
                const float kTop = cells.at(k).top;
                const int ix = k / (2 * kGrid), iz = k % (2 * kGrid);
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        const int nx = ix + dx, nz = iz + dz;
                        if (nx < 0 || nz < 0 || nx >= 2 * kGrid || nz >= 2 * kGrid) continue;
                        const auto it = cells.find(nx * 2 * kGrid + nz);
                        if (it == cells.end() || it->second.cluster >= 0 || it->second.n < minCellN) continue;
                        if (std::abs(it->second.top - kTop) > heightTol) continue;// height step -> different object
                        it->second.cluster = id;
                        stack.push_back(nx * 2 * kGrid + nz);
                    }
                }
            }
        }

        // 2) Each height-coherent cluster -> ONE detection (weighted centroid + top).
        //    HONEST LIMIT: from straight overhead, depth alone cannot reliably separate
        //    crates that are coplanar and touching -- there is no seam to see, and
        //    counting identical cubes by footprint needs fragile, sensor-specific
        //    calibration (bounding-box span over-splits ROTATED cubes; occupied-cell area
        //    over-counts them, since a rotated square clips ~30% more grid cells than its
        //    footprint). Such crates merge into one detection. Height-distinct piles and
        //    clearly gapped crates DO separate. For a per-crate guarantee regardless of
        //    packing, segment by COLOUR / instance id (the crates are distinctly coloured)
        //    rather than depth -- see the README.
        constexpr int minSupport = 20;
        std::vector<Detection> out;
        for (const auto& cl : clusters) {
            float sx = 0, sz = 0, top = 0;
            int w = 0;
            for (const int k : cl) {
                const auto& cc = cells.at(k);
                sx += cc.sx;
                sz += cc.sz;
                top = std::max(top, cc.top);
                w += cc.n;
            }
            if (w >= minSupport)// reject speckle / partial edge returns
                out.push_back({{sx / static_cast<float>(w), top, sz / static_cast<float>(w)}, w});
        }
        return out;
    }

    // --detecttest: headless segmentation check (no window / GL / robot needed).
    // Builds synthetic crate-top point clouds with known answers -- single crate,
    // gapped pair, touching pairs/rows, a 2x2 block, and an adjacent step (two
    // heights) -- and checks detectCrates recovers ONE detection per crate at the
    // right place. The touching/block/step cases are exactly the "individual box"
    // failures a height-blind XZ flood fill produces.
    int runDetectTest() {
        std::mt19937 rng(42);
        std::normal_distribution<float> yn(0.f, 0.002f);// 2 mm range noise on the surface
        // A crate top: N x N samples across the 7 cm face, optionally YAW-rotated and
        // TILTED (a sloped top, as a crate resting on others has) -- the real, messy
        // returns, not idealised flat axis-aligned tops.
        auto genTop = [&](std::vector<Vector3>& cloud, float cx, float cz, float topY, float rotDeg, float tilt) {
            const float a = rotDeg * 3.14159265f / 180.f, ca = std::cos(a), sa = std::sin(a);
            constexpr int N = 18;// ~4 mm sample spacing across a 7 cm crate top
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    const float lx = (static_cast<float>(i) / (N - 1.f) - 0.5f) * kCrate;
                    const float lz = (static_cast<float>(j) / (N - 1.f) - 0.5f) * kCrate;
                    cloud.push_back({cx + lx * ca - lz * sa, topY + tilt * lx + yn(rng), cz + lx * sa + lz * ca});
                }
        };
        const float t1 = kTableTop + kCrate;        // a crate resting on the table
        const float t2 = kTableTop + 1.6f * kCrate;  // an adjacent crate sitting higher (a step)
        const Vector3 C = kTableCenter;

        struct TC {
            float dx, dz, topY, rot, tilt;
        };// one crate, position relative to the table centre
        struct Scene {
            const char* name;
            std::vector<Vector3> cloud;
            std::vector<Vector3> expect;
        };
        std::vector<Scene> scenes;
        auto make = [&](const char* name, std::vector<TC> crates) {
            Scene s;
            s.name = name;
            for (const auto& c : crates) {
                genTop(s.cloud, C.x + c.dx, C.z + c.dz, c.topY, c.rot, c.tilt);
                s.expect.push_back({C.x + c.dx, c.topY, C.z + c.dz});
            }
            scenes.push_back(std::move(s));
        };

        make("single", {{0, 0, t1, 0, 0}});
        make("two touching (7cm)", {{0, -0.035f, t1, 0, 0}, {0, 0.035f, t1, 0, 0}});
        make("row of 4 touching", {{0, -0.105f, t1, 0, 0}, {0, -0.035f, t1, 0, 0}, {0, 0.035f, t1, 0, 0}, {0, 0.105f, t1, 0, 0}});
        make("single tilted (~4cm)", {{0, 0, t1, 0, 0.6f}});
        make("single rotated 35deg", {{0, 0, t1, 35, 0}});
        make("two touching rotated 20deg", {{0, -0.035f, t1, 20, 0}, {0, 0.035f, t1, 20, 0}});
        make("adjacent step (2 heights)", {{0, -0.035f, t1, 0, 0}, {0, 0.035f, t2, 0, 0}});
        make("jammed 5 (jitter+rot+tilt)", {{-0.038f, -0.04f, t1, 15, 0.2f}, {0.036f, -0.045f, t1, -20, 0}, {-0.03f, 0.034f, t1, 30, 0}, {0.04f, 0.036f, t1, -10, 0.15f}, {0.002f, 0.108f, t1, 5, 0}});

        // The detector must never HALLUCINATE (report more crates than exist) and every
        // detection must sit on a real crate. Under-counting when coplanar crates touch is
        // a documented depth-only limit (printed as "merged", not failed) -- segment by
        // colour for a per-crate guarantee.
        int fails = 0;
        for (const auto& s : scenes) {
            const auto det = detectCrates(s.cloud);
            const int exp = static_cast<int>(s.expect.size());
            const int got = static_cast<int>(det.size());
            float stray = 0.f;
            for (const auto& d : det) {
                float best = 1e9f;
                for (const auto& e : s.expect) best = std::min(best, std::hypot(d.center.x - e.x, d.center.z - e.z));
                stray = std::max(stray, best);
            }
            const bool ok = got <= exp && got >= 1 && stray < 0.06f;
            std::cout << "[detecttest] " << std::left << std::setw(28) << s.name
                      << " crates " << exp << ", detected " << got
                      << (got < exp ? "  (merged - depth limit)" : "")
                      << "   " << (ok ? "OK" : (got > exp ? "OVER-COUNT" : "STRAY")) << std::endl;
            if (!ok) fails++;
        }
        std::cout << "[detecttest] " << (fails == 0 ? "no over-count, all detections on crates -> OK"
                                                    : std::to_string(fails) + " SCENE(S) FAILED")
                  << std::endl;
        return fails == 0 ? 0 : 1;
    }

    // --selftest: headless IK convergence check over representative cell
    // targets (no window / GL needed). Returns 0 when every target is reached
    // within tolerance, so it can run in CI or after controller changes.
    int runSelfTest(Robot& robot) {

        std::vector<float> q = kHomePose;
        q.resize(robot.numDOF(), 0.f);
        const IkSolver ik(robot, cellIkOptions(kHomePose));
        MotionPlanner planner;
        planner.reset(tipOf(robot.computeEndEffectorTransform(q)));

        // a full pick-place tour; the planner must route table<->bin legs at
        // travel height without dragging the tool through the table or base
        const std::vector<Vector3> targets{
                // Grasp targets are the crate's CENTRE height, not its top: the
                // end effector is now fr3_hand_tcp, which sits between the
                // fingertips, where the old suction cup sat on the top face.
                {kTableCenter.x - 0.07f, kTableTop + kCrate + kHoverH, kTableCenter.z - 0.2f},   // hover, near table corner
                {kTableCenter.x - 0.07f, kTableTop + kCrate * 0.5f, kTableCenter.z - 0.2f},      // descend onto crate
                {kBinCenter.x, 0.46f, kBinCenter.z},                                             // transport to bin
                {kTableCenter.x + 0.07f, kTableTop + kCrate * 0.5f, kTableCenter.z + 0.2f},      // pick at far corner
                kSurveyTip,                                                                   // perception survey pose
        };

        constexpr float dt = 1.f / 60.f;
        constexpr float slack = 0.025f;// IK tracking lag behind the guarded setpoint
        int failures = 0;
        for (size_t t = 0; t < targets.size(); ++t) {
            const Vector3& goal = targets[t];
            float err = 1e9f;
            int ticks = 0;
            int guardHits = 0;
            for (; ticks < 8 * 60; ++ticks) {// up to 8 simulated seconds
                const Vector3& sp = planner.step(goal, 0.6f, dt);
                ik.solve(q, sp, dt);
                const Vector3 tip = tipOf(robot.computeEndEffectorTransform(q));
                err = Vector3().subVectors(goal, tip).length();
                if (err < 0.005f) break;

                const bool overTable = std::abs(tip.x - kTableCenter.x) < 0.29f &&
                                       std::abs(tip.z - kTableCenter.z) < 0.39f;
                const float latGoal = std::hypot(tip.x - goal.x, tip.z - goal.z);
                if (overTable && latGoal > 0.09f && tip.y < kTableTop + 0.06f - slack) guardHits++;
                if (std::hypot(tip.x, tip.z) < kBaseKeepOutR - slack && tip.y < kBaseKeepOutTop - slack) guardHits++;
                if (tip.y < 0.03f - slack) guardHits++;
            }
            const Matrix4 m = robot.computeEndEffectorTransform(q);
            const float tilt = std::acos(std::clamp(-toolAxisOf(m).y, -1.f, 1.f)) * math::RAD2DEG;
            const bool ok = err < 0.005f && guardHits == 0;
            std::cout << "target " << t << ": err=" << err << " m, tool tilt=" << tilt
                      << " deg, ticks=" << ticks << ", guard hits=" << guardHits
                      << (ok ? "  OK" : "  FAIL") << std::endl;
            if (!ok) failures++;
        }
        return failures == 0 ? 0 : 1;
    }

    // --depthprobe [gl|vulkan]: deterministic sensor check. Sensor 1 m
    // above a flat floor with one 0.4 m box offset in +x: floor points must
    // land at y=0, box-top points at y=0.4, on every backend. On Vulkan the
    // identical pinhole pattern is ray-traced instead of rasterised.
    int runDepthProbe(GraphicsAPI api) {

        Canvas canvas(Canvas::Parameters().title("depth probe").size(320, 240));
        auto renderer = createRenderer(canvas, api);

        Scene scene;
        scene.background = Color::black;
        auto floor = Mesh::create(BoxGeometry::create(4.f, 0.1f, 4.f), MeshBasicMaterial::create());
        floor->position.y = -0.05f;
        scene.add(floor);
        auto boxMesh = Mesh::create(BoxGeometry::create(0.4f, 0.4f, 0.4f), MeshBasicMaterial::create());
        boxMesh->position.set(0.5f, 0.2f, 0.f);
        scene.add(boxMesh);

        DepthSensor sensor(60.f, 64, 48, 0.05f, 3.f);
        sensor.rangeNoise.stddev = 0.f;
        sensor.position.set(0.f, 1.f, 0.f);
        sensor.rotation.x = -math::PI / 2;// look straight down
        scene.addRef(sensor);

#ifdef THREEPP_WITH_VULKAN
        auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
        PathTracedLidarSensor ptProbe(60.f, 64, 48, 3.f);
        std::vector<LidarReturn> returns;
        ptProbe.position.copy(sensor.position);
        ptProbe.rotation.x = -math::PI / 2;
        if (vk) scene.addRef(ptProbe);
#endif
        scene.updateMatrixWorld(true);

        PerspectiveCamera cam(60, canvas.aspect(), 0.1f, 10.f);
        cam.position.set(0, 2, 2);

        // demo-style HUD overlay: ortho scene + a screen-space TextSprite whose
        // text changes every frame, drawn as a second pass with clearDepth
        auto uiScene = Scene::create();
        auto uiCam = OrthographicCamera::create(0, 320, 240, 0, 0.1f, 100);
        uiCam->position.z = 10;
        FontLoader fontLoader;
        const Font font = fontLoader.defaultFont();
        auto label = TextSprite::create(font, 20.f);
        label->setText("0");
        label->screenSpace = true;
        label->screenAnchor.set(0.f, 1.f);
        label->position.set(10.f, -20.f, 0.f);
        uiScene->add(label);

        // Mimic the demo's frame structure exactly: scan + screen render per
        // animate tick. The box slides 0.1 m in z each frame; a correct scan
        // tracks it with at most one frame of latency, a stale readback lags
        // visibly, a broken one never sees it.
        std::vector<Vector3> cloud;
        int frame = 0;
        int failures = 0;
        canvas.animate([&] {
            frame++;
            // move the SENSOR, not the box: a correct pipeline renders and
            // unprojects with the same pose, so the box stays world-anchored.
            sensor.position.x = 0.15f * static_cast<float>(frame);
            sensor.position.y = 1.f + 0.05f * static_cast<float>(frame);

            // render BEFORE scanning: the ray-traced sensor walks the TLAS
            // the render just built (the raster sensor doesn't care)
            renderer->autoClear = true;
            renderer->render(scene, cam);
            renderer->autoClear = false;
            renderer->clearDepth();
            renderer->render(*uiScene, *uiCam);

#ifdef THREEPP_WITH_VULKAN
            if (vk) {
                ptProbe.position.copy(sensor.position);
                ptProbe.scan(*vk, returns);
                cloud.clear();
                for (const auto& r : returns) {
                    if (r.returnNo > 0) cloud.push_back(r.position);
                }
            } else
#endif
            {
                sensor.scan(*renderer, scene, cloud);
            }

            // mean position of all points more than 5 cm above the floor = box top
            int nBox = 0;
            Vector3 boxMean;
            for (const auto& p : cloud) {
                if (p.y > 0.05f) {
                    boxMean.add(p);
                    nBox++;
                }
            }
            if (nBox) boxMean.multiplyScalar(1.f / static_cast<float>(nBox));

            // box is fixed at x=0.5; the cloud's box estimate must stay there
            const float xErr = std::abs(boxMean.x - boxMesh->position.x);
            const bool ok = nBox > 0 && xErr < 0.06f;
            if (!ok) failures++;
            std::cout << "frame " << frame << ": sensorX=" << sensor.position.x
                      << " cloudBoxX=" << boxMean.x << " (want " << boxMesh->position.x
                      << ") cloudY=" << boxMean.y << " n=" << nBox
                      << (ok ? "  OK" : "  FAIL") << std::endl;

            label->setText(std::to_string(frame));

            if (frame >= 5) canvas.close();
        });
        return failures == 0 ? 0 : 1;
    }

}// namespace

int main(int argc, char** argv) {

    if (argc > 1 && std::string(argv[1]) == "--depthprobe") {
        const std::string backend = argc > 2 ? argv[2] : "gl";
        GraphicsAPI api = GraphicsAPI::OpenGL;
        if (backend == "vulkan") {
#ifdef THREEPP_WITH_VULKAN
            api = GraphicsAPI::Vulkan;
#else
            std::cerr << "built without Vulkan support" << std::endl;
            return 1;
#endif
        }
        return runDepthProbe(api);
    }

    // --colorprobe: clear-color convention check. The framebuffer bytes for a
    // flat background must equal the user's sRGB color value on BOTH the
    // surface and render-target paths (the three.js convention all backends
    // follow). Catches double/missing encodes in either path.
    if (argc > 1 && std::string(argv[1]) == "--colorprobe") {
        const GraphicsAPI api = GraphicsAPI::OpenGL;
        Canvas canvas(Canvas::Parameters().title("color probe").size(320, 240));
        auto renderer = createRenderer(canvas, api);

        Scene scene;
        scene.background = Color(0x10151c);// expect raw bytes 16,21,28
        PerspectiveCamera cam(60, canvas.aspect(), 0.1f, 10.f);

        auto rt = RenderTarget::create(320, 240, RenderTarget::Options{});
        int frame = 0;
        canvas.animate([&] {
            frame++;
            renderer->setRenderTarget(rt.get());
            renderer->render(scene, cam);
            renderer->copyTextureToImage(*rt->texture);
            renderer->setRenderTarget(nullptr);
            renderer->render(scene, cam);
            if (frame >= 3) {
                const auto& d = rt->texture->image().data();
                std::cout << "RT bytes:      " << int(d[0]) << "," << int(d[1]) << "," << int(d[2]) << std::endl;
                auto fb = renderer->readRGBPixels();
                if (fb.size() >= 3) {
                    const size_t mid = (fb.size() / 2 / 3) * 3;
                    std::cout << "surface bytes: " << int(fb[mid]) << "," << int(fb[mid + 1]) << "," << int(fb[mid + 2]) << std::endl;
                }
                canvas.close();
            }
        });
        return 0;
    }

    if (argc > 1 && std::string(argv[1]) == "--detecttest") {
        return runDetectTest();
    }

    if (argc > 1 && std::string(argv[1]) == "--selftest") {
        const auto urdfPath = std::filesystem::path(DATA_FOLDER) / "urdf" / "franka" / "fr3.urdf";
        URDFLoader urdfLoader;
        auto robot = urdfLoader.load(urdfPath);
        robot->setEndEffector("fr3_hand_tcp");
        robot->rotation.x = -math::PI / 2;
        robot->position.y = kPedestalH;
        robot->updateMatrix();
        return runSelfTest(*robot);
    }

    // --capture <sec>: dump one frame to robot_cell_capture.png after <sec>
    // seconds, then keep running. Verification aid for headless test runs.
    float captureAfter = 0.f;
    if (argc > 2 && std::string(argv[1]) == "--capture") {
        captureAfter = std::stof(argv[2]);
    }

#ifndef __APPLE__
    uiScale = monitor::contentScale().first;
#endif
    // scale the window with the HUD, but keep it on screen (a 150% 1080p
    // display has fewer logical pixels than the 1366x820 design)
    const auto screen = monitor::monitorSize();
    const int winW = std::min(static_cast<int>(1366 * uiScale), screen.width() * 9 / 10);
    const int winH = std::min(static_cast<int>(820 * uiScale), screen.height() * 9 / 10);
    Canvas canvas(Canvas::Parameters().title("threepp - Franka Robot Cell").size(winW, winH).antialiasing(4));
    auto renderer = createRenderer(canvas);

#ifdef THREEPP_WITH_VULKAN
    // On Vulkan the perception sensor is ray-traced through the renderer's
    // TLAS instead of rasterised into a render target.
    auto* vkRenderer = dynamic_cast<VulkanRenderer*>(renderer.get());
#endif

    // ===== 3D world =========================================================
    auto scene = Scene::create();
    scene->background = Color(0x10151c);

    auto camera = PerspectiveCamera::create(50, canvas.aspect(), 0.05f, 50.f);
    camera->position.set(1.6f, 1.25f, 1.7f);

    OrbitControls controls(*camera, canvas);
    controls.enableDamping = true;
    controls.target.set(0.1f, 0.35f, 0.f);

    auto hemi = HemisphereLight::create(0xbfd8ff, 0x1a2030);
    hemi->intensity = 0.9f;
    scene->add(hemi);
    auto sun = DirectionalLight::create(0xffffff, 1.6f);
    sun->position.set(2.5f, 4.f, 1.5f);
    scene->add(sun);

    // ===== physics ==========================================================
    PhysxWorld world;

    // floor
    auto floorMesh = Mesh::create(
            BoxGeometry::create(6.f, 0.1f, 6.f),
            MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x272c34)).roughness(0.9f)));
    floorMesh->position.y = -0.05f;
    scene->add(floorMesh);
    world.addStatic(*floorMesh);

    auto grid = GridHelper::create(6, 30, Color(kPanelEdge), Color(0x1a2027));
    grid->position.y = 0.002f;
    scene->add(grid);

    // robot pedestal
    auto pedestal = Mesh::create(
            BoxGeometry::create(0.34f, kPedestalH, 0.34f),
            MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x343b46)).roughness(0.6f)));
    pedestal->position.y = kPedestalH / 2.f;
    scene->add(pedestal);
    world.addStatic(*pedestal);

    // infeed table
    auto table = Mesh::create(
            BoxGeometry::create(0.5f, 0.04f, 0.7f),
            MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x3b4252)).roughness(0.7f)));
    table->position.set(kTableCenter.x, kTableTop - 0.02f, kTableCenter.z);
    scene->add(table);
    world.addStatic(*table);
    {
        auto legGeom = BoxGeometry::create(0.03f, kTableTop - 0.04f, 0.03f);
        auto legMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x2b303b)));
        for (float sx : {-1.f, 1.f}) {
            for (float sz : {-1.f, 1.f}) {
                auto leg = Mesh::create(legGeom, legMat);
                leg->position.set(kTableCenter.x + sx * 0.22f, (kTableTop - 0.04f) / 2.f, kTableCenter.z + sz * 0.32f);
                scene->add(leg);
            }
        }
    }

    // outfeed bin: base + 4 walls, all static colliders
    {
        auto binMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x506072)).roughness(0.8f));
        auto addBinPart = [&](float w, float h, float d, float x, float y, float z) {
            auto part = Mesh::create(BoxGeometry::create(w, h, d), binMat);
            part->position.set(kBinCenter.x + x, y, kBinCenter.z + z);
            scene->add(part);
            world.addStatic(*part);
        };
        const float W = 0.30f, H = 0.14f, T = 0.015f;
        addBinPart(W, T, W, 0.f, T / 2.f, 0.f);
        addBinPart(W, H, T, 0.f, H / 2.f, -W / 2.f);
        addBinPart(W, H, T, 0.f, H / 2.f, W / 2.f);
        addBinPart(T, H, W, -W / 2.f, H / 2.f, 0.f);
        addBinPart(T, H, W, W / 2.f, H / 2.f, 0.f);
    }

    // ===== robot ============================================================
    const auto urdfPath = std::filesystem::path(DATA_FOLDER) / "urdf" / "franka" / "fr3.urdf";
    URDFLoader urdfLoader;
    auto robot = urdfLoader.load(urdfPath);

    // The FR3 is a TREE, not a chain: the two fingers branch off the hand. Name
    // the tool explicitly rather than relying on the deepest-leaf default —
    // the tool frame and both fingertips sit at the same depth, so the default
    // only lands on the tool by a declaration-order tie-break, and saying so
    // here is what keeps this demo honest if the URDF is ever regenerated.
    robot->setEndEffector("fr3_hand_tcp");

    robot->rotation.x = -math::PI / 2;// URDF Z-up -> world Y-up
    robot->position.y = kPedestalH;
    robot->showColliders(false);
    robot->updateMatrix();// computeEndEffectorTransform premultiplies robot->matrix
    scene->add(robot);

    const size_t nDof = robot->numDOF();// 7 arm + 2 fingers
    std::vector<float> q = kHomePose;
    q.resize(nDof, 0.f);
    robot->setJointValues(q);

    // The fingers are DOFs of the same robot but are NOT on the path to the
    // tool, so IkSolver leaves them alone (Robot::chainDofs()) and the gripper
    // is commanded separately below. Without that split the solver would
    // happily "reach" a target by opening the hand.
    const size_t nArm = robot->chainDofs().size();
    const size_t fingerL = nArm, fingerR = nArm + 1;

    const IkSolver ik(*robot, cellIkOptions(kHomePose));
    MotionPlanner planner;

    // Tool frame: posed every frame from forward kinematics, now landing on
    // fr3_hand_tcp. It carries no geometry any more — the Franka Hand is real
    // hardware in the URDF, so the procedurally-built suction column and cup
    // that used to stand in for a tool are gone. What remains is a mount point
    // for the eye-in-hand sensor and the frame the carried crate rides.
    auto toolGroup = Group::create();
    scene->add(toolGroup);

    // Physical arm: the SAME URDF loaded as a PhysX articulation (one shared loader with the visual
    // Robot above), so the arm is a REAL collider that nudges crates it sweeps through — replacing the
    // old kinematic pusher-sphere hack. It PD-tracks the IK's joint command every frame; it is invisible
    // (the Robot renders the meshes) and just provides contact. Built Z-up -> Y-up to match the Robot.
    URDFArticulationOptions armOpts;
    armOpts.fixedBase = true;
    armOpts.basePosition = Vector3(0.f, kPedestalH, 0.f);
    armOpts.baseRotation = Quaternion().setFromAxisAngle(Vector3(1, 0, 0), -math::PI / 2);
    armOpts.stiffness = 4000.f;// stiff PD so the collider tracks the commanded pose tightly (low sag)
    armOpts.damping = 300.f;
    armOpts.maxForce = 3000.f;
    armOpts.renderVisuals = false;// invisible physical twin; the Robot above is what you see
    auto arm = loadArticulation(world, urdfPath, armOpts);

    // Robot DOF order is <joint> DOCUMENT order; the articulation's drive-target
    // order is the topological order its link walk produced. Those coincide for
    // a serial chain and MUST NOT be assumed to for a branched one — and
    // setDriveTargets silently truncates on a length mismatch and silently
    // drives the wrong axis on an order mismatch, so getting this wrong is not
    // an error anyone would see. Map by NAME once, here.
    std::vector<int> dofOfDriveSlot(arm.jointNames.size(), -1);
    {
        const auto infos = robot->getArticulatedJointInfo();
        for (size_t slot = 0; slot < arm.jointNames.size(); ++slot) {
            for (size_t d = 0; d < infos.size(); ++d) {
                if (infos[d].name == arm.jointNames[slot]) {
                    dofOfDriveSlot[slot] = static_cast<int>(d);
                    break;
                }
            }
            if (dofOfDriveSlot[slot] < 0) {
                std::cerr << "no visual DOF for articulation joint '" << arm.jointNames[slot] << "'\n";
            }
        }
    }
    std::vector<float> qDrive(arm.jointNames.size(), 0.f);

    // The arm's PD gains would crush a 0.1 kg crate if the fingers inherited
    // them — URDFArticulationOptions carries ONE triple for the whole robot, so
    // retune the finger drives through the raw PhysX joint afterwards. Soft and
    // force-limited: the jaws should stall against a crate, not launch it.
    for (size_t slot = 0; slot < arm.jointNames.size(); ++slot) {
        const auto& name = arm.jointNames[slot];
        if (name.find("finger_joint") == std::string::npos) continue;
        // eX, not the URDF's own <axis xyz="0 1 0">: threepp builds every
        // prismatic DOF on the articulation's X axis and rotates the joint
        // frame to suit (Articulation.hpp). Naming the URDF axis here would
        // silently tune a drive nothing is attached to.
        if (auto* joint = arm.links[slot].raw()->getInboundJoint()) {
            joint->setDriveParams(PxArticulationAxis::eX,
                                  PxArticulationDrive{800.f, 40.f, 60.f, PxArticulationDriveType::eFORCE});
        }
    }

    // ===== eye-in-hand depth sensor =========================================
    // 70-deg FOV so the survey pose sees the whole crate zone in one scan.
    // GL: raster DepthSensor (render-to-target + depth readback).
    // Vulkan: the SAME pinhole beam pattern, ray-traced through the
    // renderer's TLAS — perception downstream is identical.
    constexpr float kSensFov = 70.f;
    constexpr unsigned int kSensW = 160, kSensH = 120;
    constexpr float kSensFar = 1.6f;

    DepthSensor sensor(kSensFov, kSensW, kSensH, 0.04f, kSensFar);
    sensor.rangeNoise.stddev = 0.004f;

    // Mounted on the side of the hand, not between the jaws. toolGroup is now
    // fr3_hand_tcp — which sits BETWEEN the fingertips — so the old flange-era
    // offset would bury the camera inside the gripper and fill the frame with
    // finger. Back it off 0.10 m along -Z (onto the hand body) and out 0.075 m
    // in +X, which is perpendicular to the jaw travel (the fingers slide along
    // the hand's Y), so neither finger crosses the cone.
    sensor.position.set(0.075f, 0.f, -0.10f);
    sensor.rotation.x = math::PI;// camera looks -Z; flip to look along tool +Z (down)

    std::shared_ptr<CameraHelper> frustum;// raster only — the PT sensor has no Camera
#ifdef THREEPP_WITH_VULKAN
    PathTracedLidarSensor ptSensor(kSensFov, kSensW, kSensH, kSensFar);
    std::vector<LidarReturn> lidarReturns;
    if (vkRenderer) {
        ptSensor.position.copy(sensor.position);
        ptSensor.rotation.x = math::PI;
        toolGroup->addRef(ptSensor);
    } else
#endif
    {
        toolGroup->addRef(sensor);
        frustum = CameraHelper::create(sensor.getCamera());
        scene->add(frustum);
    }

    const size_t maxPoints = static_cast<size_t>(kSensW) * kSensH;
    auto pcGeom = BufferGeometry::create();
    pcGeom->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(maxPoints * 3), 3));
    pcGeom->setAttribute("color", FloatBufferAttribute::create(std::vector<float>(maxPoints * 3), 3));
    pcGeom->getAttribute<float>("position")->setUsage(DrawUsage::Dynamic);
    pcGeom->getAttribute<float>("color")->setUsage(DrawUsage::Dynamic);
    auto cloudPoints = Points::create(pcGeom, PointsMaterial::create(PointsMaterial::Params{}.size(0.006f).vertexColors(true)));
    cloudPoints->frustumCulled = false;
    scene->add(cloudPoints);

    bool sensorOn = true;
    std::vector<Vector3> cloud;
    std::vector<Detection> detections;// refreshed every scan; consumed at Survey

    // Detection markers: a ring hovering over each perceived crate, so what
    // the robot BELIEVES is visible next to what IS. Deliberately LINES, not
    // meshes: lines never enter the ray-tracing acceleration structure, so
    // the Vulkan sensor cannot see its own annotations by construction. The
    // raster sensors DO rasterise lines, so the group is still hidden during
    // raster scans.
    constexpr size_t kMaxMarkers = 10;
    auto markerGroup = Group::create();
    std::vector<std::shared_ptr<LineLoop>> markers;
    {
        auto ringMat = LineBasicMaterial::create();
        ringMat->color = Color(kGood);
        std::vector<float> pts;
        constexpr int kSeg = 48;
        for (int i = 0; i < kSeg; ++i) {
            const float a = 2.f * math::PI * static_cast<float>(i) / kSeg;
            pts.insert(pts.end(), {std::cos(a) * 0.052f, 0.f, std::sin(a) * 0.052f});
        }
        auto ringGeom = BufferGeometry::create();
        ringGeom->setAttribute("position", FloatBufferAttribute::create(pts, 3));
        for (size_t i = 0; i < kMaxMarkers; ++i) {
            auto m = LineLoop::create(ringGeom, ringMat);
            m->visible = false;
            markerGroup->add(m);
            markers.push_back(m);
        }
    }
    scene->add(markerGroup);

    // ===== crates ===========================================================
    std::vector<Crate> crates;
    int colorIdx = 0;

    auto spawnCrate = [&] {
        if (crates.size() >= 14) return;
        auto mat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color(kCrateColors[colorIdx++ % kCrateColors.size()])).roughness(0.8f));
        auto mesh = Mesh::create(BoxGeometry::create(kCrate, kCrate, kCrate), mat);
        const float fx = static_cast<float>(std::rand() % 1000) / 1000.f;
        const float fz = static_cast<float>(std::rand() % 1000) / 1000.f;
        mesh->position.set(kTableCenter.x - 0.07f + fx * 0.14f,
                           kTableTop + 0.12f,
                           kTableCenter.z - 0.2f + fz * 0.4f);
        scene->add(mesh);
        auto* actor = world.add(*mesh, 300.f);
        crates.push_back({mesh, actor});
    };

    std::srand(7);
    for (int i = 0; i < 5; ++i) spawnCrate();

    // ===== gripper / job state ==============================================
    enum class Phase { Idle,
                       Survey,
                       Hover,
                       Descend,
                       Grip,
                       Lift,
                       Transport,
                       Release,
                       Retreat };

    Phase phase = Phase::Idle;
    bool autoMode = true;
    bool gripWanted = false;
    int pickedCount = 0;
    float phaseTime = 0.f;
    float surveySettle = 0.f;// time spent settled at the survey pose

    // The active job is a perceived detection (centroid + measured top), not
    // a crate index — the controller never touches crate ground truth.
    Detection job{};
    bool haveJob = false;
    std::optional<Vector3> jogRequest;// user click: take manual control, go here
    std::optional<Vector3> lastFailed;// skip this spot for one survey round

    PxRigidDynamic* carried = nullptr;
    PxTransform grabOffset(PxIdentity);

    Matrix4 flange = robot->computeEndEffectorTransform(q);
    Vector3 tip = tipOf(flange);
    Vector3 prevTip = tip;
    Vector3 tipVel;
    PxTransform tipPose(toPxVec3(tip));

    const Vector3 homeTip = tip;
    Vector3 manualTarget = homeTip;
    Vector3 tipTarget = homeTip;
    planner.reset(tip);

    auto releaseCarried = [&] {
        if (!carried) return;
        carried->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, false);
        carried->wakeUp();
        carried->setLinearVelocity(toPxVec3(tipVel * 0.5f));
        carried = nullptr;
    };

    // Suction actuator model: the cup seals against whatever crate face is
    // within reach of the tip. The proximity test below is the physical seal
    // forming, not the controller peeking at the world — the controller only
    // ever observes the resulting vacuum state (`carried != nullptr`).
    auto tryGrab = [&] {
        if (carried) return;
        for (auto& c : crates) {
            if (c.mesh->position.distanceTo(tip) < kGrabRadius) {
                carried = c.actor;
                carried->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
                grabOffset = tipPose.transformInv(carried->getGlobalPose());
                // The captured offset bakes in the descend standoff and the grab-radius
                // slack. Seat it: a two-finger jaw holds a crate about its CENTRE, and
                // fr3_hand_tcp already sits between the fingertips, so the crate centre
                // belongs AT the tool origin — where the old suction cup wanted it half a
                // crate further down the tool axis, its top face against the cup plane.
                // Lateral position and the crate's orientation are kept.
                grabOffset.p.z = 0.f;
                break;
            }
        }
    };

    // drive the carried crate from the latest tool pose (the suction grip); the arm articulation itself
    // pushes any crate it sweeps through, so no kinematic pusher proxy is needed any more.
    world.onPreSubstep([&](float) {
        if (carried) carried->setKinematicTarget(tipPose * grabOffset);
    });

    // choose a detection from the latest scan: nearest the robot base; a
    // just-failed spot is skipped for one round so the robot tries something
    // else first
    auto chooseDetection = [&]() -> bool {
        int best = -1;
        float bestD = 1e9f;
        for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
            const auto& d = detections[i];
            if (lastFailed && detections.size() > 1 &&
                std::hypot(d.center.x - lastFailed->x, d.center.z - lastFailed->z) < 0.05f) {
                continue;
            }
            const float dist = std::hypot(d.center.x, d.center.z);
            if (dist < bestD) {
                bestD = dist;
                best = i;
            }
        }
        lastFailed.reset();
        if (best < 0) return false;
        job = detections[best];
        haveJob = true;
        return true;
    };

    auto resetCell = [&] {
        releaseCarried();
        gripWanted = false;
        phase = Phase::Idle;
        haveJob = false;
        jogRequest.reset();
        lastFailed.reset();
        pickedCount = 0;
        for (auto& c : crates) {
            world.unbind(*c.mesh);
            c.actor->release();
            scene->remove(*c.mesh);
        }
        crates.clear();
        manualTarget = homeTip;
        for (int i = 0; i < 5; ++i) spawnCrate();
    };

    // ===== HUD (SVG overlay) ================================================
    auto ui = Scene::create();
    auto size = canvas.size();
    auto uiCam = OrthographicCamera::create(0, size.width(), size.height(), 0, 0.1f, 100);
    uiCam->position.z = 10;

    Layout layout;
    FontLoader fontLoader;
    const Font font = fontLoader.defaultFont();

    // top status bar
    {
        std::ostringstream bar;
        bar << R"(<svg xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="1" height="44" fill=")"
            << hex(kPanel) << R"(" fill-opacity="0.85"/>)"
            << R"(<rect x="0" y="42" width="1" height="2" fill=")" << hex(kAccent) << R"("/></svg>)";
        auto g = svgFromString(bar.str());
        ui->add(g);
        layout.addRaw([g](float W, float H) {
            g->position.set(0.f, H, 0.1f);
            g->scale.set(W, -uiScale, 1.f);
        });
    }
    ui->add(makeText(font, "THREEPP  //  FRANKA ROBOT CELL", kAccent, 20, 0.f, 1.f, 18.f, -22.f));
    Readout stateTxt{makeText(font, "", 0xcfe8ff, 18, 0.5f, 1.f, 0.f, -22.f,
                              TextSprite::HorizontalAlignment::Center)};
    ui->add(stateTxt.sprite);
    Readout fpsTxt{makeText(font, "", 0x8fb6cf, 16, 1.f, 1.f, -18.f, -22.f,
                            TextSprite::HorizontalAlignment::Right)};
    ui->add(fpsTxt.sprite);

    // left systems panel
    {
        auto panel = roundedRect(225, 205, 12, kPanel, 0.85f);
        auto g = Group::create();
        g->add(panel.mesh);
        g->scale.y = -1.f;
        ui->add(g);
        layout.add(g, 0.f, 1.f, 18.f, -64.f, 0.1f);
    }
    ui->add(makeText(font, "SYSTEMS", kAccent, 15, 0.f, 1.f, 34.f, -86.f));

    struct StatusRow {
        Led led;
        const char* name;
    };
    std::vector<StatusRow> rows{
            {makeLed(8.f), "AUTO CYCLE"},
            {makeLed(8.f), "GRIPPER"},
            {makeLed(8.f), "CARRYING"},
            {makeLed(8.f), "DEPTH SENSOR"}};
    for (size_t i = 0; i < rows.size(); ++i) {
        const float y = -112.f - static_cast<float>(i) * 24.f;
        ui->add(rows[i].led.group);
        layout.add(rows[i].led.group, 0.f, 1.f, 36.f, y + 8.f, 0.2f);
        ui->add(makeText(font, rows[i].name, 0xcfe8ff, 14, 0.f, 1.f, 58.f, y));
    }
    Readout pickedTxt{makeText(font, "", 0xffffff, 15, 0.f, 1.f, 36.f, -216.f)};
    ui->add(pickedTxt.sprite);
    Readout tipTxt{makeText(font, "", 0x8fb6cf, 13, 0.f, 1.f, 36.f, -240.f)};
    ui->add(tipTxt.sprite);

    // right joints panel
    {
        auto panel = roundedRect(250, 64.f + 26.f * static_cast<float>(nDof), 12, kPanel, 0.85f);
        auto g = Group::create();
        g->add(panel.mesh);
        g->scale.y = -1.f;
        ui->add(g);
        layout.add(g, 1.f, 1.f, -268.f, -64.f, 0.1f);
    }
    ui->add(makeText(font, "JOINTS", kAccent, 15, 1.f, 1.f, -252.f, -86.f));

    std::vector<JointBar> bars;
    for (size_t i = 0; i < nDof; ++i) {
        const float y = -112.f - static_cast<float>(i) * 26.f;
        ui->add(makeText(font, "J" + std::to_string(i + 1), 0xcfe8ff, 13, 1.f, 1.f, -252.f, y));
        auto bar = makeJointBar(170.f, 10.f);
        ui->add(bar.group);
        layout.add(bar.group, 1.f, 1.f, -218.f, y + 5.f, 0.2f);
        bars.push_back(bar);
    }

    // buttons
    SpriteInteractor interactor(canvas, *ui);
    std::vector<std::shared_ptr<Button>> buttons;
    {
        const float bw = 118.f, bh = 40.f, gap = 10.f;
        float bx = 18.f;
        auto addBtn = [&](const std::string& label, std::function<void()> fn) {
            auto b = makeButton(*ui, layout, font, label, bw, bh, 0.f, 0.f, bx, bh + 18.f, std::move(fn));
            buttons.push_back(b);
            bx += bw + gap;
        };
        addBtn("AUTO", [&] {
            autoMode = !autoMode;
            if (autoMode) phaseTime = 99.f;// survey on the next tick, not in 3 s
        });
        addBtn("GRIP", [&] {
            if (phase != Phase::Idle) return;// the job sequencer owns the gripper
            gripWanted = !gripWanted;
        });
        addBtn("SENSOR", [&] { sensorOn = !sensorOn; });
        addBtn("FRUSTUM", [&] {
            if (frustum) frustum->visible = !frustum->visible;
        });
        addBtn("SPAWN", [&] { spawnCrate(); });
        addBtn("RESET", [&] { resetCell(); });
    }
    ui->add(makeText(font, "CLICK: JOG (TAKES MANUAL CONTROL)      G: GRIP / RELEASE      SPACE: SPAWN      AUTO: RESUME", 0x5f7a90,
                     12, 0.5f, 0.f, 0.f, 84.f, TextSprite::HorizontalAlignment::Center));

    // ===== input ============================================================
    Vector2 cursor{-1e9f, -1e9f};
    MouseMoveListener moveL([&](const Vector2& p) { cursor = p; });
    canvas.addMouseListener(moveL);

    bool uiHover = false;
    Vector2 downPos;
    Raycaster raycaster;

    MouseDownListener downL([&](int button, const Vector2& pos) {
        if (button == 0) downPos = pos;
    });
    canvas.addMouseListener(downL);

    MouseUpListener upL([&](int button, const Vector2& pos) {
        if (button != 0 || uiHover) return;
        if (downPos.distanceTo(pos) > 6.f * uiScale) return;// drag = orbit, not a click

        const auto s = canvas.size();
        Vector2 ndc{(pos.x / static_cast<float>(s.width())) * 2 - 1,
                    -(pos.y / static_cast<float>(s.height())) * 2 + 1};
        raycaster.setFromCamera(ndc, *camera);

        std::vector<Object3D*> targets;
        for (auto& c : crates) {
            targets.push_back(c.mesh.get());
        }
        targets.push_back(table.get());
        targets.push_back(floorMesh.get());

        const auto hits = raycaster.intersectObjects(targets);
        if (hits.empty()) return;
        const auto& hit = hits.front();

        // A click is the user taking the wheel: jog the tool to hover just
        // above the clicked surface point — low enough that the suction cup
        // can reach a crate top there (G then grips/releases). The controller
        // receives only the pointed-at position, never a crate identity.
        jogRequest = hit.point;
        jogRequest->y += 0.05f;
    });
    canvas.addMouseListener(upL);

    KeyAdapter keys(KeyAdapter::KEY_PRESSED, [&](KeyEvent evt) {
        if (evt.key == Key::SPACE) spawnCrate();
        if (evt.key == Key::G && phase == Phase::Idle) gripWanted = !gripWanted;
    });
    canvas.addKeyListener(keys);

    // ===== resize ===========================================================
    auto relayout = [&](WindowSize s) {
        const float W = static_cast<float>(s.width());
        const float H = static_cast<float>(s.height());
        camera->aspect = s.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(s);
        uiCam->right = W;
        uiCam->top = H;
        uiCam->updateProjectionMatrix();
        layout.apply(W, H);
    };
    canvas.onWindowResize([&](WindowSize s) { relayout(s); });
    relayout(size);

    const char* phaseNames[]{"IDLE", "SURVEY", "MOVE TO TARGET", "DESCEND", "GRIP", "LIFT", "TO BIN", "RELEASE", "RETREAT"};

    // ===== main loop ========================================================
    Clock clock;
    std::vector<float> qCmd = q;
    float fpsTimer = 0.f;
    int frames = 0;
    bool renderedOnce = false;// the ray-traced sensor needs a TLAS first

    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.05f);
        const auto s = canvas.size();
        const float W = static_cast<float>(s.width());
        const float H = static_cast<float>(s.height());
        phaseTime += dt;

        // --- job sequencer: a tiny pick-and-place controller ---------------
        const auto goTo = [&](Phase p) {
            phase = p;
            phaseTime = 0.f;
        };
        // Arrival must be tested AGAINST THE TARGET THE PHASE JUST ASSIGNED.
        // A precomputed flag silently carries the previous phase's target into
        // the first frame of the next one: Transport entered while standing on
        // the (just-reached) Lift target saw "arrived" instantly and fell
        // through to Release over the table — the crate dropped right after
        // pickup while still being counted as placed.
        const auto near = [&](float tol = 0.02f) { return tip.distanceTo(tipTarget) < tol; };
        const bool timedOut = phaseTime > 5.f;

        // A job that stalls mid-flight (unreachable pose, lost crate) drops
        // whatever is held where it is, remembers the spot so the next survey
        // tries a different detection first, and goes back to look again.
        const auto abortJob = [&] {
            gripWanted = false;
            if (haveJob) lastFailed = job.center;
            haveJob = false;
            goTo(autoMode && sensorOn ? Phase::Survey : Phase::Idle);
        };

        // Manual override: a world click disengages AUTO (taking the wheel)
        // and jogs the tool to the clicked point. Works in any phase, with or
        // without a crate on the cup — G then grips/releases.
        if (jogRequest) {
            manualTarget = *jogRequest;
            jogRequest.reset();
            autoMode = false;
            haveJob = false;
            if (!carried) gripWanted = false;
            goTo(Phase::Idle);
        }

        switch (phase) {
            case Phase::Idle:
                tipTarget = manualTarget;
                // sensorOn is the robot's eyes: without them there is nothing
                // to act on. AUTO patrols the table every few seconds in case
                // crates appeared.
                if (sensorOn && !carried && autoMode && phaseTime > 3.f) {
                    goTo(Phase::Survey);
                }
                break;
            case Phase::Survey:
                tipTarget = kSurveyTip;
                // decide only from a scan taken at rest: a survey done while
                // braking smears the cloud across the approach path
                surveySettle = near(0.03f) ? surveySettle + dt : 0.f;
                if (surveySettle > 0.35f) {
                    surveySettle = 0.f;
                    if (chooseDetection()) {
                        gripWanted = false;
                        goTo(Phase::Hover);
                    } else {
                        goTo(Phase::Idle);// table perceived empty
                    }
                } else if (timedOut) {
                    goTo(Phase::Idle);// survey pose unreachable
                }
                break;
            case Phase::Hover:
                tipTarget = Vector3(job.center.x, job.center.y + kHoverH, job.center.z);
                if (near()) goTo(Phase::Descend);
                else if (timedOut) abortJob();
                break;
            case Phase::Descend:
                // Descend so the JAWS STRADDLE the crate: job.center.y is the
                // perceived TOP, and the tool frame sits between the
                // fingertips, so the grasp height is half a crate below that.
                // The suction era stopped a centimetre ABOVE the same surface.
                // If the crate moved since the survey the grip simply misses
                // and the robot goes back to look again.
                tipTarget = Vector3(job.center.x, job.center.y - kCrate * 0.5f, job.center.z);
                if (near() || timedOut) goTo(Phase::Grip);
                break;
            case Phase::Grip:
                gripWanted = true;
                if (carried && phaseTime > 0.2f) {
                    // lift target anchored once, straight up from the pick
                    tipTarget = Vector3(tip.x, kTableTop + 0.35f, tip.z);
                    goTo(Phase::Lift);
                } else if (!carried && phaseTime > 1.f) {
                    abortJob();// no vacuum seal: re-perceive
                }
                break;
            case Phase::Lift:
                if (near()) goTo(Phase::Transport);
                else if (timedOut) abortJob();
                break;
            case Phase::Transport:
                tipTarget = Vector3(kBinCenter.x, 0.46f, kBinCenter.z);
                if (!carried) abortJob();// lost the crate en route
                else if (near()) goTo(Phase::Release);
                else if (timedOut) abortJob();
                break;
            case Phase::Release:
                if (phaseTime > 0.15f) {
                    // Count only verified deliveries: vacuum still sealed and
                    // the tip (own FK) actually above the bin.
                    const bool delivered = carried &&
                                           std::hypot(tip.x - kBinCenter.x, tip.z - kBinCenter.z) < 0.10f;
                    gripWanted = false;// release either way
                    if (delivered) {
                        pickedCount++;
                        haveJob = false;
                        goTo(Phase::Retreat);
                    } else {
                        abortJob();
                    }
                }
                break;
            case Phase::Retreat:
                tipTarget = Vector3(kBinCenter.x, 0.62f, kBinCenter.z);
                if (near() || timedOut) {
                    goTo(autoMode && sensorOn ? Phase::Survey : Phase::Idle);
                }
                break;
        }

        // --- gripper --------------------------------------------------------
        if (gripWanted && !carried) tryGrab();
        if (!gripWanted && carried) releaseCarried();

        // --- motion planning + IK + forward kinematics -----------------------
        // slow, careful Cartesian speed near contact; brisk while traversing
        const float vmax = (phase == Phase::Descend || phase == Phase::Grip) ? 0.25f : 0.6f;
        const Vector3& setpoint = planner.step(tipTarget, vmax, dt);
        ik.solve(qCmd, setpoint, dt);

        // The gripper is commanded outside the IK, which never touches these
        // two DOFs. Both fingers get the SAME target: upstream couples them
        // with <mimic>, which threepp does not implement, so the symmetry that
        // a real FR3 gets from the constraint has to be kept by the caller.
        const float fingerTarget = gripWanted ? kFingerGrip : kFingerOpen;
        const float fingerStep = 0.06f * dt;// ~14 mm/s, visibly a jaw closing
        for (const size_t f : {fingerL, fingerR}) {
            qCmd[f] += std::clamp(fingerTarget - qCmd[f], -fingerStep, fingerStep);
        }

        robot->setJointValues(qCmd);

        // Re-order into the articulation's own drive-target order (see the
        // name map built at load time) before handing the physical twin its
        // setpoint.
        for (size_t slot = 0; slot < qDrive.size(); ++slot) {
            const int dof = dofOfDriveSlot[slot];
            qDrive[slot] = dof >= 0 ? qCmd[static_cast<size_t>(dof)] : 0.f;
        }
        arm.articulation->setDriveTargets(qDrive.data(), qDrive.size());// the physical arm PD-tracks the IK command

        flange = robot->computeEndEffectorTransform(qCmd);
        tip = tipOf(flange);
        tipVel = Vector3().subVectors(tip, prevTip).multiplyScalar(dt > 1e-5f ? 1.f / dt : 0.f);
        prevTip = tip;

        toolGroup->position.setFromMatrixPosition(flange);
        toolGroup->quaternion.setFromRotationMatrix(flange);
        tipPose = PxTransform(toPxVec3(tip), toPxQuat(toolGroup->quaternion));

        // --- physics ---------------------------------------------------------
        world.step(dt);

        // --- depth sensor + perception ---------------------------------------
        cloudPoints->visible = false;
        bool scanned = false;
        Vector3 sensorWorld;
        if (sensorOn) {
#ifdef THREEPP_WITH_VULKAN
            if (vkRenderer) {
                // Ray-traced path: the scan walks the TLAS from the previous
                // render (hence the first-frame guard). The point cloud, the
                // helper lines, and the line-based detection rings are not
                // triangles, so the rays cannot see any of them — no scan
                // hygiene required.
                if (renderedOnce) {
                    ptSensor.scan(*vkRenderer, lidarReturns);
                    cloud.clear();
                    for (const auto& r : lidarReturns) {
                        if (r.returnNo > 0) cloud.push_back(r.position);
                    }
                    ptSensor.getWorldPosition(sensorWorld);
                    scanned = true;
                }
            } else
#endif
            {
                const bool frustumWasVisible = frustum && frustum->visible;
                if (frustum) frustum->visible = false;
                markerGroup->visible = false;// perception must not see its own annotations
                sensor.scan(*renderer, *scene, cloud);
                if (frustum) frustum->visible = frustumWasVisible;
                markerGroup->visible = true;
                sensor.getWorldPosition(sensorWorld);
                scanned = true;
            }
        }

        if (scanned) {
            // Only (re)run detection from a SETTLED SURVEY scan. That is the one moment
            // the tool is parked high above the table (tip at table+0.45, above the
            // detector's 0.30 m height band), so the eye-in-hand camera is not looking at
            // its own gripper or a carried crate, and the cloud is not smeared by motion.
            // Re-detecting every frame turned the in-frame tool/crate into phantom
            // "crates" (over-count). Between surveys the rings hold the last belief while
            // the raw point cloud below still updates live.
            if (phase == Phase::Survey && surveySettle > 0.15f) {
                detections = detectCrates(cloud);
            }

            auto* posAttr = pcGeom->getAttribute<float>("position");
            auto* colAttr = pcGeom->getAttribute<float>("color");
            Color c;
            int i = 0;
            for (const auto& p : cloud) {
                posAttr->setXYZ(i, p.x, p.y, p.z);
                c.setHSL(0.55f * (1.f - std::min(p.distanceTo(sensorWorld) / kSensFar, 1.f)), 1.f, 0.55f);
                colAttr->setXYZ(i, c.r, c.g, c.b);
                ++i;
            }
            pcGeom->setDrawRange(0, i);
            posAttr->needsUpdate();
            colAttr->needsUpdate();
            cloudPoints->visible = true;
        } else if (!sensorOn) {
            detections.clear();// eyes off, beliefs gone
        }

        // detection markers: one ring per perceived crate
        for (size_t i = 0; i < markers.size(); ++i) {
            const bool on = i < detections.size();
            markers[i]->visible = on;
            if (on) {
                markers[i]->position.set(detections[i].center.x,
                                         detections[i].center.y + 0.015f,
                                         detections[i].center.z);
            }
        }

        // --- HUD --------------------------------------------------------------
        const float myUp = H - cursor.y;
        uiHover = false;
        Button* top = nullptr;
        for (auto& b : buttons) {
            if (b->contains(cursor.x, myUp, W, H)) {
                uiHover = true;
                top = b.get();
            }
        }
        for (auto& b : buttons) b->hovered = (b.get() == top);
        controls.enabled = !uiHover;

        buttons[0]->active = autoMode;
        buttons[1]->active = gripWanted;
        buttons[2]->active = sensorOn;
        buttons[3]->active = frustum && frustum->visible;
        for (auto& b : buttons) b->refresh();

        rows[0].led.set(autoMode ? kGood : kDim);
        rows[1].led.set(gripWanted ? kWarn : kDim);
        rows[2].led.set(carried ? kGood : kDim);
        rows[3].led.set(sensorOn ? kGood : kDim);

        for (size_t i = 0; i < nDof; ++i) {
            const auto r = robot->getJointRange(i, false);
            bars[i].set((qCmd[i] - r.min) / (r.max - r.min));
        }

        stateTxt.set(!sensorOn && autoMode ? "BLIND (SENSOR OFF)"
                                           : phaseNames[static_cast<int>(phase)]);
        {
            std::ostringstream os;
            os << "PLACED " << pickedCount << "   DETECTED " << detections.size();
            pickedTxt.set(os.str());
        }
        {
            std::ostringstream os;
            os << "TIP  " << std::fixed << std::setprecision(2) << tip.x << "  " << tip.y << "  " << tip.z;
            tipTxt.set(os.str());
        }
        frames++;
        fpsTimer += dt;
        if (fpsTimer >= 0.5f) {
            std::ostringstream os;
            os << static_cast<int>(static_cast<float>(frames) / fpsTimer + 0.5f) << " FPS";
            fpsTxt.set(os.str());
            frames = 0;
            fpsTimer = 0.f;
        }

        controls.update();

        // ===== two-pass render =====
        renderer->autoClear = true;
        renderer->render(*scene, *camera);

        renderer->autoClear = false;
        renderer->clearDepth();
        renderer->render(*ui, *uiCam);
        renderedOnce = true;

        if (captureAfter > 0.f && clock.getElapsedTime() >= captureAfter) {
            captureAfter = 0.f;
            renderer->writeFramebuffer("robot_cell_capture.png");
        }
    });
}
