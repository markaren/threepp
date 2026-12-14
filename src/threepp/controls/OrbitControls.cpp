
#include "threepp/controls/OrbitControls.hpp"

#include "threepp/input/PeripheralsEventSource.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Spherical.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "threepp/utils/Log.hpp"
using namespace threepp;

namespace {
    constinit log::Category kLog{"core.controls"};
}

namespace {

    const float EPS = 0.000001f;

    enum State {

        NONE,
        ROTATE,
        DOLLY,
        PAN,

    };


}// namespace

struct OrbitControls::Impl {

    OrbitControls& scope;
    PeripheralsEventSource& canvas;
    Camera& camera;

    std::unique_ptr<KeyListener> keyListener;
    std::unique_ptr<MouseListener> mouseListener;

    State state = NONE;

    // current position in spherical coordinates
    Spherical spherical;
    Spherical sphericalDelta;

    float scale = 1.f;
    Vector3 panOffset;
    bool zoomChanged = false;

    Vector2 rotateStart;
    Vector2 rotateEnd;
    Vector2 rotateDelta;

    Vector2 panStart;
    Vector2 panEnd;
    Vector2 panDelta;

    Vector2 dollyStart;
    Vector2 dollyEnd;
    Vector2 dollyDelta;

    // what the previous update wrote; a difference means an outside write
    bool derived = false;
    Vector3 writtenPosition;
    Vector3 writtenTarget;
    Vector3 writtenUp;

    // the pose the last true return of update() reported
    Vector3 lastPosition;
    Quaternion lastQuaternion;

    Impl(OrbitControls& scope, PeripheralsEventSource& canvas, Camera& camera)
        : scope(scope), canvas(canvas), camera(camera),
          keyListener(std::make_unique<MyKeyListener>(scope)),
          mouseListener(std::make_unique<MyMouseListener>(scope)) {

        canvas.addMouseListener(*mouseListener);
        canvas.addKeyListener(*keyListener);

        update();
    }

    bool update() {

        Vector3 offset;

        // so camera.up is the orbit axis
        const auto quat = Quaternion().setFromUnitVectors(camera.up, {0, 1, 0});
        auto quatInverse = Quaternion().copy(quat).invert();

        auto& position = this->camera.position;

        // The spherical state is kept between updates and re-derived from the camera
        // only when the camera position, the target or camera.up differ from what the
        // previous update left. At the polar clamp the heading is carried by a
        // horizontal offset of radius * 1e-6, which a float position no longer holds
        // once the target is away from the origin, so reading it back from the
        // camera on every update lost it.
        if (!derived || position != writtenPosition || scope.target != writtenTarget || camera.up != writtenUp) {

            offset.copy(position).sub(scope.target);

            // rotate offset to "y-axis-is-up" space
            offset.applyQuaternion(quat);

            // angle from z-axis around y-axis
            spherical.setFromVector3(offset);

            derived = true;

        } else {

            // the range the re-derivation (atan2) gives, so the azimuth limits see
            // the same values and the angle keeps its precision under autoRotate
            spherical.theta = std::remainder(spherical.theta, math::TWO_PI);
        }

        if (scope.autoRotate && state == NONE) {

            rotateLeft(scope.getAutoRotationAngle());
        }

        if (scope.enableDamping) {

            spherical.theta += sphericalDelta.theta * scope.dampingFactor;
            spherical.phi += sphericalDelta.phi * scope.dampingFactor;

        } else {

            spherical.theta += sphericalDelta.theta;
            spherical.phi += sphericalDelta.phi;
        }

        // restrict theta to be between desired limits
        spherical.theta = std::max(scope.minAzimuthAngle, std::min(scope.maxAzimuthAngle, spherical.theta));

        // restrict phi to be between desired limits
        spherical.phi = std::max(scope.minPolarAngle, std::min(scope.maxPolarAngle, spherical.phi));

        spherical.makeSafe();

        // move target to panned location

        if (scope.enableDamping) {

            scope.target.addScaledVector(panOffset, scope.dampingFactor);

        } else {

            scope.target.add(panOffset);
        }

        spherical.radius *= scale;

        // restrict radius to be between desired limits, and keep it above the
        // resolution of a float position next to the target (see minimumRadius)
        const auto minRadius = std::max(scope.minDistance, minimumRadius(scope.target));
        spherical.radius = std::max(minRadius, std::min(scope.maxDistance, spherical.radius));

        offset.setFromSpherical(spherical);

        // rotate offset back to "camera-up-vector-is-up" space
        offset.applyQuaternion(quatInverse);

        position.copy(scope.target).add(offset);

        orient(quatInverse);

        writtenPosition.copy(position);
        writtenTarget.copy(scope.target);
        writtenUp.copy(camera.up);

        if (scope.enableDamping) {

            sphericalDelta.theta *= (1 - scope.dampingFactor);
            sphericalDelta.phi *= (1 - scope.dampingFactor);

            panOffset.multiplyScalar(1 - scope.dampingFactor);

        } else {

            sphericalDelta.set(0, 0, 0);

            panOffset.set(0, 0, 0);
        }

        scale = 1;

        // update condition is:
        // min(camera displacement, camera rotation in radians)^2 > EPS
        // using small-angle approximation cos(x/2) = 1 - x^2 / 8

        if (zoomChanged ||
            lastPosition.distanceToSquared(this->camera.position) > EPS ||
            8 * (1 - lastQuaternion.dot(this->camera.quaternion)) > EPS) {

            lastPosition.copy(this->camera.position);
            lastQuaternion.copy(this->camera.quaternion);
            zoomChanged = false;

            return true;
        }

        return false;
    }

    // Below this distance a float position next to the target cannot resolve the
    // offset: with every coordinate at most m in magnitude, a position is
    // quantised to about m * 2^-24, and 2^-16 * m keeps that error under 1/256 of
    // the radius. Without it, dollying in with minDistance = 0 shrinks the radius
    // until position - target rounds to zero. The absolute 1e-18 is where the
    // squared length of an offset leaves the float range, which reads back as a
    // distance of zero.
    static float minimumRadius(const Vector3& target) {

        const auto magnitude = std::max({std::abs(target.x), std::abs(target.y), std::abs(target.z)});

        return std::max(1e-18f, magnitude * (1.f / 65536.f));
    }

    // The orientation lookAt(target) gives in exact arithmetic, built from the
    // spherical angles instead of from position - target. At the polar clamp the
    // float offset no longer carries theta, and lookAt() from straight above has
    // no defined roll; the angles carry it at every phi, and the right vector,
    // (cos theta, 0, -sin theta) in "y-axis-is-up" space, depends on theta alone,
    // so turning the view while looking straight down rolls the picture smoothly
    // and crossing in and out of the clamp is continuous.
    void orient(const Quaternion& quatInverse) {

        // the world-matrix refresh lookAt() performs, kept for code that reads
        // camera.matrix between updates
        camera.updateWorldMatrix(true, false);

        // A parent that moves the camera makes lookAt() aim from the world position
        // at the target as a world point, which the spherical angles do not describe;
        // that case keeps the lookAt() it always had.
        if (camera.parent && !camera.parent->matrixWorld->equals(Matrix4())) {

            camera.lookAt(scope.target);
            return;
        }

        Quaternion azimuth;
        azimuth.setFromAxisAngle({0, 1, 0}, spherical.theta);
        Quaternion polar;
        polar.setFromAxisAngle({1, 0, 0}, spherical.phi - math::PI / 2);

        camera.quaternion.copy(quatInverse).multiply(azimuth).multiply(polar);
    }

    [[nodiscard]] float getDistance() const {

        return this->camera.position.distanceTo(this->scope.target);
    }

    // A minimised window is 0 x 0, and a drag is measured against its size.
    [[nodiscard]] bool hasArea() const {

        const auto size = canvas.size();
        return size.width() > 0 && size.height() > 0;
    }

    void rotateLeft(float angle) {

        sphericalDelta.theta -= angle;
    }

    void rotateUp(float angle) {

        sphericalDelta.phi -= angle;
    }

    void panLeft(float distance, const Matrix4& objectMatrix) {

        Vector3 v;

        v.setFromMatrixColumn(objectMatrix, 0);// get X column of objectMatrix
        v.multiplyScalar(-distance);

        panOffset.add(v);
    }

    void panUp(float distance, const Matrix4& objectMatrix) {

        Vector3 v;

        if (scope.screenSpacePanning) {

            v.setFromMatrixColumn(objectMatrix, 1);

        } else {

            v.setFromMatrixColumn(objectMatrix, 0);
            v.crossVectors(this->camera.up, v);
        }

        v.multiplyScalar(distance);

        panOffset.add(v);
    }

    void pan(float deltaX, float deltaY) {

        if (!hasArea()) return;

        Vector3 offset;

        if (auto perspective = camera.as<PerspectiveCamera>()) {

            // perspective
            auto& position = this->camera.position;
            offset.copy(position).sub(scope.target);
            auto targetDistance = offset.length();

            // half of the fov is center to top of screen
            targetDistance *= std::tan((perspective->fov / 2) * math::PI / 180.f);

            // we use only clientHeight here so aspect ratio does not distort speed
            const auto size = canvas.size();
            panLeft(2 * deltaX * targetDistance / static_cast<float>(size.height()), *this->camera.matrix);
            panUp(2 * deltaY * targetDistance / static_cast<float>(size.height()), *this->camera.matrix);
        } else if (auto ortho = camera.as<OrthographicCamera>()) {

            const auto size = canvas.size();

            // orthographic
            panLeft(
                    deltaX * (ortho->right - ortho->left) / this->camera.zoom / static_cast<float>(size.width()),
                    *this->camera.matrix);
            panUp(
                    deltaY * (ortho->top - ortho->bottom) / this->camera.zoom / static_cast<float>(size.height()),
                    *this->camera.matrix);

        } else {

            // camera neither orthographic nor perspective
            THREEPP_LOG(kLog, Warn) << "OrbitControls: the camera is neither perspective nor orthographic; panning is turned off";
            scope.enablePan = false;
        }
    }

    void dollyIn(float dollyScale) {

        if (camera.as<PerspectiveCamera>()) {

            scale /= dollyScale;

        } else if (camera.as<OrthographicCamera>()) {

            this->camera.zoom = std::max(scope.minZoom, std::min(scope.maxZoom, this->camera.zoom * dollyScale));
            this->camera.updateProjectionMatrix();
            zoomChanged = true;
        } else {

            THREEPP_LOG(kLog, Warn) << "OrbitControls: the camera is neither perspective nor orthographic; zoom is turned off";
            scope.enableZoom = false;
        }
    }

    void dollyOut(float dollyScale) {

        if (camera.as<PerspectiveCamera>()) {
            scale *= dollyScale;
        } else if (camera.as<OrthographicCamera>()) {
            this->camera.zoom = std::max(scope.minZoom, std::min(scope.maxZoom, this->camera.zoom / dollyScale));
            this->camera.updateProjectionMatrix();
            zoomChanged = true;
        } else {
            THREEPP_LOG(kLog, Warn) << "OrbitControls: the camera is neither perspective nor orthographic; zoom is turned off";
            scope.enableZoom = false;
        }
    }


    void handleKeyDown(Key key) {

        bool needsUpdate = true;

        switch (key) {

            case Key::UP:
                pan(0, scope.keyPanSpeed);
                break;
            case Key::DOWN:
                pan(0, -scope.keyPanSpeed);
                break;
            case Key::LEFT:
                pan(scope.keyPanSpeed, 0);
                break;
            case Key::RIGHT:
                pan(-scope.keyPanSpeed, 0);
                break;
            default:
                needsUpdate = false;
                break;
        }

        if (needsUpdate) {
            scope.update();
        }
    }

    void handleMouseDownRotate(const Vector2& pos) {

        rotateStart.copy(pos);
    }

    void handleMouseDownDolly(const Vector2& pos) {

        dollyStart.copy(pos);
    }

    void handleMouseDownPan(const Vector2& pos) {

        panStart.copy(pos);
    }

    void handleMouseMoveRotate(const Vector2& pos) {

        if (!hasArea()) return;

        rotateEnd.copy(pos);

        rotateDelta.subVectors(rotateEnd, rotateStart).multiplyScalar(scope.rotateSpeed);

        const auto size = canvas.size();
        rotateLeft(2 * math::PI * rotateDelta.x / static_cast<float>(size.height()));// yes, height

        rotateUp(2 * math::PI * rotateDelta.y / static_cast<float>(size.height()));

        rotateStart.copy(rotateEnd);

        scope.update();
    }

    void handleMouseMoveDolly(const Vector2& pos) {

        dollyEnd.copy(pos);

        dollyDelta.subVectors(dollyEnd, dollyStart);

        if (dollyDelta.y > 0) {

            dollyIn(scope.getZoomScale());

        } else if (dollyDelta.y < 0) {

            dollyOut(scope.getZoomScale());
        }

        dollyStart.copy(dollyEnd);

        scope.update();
    }


    void handleMouseMovePan(const Vector2& pos) {

        panEnd.copy(pos);

        panDelta.subVectors(panEnd, panStart).multiplyScalar(scope.panSpeed);

        pan(panDelta.x, panDelta.y);

        panStart.copy(panEnd);

        scope.update();
    }

    void handleMouseWheel(const Vector2& delta) {
        if (delta.y < 0) {

            dollyIn(scope.getZoomScale());

        } else if (delta.y > 0) {

            dollyOut(scope.getZoomScale());
        }

        scope.update();
    }

    ~Impl() {

        // The move and up listeners are registered for as long as a drag lasts.
        auto& listener = static_cast<MyMouseListener&>(*mouseListener);
        canvas.removeMouseListener(listener.mouseMoveListener);
        canvas.removeMouseListener(listener.mouseUpListener);
        canvas.removeMouseListener(*mouseListener);
        canvas.removeKeyListener(*keyListener);
    }

    struct MyKeyListener: KeyListener {

        OrbitControls& controls;

        explicit MyKeyListener(OrbitControls& controls)
            : controls(controls) {}

        void onKeyPressed(KeyEvent evt) override {
            if (controls.enabled && controls.enableKeys && controls.enablePan) {
                controls.pimpl_->handleKeyDown(evt.key);
            }
        }

        void onKeyRepeat(KeyEvent evt) override {
            if (controls.enabled && controls.enableKeys && controls.enablePan) {
                controls.pimpl_->handleKeyDown(evt.key);
            }
        }
    };

    struct MyMouseMoveListener: MouseListener {

        OrbitControls& controls;

        explicit MyMouseMoveListener(OrbitControls& controls): controls(controls) {}

        void onMouseMove(const Vector2& pos) override {
            if (controls.enabled) {

                switch (controls.pimpl_->state) {
                    case ROTATE:
                        if (controls.enableRotate) {
                            controls.pimpl_->handleMouseMoveRotate(pos);
                        }
                        break;
                    case DOLLY:
                        if (controls.enableZoom) {
                            controls.pimpl_->handleMouseMoveDolly(pos);
                        }
                        break;
                    case PAN:
                        if (controls.enablePan) {
                            controls.pimpl_->handleMouseMovePan(pos);
                        }
                        break;
                    default:
                        //TODO ?
                        break;
                }
            }
        }
    };


    struct MyMouseUpListener: MouseListener {

        OrbitControls& scope;
        MouseListener* mouseMoveListener;

        MyMouseUpListener(OrbitControls& scope, MyMouseMoveListener* mouseMoveListener)
            : scope(scope), mouseMoveListener(mouseMoveListener) {}

        void onMouseUp(int, const Vector2&) override {
            scope.pimpl_->canvas.removeMouseListener(*mouseMoveListener);
            scope.pimpl_->canvas.removeMouseListener(*this);
            scope.pimpl_->state = NONE;
        }
    };

    struct MyMouseListener: MouseListener {

        OrbitControls& scope;
        MyMouseMoveListener mouseMoveListener;
        MyMouseUpListener mouseUpListener;

        explicit MyMouseListener(OrbitControls& scope)
            : scope(scope), mouseMoveListener(scope), mouseUpListener(scope, &mouseMoveListener) {}

        void onMouseDown(int button, const Vector2& pos) override {
            if (scope.enabled) {
                switch (button) {
                    case 0:// LEFT
                        if (scope.enableRotate) {
                            scope.pimpl_->handleMouseDownRotate(pos);
                            scope.pimpl_->state = ROTATE;
                        }
                        break;
                    case 1:// RIGHT
                        if (scope.enablePan) {
                            scope.pimpl_->handleMouseDownRotate(pos);
                            scope.pimpl_->handleMouseDownPan(pos);
                            scope.pimpl_->state = PAN;
                        }
                        break;
                    case 2:// MIDDLE
                        if (scope.enableZoom) {
                            scope.pimpl_->handleMouseDownDolly(pos);
                            scope.pimpl_->state = DOLLY;
                        }
                        break;
                }
            }

            if (scope.pimpl_->state != NONE) {

                scope.pimpl_->canvas.addMouseListener(mouseMoveListener);
                scope.pimpl_->canvas.addMouseListener(mouseUpListener);
            }
        }

        void onMouseWheel(const Vector2& delta) override {
            if (scope.enabled && scope.enableZoom && !(scope.pimpl_->state != State::NONE && scope.pimpl_->state != State::ROTATE)) {
                scope.pimpl_->handleMouseWheel(delta);
            }
        }
    };
};

OrbitControls::OrbitControls(Camera& camera, PeripheralsEventSource& eventSource)
    : pimpl_(std::make_unique<Impl>(*this, eventSource, camera)) {}


bool OrbitControls::update() {

    return pimpl_->update();
}

float OrbitControls::getAutoRotationAngle() const {

    return 2 * math::PI / 60 / 60 * this->autoRotateSpeed;
}

float OrbitControls::getZoomScale() const {

    return std::pow(0.95f, this->zoomSpeed);
}

float OrbitControls::getDistance() const {

    return this->pimpl_->getDistance();
}

OrbitControls::~OrbitControls() = default;
