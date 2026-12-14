
#include "threepp/math/Euler.hpp"

#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;

Euler::Euler(float x, float y, float z, RotationOrders order)
    : x(x), y(y), z(z), order_(order) {}

Euler::Euler(const Euler& e)
    : x(e.x), y(e.y), z(e.z), order_(e.order_) {}

Euler& Euler::operator=(const Euler& e) {

    return copy(e);
}


Euler::RotationOrders Euler::getOrder() const {

    return order_;
}
void Euler::setOrder(RotationOrders value) {

    this->order_ = value;
    onChangeCallback_();
}

Euler& Euler::set(float x, float y, float z, const std::optional<RotationOrders>& order) {

    this->x.value_ = x;
    this->y.value_ = y;
    this->z.value_ = z;
    this->order_ = order.value_or(this->order_);

    this->onChangeCallback_();

    return *this;
}

Euler& Euler::copy(const Euler& euler) {
    this->x.value_ = euler.x;
    this->y.value_ = euler.y;
    this->z.value_ = euler.z;
    this->order_ = euler.order_;

    this->onChangeCallback_();

    return *this;
}

Euler& Euler::setFromRotationMatrix(const Matrix4& m, std::optional<RotationOrders> order, bool update) {

    // assumes the upper 3x3 of m is a pure rotation matrix (i.e, unscaled)

    const auto& te = m.elements;
    const auto m11 = te[0], m12 = te[4], m13 = te[8];
    const auto m21 = te[1], m22 = te[5], m23 = te[9];
    const auto m31 = te[2], m32 = te[6], m33 = te[10];

    const float EPS = 0.9999999f;

    // From here to 90 degrees (the middle angle) the elements the other two are
    // read from are near 0 and mostly rounding. The last angle is then read from
    // the rows turned back by the first, so it makes up for what that came out as.
    const float LOCK = 0.999f;

    this->order_ = order.value_or(this->order_);

    switch (this->order_) {

        case XYZ:

            this->y.value_ = std::atan2(m13, std::sqrt(m23 * m23 + m33 * m33));

            if (std::abs(m13) < EPS) {

                this->x.value_ = std::atan2(-m23, m33);
                this->z.value_ = std::abs(m13) < LOCK ? std::atan2(-m12, m11)
                                                     : std::atan2(m33 * m21 - m23 * m31, m33 * m22 - m23 * m32);

            } else {

                this->x.value_ = std::atan2(m32, m22);
                this->z.value_ = 0;
            }

            break;

        case YXZ:

            this->x.value_ = std::atan2(-m23, std::sqrt(m13 * m13 + m33 * m33));

            if (std::abs(m23) < EPS) {

                this->y.value_ = std::atan2(m13, m33);
                this->z.value_ = std::abs(m23) < LOCK ? std::atan2(m21, m22)
                                                     : std::atan2(m13 * m32 - m33 * m12, m33 * m11 - m13 * m31);

            } else {

                this->y.value_ = std::atan2(-m31, m11);
                this->z.value_ = 0;
            }

            break;

        case ZXY:

            this->x.value_ = std::atan2(m32, std::sqrt(m12 * m12 + m22 * m22));

            if (std::abs(m32) < EPS) {

                this->y.value_ = std::abs(m32) < LOCK ? std::atan2(-m31, m33)
                                                     : std::atan2(m22 * m13 - m12 * m23, m22 * m11 - m12 * m21);
                this->z.value_ = std::atan2(-m12, m22);

            } else {

                this->y.value_ = 0;
                this->z.value_ = std::atan2(m21, m11);
            }

            break;

        case ZYX:

            this->y.value_ = std::atan2(-m31, std::sqrt(m11 * m11 + m21 * m21));

            if (std::abs(m31) < EPS) {

                this->x.value_ = std::abs(m31) < LOCK ? std::atan2(m32, m33)
                                                     : std::atan2(m21 * m13 - m11 * m23, m11 * m22 - m21 * m12);
                this->z.value_ = std::atan2(m21, m11);

            } else {

                this->x.value_ = 0;
                this->z.value_ = std::atan2(-m12, m22);
            }

            break;

        case YZX:

            this->z.value_ = std::atan2(m21, std::sqrt(m11 * m11 + m31 * m31));

            if (std::abs(m21) < EPS) {

                this->x.value_ = std::abs(m21) < LOCK ? std::atan2(-m23, m22)
                                                     : std::atan2(m11 * m32 - m31 * m12, m11 * m33 - m31 * m13);
                this->y.value_ = std::atan2(-m31, m11);

            } else {

                this->x.value_ = 0;
                this->y.value_ = std::atan2(m13, m33);
            }

            break;

        case XZY:

            this->z.value_ = std::atan2(-m12, std::sqrt(m22 * m22 + m32 * m32));

            if (std::abs(m12) < EPS) {

                this->x.value_ = std::atan2(m32, m22);
                this->y.value_ = std::abs(m12) < LOCK ? std::atan2(m13, m11)
                                                     : std::atan2(m32 * m21 - m22 * m31, m22 * m33 - m32 * m23);

            } else {

                this->x.value_ = std::atan2(-m23, m33);
                this->y.value_ = 0;
            }

            break;
    }

    if (update) this->onChangeCallback_();

    return *this;
}

Euler& Euler::setFromQuaternion(const Quaternion& q, std::optional<RotationOrders> order, bool update) {

    Matrix4 _matrix{};
    _matrix.makeRotationFromQuaternion(q);

    return this->setFromRotationMatrix(_matrix, order, update);
}

Euler& Euler::setFromVector3(const Vector3& v, std::optional<RotationOrders> order) {

    return this->set(v.x, v.y, v.z, order);
}

Euler& Euler::_onChange(std::function<void()> callback) {

    this->onChangeCallback_ = std::move(callback);
    this->x.setCallback(this->onChangeCallback_);
    this->y.setCallback(this->onChangeCallback_);
    this->z.setCallback(this->onChangeCallback_);

    return *this;
}

bool Euler::equals(const Euler& euler) const {

    return (euler.x == this->x) && (euler.y == this->y) && (euler.z == this->z) && (euler.order_ == this->order_);
}
