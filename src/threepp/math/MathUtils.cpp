
#include "threepp/math/MathUtils.hpp"

#include <cmath>
#include <random>
#include <array>

using namespace threepp;


std::string math::generateUUID() {

    thread_local std::random_device rd;
    thread_local std::mt19937 e2(rd());

    thread_local  std::uniform_int_distribution<int32_t> dist(0.0, 0xffffff);

    const auto d0 = dist(e2);
    const auto d1 = dist(e2);
    const auto d2 = dist(e2);
    const auto d3 = dist(e2);

    const std::array<int32_t, 16> bytes{
            d0 & 0xff, d0 >> 8 & 0xff, d0 >> 16 & 0xff, d0 >> 24 & 0xff,
            d1 & 0xff, d1 >> 8 & 0xff,
            (d1 >> 16 & 0x0f) | 0x40, d1 >> 24 & 0xff,// version 4
            (d2 & 0x3f) | 0x80, d2 >> 8 & 0xff,       // variant 1
            d2 >> 16 & 0xff, d2 >> 24 & 0xff, d3 & 0xff, d3 >> 8 & 0xff, d3 >> 16 & 0xff, d3 >> 24 & 0xff};

    // Written in place: every object, geometry and material made has one.
    constexpr char hex[] = "0123456789abcdef";
    std::string uuid(36, '-');
    size_t at = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) ++at;// a dash
        uuid[at++] = hex[bytes[i] >> 4];
        uuid[at++] = hex[bytes[i] & 0xf];
    }

    return uuid;
}

float math::euclideanModulo(float n, float m) {

    return std::fmod(((std::fmod(n, m) + m) + m), m);
}

float math::mapLinear(float x, float a1, float a2, float b1, float b2) {

    return b1 + (x - a1) * (b2 - b1) / (a2 - a1);
}

// https://www.gamedev.net/tutorials/programming/general-and-gameplay-programming/inverse-lerp-a-super-useful-yet-often-overlooked-function-r5230/
float math::inverseLerp(float x, float y, float value) {

    if (x != y) {

        return (value - x) / (y - x);

    } else {

        return 0;
    }
}

// https://en.wikipedia.org/wiki/Linear_interpolation
float math::lerp(float x, float y, float t) {

    return (1 - t) * x + t * y;
}

// http://www.rorydriscoll.com/2016/03/07/frame-rate-independent-damping-using-lerp/
float math::damp(float x, float y, float lambda, float dt) {

    return lerp(x, y, 1 - std::exp(-lambda * dt));
}

int math::randInt(int low, int high) {

    thread_local  std::random_device rd;
    thread_local std::mt19937 e2(rd());

    std::uniform_int_distribution<> dist(low, high);

    return dist(e2);
}

float math::randFloatSpread(float range) {

    return range * (0.5f - randFloat(0, 1));
}

float math::randFloat() {

    return randFloat(0, 1);
}

float math::randFloat(float min, float max) {

    thread_local std::random_device rd;
    thread_local std::mt19937 e2(rd());

    std::uniform_real_distribution<float> dist(min, max);

    return dist(e2);
}

bool math::isPowerOfTwo(int value) {

    return (value & (value - 1)) == 0 && value != 0;
}

int math::floorPowerOfTwo(float value) {

    // value = m * 2^e with m in [0.5, 1), exactly
    int e;
    std::frexp(value, &e);
    return static_cast<int>(std::ldexp(1.f, e - 1));
}

int math::ceilPowerOfTwo(float value) {

    return std::pow(2.f, std::ceil(std::log(value) / LN2));
}

bool math::compareFloats(float f1, float f2, float eps) {

    return (std::fabs(f1 - f2) <= eps * std::fmax(std::fabs(f1), std::fabs(f2)));
}
