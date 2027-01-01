#include "threepp/objects/Hair.hpp"

#include "HairModel.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

using namespace threepp;
using hair::F4;
using hair::U4;

namespace {

    constexpr float kMaxStep    = 0.1f;       // s
    constexpr float kMaxSubstep = 1.f / 120.f;// s
    constexpr float kRadius     = 4.0e-5f;    // m
    constexpr int   kLock       = 260;        // strands in a lock, about

    // A matrix's upper three rows, in double: a hair is thin, and the world is large.
    using Rows = std::array<Hair::Impl::Row, 3>;

    Rows rowsOf(const Matrix4& m) {
        Rows r;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) r[i][j] = m.elements[j * 4 + i];
        }
        return r;
    }

    Rows times(const Rows& a, const Rows& b) {
        Rows r;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + (j == 3 ? a[i][3] : 0.0);
            }
        }
        return r;
    }

    Rows inverse(const Rows& m) {
        Rows       r{};
        const auto minor = [&](int i, int j) {// of the element (i, j), with its sign
            const int a = (i + 1) % 3, b = (i + 2) % 3, c = (j + 1) % 3, d = (j + 2) % 3;
            return m[a][c] * m[b][d] - m[a][d] * m[b][c];
        };
        const double det = m[0][0] * minor(0, 0) + m[0][1] * minor(0, 1) + m[0][2] * minor(0, 2);
        const double inv = det != 0.0 ? 1.0 / det : 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) r[i][j] = minor(j, i) * inv;
            r[i][3] = -(r[i][0] * m[0][3] + r[i][1] * m[1][3] + r[i][2] * m[2][3]);
        }
        return r;
    }

    std::array<double, 3> apply(const Hair::Impl::Row* m, double x, double y, double z) {
        std::array<double, 3> p{};
        for (int i = 0; i < 3; ++i) p[i] = m[i][0] * x + m[i][1] * y + m[i][2] * z + m[i][3];
        return p;
    }

    double scaleOf(const Hair::Impl::Row* m) {// the largest of its axes' lengths
        double most = 0.0;
        for (int j = 0; j < 3; ++j) most = std::max(most, std::sqrt(m[0][j] * m[0][j] + m[1][j] * m[1][j] + m[2][j] * m[2][j]));
        return most;
    }

    void expect(bool right, const char* what) {
        if (!right) throw std::invalid_argument(std::string("Hair: ") + what);
    }

    // Strands that lie together hang together: each takes after the nearest of a few, by its middle
    std::vector<float> stiffnesses(const std::vector<F4>& rest, int points, int count) {
        std::mt19937                    rng(9);
        std::normal_distribution<float> lock(0.f, 0.22f), alone(0.f, 0.05f);
        const int                       locks = std::max(std::min(count, 8), count / kLock);
        const auto                      middle = [&](int i) { return rest[static_cast<std::size_t>(i) * points + points / 2]; };
        std::vector<F4>                 heads(locks);// the strands are in no order, so the first of them lie everywhere
        for (int l = 0; l < locks; ++l) {
            heads[l]    = middle(l);
            heads[l][3] = lock(rng);
        }
        std::vector<float> own(count);
        for (auto& v : own) v = alone(rng);
        ThreadPool::shared().parallelFor(0, count, [&](int i) {
            const auto p    = middle(i);
            float      best = std::numeric_limits<float>::max(), with = 0.f;
            for (const auto& h : heads) {
                const float x = p[0] - h[0], y = p[1] - h[1], z = p[2] - h[2], d = x * x + y * y + z * z;
                if (d < best) best = d, with = h[3];
            }
            own[i] = std::clamp(std::exp(own[i] + with), 0.6f, 1.6f);
        });
        return own;
    }

    std::shared_ptr<const hair::Model> modelOf(const Hair::Strands& s, std::vector<int>& order) {

        expect(s.points >= 2, "a strand needs two points or more");
        const auto per = static_cast<std::size_t>(s.points);
        expect(!s.positions.empty() && s.positions.size() % (3 * per) == 0, "positions must hold 3 floats for each point of every strand");
        const std::size_t total = s.positions.size() / 3, count = total / per;
        expect(total <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 12), "too many points");
        expect(s.normals.empty() || s.normals.size() == 3 * total, "normals must be as long as positions");
        expect(s.colors.empty() || s.colors.size() == 3 * total, "colors must be as long as positions");
        expect(s.radii.empty() || s.radii.size() == count, "radii must hold one float for each strand");
        expect(s.skinIndex.size() == s.skinWeight.size() && (s.skinIndex.empty() || s.skinIndex.size() == 4 * total),
               "skinIndex and skinWeight must hold 4 values for each point");

        auto model    = std::make_shared<hair::Model>();
        auto& m       = *model;
        m.points      = s.points;
        m.count       = static_cast<int>(count);

        // In no order: the first so many of them are as good a choice as any
        std::mt19937 rng(3);
        order.resize(count);
        std::iota(order.begin(), order.end(), 0);
        for (std::size_t i = count; i > 1; --i) std::swap(order[i - 1], order[rng() % i]);

        double middle[3]{};
        if (s.normals.empty()) {
            for (std::size_t i = 0; i < count; ++i) {
                for (int k = 0; k < 3; ++k) middle[k] += s.positions[3 * per * i + k] / static_cast<double>(count);
            }
        }

        m.rest.resize(total);
        m.skin.resize(total);
        m.threads.resize(count);
        for (std::size_t to = 0; to < count; ++to) {
            const auto from = static_cast<std::size_t>(order[to]);
            for (std::size_t k = 0; k < per; ++k) {
                const std::size_t a = from * per + k, b = to * per + k;
                const float*      p = &s.positions[3 * a];
                float             n[3];
                for (int j = 0; j < 3; ++j) n[j] = s.normals.empty() ? p[j] - static_cast<float>(middle[j]) : s.normals[3 * a + j];
                m.rest[b] = {p[0], p[1], p[2], std::bit_cast<float>(hair::packNormal(n[0], n[1], n[2]))};

                std::uint32_t bone[4]{}, weight[4]{65535u, 0u, 0u, 0u};
                if (!s.skinIndex.empty()) {
                    float sum = 0.f;
                    for (int j = 0; j < 4; ++j) sum += std::max(s.skinWeight[4 * a + j], 0.f);
                    for (int j = 0; j < 4 && sum > 0.f; ++j) {
                        weight[j] = static_cast<std::uint32_t>(std::max(s.skinWeight[4 * a + j], 0.f) / sum * 65535.f + 0.5f);
                        bone[j]   = weight[j] > 0u ? s.skinIndex[4 * a + j] : 0u;
                        m.bones   = std::max(m.bones, static_cast<int>(bone[j]) + 1);
                    }
                }
                m.skin[b] = {bone[0] | bone[1] << 16, bone[2] | bone[3] << 16, weight[0] | weight[1] << 16, weight[2] | weight[3] << 16};
            }
        }

        std::normal_distribution<float> turned(0.f, 1.f);
        const auto                      own = stiffnesses(m.rest, m.points, m.count);
        std::vector<float>              radii(count);
        for (std::size_t i = 0; i < count; ++i) {
            radii[i]     = s.radii.empty() ? kRadius : std::max(s.radii[order[i]], 0.f);
            m.threads[i] = {radii[i], std::clamp(turned(rng), -2.f, 2.f), own[i], 0.f};
        }
        const auto thick = radii.begin() + static_cast<std::ptrdiff_t>((count - 1) * 98 / 100);
        std::nth_element(radii.begin(), thick, radii.end());
        m.thickest = *thick;

        // What each bone carries, for most of its weight
        std::vector<Box3> boxes(static_cast<std::size_t>(m.bones));
        for (std::size_t n = 0; n < total; ++n) {
            const auto& w     = m.skin[n];
            const std::uint32_t weight[4]{w[2] & 0xffffu, w[2] >> 16, w[3] & 0xffffu, w[3] >> 16};
            const std::uint32_t bone[4]{w[0] & 0xffffu, w[0] >> 16, w[1] & 0xffffu, w[1] >> 16};
            boxes[bone[std::max_element(weight, weight + 4) - weight]].expandByPoint({m.rest[n][0], m.rest[n][1], m.rest[n][2]});
        }
        for (int b = 0; b < m.bones; ++b) {
            if (boxes[b].isEmpty()) continue;
            const auto c = boxes[b].getCenter(), size = boxes[b].getSize();
            m.patches.push_back({b, {c.x, c.y, c.z}, 0.5f * size.length()});
        }
        return model;
    }

    // Two vertices a point, side by side, and two triangles between one point and the next
    std::shared_ptr<BufferGeometry> ribbons(const hair::Model& m, const Hair::Strands& s, const std::vector<int>& order) {
        const auto  per = static_cast<std::size_t>(m.points), total = m.rest.size();
        std::vector<float>        position(total * 6), normal(total * 6, 0.f), uv(total * 4), color(s.colors.empty() ? 0 : total * 6);
        std::vector<unsigned int> index;
        index.reserve(total * 6);
        for (std::size_t n = 0; n < total; ++n) {
            const std::size_t k = n % per, a = static_cast<std::size_t>(order[n / per]) * per + k;
            for (std::size_t side = 0; side < 2; ++side) {
                const std::size_t v = 2 * n + side;
                for (std::size_t j = 0; j < 3; ++j) {
                    position[3 * v + j] = m.rest[n][j];
                    if (!color.empty()) color[3 * v + j] = s.colors[3 * a + j];
                }
                normal[3 * v + 1] = 1.f;
                uv[2 * v]         = static_cast<float>(side);
                uv[2 * v + 1]     = 1.f - static_cast<float>(k) / static_cast<float>(per - 1);// MaterialWithHair: the root at high v
            }
            if (k + 1 < per) {
                const auto i = static_cast<unsigned int>(2 * n);
                index.insert(index.end(), {i, i + 1, i + 2, i + 2, i + 1, i + 3});
            }
        }
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        if (!color.empty()) geometry->setAttribute("color", FloatBufferAttribute::create(color, 3));
        geometry->setIndex(index);
        for (const auto* name : {"position", "normal"}) geometry->getAttribute(name)->setUsage(DrawUsage::Dynamic);
        return geometry;
    }

}// namespace

std::uint32_t hair::packNormal(float x, float y, float z) {
    const float sum = std::abs(x) + std::abs(y) + std::abs(z);
    if (!(sum > 0.f)) return packNormal(0.f, 1.f, 0.f);
    x /= sum, y /= sum, z /= sum;
    if (z < 0.f) {
        const float a = (1.f - std::abs(y)) * (x >= 0.f ? 1.f : -1.f), b = (1.f - std::abs(x)) * (y >= 0.f ? 1.f : -1.f);
        x = a, y = b;
    }
    const auto snorm = [](float v) { return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(std::lround(std::clamp(v, -1.f, 1.f) * 32767.f)))); };
    return snorm(x) | snorm(y) << 16;
}

// The kernel on the CPU, over the thread pool
struct hair::Cpu {

    // ---- the little of GLSL that it uses
    struct vec3 {
        float x = 0.f, y = 0.f, z = 0.f;
        vec3() = default;
        vec3(float x, float y, float z): x(x), y(y), z(z) {}
        vec3 operator+(const vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
        vec3 operator-(const vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
        vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    };
    struct vec4 {
        float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
        vec4() = default;
        vec4(float x, float y, float z, float w): x(x), y(y), z(z), w(w) {}
        vec4(const F4& v): x(v[0]), y(v[1]), z(v[2]), w(v[3]) {}
        vec4 operator+(const vec4& b) const { return {x + b.x, y + b.y, z + b.z, w + b.w}; }
        vec4 operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
    };
    static float min(float a, float b) { return a < b ? a : b; }
    static float max(float a, float b) { return a > b ? a : b; }
    static float clamp(float v, float lo, float hi) { return min(max(v, lo), hi); }
    static float sqrt(float v) { return std::sqrt(v); }
    static float exp(float v) { return std::exp(v); }
    static float sin(float v) { return std::sin(v); }
    static float dot(const vec3& a, const vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    static float dot(const vec4& a, const vec4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
    static float length(const vec3& v) { return std::sqrt(dot(v, v)); }
    static vec3  cross(const vec3& a, const vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    static float smoothstep(float a, float b, float v) {
        const float t = clamp((v - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    // The frame, its rows as the kernel's vectors
    struct View: Frame {
        explicit View(const Frame& f): Frame(f), eye(f.eye) {
            for (int r = 0; r < 3; ++r) local[r] = f.local[r], across[r] = f.across[r];
        }
        vec4 eye, local[3], across[3];
    };

    const Model&      model;
    std::vector<vec3> own;// three a point: off, speed, lead
    View              F{Frame{}};
    const F4 *        now = nullptr, *was = nullptr, *ball = nullptr;
    float *           place = nullptr, *turned = nullptr;

    explicit Cpu(const Model& model): model(model), own(model.rest.size() * 3) {}

    [[nodiscard]] vec3 hrRest(int n) const { return {model.rest[n][0], model.rest[n][1], model.rest[n][2]}; }
    [[nodiscard]] vec3 hrNormal(int n) const {
        const auto  bits = std::bit_cast<std::uint32_t>(model.rest[n][3]);
        const auto  part = [](std::uint32_t v) { return max(static_cast<float>(static_cast<std::int16_t>(v & 0xffffu)) / 32767.f, -1.f); };
        const float x = part(bits), y = part(bits >> 16);
        vec3        v(x, y, 1.f - std::abs(x) - std::abs(y));
        const float t = max(-v.z, 0.f);
        v.x += v.x >= 0.f ? -t : t;
        v.y += v.y >= 0.f ? -t : t;
        return v * (1.f / length(v));
    }
    [[nodiscard]] int hrBone(int n, int j) const {
        const auto two = model.skin[n][j >> 1];
        return static_cast<int>((j & 1) == 0 ? two & 0xffffu : two >> 16);
    }
    [[nodiscard]] float hrWeight(int n, int j) const {
        const auto two = model.skin[n][2 + (j >> 1)];
        return static_cast<float>((j & 1) == 0 ? two & 0xffffu : two >> 16) * (1.f / 65535.f);
    }
    [[nodiscard]] vec4 hrNow(int b, int r) const { return now[3 * b + r]; }
    [[nodiscard]] vec4 hrWas(int b, int r) const { return was[3 * b + r]; }
    [[nodiscard]] vec4 hrThread(int i) const { return model.threads[i]; }
    [[nodiscard]] vec4 hrBall(int j) const { return ball[j]; }
    [[nodiscard]] vec3 hrOff(int n) const { return own[3 * static_cast<std::size_t>(n)]; }
    [[nodiscard]] vec3 hrSpeed(int n) const { return own[3 * static_cast<std::size_t>(n) + 1]; }
    [[nodiscard]] vec3 hrLead(int n) const { return own[3 * static_cast<std::size_t>(n) + 2]; }
    void hrKeep(int n, const vec3& off, const vec3& speed, const vec3& lead) {
        vec3* to = &own[3 * static_cast<std::size_t>(n)];
        to[0] = off, to[1] = speed, to[2] = lead;
    }
    void hrPut(int v, const vec3& p, const vec3& n) {
        float *a = place + 3 * static_cast<std::size_t>(v), *b = turned + 3 * static_cast<std::size_t>(v);
        a[0] = p.x, a[1] = p.y, a[2] = p.z;
        b[0] = n.x, b[1] = n.y, b[2] = n.z;
    }

#include "threepp/renderers/vulkan/shaders/hair_kernel.h"
};

Hair::Impl::Impl()  = default;
Hair::Impl::~Impl() = default;

void Hair::Impl::readBones(const Hair& hair) {

    now.resize(static_cast<std::size_t>(model->bones) * 3);
    const auto bind = rowsOf(bindMatrix);
    for (int b = 0; b < model->bones; ++b) {
        Rows m;
        if (skeleton && b < static_cast<int>(skeleton->bones.size()) && skeleton->bones[b]) {
            m = times(times(rowsOf(*skeleton->bones[b]->matrixWorld), rowsOf(skeleton->boneInverses[b])), bind);
        } else {
            m = rowsOf(*hair.matrixWorld);
        }
        std::copy(m.begin(), m.end(), now.begin() + 3 * b);
    }
}

void Hair::Impl::look(Hair& hair, const Camera& camera, float pixels) {

    readBones(hair);
    const auto& m = camera.matrixWorld->elements;
    const auto& p = camera.projectionMatrix.elements;
    eyeIsPoint    = p[15] == 0.f;
    eye           = eyeIsPoint ? std::array<double, 3>{m[12], m[13], m[14]} : std::array<double, 3>{m[8], m[9], m[10]};
    pixel         = p[5] != 0.f && pixels > 0.f ? 2.f / (std::abs(p[5]) * pixels) : 0.f;

    // As many as are drawn of the nearest and thickest of them (hrRibbon)
    double nearest = eyeIsPoint ? 1e9 : 1.0, scale = 0.0;
    for (const auto& patch : model->patches) {
        const auto*  bone = &now[static_cast<std::size_t>(patch.bone) * 3];
        const double size = scaleOf(bone);
        scale             = std::max(scale, size);
        if (!eyeIsPoint) continue;
        const auto c = apply(bone, patch.center[0], patch.center[1], patch.center[2]);
        nearest      = std::min(nearest, std::hypot(c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]) - patch.radius * size);
    }
    nearest            = std::max(nearest, 0.05);
    const double least = hair.params.leastPixels * pixel * nearest * 0.5;
    const double want  = least > 0.0 ? 1.12 * model->thickest * scale * hair.params.width / least + 0.02 : 1.0;
    const double count = model->count;
    // Not another number every frame: each change builds the draws and the ray tracing anew
    if (live == 0 || want * count > live || want * count < 0.85 * live) {
        live = std::clamp(static_cast<int>(std::min(want * 1.06, 1.0) * count), std::min(64, model->count), model->count);
    }
    const int drawn = live * (model->points - 1) * 6;
    auto&     geometry = *hair.geometry();
    if (geometry.drawRange.start != 0 || geometry.drawRange.count != drawn) geometry.setDrawRange(0, drawn);
}

void Hair::Impl::take(const Hair& hair) {

    if (now.empty()) readBones(hair);
    if (live == 0) live = model->count;
    const auto& p = hair.params;
    const auto  bones = static_cast<std::size_t>(model->bones);

    // An origin that goes with the hair
    const auto& patch  = model->patches.front();
    const auto  origin = apply(&now[static_cast<std::size_t>(patch.bone) * 3], patch.center[0], patch.center[1], patch.center[2]);
    const auto  from   = [&](const Row& row, int r) {
        return F4{static_cast<float>(row[0]), static_cast<float>(row[1]), static_cast<float>(row[2]), static_cast<float>(row[3] - origin[r])};
    };

    if (restart || was.size() != now.size()) {
        was   = now;
        awake = 0;
    }
    restart = false;

    auto& f  = frame;
    f        = {};
    f.dt     = std::min(std::exchange(due, 0.f), kMaxStep);
    f.steps  = p.reach > 0.f && f.dt > 0.f ? static_cast<std::int32_t>(std::ceil(f.dt / kMaxSubstep - 1e-4f)) : 0;
    clock    = std::fmod(clock + f.dt, 3600.0);
    f.time   = static_cast<float>(clock);
    f.root   = p.rootStiffness;
    f.tip    = p.tipStiffness;
    f.press  = p.press;
    f.reach  = p.reach;
    f.damping = p.damping;
    f.breeze = p.breeze;
    f.width  = p.width;
    f.least  = p.leastPixels;
    f.spread = p.spread;
    f.pixel  = pixel;
    f.points = model->points;
    f.count  = model->count;
    f.awake  = awake;
    f.scale  = static_cast<float>(scaleOf(&now[static_cast<std::size_t>(patch.bone) * 3]));
    for (int i = 0; i < 3; ++i) f.eye[i] = static_cast<float>(eye[i] - (eyeIsPoint ? origin[i] : 0.0));
    f.eye[3] = eyeIsPoint ? 1.f : 0.f;
    if (!eyeIsPoint) {
        const float l = std::hypot(f.eye[0], f.eye[1], f.eye[2]);
        for (int i = 0; i < 3 && l > 0.f; ++i) f.eye[i] /= l;
    }
    const auto world = rowsOf(*hair.matrixWorld);
    const auto back  = inverse(world);
    for (int i = 0; i < 3; ++i) {
        f.local[i]  = {static_cast<float>(back[i][0]), static_cast<float>(back[i][1]), static_cast<float>(back[i][2]),
                       static_cast<float>(back[i][0] * origin[0] + back[i][1] * origin[1] + back[i][2] * origin[2] + back[i][3])};
        f.across[i] = {static_cast<float>(world[0][i]), static_cast<float>(world[1][i]), static_cast<float>(world[2][i]), 0.f};
    }

    rows.clear();
    rows.reserve(bones * 6 + hair.balls.size());
    for (std::size_t r = 0; r < bones * 3; ++r) rows.push_back(from(now[r], static_cast<int>(r % 3)));
    for (std::size_t r = 0; r < bones * 3; ++r) rows.push_back(from(was[r], static_cast<int>(r % 3)));
    for (const auto& ball : hair.balls) {
        const bool on   = skeleton && ball.bone >= 0 && ball.bone < static_cast<int>(skeleton->bones.size()) && skeleton->bones[ball.bone];
        const auto m    = on ? rowsOf(*skeleton->bones[ball.bone]->matrixWorld) : world;
        const auto c    = apply(m.data(), ball.center.x, ball.center.y, ball.center.z);
        rows.push_back({static_cast<float>(c[0] - origin[0]), static_cast<float>(c[1] - origin[1]), static_cast<float>(c[2] - origin[2]),
                        static_cast<float>(ball.radius * scaleOf(m.data()))});
    }
    f.balls = static_cast<std::int32_t>(hair.balls.size());

    if (f.steps > 0) {
        was   = now;
        awake = live;
    } else if (f.reach > 0.f) {
        awake = std::min(awake, live);
    }
}

std::shared_ptr<Hair> Hair::create(const Strands& strands, const std::shared_ptr<Material>& material) {

    return create(strands, material, Params{});
}

std::shared_ptr<Hair> Hair::create(const Strands& strands, const std::shared_ptr<Material>& material, const Params& params) {

    return std::make_shared<Hair>(strands, material, params);
}

Hair::Hair(const Strands& strands, const std::shared_ptr<Material>& material, const Params& params)
    : Mesh(BufferGeometry::create(), material ? material : strandMaterial()), params(params), pimpl_(std::make_shared<Impl>()) {

    std::vector<int> order;
    pimpl_->model = modelOf(strands, order);
    setGeometry(ribbons(*pimpl_->model, strands, order));
    if (!material) this->material()->vertexColors = !strands.colors.empty();
    frustumCulled = false;// it is where its bones are
    receiveShadow = true;
}

Hair::Hair(const Hair& source, int): Mesh(source.geometry(), source.material()), params(source.params), pimpl_(std::make_shared<Impl>()) {

    pimpl_->model = source.pimpl_->model;
    frustumCulled = false;
}

Hair::~Hair() = default;

std::shared_ptr<MeshPhysicalMaterial> Hair::strandMaterial() {

    auto m               = MeshPhysicalMaterial::create();
    m->color             = Color(1.f, 1.f, 1.f);
    m->vertexColors      = true;
    m->roughness         = 0.38f;
    m->metalness         = 0.f;
    m->specularIntensity = 0.35f;
    m->hair              = 0.85f;
    m->side              = Side::Double;
    return m;
}

const std::string& Hair::type() const {

    static const std::string name = "Hair";
    return name;
}

void Hair::bind(const std::shared_ptr<Skeleton>& skeleton, const Matrix4& bindMatrix) {

    if (skeleton) {
        expect(pimpl_->model->bones <= static_cast<int>(skeleton->bones.size()), "skinIndex names bones that the skeleton does not have");
        expect(skeleton->boneInverses.size() >= skeleton->bones.size(), "the skeleton has no bind pose");
    }
    pimpl_->skeleton   = skeleton;
    pimpl_->bindMatrix = bindMatrix;
    pimpl_->now.clear();
    pimpl_->restart = true;
}

void Hair::step(float dt) {
    if (dt > 0.f) pimpl_->due = std::min(pimpl_->due + dt, kMaxStep);
}

void Hair::reset() { pimpl_->restart = true; }

void Hair::solve(const Camera& camera, float pixels) {

    auto& m = *pimpl_;
    m.look(*this, camera, pixels);
    m.take(*this);
    if (!m.cpu) m.cpu = std::make_unique<hair::Cpu>(*m.model);
    auto& cpu = *m.cpu;
    cpu.F     = hair::Cpu::View(m.frame);
    cpu.now   = m.rows.data();
    cpu.was   = cpu.now + m.model->bones * 3;
    cpu.ball  = cpu.was + m.model->bones * 3;

    auto& g      = *geometry();
    auto* place  = g.getAttribute<float>("position");
    auto* normal = g.getAttribute<float>("normal");
    cpu.place    = place->array().data();
    cpu.turned   = normal->array().data();
    ThreadPool::shared().parallelFor(0, m.live, [&](int i) { cpu.hrStrand(i); });
    for (auto* a : {place, normal}) {
        a->updateRange = {0, m.live * m.model->points * 6};
        a->needsUpdate();
    }
}

std::size_t Hair::strandCount() const { return static_cast<std::size_t>(pimpl_->model->count); }

std::size_t Hair::drawnCount() const { return static_cast<std::size_t>(pimpl_->live); }

int Hair::pointCount() const { return pimpl_->model->points; }

void Hair::copy(const Object3D& source, bool recursive) {

    Mesh::copy(source, recursive);
    if (const auto* other = source.as<Hair>()) {
        params             = other->params;
        balls              = other->balls;
        auto fresh         = std::make_shared<Impl>();
        fresh->model       = other->pimpl_->model;
        fresh->skeleton    = other->pimpl_->skeleton;
        fresh->bindMatrix  = other->pimpl_->bindMatrix;
        pimpl_             = std::move(fresh);
        setGeometry(other->geometry()->clone());// it is written to
    }
}

std::shared_ptr<Object3D> Hair::createDefault() {

    return std::shared_ptr<Hair>(new Hair(*this, 0));
}
