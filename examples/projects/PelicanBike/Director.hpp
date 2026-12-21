// Where the camera is. Every view is given in the bicycle's own frame (ahead, up, to the right; metres from the rear
// wheel's foot), so it reads the same anywhere on the road. Left alone the director cuts from shot to shot, each with a
// slow move of its own; a hand on the mouse takes over and rides along.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_DIRECTOR_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_DIRECTOR_HPP

#include "Island.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"

#include <map>
#include <string>

namespace pb {

    struct View {
        Vector3 eye, target;
        float fov;
    };

    inline const std::map<std::string, View>& views() {
        static const std::map<std::string, View> v{
                {"side", {{0.5f, 0.95f, 3.7f}, {0.5f, 0.80f, 0.f}, 34.f}},
                {"hero", {{2.7f, 0.80f, 2.5f}, {0.42f, 0.88f, 0.f}, 36.f}},
                {"heroleft", {{2.7f, 0.80f, -2.5f}, {0.42f, 0.88f, 0.f}, 36.f}},
                {"front", {{4.0f, 1.05f, 0.9f}, {0.4f, 0.92f, 0.f}, 30.f}},
                {"wide", {{5.6f, 1.7f, 4.6f}, {0.2f, 1.0f, -0.4f}, 46.f}},
                {"wideleft", {{5.6f, 1.7f, -4.6f}, {0.2f, 1.0f, 0.4f}, 46.f}},
                {"behind", {{-3.6f, 1.65f, 0.9f}, {1.2f, 1.05f, 0.f}, 50.f}},
                {"high", {{-6.5f, 5.2f, 3.5f}, {2.0f, 0.4f, -0.5f}, 48.f}},
                {"head", {{1.7f, 1.50f, 1.25f}, {0.62f, 1.33f, 0.f}, 26.f}},
                {"face", {{1.36f, 1.42f, 0.95f}, {0.66f, 1.31f, 0.02f}, 20.f}},
                {"faceleft", {{1.36f, 1.42f, -0.95f}, {0.66f, 1.31f, -0.02f}, 20.f}},
                {"basket", {{1.55f, 1.62f, 0.85f}, {0.78f, 1.0f, 0.0f}, 28.f}},
                {"wing", {{0.2f, 1.05f, 2.1f}, {0.15f, 0.90f, 0.f}, 32.f}},
                {"wings", {{3.1f, 2.25f, 2.3f}, {0.1f, 0.95f, 0.f}, 46.f}},
                {"wingsbehind", {{-3.2f, 2.0f, 0.6f}, {0.6f, 1.05f, 0.f}, 52.f}},
                {"legs", {{1.25f, 0.5f, 1.7f}, {0.38f, 0.45f, 0.1f}, 30.f}},
                {"chain", {{0.5f, 0.38f, 1.1f}, {0.25f, 0.3f, 0.05f}, 32.f}},
                {"rear", {{-1.7f, 1.0f, 1.5f}, {0.25f, 0.85f, 0.f}, 38.f}},
                {"low", {{-0.7f, 0.30f, 2.1f}, {0.6f, 0.85f, 0.f}, 44.f}},
        };
        return v;
    }

    struct Director {
        struct Shot {
            View from, to;
            float seconds;
            int when = 0;// 0 any time, 1 only while it lets the machine run, 2 only while it pedals
        };
        const Island& land;
        std::vector<Shot> shots{
                {{{3.4f, 0.75f, 2.9f}, {0.45f, 0.92f, 0.f}, 34.f}, {{2.4f, 0.95f, 2.6f}, {0.45f, 0.95f, 0.f}, 34.f}, 9.f, 2},
                {{{1.55f, 1.40f, -1.15f}, {0.62f, 1.30f, 0.f}, 24.f}, {{1.75f, 1.46f, -0.75f}, {0.62f, 1.31f, 0.f}, 24.f}, 7.f, 2},
                {{{-5.5f, 3.4f, 3.0f}, {2.5f, 0.7f, -0.3f}, 48.f}, {{-3.4f, 1.6f, 1.2f}, {1.6f, 1.0f, 0.f}, 48.f}, 9.f},
                {{{0.95f, 0.34f, 1.75f}, {0.40f, 0.42f, 0.f}, 34.f}, {{0.35f, 0.42f, 1.65f}, {0.30f, 0.46f, 0.f}, 34.f}, 6.f, 2},
                {{{6.2f, 0.55f, -2.6f}, {0.3f, 1.05f, 0.f}, 32.f}, {{4.0f, 0.60f, -2.2f}, {0.3f, 1.0f, 0.f}, 34.f}, 8.f},
                {{{1.35f, 1.78f, 0.55f}, {0.80f, 1.0f, 0.f}, 34.f}, {{1.50f, 1.55f, -0.35f}, {0.76f, 1.04f, 0.f}, 32.f}, 6.f, 2},
                {{{4.6f, 1.15f, 2.6f}, {0.3f, 1.15f, 0.f}, 46.f}, {{3.4f, 1.5f, 1.0f}, {0.3f, 1.15f, 0.f}, 48.f}, 7.f, 1},
                {{{-3.4f, 2.1f, -1.4f}, {1.0f, 1.0f, 0.f}, 54.f}, {{-2.8f, 1.5f, 1.4f}, {1.0f, 1.05f, 0.f}, 54.f}, 7.f, 1},
                {{{0.6f, 1.0f, 4.4f}, {0.5f, 0.90f, 0.f}, 34.f}, {{1.1f, 0.9f, 4.0f}, {0.5f, 0.90f, 0.f}, 34.f}, 8.f},
        };
        // the film: one climb and the run down after it, from 190 m on, where it lets go 13.5 s later
        std::vector<Shot> film{
                {{{13.f, 3.4f, -7.5f}, {0.3f, 1.3f, 0.f}, 34.f}, {{6.8f, 1.9f, -5.0f}, {0.3f, 1.15f, 0.f}, 32.f}, 4.8f},
                {{{3.4f, 0.70f, -2.9f}, {0.45f, 0.92f, 0.f}, 34.f}, {{2.5f, 0.95f, -2.6f}, {0.45f, 0.95f, 0.f}, 34.f}, 3.4f},
                {{{0.95f, 0.36f, -1.85f}, {0.40f, 0.44f, 0.f}, 34.f}, {{0.35f, 0.44f, -1.75f}, {0.30f, 0.48f, 0.f}, 34.f}, 2.3f},
                {{{1.15f, 1.78f, -1.66f}, {0.80f, 1.20f, 0.f}, 18.f}, {{0.95f, 1.74f, -1.72f}, {0.79f, 1.21f, 0.f}, 18.f}, 2.8f},
                {{{-3.3f, 2.7f, -1.3f}, {1.0f, 0.95f, 0.f}, 50.f}, {{-2.7f, 2.0f, 0.9f}, {1.0f, 1.0f, 0.f}, 50.f}, 5.0f},
                {{{0.9f, 0.85f, -3.5f}, {0.25f, 1.05f, 0.f}, 46.f}, {{0.1f, 1.25f, -3.7f}, {0.15f, 1.05f, 0.f}, 46.f}, 3.6f},
                {{{-3.4f, 2.3f, -1.4f}, {1.4f, 1.0f, 0.f}, 46.f}, {{-5.2f, 3.5f, -2.0f}, {1.8f, 0.9f, 0.f}, 46.f}, 3.4f},
                {{{2.5f, 1.70f, -1.35f}, {0.2f, 1.12f, 0.f}, 46.f}, {{4.7f, 2.3f, -2.4f}, {0.2f, 1.15f, 0.f}, 40.f}, 7.5f}};
        bool filming = false;
        [[nodiscard]] float filmSeconds() const {
            float s = 0.f;
            for (const auto& q : film) s += q.seconds;
            return s;
        }

        bool on = true;
        int shot = 0;
        float t = 0.f;

        explicit Director(const Island& l): land(l) {}

        // the frame the views are given in: on the road, level across it
        [[nodiscard]] Matrix4 frame(float s) const {
            const Vector3 p = land.road.point(s), f = Vector3(land.road.point(s + 2.2f) - land.road.point(s - 1.2f)).normalize();
            const Vector3 r = Vector3(-f.z, 0.f, f.x).normalize(), u = Vector3(r).cross(f).normalize();
            Matrix4 m;
            m.makeBasis(f, u, r);
            m.setPosition(p + r * 0.55f);
            return m;
        }

        // the distance to what the view looks at
        float take(PerspectiveCamera& camera, const View& v, float s, Vector3* target = nullptr) const {
            const Matrix4 m = frame(s);
            Vector3 eye = Vector3(v.eye).applyMatrix4(m);
            const Vector3 at = Vector3(v.target).applyMatrix4(m);
            // never in the ground, nor in the grass
            eye.y = std::max(eye.y, land.height(eye.x, eye.z) + 0.30f);
            camera.position.copy(eye);
            if (camera.fov != v.fov) {
                camera.fov = v.fov;
                camera.updateProjectionMatrix();
            }
            camera.lookAt(at);
            if (target) *target = at;
            return eye.distanceTo(at);
        }

        // true on a cut
        bool step(float dt, bool freewheeling) {
            t += dt;
            if (filming) {
                if (t < film[shot].seconds || shot + 1 == int(film.size())) return false;
                t -= film[shot++].seconds;
                return true;
            }
            const auto fits = [&](const Shot& q) { return q.when == 0 || (q.when == 1) == freewheeling; };
            if (t < shots[shot].seconds && (t < 2.5f || fits(shots[shot]))) return false;
            t = 0.f;
            for (std::size_t k = 0; k < shots.size(); ++k) {
                shot = (shot + 1) % int(shots.size());
                if (fits(shots[shot])) break;
            }
            return true;
        }

        [[nodiscard]] View now() const {
            const Shot& q = filming ? film[shot] : shots[shot];
            const float u = clamp01(t / q.seconds), e = mill::lerpf(u, u * u * (3.f - 2.f * u), 0.5f);
            return {lerp3(q.from.eye, q.to.eye, e), lerp3(q.from.target, q.to.target, e), mill::lerpf(q.from.fov, q.to.fov, e)};
        }
    };

}// namespace pb

#endif
