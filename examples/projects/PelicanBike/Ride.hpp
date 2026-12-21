// The ride: how fast the bicycle goes round the island and how it stands on the road. The rider pushes with a steady
// power, the hill and the air push back, and going down it stops pedalling and lets the machine run.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_RIDE_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_RIDE_HPP

#include "Bicycle.hpp"
#include "Island.hpp"

namespace pb {

    struct Ride {
        const Road& road;
        float s = 0.f, v = 4.6f;       // m along the road, m/s
        float effort = 1.f;            // 1: some 45 W, all a pelican has
        float crank = 0.35f, wheel = 0.f;// rad
        float freewheel = 0.f;         // 0 pedalling .. 1 letting it run (what the rider's body follows)
        float lean = 0.f, steer = 0.f, slope = 0.f, bump = 0.f, bumpRate = 0.f, time = 0.f;
        bool rolling = false;

        static constexpr float mass = 26.f, wheelbase = 1.02f;
        static constexpr float gear = float(Bicycle::ringTeeth) / float(Bicycle::cogTeeth);

        explicit Ride(const Road& r): road(r) {}

        void step(float dt) {
            time += dt;
            const auto a = road.at(s);
            slope = a.forward.y;
            // it lets go when the hill pulls harder than it could, and picks the pedals up again when the run is out
            if (!rolling && slope < -0.028f && v > 5.2f) rolling = true;
            else if (rolling && (slope > -0.012f && v < 6.6f)) rolling = false;
            const float want = rolling ? 1.f : 0.f;
            freewheel += (want - freewheel) * (1.f - std::exp(-dt * 1.9f));
            const float push = rolling ? 0.f : 46.f * effort / std::max(v, 1.5f);
            v += dt * (push - mass * 9.81f * (slope + 0.0045f) - 0.21f * v * v) / mass;
            v = std::clamp(v, 1.6f, 9.5f);
            const float ds = v * dt;
            s = std::fmod(s + ds, road.length);
            wheel += ds / 0.325f;
            // the cranks: with the wheel, or coasting to the nearest level and waiting there
            const float with = v / 0.325f / gear;
            if (rolling) {
                const float level = std::ceil((crank - 0.12f) / PI) * PI + 0.12f, left = level - crank;
                crank += std::min(with * dt, left * (1.f - std::exp(-dt * 3.f)) + 0.02f * dt);
                turning += (0.f - turning) * std::min(1.f, 6.f * dt);
            } else {
                turning += (1.f - turning) * std::min(1.f, 2.2f * dt);
                crank += with * turning * dt;
            }
            // leaning into the bend, and rocking a little with every stroke
            const float bend = 0.5f * (a.curve + road.at(s + 0.7f * v).curve);
            const float rock = 0.016f * turning * std::sin(crank);
            const float to = std::atan(v * v * bend / 9.81f);
            lean += (to - lean) * std::min(1.f, 2.6f * dt);
            steer = std::atan(wheelbase * a.curve) + 0.5f * rock + 0.006f * std::sin(1.3f * time) * (1.f - 0.5f * freewheel);
            shown = lean + rock + 0.006f * std::sin(0.9f * time + 1.f);
            // the road is not a table: what comes up through the tyres
            const float r = 0.0022f * fbm2(s * 1.7f, 0.5f, 4, 71) + 0.0011f * fbm2(s * 7.f, 2.5f, 3, 72);
            bumpRate = (r - bump) / std::max(dt, 1e-4f);
            bump = r;
        }

        // the bicycle's frame: its root is on the road between the wheels
        void place(Bicycle& bike) const {
            const Vector3 p0 = road.point(s), p1 = road.point(s + wheelbase);
            const Vector3 fwd = Vector3(p1 - p0).normalize();
            const Vector3 right = Vector3(-fwd.z, 0.f, fwd.x).normalize();
            const Vector3 up = Vector3(right).cross(fwd).normalize();
            const Vector3 u = up * std::cos(shown) - right * std::sin(shown), r = right * std::cos(shown) + up * std::sin(shown);
            Matrix4 m;
            m.makeBasis(fwd, u, r);
            // riding on the right
            const Vector3 at = p0 + right * 0.55f + up * (bump - 0.004f);
            m.setPosition(at);
            bike.root->position.copy(at);
            bike.root->quaternion.setFromRotationMatrix(m);
            bike.pose(crank, wheel, steer);
            bike.root->updateMatrixWorld(true);
        }

        [[nodiscard]] float cadence() const { return turning * v / 0.325f / gear * 60.f / TAU; }

    private:
        float turning = 1.f, shown = 0.f;
    };

}// namespace pb

#endif
