// A school of generated fish that swim: saithe, cod or mackerel.
//
//     auto school = School::create({.count = 80, .center = {0.f, -4.f, 0.f}});
//     scene.add(school);
//     // every frame
//     school->update(clock.getDelta(), &camera);
//
// Every fish minds those nearest to it, keeps its distance to them, goes their way at their speed, and all of them follow
// one point that wanders about the water the school keeps to. A body bends with the beat of its tail and along the turn it
// makes; the mouth breathes.
//
// The fish are drawn as a few skinned meshes, bent by the renderer, on GL and on Vulkan alike. Everything is in the
// school's own frame: move the node and the water it swims in moves along. The same parameters and the same steps in time
// give the same school.

#ifndef THREEPP_EXTRAS_FAUNA_SCHOOL_HPP
#define THREEPP_EXTRAS_FAUNA_SCHOOL_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/extras/fauna/Fish.hpp"

#include <functional>
#include <memory>

namespace threepp {

    class Camera;

}// namespace threepp

namespace threepp::fauna {

    struct SchoolParams {
        FishParams fish;           // what it is made of: `length` is their mean, `seed` the school's
        int count = 60;
        int kinds = 3;             // how many different fish are made for it, each with textures of its own
        float lengthSpread = 0.08f;// the standard deviation of their lengths, over the mean
        float spacing = 0.7f;      // from a fish to the one nearest to it, about, in lengths of a fish
        float speed = 0.f;         // they cruise at (m/s); 0: one usual for the species and the length

        Vector3 center{0.f, -4.f, 0.f};// the water it keeps to: about here,
        Vector3 reach{6.f, 1.5f, 6.f}; // and so far to each side (m)
        float surface = 0.f;           // the height none swims over (m)

        int level = 2;    // of detail, of Fish::levels
        int closeUps = 12;// how many of them, those nearest to the camera, are drawn a level finer
    };

    class School: public Object3D {

    public:
        explicit School(const SchoolParams& params);

        static std::shared_ptr<School> create(const SchoolParams& params = {});

        [[nodiscard]] const std::string& type() const override;

        // Lets them swim for `dt` seconds. Once a frame, with the camera for the finer ones close to it.
        void update(float dt, const Camera* camera = nullptr);

        // What they must not swim into: the distance from a point to the nearest of it (m), negative inside. The bottom, posts,
        // a hull. Null: nothing.
        void setSolids(std::function<float(const Vector3&)> distance);

        // Sends those within `radius` of a point off, away from it. The alarm takes a moment to reach the farther ones.
        void frighten(const Vector3& from, float radius = 4.f);

        struct Swimmer {
            Vector3 position;     // the middle of its length
            Vector3 heading;      // unit
            float speed = 0.f;    // (m/s)
            float turn = 0.f;     // to its left (rad/s)
            float length = 0.f;   // (m)
            float beat = 0.f;     // tail beats so far
            float effort = 1.f;   // how wide the tail sweeps: 1 cruising, about 0 gliding
            float fear = 0.f;     // 0 to 1
        };
        [[nodiscard]] int count() const;
        [[nodiscard]] const Swimmer& swimmer(int i) const;

        // The bones of a fish as last posed, in the school's frame: the turn, size and place that FishRig's rest gets.
        [[nodiscard]] const Matrix4& bone(int fish, int bone) const;

        [[nodiscard]] const SchoolParams& params() const;

        ~School() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_SCHOOL_HPP
