// A solid made of parts that have names, so that what comes after the sculpting knows what is what: where the mesh has to be
// finer, which bones hold which skin, and where triangles and texture are worth more.
//
//   sdf::Parts hare;
//   hare["body"].bones = {Hips, Back, Chest};
//   hare["ear"] = {.mirrored = true, .bones = {EarLeft, EarRight}, .cell = 0.1f, .detail = 2.f};
//   hare.join("body", body, {{-6.f, 3.f, -14.f}, {6.f, 16.f, 8.f}});
//   hare.join("ear", ear, {{0.f, 15.f, 4.f}, {5.f, 26.f, 9.f}}, 1.f);// runs into the body
//
//   auto skin = sdf::mesh(hare, {{-8.f, -1.f, -16.f}, {8.f, 28.f, 14.f}}, 0.4f).geometry();
//   setSkinWeights(*skin, skinWeights(*skin, *skeleton, {.parts = hare.held(*skin)}));
//   skin = thinGeometry(*skin, 0.02f, false, hare.detail(*skin));// what is left of an ear is within half of that
//   skin = unwrap(*skin, {.detail = hare.detail(*skin)}).geometry;// and gets twice as many texels to its length
//
// A shape is a function as in Sdf.hpp, with a box round it, and it is only asked about what is near that box. Several may go by
// one name: together they are the part. All of it is again such a function, for whatever takes one.

#ifndef THREEPP_SDFPARTS_HPP
#define THREEPP_SDFPARTS_HPP

#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/extras/geometry/SkinWeights.hpp"

#include <deque>
#include <string>
#include <type_traits>

namespace threepp::sdf {

    // What there is to know of a part.
    struct Part {
        // It is there once more on the other side of x = 0. Its shapes are the one where x is above 0.
        bool mirrored = false;
        // The bones that hold its skin, by their numbers in the skeleton; of a mirrored one those of both sides, and each holds
        // what is on its own. Without any it goes with what it sits on.
        std::vector<int> bones;
        // How softly those go over into each other, as SkinOptions::soft.
        float soft = 1.f;
        // Over how far its skin goes over into that of the parts round it. Below 0: as far as its shapes run into them.
        float give = -1.f;
        // How far apart the nodes of the mesh are in the boxes of its shapes, at most. 0: as everywhere else.
        float cell = 0.f;
        // How many times finer it is than the rest, in the triangles that thinning leaves and in the texture. 0: as what it
        // sits on, and that is 1 for the first.
        float detail = 0.f;
    };

    class Parts {

    public:
        // What is known of a part, to be read and changed. If there is none by that name, there is one from now on, which needs
        // to have a shape by the time it matters. It stays where it is when there are more.
        Part& operator[](const std::string& name);
        // Throws std::invalid_argument if there is none.
        [[nodiscard]] const Part& at(const std::string& name) const;
        // In the order they were first named in.
        [[nodiscard]] const std::vector<std::string>& names() const { return names_; }
        [[nodiscard]] bool empty() const { return shapes_.empty(); }

        // A box without end, for a shape that is asked about everything.
        [[nodiscard]] static Box3 everywhere();

        // Puts a shape to a part. It is all in the box, and runs into what is there already where they are less than `blend`
        // apart.
        //
        // `distance` is a float(const Vector3&), which is called from several threads at once and must not throw, or one for
        // many points at once (Distances), which is called from the calling thread only.
        template<class Distance>
        Parts& join(const std::string& part, Distance distance, const Box3& box = everywhere(), float blend = 0.f) {
            return add(part, How::Join, std::move(distance), box, blend);
        }
        // Takes a shape away from what is there already. The skin that this leaves belongs to the part.
        template<class Distance>
        Parts& cut(const std::string& part, Distance distance, const Box3& box = everywhere(), float blend = 0.f) {
            return add(part, How::Cut, std::move(distance), box, blend);
        }
        // Gives a part the skin that is inside of a shape, whose edge is `blend` wide. The solid stays as it is.
        template<class Distance>
        Parts& mark(const std::string& part, Distance distance, const Box3& box = everywhere(), float blend = 0.f) {
            return add(part, How::Mark, std::move(distance), box, blend);
        }

        // All of it as one shape: how far a point is from it.
        [[nodiscard]] float operator()(const Vector3& p) const;
        // The same for many. With this it goes wherever there is to be a Distances.
        void operator()(const Vector3* points, float* distances, std::size_t count) const;

        // How much of a part there is at each of some places on the skin, 0 to 1: all the parts together are 1.
        [[nodiscard]] std::vector<float> share(const std::string& part, const std::vector<Vector3>& points) const;
        [[nodiscard]] std::vector<float> share(const std::string& part, const BufferGeometry& skin) const;
        // How many times finer than the rest each is to be: as the part that there is most of. For thinGeometry() and unwrap().
        [[nodiscard]] std::vector<float> detail(const std::vector<Vector3>& points) const;
        [[nodiscard]] std::vector<float> detail(const BufferGeometry& skin) const;
        // Which bones hold how much of each, for SkinOptions::parts.
        [[nodiscard]] std::vector<SkinPart> held(const std::vector<Vector3>& points) const;
        [[nodiscard]] std::vector<SkinPart> held(const BufferGeometry& skin) const;

        // Where the mesh is to be finer, for MeshOptions::finer.
        [[nodiscard]] std::vector<Finer> finer() const;

    private:
        enum class How {
            Join,
            Cut,
            Mark
        };
        struct Shape {
            std::size_t part;
            How how;
            Box3 box;
            float blend;
            Distances distance;
            bool anywhere;// it may be called from any thread
        };
        std::vector<std::string> names_;
        std::deque<Part> parts_;// so that none moves when more come
        std::vector<Shape> shapes_;

        template<class Distance>
        Parts& add(const std::string& part, How how, Distance distance, const Box3& box, float blend) {
            if constexpr (std::is_invocable_r_v<float, const Distance&, const Vector3&>) {
                return add(part, how, Distances([distance = std::move(distance)](const Vector3* points, float* distances, std::size_t count) {
                    for (std::size_t i = 0; i < count; ++i) distances[i] = distance(points[i]);
                }), true, box, blend);
            } else {
                return add(part, how, Distances(std::move(distance)), false, box, blend);
            }
        }
        Parts& add(const std::string& part, How how, Distances distance, bool anywhere, const Box3& box, float blend);

        [[nodiscard]] std::size_t number(const std::string& name) const;
        void check() const;
        std::size_t bounds(const Vector3& p, float* least) const;
        void passOver(float* least, std::size_t first, float own) const;
        template<class Counts>
        [[nodiscard]] std::vector<float> shares(const std::vector<Vector3>& points, const Counts& counts) const;
    };

    // The surface of all of it. In the boxes of parts with a cell size of their own the grid is that fine.
    [[nodiscard]] Surface mesh(const Parts& parts, const Box3& box, float cell, const MeshOptions& options = {}, std::size_t batch = 400'000);

}// namespace threepp::sdf

#endif//THREEPP_SDFPARTS_HPP
