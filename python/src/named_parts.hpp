// sdf::Parts as Python has them: their shapes are Python functions, and the bones of a part go by name or number. Which number
// a name is, is known once there is a skeleton.
#ifndef THREEPP_PY_NAMED_PARTS_HPP
#define THREEPP_PY_NAMED_PARTS_HPP

#include "float_arrays.hpp"

#include "threepp/extras/geometry/SdfParts.hpp"
#include "threepp/objects/Skeleton.hpp"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace threepp_py {

    using NamedBone = std::variant<int, std::string>;

    inline int numberOf(const threepp::Skeleton& skeleton, const NamedBone& bone) {
        if (const auto* number = std::get_if<int>(&bone)) return *number;
        const auto& name = std::get<std::string>(bone);
        for (std::size_t b = 0; b < skeleton.bones.size(); ++b)
            if (skeleton.bones[b] && skeleton.bones[b]->name == name) return static_cast<int>(b);
        throw py::value_error("skin_weights: there is no bone called " + name);
    }

    struct NamedPart {
        bool mirrored = false;
        std::vector<NamedBone> bones;
        float soft = 1.f, give = -1.f, cell = 0.f, detail = 0.f;
    };

    class NamedParts {

    public:
        // Python may keep it and change it later.
        std::shared_ptr<NamedPart> at(const std::string& name) {
            parts_[name];
            auto& part = known_[name];
            if (!part) part = std::make_shared<NamedPart>();
            return part;
        }
        void set(const std::string& name, std::shared_ptr<NamedPart> part) {
            parts_[name];
            known_[name] = std::move(part);
        }
        [[nodiscard]] const std::vector<std::string>& names() const { return parts_.names(); }

        enum class How {
            Join,
            Cut,
            Mark
        };
        void add(How how, const std::string& name, py::function distance, const threepp::Box3& box, float blend) {
            at(name);
            // Held where C++ copies it without the GIL.
            const std::shared_ptr<py::function> kept(new py::function(std::move(distance)), [](const py::function* f) {
                py::gil_scoped_acquire gil;
                delete f;
            });
            threepp::sdf::Distances ask = [kept, who = "sdf.Parts: a shape of '" + name + "'"](const threepp::Vector3* points, float* to, std::size_t count) {
                distancesOf(*kept, who)(points, to, count);
            };
            if (how == How::Join) parts_.join(name, std::move(ask), box, blend);
            else if (how == How::Cut)
                parts_.cut(name, std::move(ask), box, blend);
            else
                parts_.mark(name, std::move(ask), box, blend);
        }

        // With all that is said of each part by now; their bones only with a skeleton. To be called with the GIL.
        const threepp::sdf::Parts& now(const threepp::Skeleton* skeleton = nullptr) {
            for (const auto& [name, known] : known_) {
                auto& part = parts_[name];
                part = {known->mirrored, {}, known->soft, known->give, known->cell, known->detail};
                if (!skeleton) continue;
                for (const auto& bone : known->bones) part.bones.push_back(numberOf(*skeleton, bone));
            }
            return parts_;
        }

    private:
        threepp::sdf::Parts parts_;
        std::map<std::string, std::shared_ptr<NamedPart>> known_;
    };

}// namespace threepp_py

#endif//THREEPP_PY_NAMED_PARTS_HPP
