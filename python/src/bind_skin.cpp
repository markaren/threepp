// Skin weights: how much each vertex of a mesh follows each bone (extras/geometry/SkinWeights.hpp).
#include "bindings.hpp"
#include "float_arrays.hpp"
#include "named_parts.hpp"

#include <pybind11/stl.h>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/SkinWeights.hpp"
#include "threepp/objects/Skeleton.hpp"

#include <array>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace threepp;
namespace py = pybind11;

namespace {

    using Named = threepp_py::NamedBone;
    using Place = std::variant<Vector3, std::array<float, 3>>;// tp.Vector3, or three numbers

    std::size_t vertices(const BufferGeometry& geometry) {
        const auto* position = geometry.getAttribute("position");
        return position ? static_cast<std::size_t>(position->count()) : 0;
    }

}// namespace

namespace threepp_py {

    void init_skin(py::module_& m) {

        m.def(
                "skin_weights", [](const BufferGeometry& geometry, const Skeleton& skeleton, const std::map<Named, Place>& ends, const std::vector<Named>& leave_out, const std::optional<py::array_t<bool, py::array::c_style | py::array::forcecast>>& allow, float soft, const std::optional<std::shared_ptr<NamedParts>>& parts) {
                    SkinOptions options;
                    options.soft = soft;
                    for (const auto& [bone, end] : ends) {
                        const auto* xyz = std::get_if<std::array<float, 3>>(&end);
                        options.ends[numberOf(skeleton, bone)] = xyz ? Vector3((*xyz)[0], (*xyz)[1], (*xyz)[2]) : std::get<Vector3>(end);
                    }
                    for (const auto& bone : leave_out) options.leaveOut.push_back(numberOf(skeleton, bone));
                    const std::size_t rows = vertices(geometry), bones = skeleton.bones.size();
                    if (allow) {
                        if (allow->ndim() != 2 || static_cast<std::size_t>(allow->shape(0)) != rows || static_cast<std::size_t>(allow->shape(1)) != bones)
                            throw py::value_error("skin_weights: allow must have a row for each of the " + std::to_string(rows) + " vertices and a column for each of the " + std::to_string(bones) + " bones");
                        options.allow.assign(allow->data(), allow->data() + allow->size());
                    }
                    const sdf::Parts* pieces = parts ? &(*parts)->now(&skeleton) : nullptr;
                    SkinWeights weights;
                    {
                        py::gil_scoped_release release;
                        if (pieces) options.parts = pieces->held(geometry);
                        if (pieces && options.parts.empty()) throw py::value_error("skin_weights: none of the parts has any bones");
                        weights = skinWeights(geometry, skeleton, options);
                    }
                    return handedOver<float>(std::move(weights.values), {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(bones)});
                },
                py::arg("geometry"), py::arg("skeleton"), py::arg("ends") = std::map<Named, Place>{}, py::arg("leave_out") = std::vector<Named>{}, py::arg("allow") = py::none(), py::arg("soft") = 1.f, py::arg("parts") = py::none(), "How much each vertex of a mesh follows each bone of a skeleton, which is what lets a figure bend: (V, B) float32, "
                                                                                                                                                                                                         "each row adding up to 1.\n\n"
                                                                                                                                                                                                         "    w = tp.skin_weights(geometry, skeleton)\n"
                                                                                                                                                                                                         "    w[ear] = w[ear] * .5 + only_the_ear * .5       # change them as you like\n"
                                                                                                                                                                                                         "    tp.set_skin_weights(geometry, w)\n"
                                                                                                                                                                                                         "    figure = tp.SkinnedMesh(geometry, material)\n"
                                                                                                                                                                                                         "    figure.bind(skeleton, tp.Matrix4())\n\n"
                                                                                                                                                                                                         "The skeleton is taken as it was bound, and the geometry as standing in the same place. Each vertex is held by the "
                                                                                                                                                                                                         "nearest bone it can see from inside the body, so nothing reaches across a gap, from one finger to the next or from "
                                                                                                                                                                                                         "a hand to the hip beside it. A thin arm holds little of the thick chest it hangs by, and a head goes with its bone as "
                                                                                                                                                                                                         "one thing. Then the bones go over into each other about as softly as the limb is thick, or `soft` times that.\n\n"
                                                                                                                                                                                                         "A bone runs to every joint that comes next, and the last one of a limb as far as the limb goes. `ends` says where "
                                                                                                                                                                                                         "one ends instead, as {\"head\": (0, 1.8, 0)}: bones go by name or number. `leave_out` are bones that hold nothing, "
                                                                                                                                                                                                         "because you give them a share yourself afterwards. A jaw is best done so: its joint is in the middle of the head, and by "
                                                                                                                                                                                                         "itself it would take half the face along. A root that stands on the floor is left out without being asked. `allow` is a "
                                                                                                                                                                                                         "(V, B) array that says which bones may hold which vertices, if the shape alone does not. A vertex that none may hold "
                                                                                                                                                                                                         "follows those round it.\n\n"
                                                                                                                                                                                                         "`parts` are the sdf.Parts that the figure is made of, where they are known: each is held by its own bones as if there "
                                                                                                                                                                                                         "were no others, and where two of them meet, the one goes over into the other as their shapes do. A belly does not go "
                                                                                                                                                                                                         "along with the leg beside it, however near that is. Bones that no part has hold nothing, and one that is left out "
                                                                                                                                                                                                         "still holds a part that names it.");

        m.def(
                "set_skin_weights", [](BufferGeometry& geometry, const py::object& weights) {
                    const Floats w = floatsOf(weights);
                    if (w.ndim() != 2) throw py::value_error("set_skin_weights: the weights must be a (V, B) array");
                    SkinWeights all;
                    all.bones = static_cast<int>(w.shape(1));
                    all.values.assign(w.data(), w.data() + w.size());
                    py::gil_scoped_release release;
                    setSkinWeights(geometry, all);
                },
                py::arg("geometry"), py::arg("weights"), "Gives a geometry its skinIndex and skinWeight from (V, B) weights, one column for each bone of the skeleton: the four "
                                                         "strongest of each vertex, adding up to 1. What the fifth has is taken off them all, so that nothing jumps where one "
                                                         "bone takes over from another.");

        m.def(
                "get_skin_weights", [](const BufferGeometry& geometry, int bones) {
                    auto weights = getSkinWeights(geometry, bones);
                    return handedOver<float>(std::move(weights.values), {static_cast<py::ssize_t>(vertices(geometry)), static_cast<py::ssize_t>(bones)});
                },
                py::arg("geometry"), py::arg("bones"), "The skinIndex and skinWeight of a geometry as (V, B) weights, for a skeleton of so many bones.");

        m.def(
                "carry_weights", [](const BufferGeometry& skin, BufferGeometry& to, float reach, const std::optional<py::object>& from) {
                    CarryOptions options;
                    options.reach = reach;
                    if (from && !from->is_none()) options.from = pointsOf(*from, "carry_weights: from_points");
                    py::gil_scoped_release release;
                    carryWeights(skin, to, options);
                },
                py::arg("skin"), py::arg("to"), py::arg("reach") = 0.f, py::arg("from_points") = py::none(), "Gives another geometry, standing in the same place, the skinIndex and skinWeight that `skin` has where it is "
                                                                                                             "nearest: a lighter version of the same figure, its clothes, its hair. What lies on the skin moves with it, and what "
                                                                                                             "hangs loose moves the more evenly the further off it is. A sleeve goes by the arm in it and not by the body beside "
                                                                                                             "it.\n\n"
                                                                                                             "What is further from the skin than `reach` goes only by the rest of its own surface, as the hem of a stiff coat does "
                                                                                                             "by the coat; 0 is no limit. `from_points` gives each vertex a place to take its weights from instead of its own: with "
                                                                                                             "its root for each vertex of a hair, the hair stays as stiff as it is.");
    }

}// namespace threepp_py
