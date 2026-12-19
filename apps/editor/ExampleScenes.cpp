// The scenes the editor ships, and the order File ▸ Open Example lists them in.
//
// Adding one is: its translation unit, added to apps/editor/CMakeLists.txt and
// declared in ExampleSceneData.hpp, and an entry in each of the two below. If it is
// a document, the program in tools/ that writes it goes with it.

#include "ExampleScenes.hpp"

#include "ExampleSceneData.hpp"

#include "threepp/extras/editor/SceneDocument.hpp"

#include <string>
#include <vector>

namespace threepp::editor::examples {

    const std::vector<Example>& all() {

        static const std::vector<Example> examples{
                {"drone-race", "Drone Race",
                 "fly nine gates against the clock, and then against your best lap"},
                {"timber-yard", "Timber Yard",
                 "a jointed gate, a conveyor and a breakable stop bar, run by coroutine scripts"},
        };
        return examples;
    }

    const Example* find(std::string_view slug) {

        for (const auto& example : all()) {
            if (example.slug == slug) return &example;
        }
        return nullptr;
    }

    bool open(std::string_view slug, SceneDocument& document, std::string* error) {

        if (slug == "drone-race") {
            document.openScene(detail::droneRace());
            return true;
        }
        if (slug == "timber-yard") return document.openJson(detail::timberYardJson(), error);

        if (error) *error = "there is no example named \"" + std::string(slug) + "\"";
        return false;
    }

}// namespace threepp::editor::examples
