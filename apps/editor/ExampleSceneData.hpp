// What is behind the shipped examples, one translation unit each.
//
// Internal to the examples library — ExampleScenes.hpp is what everything else
// includes. An example is either a document, as JSON that its author program
// (apps/editor/tools/*Author.cpp) wrote, or a scene that is built when it is
// opened. The registry that names them is in ExampleScenes.cpp: in a generated
// file, regenerating one example would drop the others from the menu.

#ifndef THREEPP_EDITOR_EXAMPLESCENEDATA_HPP
#define THREEPP_EDITOR_EXAMPLESCENEDATA_HPP

#include <memory>
#include <string>

namespace threepp {

    class Scene;

}

namespace threepp::editor::examples::detail {

    // ExampleSceneDroneRace.cpp: built in code, in about half a second.
    [[nodiscard]] std::shared_ptr<Scene> droneRace();

    // ExampleSceneTimberYard.cpp, from tools/TimberYardAuthor.cpp. Assembles the
    // document from the chunks compiled into the binary (MSVC refuses a single
    // string literal over 65535 bytes).
    [[nodiscard]] std::string timberYardJson();

}// namespace threepp::editor::examples::detail

#endif//THREEPP_EDITOR_EXAMPLESCENEDATA_HPP
