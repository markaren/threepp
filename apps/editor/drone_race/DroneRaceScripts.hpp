// The race's scripts, from the .py files beside this one. CMake writes the
// translation unit that holds them (threepp_embed_scripts in ../CMakeLists.txt).

#ifndef THREEPP_EDITOR_DRONERACESCRIPTS_HPP
#define THREEPP_EDITOR_DRONERACESCRIPTS_HPP

namespace threepp::editor::drone_race {

    [[nodiscard]] const char* droneScript();
    [[nodiscard]] const char* gateScript();
    [[nodiscard]] const char* raceScript();

}// namespace threepp::editor::drone_race

#endif//THREEPP_EDITOR_DRONERACESCRIPTS_HPP
