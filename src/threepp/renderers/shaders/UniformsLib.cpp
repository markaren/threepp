
#include "threepp/renderers/shaders/UniformsLib.hpp"

using namespace threepp::shaders;

UniformsLib& UniformsLib::instance() {

    static UniformsLib instance;
    return instance;
}
