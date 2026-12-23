// Sawn softwood, for the pallets and the fences: its colour, what paint leaves of it, and its relief.

#ifndef THREEPP_INDUSTRIAL_WOODWORK_HPP
#define THREEPP_INDUSTRIAL_WOODWORK_HPP

#include "threepp/textures/DataTexture.hpp"

#include <memory>

namespace threepp::industrial::build {

    // Growth rings that wander and part round knots, short fibres, and the marks of the saw across them.
    // Near white: the boards' own colour is in their vertices. One repeat covers kWoodLength metres along
    // the grain (u) and kWoodWidth across it (v).
    std::shared_ptr<DataTexture> woodTexture();
    constexpr float kWoodLength = 0.8f, kWoodWidth = 0.2f;

    // Better boards, planed and longer in the grain, with fewer knots and those unlike each other: bare,
    // under paint, and their relief as a normal map.
    std::shared_ptr<DataTexture> boardTexture();
    std::shared_ptr<DataTexture> paintedBoardTexture();
    std::shared_ptr<DataTexture> boardNormals();
    constexpr float kBoardLength = 1.6f, kBoardWidth = 0.4f;

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_WOODWORK_HPP
