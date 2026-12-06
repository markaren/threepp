// LensRig — moved to src/threepp/renderers/common/LensRig.hpp (namespace
// threepp::lensrig), shared by the Vulkan and GL renderers. This header keeps
// the Vulkan sources' threepp::vulkan::lensrig spelling.

#ifndef THREEPP_VULKAN_LENS_RIG_HPP
#define THREEPP_VULKAN_LENS_RIG_HPP

#include "threepp/renderers/common/LensRig.hpp"

namespace threepp::vulkan {
    namespace lensrig = ::threepp::lensrig;
}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_LENS_RIG_HPP
