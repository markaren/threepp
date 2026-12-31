// The light in a scene's fog, as the Vulkan renderer lights it: the authored colour
// times what the ambient lights, the suns and the sky send into the air, the sky low
// over the horizon in the direction looked. The sky is reduced once to a few numbers, so the
// materials need no texture for it: the fog's shader has six colours (fogAir of
// fog_pars_fragment).
//
// The same haze lies over the background, thick at the horizon and thin overhead, or
// far ground would end in a line against the sky it fades to.
//
// Core OpenGL 3.3.

#ifndef THREEPP_GLFOGLIGHT_HPP
#define THREEPP_GLFOGLIGHT_HPP

#include "threepp/cameras/Camera.hpp"
#include "threepp/constants.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/renderers/common/AirMedium.hpp"
#include "threepp/scenes/Scene.hpp"

#include <array>
#include <vector>

namespace threepp::gl {

    struct GLState;

    class GLFogLight {

    public:
        // 0: from all round. 1: the mean round the horizon. 2, 3: times the cosine
        // and sine of the azimuth (x, z). 4, 5: times those of twice it.
        using Terms = std::vector<Vector3>;

        // How the fog lies: Scene::heightFog.
        struct Layer {
            AirMedium medium;
            Vector3 topOffset;// topNoiseOffset now
        };

        // The same light from everywhere.
        [[nodiscard]] static Terms even(const Color& light);

        // From a prefiltered environment (GLPMREM's atlas). `key` changes with its
        // content: the atlas is read back only then.
        Terms sky(unsigned int atlas, unsigned int key, const Matrix3& toMap, float intensity);

        // Over the background in the bound framebuffer, in the viewport that is set,
        // before anything else is drawn.
        void hazeBackground(const Terms& air, const AirMedium& medium, Camera& camera,
                            ToneMapping toneMapping, float exposure, ColorSpace outputColorSpace, GLState& state);

        void dispose(GLState& state);

    private:
        // The atlas's strips the fog reads, at an eighth of their size
        static constexpr int kWidth = 64, kHeight = 32, kStrips = 3;
        std::array<Vector3, kWidth * kHeight * kStrips> small_{};
        unsigned int atlas_{0}, key_{0};

        [[nodiscard]] Vector3 sample(int strip, const Vector3& dir) const;

        unsigned int program_{0}, vao_{0};
        ToneMapping builtToneMapping_{ToneMapping::None};
        ColorSpace builtColorSpace_{ColorSpace::NoColorSpace};
        int air_{-1}, view_{-1}, up_{-1}, frustum_{-1}, parallel_{-1}, strength_{-1}, layer_{-1}, eyeY_{-1}, exposure_{-1};

        void build(ToneMapping toneMapping, ColorSpace outputColorSpace, GLState& state);
    };

    // What a program holds of a scene's fog, as bits: that it is there, that it is a
    // FogExp2, that Scene::heightFog lays it over the ground, and that the layer's
    // top is noisy. Its values are uniforms.
    enum FogKind : int {
        FogPresent = 1,
        FogExponential = 2,
        FogLayered = 4,
        FogNoisyTop = 8
    };
    [[nodiscard]] int fogKindOf(const Scene& scene);

}// namespace threepp::gl

#endif//THREEPP_GLFOGLIGHT_HPP
