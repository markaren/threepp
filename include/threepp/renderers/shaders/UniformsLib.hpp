// https://github.com/mrdoob/three.js/blob/r129/src/renderers/shaders/UniformsLib.js

#ifndef THREEPP_UNIFORMSLIB_HPP
#define THREEPP_UNIFORMSLIB_HPP

#include "threepp/core/Uniform.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <unordered_map>

namespace threepp::shaders {

    class UniformsLib {

    public:
        UniformMap common{
                {"diffuse", Uniform(Color(0xffffff))},
                {"opacity", Uniform(1.f)},
                {"map", Uniform()},
                {"uvTransform", Uniform(Matrix3())},
                {"uv2Transform", Uniform(Matrix3())},
                {"alphaMap", Uniform()},
                // three.js r152 per-map transforms (#25721)
                {"mapTransform", Uniform(Matrix3())},
                {"alphaMapTransform", Uniform(Matrix3())}};

        UniformMap specularmap{
                {"specularMap", Uniform()},
                {"specularMapTransform", Uniform(Matrix3())}};

        UniformMap envmap{
                {"envMap", Uniform()},
                // A float, and a MULTIPLIER on the sampled direction's x, not a
                // flag: the shader does vec3( flipEnvMap * reflectVec.x, ... ).
                // The two legal values are -1 and +1.
                {"flipEnvMap", Uniform(1.f)},
                // three.js r162: world direction -> environment direction,
                // i.e. transpose(makeRotationFromEuler(rotation)). Applied
                // BEFORE the flipEnvMap x-mirror, as r162 folds it in.
                {"envMapRotation", Uniform(Matrix3())},
                {"reflectivity", Uniform(1.f)},
                {"refractionRatio", Uniform(0.98f)},
                {"maxMipLevel", Uniform(0)}};

        UniformMap aomap{
                {"aoMap", Uniform()},
                {"aoMapIntensity", Uniform(1.f)},
                {"aoMapTransform", Uniform(Matrix3())}};

        UniformMap lightmap{
                {"lightMap", Uniform()},
                {"lightMapIntensity", Uniform(1.f)},
                {"lightMapTransform", Uniform(Matrix3())}};

        UniformMap emissivemap{
                {"emissiveMap", Uniform()},
                {"emissiveMapTransform", Uniform(Matrix3())}};

        UniformMap bumpmap{
                {"bumpMap", Uniform()},
                {"bumpScale", Uniform(1.f)},
                {"bumpMapTransform", Uniform(Matrix3())}};

        UniformMap normalmap{
                {"normalMap", Uniform()},
                {"normalScale", Uniform(Vector2(1, 1))},
                {"normalMapTransform", Uniform(Matrix3())}};

        UniformMap displacementmap{
                {"displacementMap", Uniform()},
                {"displacementScale", Uniform(1.f)},
                {"displacementBias", Uniform(0.f)},
                {"displacementMapTransform", Uniform(Matrix3())}};

        UniformMap roughnessmap{
                {"roughnessMap", Uniform()},
                {"roughnessMapTransform", Uniform(Matrix3())}};

        UniformMap metalnessmap{
                {"metalnessMap", Uniform()},
                {"metalnessMapTransform", Uniform(Matrix3())}};

        UniformMap gradientmap{
                {"gradientMap", Uniform()}};

        UniformMap fog{
                {"fogDensity", Uniform(0.00025f)},
                {"fogNear", Uniform(1.f)},
                {"fogFar", Uniform(2000.f)},
                {"fogColor", Uniform(Color(0xffffff))},
                {"fogAir", Uniform(std::vector<Vector3>(6))},
                {"fogLayer", Uniform(Vector4())},
                {"fogTop", Uniform(Vector2())},
                {"fogTopOffset", Uniform(Vector3())}};

        UniformMap lights{
                {"ambientLightColor", Uniform()},
                {"lightProbe", Uniform()},
                {"directionalLights", Uniform()},
                {"directionalLightShadows", Uniform()},
                {"directionalShadowMap", Uniform()},
                {"directionalShadowMatrix", Uniform()},
                {"spotLights", Uniform()},
                {"spotLightShadows", Uniform()},
                {"spotShadowMap", Uniform()},
                {"spotShadowMatrix", Uniform()},
                {"pointLights", Uniform()},
                {"pointLightShadows", Uniform()},
                {"pointShadowMap", Uniform()},
                {"pointShadowMatrix", Uniform()},
                {"hemisphereLights", Uniform()},
                {"rectAreaLights", Uniform()},
                {"ltc_1", Uniform()},
                {"ltc_2", Uniform()},
        };

        UniformMap points{
                {"diffuse", Uniform(Color(0xffffff))},
                {"opacity", Uniform(1.f)},
                {"size", Uniform(1.f)},
                {"scale", Uniform(1.f)},
                {"map", Uniform()},
                {"alphaMap", Uniform()},
                {"uvTransform", Uniform(Matrix3())}};

        UniformMap sprite{
                {"diffuse", Uniform(Color(0xffffff))},
                {"opacity", Uniform(1.f)},
                {"center", Uniform(Vector2(0.5f, 0.5f))},
                {"rotation", Uniform(0.f)},
                {"map", Uniform()},
                {"alphaMap", Uniform()},
                {"uvTransform", Uniform(Matrix3())},
                {"mapTransform", Uniform(Matrix3())},
                {"alphaMapTransform", Uniform(Matrix3())}};

        UniformsLib(const UniformsLib&) = delete;
        void operator=(const UniformsLib&) = delete;

        // Defined in the library, so that an application and the renderer share one.
        static UniformsLib& instance();

    private:
        UniformsLib() = default;
    };

}// namespace threepp::shaders

#endif//THREEPP_UNIFORMSLIB_HPP
