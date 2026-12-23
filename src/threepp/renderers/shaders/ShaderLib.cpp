
#include "threepp/renderers/shaders/ShaderLib.hpp"
#include "threepp/renderers/shaders/ShaderChunk.hpp"
#include "threepp/renderers/shaders/UniformsLib.hpp"
#include "threepp/renderers/shaders/UniformsUtil.hpp"


using namespace threepp::shaders;

ShaderLib::ShaderLib()
    : basic({mergeUniforms({// clang-format off
                                    UniformsLib::instance().common,
                                    UniformsLib::instance().specularmap,
                                    UniformsLib::instance().envmap,
                                    UniformsLib::instance().aomap,
                                    UniformsLib::instance().lightmap,
                                    UniformsLib::instance().fog
                        }),// clang-format on

             ShaderChunk::instance().meshbasic_vert(),
             ShaderChunk::instance().meshbasic_frag()}),
      lambert{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().specularmap,
                                      UniformsLib::instance().envmap,
                                      UniformsLib::instance().aomap,
                                      UniformsLib::instance().lightmap,
                                      UniformsLib::instance().emissivemap,
                                      UniformsLib::instance().fog,
                                      UniformsLib::instance().lights,
                                      UniformMap{
                                              {"emissive", Uniform(Color(0x000000))},
                                              {"envMapIntensity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshlambert_vert(),
              ShaderChunk::instance().meshlambert_frag()},
      phong{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().specularmap,
                                      UniformsLib::instance().envmap,
                                      UniformsLib::instance().aomap,
                                      UniformsLib::instance().lightmap,
                                      UniformsLib::instance().emissivemap,
                                      UniformsLib::instance().bumpmap,
                                      UniformsLib::instance().normalmap,
                                      UniformsLib::instance().displacementmap,
                                      UniformsLib::instance().fog,
                                      UniformsLib::instance().lights,
                                      UniformMap{
                                            {"emissive", Uniform(Color(0x000000))},
                                            {"specular", Uniform(Color(0x111111))},
                                            {"shininess", Uniform(30.f)},
                                            {"envMapIntensity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshphong_vert(),
              ShaderChunk::instance().meshphong_frag()},
      standard{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().envmap,
                                      UniformsLib::instance().aomap,
                                      UniformsLib::instance().lightmap,
                                      UniformsLib::instance().emissivemap,
                                      UniformsLib::instance().bumpmap,
                                      UniformsLib::instance().normalmap,
                                      UniformsLib::instance().displacementmap,
                                      UniformsLib::instance().roughnessmap,
                                      UniformsLib::instance().metalnessmap,
                                      UniformsLib::instance().fog,
                                      UniformsLib::instance().lights,
                                      UniformMap{
                                              {"emissive", Uniform(Color(0x000000))},
                                              {"roughness", Uniform(1.f)},
                                              {"metalness", Uniform(0.f)},
                                              {"envMapIntensity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshphysical_vert(),
              ShaderChunk::instance().meshphysical_frag()},
      toon{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().aomap,
                                      UniformsLib::instance().lightmap,
                                      UniformsLib::instance().emissivemap,
                                      UniformsLib::instance().bumpmap,
                                      UniformsLib::instance().normalmap,
                                      UniformsLib::instance().displacementmap,
                                      UniformsLib::instance().gradientmap,
                                      UniformsLib::instance().fog,
                                      UniformsLib::instance().lights,
                                      UniformMap{
                                              {"emissive", Uniform(Color(0x000000))}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshtoon_vert(),
              ShaderChunk::instance().meshtoon_frag()},
      matcap{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().bumpmap,
                                      UniformsLib::instance().normalmap,
                                      UniformsLib::instance().displacementmap,
                                      UniformsLib::instance().fog,
                                      UniformMap{
                                              {"matcap", Uniform()}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshmatcap_vert(),
              ShaderChunk::instance().meshmatcap_frag()},
      points{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().points,
                                      UniformsLib::instance().fog
                              }),// clang-format on

              ShaderChunk::instance().points_vert(),
              ShaderChunk::instance().points_frag()},
      dashed{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().fog,
                                      UniformMap{
                                              {"scale", Uniform(1.f)},
                                              {"dashSize", Uniform(1.f)},
                                              {"totalSize", Uniform(2.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().linedashed_vert(),
              ShaderChunk::instance().linedashed_frag()},
      depth{
              mergeUniforms({
                      // clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().displacementmap,
                              }),// clang-format on

              ShaderChunk::instance().depth_vert(),
              ShaderChunk::instance().depth_frag()},
      normal{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().bumpmap,
                                      UniformsLib::instance().normalmap,
                                      UniformsLib::instance().displacementmap,
                                      UniformMap{
                                              {"opacity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().normal_vert(),
              ShaderChunk::instance().normal_frag()},
      sprite{
              mergeUniforms({
                      // clang-format off
                                      UniformsLib::instance().sprite,
                                      UniformsLib::instance().fog,
                              }),// clang-format on

              ShaderChunk::instance().sprite_vert(),
              ShaderChunk::instance().sprite_frag()},
      background{
              mergeUniforms({// clang-format off
                                      UniformMap{
                                              {"uvTransform", Uniform(Matrix3())},
                                              {"t2D", Uniform()},
                                              {"backgroundIntensity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().background_vert(),
              ShaderChunk::instance().background_frag()},
      cube{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().envmap,
                                      UniformMap{
                                              {"opacity", Uniform(1.f)},
                                              {"backgroundBlurriness", Uniform(0.f)},
                                              {"backgroundIntensity", Uniform(1.f)},
                                              // xyz = the camera's world forward, w = 1 under an
                                              // orthographic camera. The w=0 default leaves the
                                              // perspective path exactly as it was.
                                              {"orthoDirection", Uniform(Vector4(0.f, 0.f, -1.f, 0.f))}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().cube_vert(),
              ShaderChunk::instance().cube_frag()},
      equirect{
              mergeUniforms({// clang-format off
                                      UniformMap{
                                              {"tEquirect", Uniform()}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().equirect_vert(),
              ShaderChunk::instance().equirect_frag()},
      distanceRGBA{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().common,
                                      UniformsLib::instance().displacementmap,
                                      UniformMap{
                                              {"referencePosition", Uniform(Vector3())},
                                              {"nearDistance", Uniform(1.f)},
                                              {"farDistance", Uniform(1000.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().distanceRGBA_vert(),
              ShaderChunk::instance().distanceRGBA_frag()},
      shadow{
              mergeUniforms({// clang-format off
                                      UniformsLib::instance().lights,
                                      UniformsLib::instance().fog,
                                      UniformMap{
                                              {"color", Uniform(Color(0x00000))},
                                              {"opacity", Uniform(1.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().shadow_vert(),
              ShaderChunk::instance().shadow_frag()},
      physical{
              mergeUniforms({// clang-format off
                                      standard.uniforms,
                                      UniformMap{
                                              {"clearcoat", Uniform(0.f)},
                                              {"clearcoatMap", Uniform()}, {"clearcoatMapTransform", Uniform(Matrix3())},
                                              {"clearcoatRoughness", Uniform(0.f)},
                                              {"clearcoatRoughnessMap", Uniform()}, {"clearcoatRoughnessMapTransform", Uniform(Matrix3())},
                                              {"clearcoatNormalScale", Uniform(Vector2(1,1))},
                                              {"clearcoatNormalMap", Uniform()}, {"clearcoatNormalMapTransform", Uniform(Matrix3())},
                                              {"sheenColor", Uniform(Color(0x000000))},
                                              {"sheenRoughness", Uniform(0.f)},
                                              {"specularIntensity", Uniform(1.f)},
                                              {"specularColor", Uniform(Color(0xffffff))},
                                              {"iridescence", Uniform(0.f)},
                                              {"iridescenceIOR", Uniform(1.3f)},
                                              {"iridescenceThicknessNm", Uniform(400.f)},
                                              {"transmission", Uniform(0.f)},
                                              {"transmissionMap", Uniform()}, {"transmissionMapTransform", Uniform(Matrix3())},
                                              {"transmissionSamplerSize", Uniform(Vector2(0,0))},
                                              {"transmissionSamplerMap", Uniform()},
                                              {"thickness", Uniform(0.f)},
                                              {"thicknessMap", Uniform()}, {"thicknessMapTransform", Uniform(Matrix3())},
                                              {"attenuationDistance", Uniform(0.f)},
                                              {"attenuationColor", Uniform(Color(0x000000))},
                                              {"planarReflection", Uniform()},
                                              {"planarReflectionMatrix", Uniform(Matrix4())},
                                              {"planarReflectionDistortion", Uniform(2.f)},
                                              {"flow", Uniform(0.f)},
                                              {"flowTile", Uniform(1.f)},
                                              {"flowPeriod", Uniform(1.f)},
                                              {"flowTime", Uniform(0.f)},
                                              {"flowFoam", Uniform(1.f)},
                                              {"flowFoamAlbedo", Uniform(0.8f)},
                                              {"flowScene", Uniform()},
                                              {"flowSceneDepth", Uniform()},
                                              {"flowSceneRect", Uniform(Vector4())},
                                              {"flowSceneEncoded", Uniform(0.f)},
                                              {"flowWhite", Uniform(0.f)}
                                      }
                              }),// clang-format on

              ShaderChunk::instance().meshphysical_vert(),
              ShaderChunk::instance().meshphysical_frag()} {}

ShaderLib& ShaderLib::instance() {

    static ShaderLib instance;
    return instance;
}
