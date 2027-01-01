set(publicHeaderDir ${PROJECT_SOURCE_DIR}/include)

set(publicHeaders

        "threepp/constants.hpp"
        "threepp/threepp.hpp"

        "threepp/animation/AnimationAction.hpp"
        "threepp/animation/AnimationClip.hpp"
        "threepp/animation/AnimationMixer.hpp"
        "threepp/animation/AnimationUtils.hpp"
        "threepp/animation/KeyframeTrack.hpp"

        "threepp/animation/tracks/VectorKeyframeTrack.hpp"
        "threepp/animation/tracks/QuaternionKeyframeTrack.hpp"

        "threepp/canvas/Canvas.hpp"
        "threepp/canvas/EglContext.hpp"
        "threepp/canvas/Monitor.hpp"
        "threepp/canvas/WindowSize.hpp"

        "threepp/controls/DragControls.hpp"
        "threepp/controls/FlyControls.hpp"
        "threepp/controls/OrbitControls.hpp"
        "threepp/controls/TrackballControls.hpp"
        "threepp/controls/TransformControls.hpp"

        "threepp/core/Assert.hpp"
        "threepp/core/AttributeView.hpp"
        "threepp/core/BufferAttribute.hpp"
        "threepp/core/BufferGeometry.hpp"
        "threepp/core/Clock.hpp"
        "threepp/core/EventDispatcher.hpp"
        "threepp/core/Face3.hpp"
        "threepp/core/Layers.hpp"
        "threepp/core/misc.hpp"
        "threepp/core/InterleavedBuffer.hpp"
        "threepp/core/InterleavedBufferAttribute.hpp"
        "threepp/core/Object3D.hpp"
        "threepp/core/ObjectRef.hpp"
        "threepp/core/Raycaster.hpp"
        "threepp/core/Shader.hpp"
        "threepp/core/Uniform.hpp"

        "threepp/plot/Colormap.hpp"
        "threepp/plot/Data.hpp"
        "threepp/plot/Figure.hpp"
        "threepp/plot/plot.hpp"
        "threepp/plot/Theme.hpp"
        "threepp/plot/View.hpp"

        "threepp/ui/Binding.hpp"
        "threepp/ui/Dock.hpp"
        "threepp/ui/Document.hpp"
        "threepp/ui/DrawList.hpp"
        "threepp/ui/Element.hpp"
        "threepp/ui/FontFace.hpp"
        "threepp/ui/List.hpp"
        "threepp/ui/Markup.hpp"
        "threepp/ui/Menu.hpp"
        "threepp/ui/RendererSettings.hpp"
        "threepp/ui/Style.hpp"
        "threepp/ui/Surface.hpp"
        "threepp/ui/Svg.hpp"
        "threepp/ui/FileDialog.hpp"
        "threepp/ui/Table.hpp"
        "threepp/ui/TextArea.hpp"
        "threepp/ui/TextInput.hpp"
        "threepp/ui/ui.hpp"
        "threepp/ui/Widgets.hpp"

        "threepp/cameras/Camera.hpp"
        "threepp/cameras/CubeCamera.hpp"
        "threepp/cameras/PerspectiveCamera.hpp"
        "threepp/cameras/OrthographicCamera.hpp"
        "threepp/cameras/StereoCamera.hpp"

        "threepp/extras/ShapeUtils.hpp"
        "threepp/extras/environments/RoomEnvironment.hpp"
        "threepp/extras/core/Curve.hpp"
        "threepp/extras/core/CurvePath.hpp"
        "threepp/extras/core/Font.hpp"
        "threepp/extras/core/Interpolations.hpp"
        "threepp/extras/core/Path.hpp"
        "threepp/extras/core/Shape.hpp"
        "threepp/extras/core/ShapePath.hpp"
        "threepp/extras/character/CharacterController.hpp"
        "threepp/extras/character/HumanoidAnimator.hpp"
        "threepp/extras/character/HumanoidGesture.hpp"
        "threepp/extras/character/HumanoidModel.hpp"
        "threepp/extras/character/HumanoidRig.hpp"
        "threepp/extras/conveyor/ConveyorGeometry.hpp"
        "threepp/extras/effects/FireEffect.hpp"
        "threepp/extras/fauna/Butterflies.hpp"
        "threepp/extras/fauna/Butterfly.hpp"
        "threepp/extras/fauna/Deer.hpp"
        "threepp/extras/fauna/Dipper.hpp"
        "threepp/extras/fauna/Eagle.hpp"
        "threepp/extras/fauna/Fish.hpp"
        "threepp/extras/fauna/Gull.hpp"
        "threepp/extras/fauna/School.hpp"
        "threepp/extras/fauna/SoftFish.hpp"
        "threepp/extras/fauna/Squirrel.hpp"
        "threepp/extras/industrial/FactoryHall.hpp"
        "threepp/extras/industrial/GuardRail.hpp"
        "threepp/extras/industrial/Ladder.hpp"
        "threepp/extras/industrial/Pallet.hpp"
        "threepp/extras/industrial/PalletRack.hpp"
        "threepp/extras/industrial/SafetyFence.hpp"
        "threepp/extras/industrial/Warehouse.hpp"
        "threepp/extras/marine/VesselWash.hpp"
        "threepp/extras/terrain/Corridors.hpp"
        "threepp/extras/terrain/Fence.hpp"
        "threepp/extras/terrain/GroundGrain.hpp"
        "threepp/extras/terrain/Land.hpp"
        "threepp/extras/terrain/OnLand.hpp"
        "threepp/extras/terrain/Rock.hpp"
        "threepp/extras/terrain/Tunnel.hpp"
        "threepp/extras/vegetation/TreeGenerator.hpp"
        "threepp/extras/vegetation/BarkRelief.hpp"
        "threepp/extras/vegetation/DeadWood.hpp"
        "threepp/extras/vegetation/ForestLitter.hpp"
        "threepp/extras/vegetation/ForestPlan.hpp"
        "threepp/extras/vegetation/LooseLitter.hpp"
        "threepp/extras/vegetation/ScatterField.hpp"
        "threepp/extras/vegetation/WildPlants.hpp"
        "threepp/extras/vehicle/Buggy.hpp"
        "threepp/extras/vehicle/BuggyDrive.hpp"
        "threepp/extras/vehicle/BuggyDust.hpp"
        "threepp/extras/vehicle/BuggyDynamics.hpp"
        "threepp/extras/vehicle/DrivenBuggy.hpp"
        "threepp/extras/vehicle/ReachTruck.hpp"
        "threepp/extras/vehicle/ReachTruckPilot.hpp"
        "threepp/extras/curves/CatmullRomCurve3.hpp"
        "threepp/extras/curves/CubicBezierCurve.hpp"
        "threepp/extras/curves/CubicBezierCurve3.hpp"
        "threepp/extras/curves/EllipseCurve.hpp"
        "threepp/extras/curves/LineCurve.hpp"
        "threepp/extras/curves/SplineCurve.hpp"
        "threepp/extras/curves/QuadraticBezierCurve.hpp"
        "threepp/extras/curves/QuadraticBezierCurve3.hpp"
        "threepp/extras/imgui/ImguiContext.hpp"

        "threepp/input/InputLayer.hpp"
        "threepp/input/KeyListener.hpp"
        "threepp/input/MouseListener.hpp"
        "threepp/input/PeripheralsEventSource.hpp"

        "threepp/geometries/geometries.hpp"
        "threepp/geometries/BoxGeometry.hpp"
        "threepp/geometries/CapsuleGeometry.hpp"
        "threepp/geometries/CircleGeometry.hpp"
        "threepp/geometries/ConeGeometry.hpp"
        "threepp/geometries/ConvexGeometry.hpp"
        "threepp/geometries/CylinderGeometry.hpp"
        "threepp/geometries/DecalGeometry.hpp"
        "threepp/geometries/EdgesGeometry.hpp"
        "threepp/geometries/ExtrudeGeometry.hpp"
        "threepp/geometries/ExtrudeTextGeometry.hpp"
        "threepp/geometries/IcosahedronGeometry.hpp"
        "threepp/geometries/LatheGeometry.hpp"
        "threepp/geometries/OctahedronGeometry.hpp"
        "threepp/geometries/PlaneGeometry.hpp"
        "threepp/geometries/PolyhedronGeometry.hpp"
        "threepp/geometries/RingGeometry.hpp"
        "threepp/geometries/RoundedBoxGeometry.hpp"
        "threepp/geometries/ShapeGeometry.hpp"
        "threepp/geometries/SphereGeometry.hpp"
        "threepp/geometries/TextGeometry.hpp"
        "threepp/geometries/TorusGeometry.hpp"
        "threepp/geometries/TorusKnotGeometry.hpp"
        "threepp/geometries/TubeGeometry.hpp"
        "threepp/geometries/WireframeGeometry.hpp"

        "threepp/helpers/helpers.hpp"
        "threepp/helpers/AxesHelper.hpp"
        "threepp/helpers/ArrowHelper.hpp"
        "threepp/helpers/Box3Helper.hpp"
        "threepp/helpers/BoxHelper.hpp"
        "threepp/helpers/CameraHelper.hpp"
        "threepp/helpers/CameraSensor.hpp"
        "threepp/helpers/DepthSensor.hpp"
        "threepp/helpers/EventCameraSensor.hpp"
        "threepp/helpers/LidarModel.hpp"
        "threepp/helpers/SonarModel.hpp"
        "threepp/helpers/EchoSynthesis.hpp"
        "threepp/helpers/ImagingSonarModel.hpp"
        "threepp/helpers/MarineRadarModel.hpp"
        "threepp/helpers/LidarSensor.hpp"
        "threepp/helpers/LidarTypes.hpp"
        "threepp/helpers/LidarWaveform.hpp"
        "threepp/helpers/DirectionalLightHelper.hpp"
        "threepp/helpers/GridHelper.hpp"
        "threepp/helpers/HemisphereLightHelper.hpp"
        "threepp/helpers/PlaneHelper.hpp"
        "threepp/helpers/PointLightHelper.hpp"
        "threepp/helpers/PolarGridHelper.hpp"
        "threepp/helpers/SkeletonHelper.hpp"
        "threepp/helpers/SpotLightHelper.hpp"

        "threepp/loaders/AsyncGroup.hpp"
        "threepp/loaders/loaders.hpp"
        "threepp/loaders/CubeTextureLoader.hpp"
        "threepp/loaders/ColladaLoader.hpp"
        "threepp/loaders/DDSLoader.hpp"
        "threepp/loaders/EXRLoader.hpp"
        "threepp/loaders/FontLoader.hpp"
        "threepp/loaders/GLTFLoader.hpp"
        "threepp/loaders/MaterialVariants.hpp"
        "threepp/loaders/MTLLoader.hpp"
        "threepp/loaders/ImageLoader.hpp"
        "threepp/loaders/RGBELoader.hpp"
        "threepp/loaders/ModelLoader.hpp"
        "threepp/loaders/ObjectExporter.hpp"
        "threepp/loaders/ObjectLoader.hpp"
        "threepp/loaders/OBJLoader.hpp"
        "threepp/loaders/STLLoader.hpp"
        "threepp/loaders/SogLoader.hpp"
        "threepp/loaders/SplatLoader.hpp"
        "threepp/loaders/SVGLoader.hpp"
        "threepp/loaders/TextureLoader.hpp"
        "threepp/loaders/URDFLoader.hpp"
        "threepp/loaders/Xacro.hpp"

        "threepp/materials/LineDashedMaterial.hpp"
        "threepp/materials/Material.hpp"
        "threepp/materials/MeshBasicMaterial.hpp"
        "threepp/materials/MeshDepthMaterial.hpp"
        "threepp/materials/MeshLambertMaterial.hpp"
        "threepp/materials/MeshNormalMaterial.hpp"
        "threepp/materials/MeshPhongMaterial.hpp"
        "threepp/materials/MeshPhysicalMaterial.hpp"
        "threepp/materials/MeshStandardMaterial.hpp"
        "threepp/materials/MeshToonMaterial.hpp"
        "threepp/materials/PointsMaterial.hpp"
        "threepp/materials/RawShaderMaterial.hpp"
        "threepp/materials/ShaderMaterial.hpp"
        "threepp/materials/ShadowMaterial.hpp"
        "threepp/materials/SpriteMaterial.hpp"
        "threepp/materials/interfaces.hpp"

        "threepp/math/Box2.hpp"
        "threepp/math/Box3.hpp"
        "threepp/math/Capsule.hpp"
        "threepp/math/Color.hpp"
        "threepp/math/Cylindrical.hpp"
        "threepp/math/Euler.hpp"
        "threepp/math/float_view.hpp"
        "threepp/math/Frustum.hpp"
        "threepp/math/ImprovedNoise.hpp"
        "threepp/math/Interpolant.hpp"
        "threepp/math/Line3.hpp"
        "threepp/math/Lut.hpp"
        "threepp/math/MathUtils.hpp"
        "threepp/math/Matrix3.hpp"
        "threepp/math/Matrix4.hpp"
        "threepp/math/Plane.hpp"
        "threepp/math/Ray.hpp"
        "threepp/math/Sphere.hpp"
        "threepp/math/Spherical.hpp"
        "threepp/math/SphericalHarmonics3.hpp"
        "threepp/math/Triangle.hpp"
        "threepp/math/Vector2.hpp"
        "threepp/math/Vector3.hpp"
        "threepp/math/Vector4.hpp"
        "threepp/math/Quaternion.hpp"

        "threepp/objects/Bone.hpp"
        "threepp/objects/DisplacedMesh.hpp"
        "threepp/objects/Group.hpp"
        "threepp/objects/InstancedMesh.hpp"
        "threepp/objects/Line.hpp"
        "threepp/objects/LineLoop.hpp"
        "threepp/objects/LineSegments.hpp"
        "threepp/objects/LOD.hpp"
        "threepp/objects/Mesh.hpp"
        "threepp/objects/ObjectWithMaterials.hpp"
        "threepp/objects/ObjectWithMorphTargetInfluences.hpp"
        "threepp/objects/Ocean.hpp"
        "threepp/objects/ParticleSprites.hpp"
        "threepp/objects/Plot.hpp"
        "threepp/objects/Sky.hpp"
        "threepp/objects/Skeleton.hpp"
        "threepp/objects/SkinnedMesh.hpp"
        "threepp/objects/Sprite.hpp"
        "threepp/objects/Points.hpp"
        "threepp/objects/Reflector.hpp"
        "threepp/objects/Text.hpp"
        "threepp/objects/TextOverlay.hpp"
        "threepp/objects/Windscreen.hpp"
        "threepp/objects/TextSprite.hpp"
        "threepp/objects/Water.hpp"
        "threepp/objects/GrassMesh.hpp"
        "threepp/objects/Hair.hpp"
        "threepp/objects/ParticleField.hpp"
        "threepp/objects/River.hpp"
        "threepp/objects/SoftMesh.hpp"
        "threepp/objects/SplatCloud.hpp"

        "threepp/splats/PointSurface.hpp"
        "threepp/splats/SplatData.hpp"
        "threepp/splats/SplatLod.hpp"
        "threepp/splats/SplatSH.hpp"

        "threepp/textures/CubeTexture.hpp"
        "threepp/textures/DataTexture.hpp"
        "threepp/textures/DataTexture3D.hpp"
        "threepp/textures/DepthTexture.hpp"
        "threepp/textures/FramebufferTexture.hpp"
        "threepp/textures/Image.hpp"
        "threepp/textures/Texture.hpp"

        "threepp/utils/BufferGeometryUtils.hpp"
        "threepp/utils/BVH.hpp"
        "threepp/utils/ClusterBuilder.hpp"
        "threepp/utils/ImageUtils.hpp"
        "threepp/utils/Log.hpp"
        "threepp/utils/PathText.hpp"
        "threepp/utils/StringUtils.hpp"
        "threepp/utils/TaskManager.hpp"
        "threepp/utils/WebDownload.hpp"
        "threepp/utils/WebUpload.hpp"
        "threepp/utils/ZipReader.hpp"
        "threepp/utils/ZipWriter.hpp"

        "threepp/lights/lights.hpp"
        "threepp/lights/Light.hpp"
        "threepp/lights/LightProbe.hpp"
        "threepp/lights/AmbientLight.hpp"
        "threepp/lights/DirectionalLight.hpp"
        "threepp/lights/DirectionalLightShadow.hpp"
        "threepp/lights/HemisphereLight.hpp"
        "threepp/lights/LightShadow.hpp"
        "threepp/lights/PointLight.hpp"
        "threepp/lights/PointLightShadow.hpp"
        "threepp/lights/RectAreaLight.hpp"
        "threepp/lights/RectAreaLightUniformsLib.hpp"
        "threepp/lights/SpotLight.hpp"
        "threepp/lights/SpotLightShadow.hpp"

        "threepp/renderers/Renderer.hpp"
        "threepp/renderers/GLRenderer.hpp"
        "threepp/renderers/RenderTarget.hpp"
        "threepp/renderers/PlanarReflection.hpp"
        "threepp/renderers/GLRenderTarget.hpp"

        "threepp/renderers/gl/GLInfo.hpp"
        "threepp/renderers/gl/GLShadowMap.hpp"
        "threepp/renderers/gl/GLState.hpp"
        "threepp/renderers/gl/PMREMGenerator.hpp"

        "threepp/renderers/shaders/ShaderChunk.hpp"
        "threepp/renderers/shaders/ShaderLib.hpp"
        "threepp/renderers/shaders/UniformsLib.hpp"

        "threepp/postprocessing/postprocessing.hpp"
        "threepp/postprocessing/BokehPass.hpp"
        "threepp/postprocessing/ClearPass.hpp"
        "threepp/postprocessing/EffectComposer.hpp"
        "threepp/postprocessing/FXAAPass.hpp"
        "threepp/postprocessing/GTAOPass.hpp"
        "threepp/postprocessing/GodRaysPass.hpp"
        "threepp/postprocessing/MaskPass.hpp"
        "threepp/postprocessing/OutlinePass.hpp"
        "threepp/postprocessing/OutputPass.hpp"
        "threepp/postprocessing/Pass.hpp"
        "threepp/postprocessing/RenderPass.hpp"
        "threepp/postprocessing/SSAARenderPass.hpp"
        "threepp/postprocessing/SavePass.hpp"
        "threepp/postprocessing/ShaderPass.hpp"
        "threepp/postprocessing/TexturePass.hpp"
        "threepp/postprocessing/UnrealBloomPass.hpp"
        "threepp/postprocessing/shaders/BokehShader.hpp"
        "threepp/postprocessing/shaders/CopyShader.hpp"
        "threepp/postprocessing/shaders/FXAAShader.hpp"
        "threepp/postprocessing/shaders/GTAOShader.hpp"
        "threepp/postprocessing/shaders/GodRaysShader.hpp"
        "threepp/postprocessing/shaders/LuminosityHighPassShader.hpp"
        "threepp/postprocessing/shaders/PoissonDenoiseShader.hpp"

)

set(publicHeadersFull)
foreach (header IN LISTS publicHeaders)
    list(APPEND publicHeadersFull "${publicHeaderDir}/${header}")
endforeach ()

set(privateHeaders

        "threepp/animation/PropertyBinding.hpp"
        "threepp/animation/PropertyMixer.hpp"

        "threepp/materials/MeshDistanceMaterial.hpp"

        "threepp/renderers/GLCubeRenderTarget.hpp"

        "threepp/renderers/common/AirMedium.hpp"
        "threepp/renderers/common/EnvSunExtract.hpp"
        "threepp/renderers/common/Lights.hpp"
        "threepp/renderers/common/RenderLists.hpp"
        "threepp/renderers/common/RenderStates.hpp"
        "threepp/renderers/common/RendererCapabilities.hpp"
        "threepp/renderers/common/ShadowConfig.hpp"
        "threepp/renderers/common/WhiteBalance.hpp"

        "threepp/renderers/gl/Buffer.hpp"
        "threepp/renderers/gl/GLAttributes.hpp"
        "threepp/renderers/gl/GLBackground.hpp"
        "threepp/renderers/gl/GLBindingStates.hpp"
        "threepp/renderers/gl/GLBufferRenderer.hpp"
        "threepp/renderers/gl/GLCapabilities.hpp"
        "threepp/renderers/gl/GLCubeMaps.hpp"
        "threepp/renderers/gl/GLClipping.hpp"
        "threepp/renderers/gl/GLGeometries.hpp"
        "threepp/renderers/gl/GLMaterials.hpp"
        "threepp/renderers/gl/GLMorphTargets.hpp"
        "threepp/renderers/gl/GLObjects.hpp"
        "threepp/renderers/gl/GLOcean.hpp"
        "threepp/renderers/gl/GLFogLight.hpp"
        "threepp/renderers/gl/GLHdrFrame.hpp"
        "threepp/renderers/gl/GLUiPass.hpp"
        "threepp/plot/ColormapData.hpp"
        "threepp/plot/Internal.hpp"
        "threepp/plot/Marks.hpp"
        "threepp/plot/ViewImpl.hpp"

        "threepp/ui/Layout.hpp"
        "threepp/renderers/gl/GLParticleField.hpp"
        "threepp/renderers/gl/GLParticleVolumes.hpp"
        "threepp/renderers/gl/GLPMREM.hpp"
        "threepp/renderers/gl/GLProperties.hpp"
        "threepp/renderers/gl/GLProgram.hpp"
        "threepp/renderers/gl/GLPrograms.hpp"
        "threepp/renderers/gl/GLRenderLists.hpp"
        "threepp/renderers/gl/GLTextures.hpp"
        "threepp/renderers/gl/GLUniforms.hpp"
        "threepp/renderers/gl/GLUtils.hpp"
        "threepp/renderers/gl/ProgramParameters.hpp"
        "threepp/renderers/gl/UniformUtils.hpp"

        "threepp/utils/Base64.hpp"
        "threepp/utils/RegexUtil.hpp"
        "threepp/utils/FileLock.hpp"
        "threepp/utils/SystemMemory.hpp"
        "threepp/utils/TriangleIntersect.hpp"
        "threepp/utils/NumberText.hpp"
        "threepp/utils/ZipCrc.hpp"
        "threepp/utils/ZipName.hpp"

        "threepp/loaders/HdrTexture.hpp"
        "threepp/loaders/NumberText.hpp"
        "threepp/loaders/ObjectJsonConstants.hpp"
        "threepp/loaders/ObjectJsonParse.hpp"
        "threepp/loaders/UriText.hpp"
        "threepp/loaders/gltf/GLTFParser.hpp"

        "threepp/loaders/exr/PizDecode.hpp"
        "threepp/loaders/tiff/TiffDecode.hpp"

        "threepp/loaders/xacro/Diagnostics.hpp"
        "threepp/loaders/xacro/Expand.hpp"
        "threepp/loaders/xacro/Expr.hpp"
        "threepp/loaders/xacro/PackageResolver.hpp"
        "threepp/loaders/xacro/Scope.hpp"
        "threepp/loaders/xacro/Strings.hpp"
        "threepp/loaders/xacro/Substitution.hpp"
        "threepp/loaders/xacro/Value.hpp"
        "threepp/loaders/xacro/YamlLite.hpp"
)

# libwebp v1.6.0, decoder subset — exactly upstream's own `webpdecoder` target, compiled
# straight into threepp the way meshoptimizer and pugixml are. Upstream's CMake is not used:
# add_subdirectory would bring install rules, pkg-config generation and package exports with
# it. Provenance and the manifest these names come from: external/libwebp/README.threepp.md.
set(libwebpSources

        "external/libwebp/src/dec/alpha_dec.c"
        "external/libwebp/src/dec/buffer_dec.c"
        "external/libwebp/src/dec/frame_dec.c"
        "external/libwebp/src/dec/idec_dec.c"
        "external/libwebp/src/dec/io_dec.c"
        "external/libwebp/src/dec/quant_dec.c"
        "external/libwebp/src/dec/tree_dec.c"
        "external/libwebp/src/dec/vp8_dec.c"
        "external/libwebp/src/dec/vp8l_dec.c"
        "external/libwebp/src/dec/webp_dec.c"

        # The SIMD kernels are all listed unconditionally: each one is wrapped in its own
        # WEBP_USE_<arch> guard and compiles to nothing off-target, and libwebp picks between
        # them at runtime. No per-file -msse4.1/-mavx2 here — without those flags the SSE4.1
        # and AVX2 kernels self-disable and dispatch falls back, which is the intended
        # degradation rather than a build error.
        "external/libwebp/src/dsp/alpha_processing.c"
        "external/libwebp/src/dsp/alpha_processing_mips_dsp_r2.c"
        "external/libwebp/src/dsp/alpha_processing_neon.c"
        "external/libwebp/src/dsp/alpha_processing_sse2.c"
        "external/libwebp/src/dsp/alpha_processing_sse41.c"
        "external/libwebp/src/dsp/cpu.c"
        "external/libwebp/src/dsp/dec.c"
        "external/libwebp/src/dsp/dec_clip_tables.c"
        "external/libwebp/src/dsp/dec_mips32.c"
        "external/libwebp/src/dsp/dec_mips_dsp_r2.c"
        "external/libwebp/src/dsp/dec_msa.c"
        "external/libwebp/src/dsp/dec_neon.c"
        "external/libwebp/src/dsp/dec_sse2.c"
        "external/libwebp/src/dsp/dec_sse41.c"
        "external/libwebp/src/dsp/filters.c"
        "external/libwebp/src/dsp/filters_mips_dsp_r2.c"
        "external/libwebp/src/dsp/filters_msa.c"
        "external/libwebp/src/dsp/filters_neon.c"
        "external/libwebp/src/dsp/filters_sse2.c"
        "external/libwebp/src/dsp/lossless.c"
        "external/libwebp/src/dsp/lossless_avx2.c"
        "external/libwebp/src/dsp/lossless_mips_dsp_r2.c"
        "external/libwebp/src/dsp/lossless_msa.c"
        "external/libwebp/src/dsp/lossless_neon.c"
        "external/libwebp/src/dsp/lossless_sse2.c"
        "external/libwebp/src/dsp/lossless_sse41.c"
        "external/libwebp/src/dsp/rescaler.c"
        "external/libwebp/src/dsp/rescaler_mips32.c"
        "external/libwebp/src/dsp/rescaler_mips_dsp_r2.c"
        "external/libwebp/src/dsp/rescaler_msa.c"
        "external/libwebp/src/dsp/rescaler_neon.c"
        "external/libwebp/src/dsp/rescaler_sse2.c"
        "external/libwebp/src/dsp/upsampling.c"
        "external/libwebp/src/dsp/upsampling_mips_dsp_r2.c"
        "external/libwebp/src/dsp/upsampling_msa.c"
        "external/libwebp/src/dsp/upsampling_neon.c"
        "external/libwebp/src/dsp/upsampling_sse2.c"
        "external/libwebp/src/dsp/upsampling_sse41.c"
        "external/libwebp/src/dsp/yuv.c"
        "external/libwebp/src/dsp/yuv_mips32.c"
        "external/libwebp/src/dsp/yuv_mips_dsp_r2.c"
        "external/libwebp/src/dsp/yuv_neon.c"
        "external/libwebp/src/dsp/yuv_sse2.c"
        "external/libwebp/src/dsp/yuv_sse41.c"

        "external/libwebp/src/utils/bit_reader_utils.c"
        "external/libwebp/src/utils/color_cache_utils.c"
        "external/libwebp/src/utils/filters_utils.c"
        "external/libwebp/src/utils/huffman_utils.c"
        "external/libwebp/src/utils/palette.c"
        "external/libwebp/src/utils/quant_levels_dec_utils.c"
        "external/libwebp/src/utils/random_utils.c"
        "external/libwebp/src/utils/rescaler_utils.c"
        "external/libwebp/src/utils/thread_utils.c"
        "external/libwebp/src/utils/utils.c"
)

# Upstream's C is not ours to keep warning-clean, and THREEPP_TREAT_WARNINGS_AS_ERRORS would
# otherwise let one of its diagnostics fail the whole build.
if (CMAKE_C_COMPILER_ID STREQUAL "GNU" OR CMAKE_C_COMPILER_ID STREQUAL "Clang")
    set_source_files_properties(${libwebpSources} PROPERTIES COMPILE_OPTIONS "-w")
elseif (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set_source_files_properties(${libwebpSources} PROPERTIES COMPILE_OPTIONS "/w")
endif ()

set(sources

        ${libwebpSources}

        "external/pugixml/pugixml.cpp"
        "external/meshoptimizer/allocator.cpp"
        "external/meshoptimizer/clusterizer.cpp"
        "external/meshoptimizer/indexcodec.cpp"
        "external/meshoptimizer/indexgenerator.cpp"
        "external/meshoptimizer/partition.cpp"
        "external/meshoptimizer/simplifier.cpp"
        "external/meshoptimizer/spatialorder.cpp"
        "external/meshoptimizer/vertexcodec.cpp"
        "external/meshoptimizer/vertexfilter.cpp"

        "threepp/animation/AnimationAction.cpp"
        "threepp/animation/AnimationClip.cpp"
        "threepp/animation/AnimationMixer.cpp"
        "threepp/animation/KeyframeTrack.cpp"
        "threepp/animation/PropertyBinding.cpp"
        "threepp/animation/PropertyMixer.cpp"

        "threepp/plot/Colormap.cpp"
        "threepp/plot/Fields.cpp"
        "threepp/plot/Figure.cpp"
        "threepp/plot/Files.cpp"
        "threepp/plot/Marks.cpp"
        "threepp/plot/Numbers.cpp"
        "threepp/plot/Pen.cpp"
        "threepp/plot/Shapes.cpp"
        "threepp/plot/Space.cpp"
        "threepp/plot/View.cpp"

        "threepp/ui/Dock.cpp"
        "threepp/ui/Document.cpp"
        "threepp/ui/DrawList.cpp"
        "threepp/ui/Element.cpp"
        "threepp/ui/FontFace.cpp"
        "threepp/ui/Layout.cpp"
        "threepp/ui/List.cpp"
        "threepp/ui/Markup.cpp"
        "threepp/ui/Menu.cpp"
        "threepp/ui/RendererSettings.cpp"
        "threepp/ui/Style.cpp"
        "threepp/ui/Surface.cpp"
        "threepp/ui/Svg.cpp"
        "threepp/ui/FileDialog.cpp"
        "threepp/ui/Table.cpp"
        "threepp/ui/TextArea.cpp"
        "threepp/ui/TextInput.cpp"
        "threepp/ui/Widgets.cpp"

        "threepp/cameras/Camera.cpp"
        "threepp/cameras/PerspectiveCamera.cpp"
        "threepp/cameras/OrthographicCamera.cpp"
        "threepp/cameras/StereoCamera.cpp"

        "threepp/controls/DragControls.cpp"
        "threepp/controls/FlyControls.cpp"
        "threepp/controls/OrbitControls.cpp"
        "threepp/controls/TrackballControls.cpp"
        "threepp/controls/TransformControls.cpp"

        "threepp/core/AttributeView.cpp"
        "threepp/core/BufferAttribute.cpp"
        "threepp/core/BufferGeometry.cpp"
        "threepp/core/Clock.cpp"
        "threepp/core/EventDispatcher.cpp"
        "threepp/core/Layers.cpp"
        "threepp/core/MatrixWorldWalk.cpp"
        "threepp/core/Object3D.cpp"
        "threepp/core/Raycaster.cpp"
        "threepp/core/Uniform.cpp"

        "threepp/extras/ShapeUtils.cpp"
        "threepp/extras/geometry/Bake.cpp"
        "threepp/extras/geometry/DistanceField.cpp"
        "threepp/extras/geometry/Sdf.cpp"
        "threepp/extras/geometry/SdfParts.cpp"
        "threepp/extras/geometry/SkinWeights.cpp"
        "threepp/extras/geometry/Unwrap.cpp"
        "threepp/extras/terrain/TerrainGenerator.cpp"
        "threepp/extras/terrain/TerrainErosion.cpp"
        "threepp/extras/terrain/TerrainSurface.cpp"
        "threepp/extras/terrain/MountainBackdrop.cpp"
        "threepp/extras/fauna/Butterflies.cpp"
        "threepp/extras/fauna/Butterfly.cpp"
        "threepp/extras/fauna/ButterflyBody.cpp"
        "threepp/extras/fauna/butterfly/Paint.cpp"
        "threepp/extras/fauna/butterfly/Species.cpp"
        "threepp/extras/fauna/Deer.cpp"
        "threepp/extras/fauna/DeerBody.cpp"
        "threepp/extras/fauna/Dipper.cpp"
        "threepp/extras/fauna/DipperBody.cpp"
        "threepp/extras/fauna/Eagle.cpp"
        "threepp/extras/fauna/EagleBody.cpp"
        "threepp/extras/fauna/eagle/Feathers.cpp"
        "threepp/extras/fauna/eagle/Loft.cpp"
        "threepp/extras/fauna/eagle/Shape.cpp"
        "threepp/extras/fauna/eagle/Skins.cpp"
        "threepp/extras/fauna/eagle/Wings.cpp"
        "threepp/extras/fauna/fish/Head.cpp"
        "threepp/extras/fauna/Fish.cpp"
        "threepp/extras/fauna/Gull.cpp"
        "threepp/extras/fauna/GullBody.cpp"
        "threepp/extras/fauna/gull/Holds.cpp"
        "threepp/extras/fauna/gull/Shape.cpp"
        "threepp/extras/fauna/gull/Skin.cpp"
        "threepp/extras/fauna/School.cpp"
        "threepp/extras/fauna/SoftFish.cpp"
        "threepp/extras/fauna/Squirrel.cpp"
        "threepp/extras/fauna/SquirrelBody.cpp"
        "threepp/extras/terrain/Corridors.cpp"
        "threepp/extras/terrain/GroundGrain.cpp"
        "threepp/extras/terrain/CorridorBridges.cpp"
        "threepp/extras/terrain/CorridorFurniture.cpp"
        "threepp/extras/terrain/CorridorGround.cpp"
        "threepp/extras/terrain/CorridorMeshes.cpp"
        "threepp/extras/terrain/CorridorParts.cpp"
        "threepp/extras/terrain/CorridorPlan.cpp"
        "threepp/extras/terrain/CorridorSides.cpp"
        "threepp/extras/terrain/CorridorStreamMeshes.cpp"
        "threepp/extras/terrain/CorridorStreams.cpp"
        "threepp/extras/terrain/CorridorTrailMeshes.cpp"
        "threepp/extras/terrain/CorridorTrails.cpp"
        "threepp/extras/terrain/CorridorTunnels.cpp"
        "threepp/extras/terrain/Land.cpp"
        "threepp/extras/terrain/Fence.cpp"
        "threepp/extras/terrain/FenceMetal.cpp"
        "threepp/extras/terrain/FencePoles.cpp"
        "threepp/extras/terrain/FenceWood.cpp"
        "threepp/extras/terrain/Rock.cpp"
        "threepp/extras/terrain/Tunnel.cpp"
        "threepp/extras/terrain/TunnelSurfaces.cpp"
        "threepp/extras/terrain/GeoTerrainPack.cpp"
        "threepp/extras/vegetation/TreeBark.cpp"
        "threepp/extras/vegetation/TreeBush.cpp"
        "threepp/extras/vegetation/TreeFoliage.cpp"
        "threepp/extras/vegetation/TreePresets.cpp"
        "threepp/extras/vegetation/TreeSkeleton.cpp"
        "threepp/extras/vegetation/TreeWood.cpp"
        "threepp/extras/vegetation/DeadWood.cpp"
        "threepp/extras/vegetation/ForestLitter.cpp"
        "threepp/extras/vegetation/ForestPlan.cpp"
        "threepp/extras/vegetation/LooseLitter.cpp"
        "threepp/extras/vegetation/ScatterField.cpp"
        "threepp/extras/vegetation/Stand.cpp"
        "threepp/extras/vegetation/WildPlants.cpp"
        "threepp/extras/vehicle/BodyKit.cpp"
        "threepp/extras/vehicle/Buggy.cpp"
        "threepp/extras/vehicle/BuggyBody.cpp"
        "threepp/extras/vehicle/BuggyDrive.cpp"
        "threepp/extras/vehicle/BuggyDust.cpp"
        "threepp/extras/vehicle/BuggyDynamics.cpp"
        "threepp/extras/vehicle/BuggyLinkage.cpp"
        "threepp/extras/vehicle/BuggyRunningGear.cpp"
        "threepp/extras/vehicle/BuggyShade.cpp"
        "threepp/extras/vehicle/BuggyShell.cpp"
        "threepp/extras/vehicle/ReachTruck.cpp"
        "threepp/extras/vehicle/ReachTruckBody.cpp"
        "threepp/extras/vehicle/ReachTruckMast.cpp"
        "threepp/extras/vehicle/ReachTruckPilot.cpp"
        "threepp/extras/marine/VesselWash.cpp"
        "threepp/extras/uav/DownwashEffect.cpp"
        "threepp/extras/sensors/RealSenseL515.cpp"
        "threepp/extras/core/Curve.cpp"
        "threepp/extras/core/CurvePath.cpp"
        "threepp/extras/core/Font.cpp"
        "threepp/extras/core/Path.cpp"
        "threepp/extras/core/Shape.cpp"
        "threepp/extras/core/ShapePath.cpp"
        "threepp/extras/character/CharacterController.cpp"
        "threepp/extras/character/HumanoidAnimator.cpp"
        "threepp/extras/character/HumanoidGesture.cpp"
        "threepp/extras/character/HumanoidModel.cpp"
        "threepp/extras/character/HumanoidRig.cpp"
        "threepp/extras/character/Boarding.cpp"
        "threepp/extras/character/Climber.cpp"
        "threepp/extras/character/CrawlGait.cpp"
        "threepp/extras/character/LadderRoute.cpp"
        "threepp/extras/character/Lying.cpp"
        "threepp/extras/character/ObstacleRoute.cpp"
        "threepp/extras/character/SeatRoute.cpp"
        "threepp/extras/character/Traversal.cpp"
        "threepp/extras/conveyor/ConveyorGeometry.cpp"
        "threepp/extras/effects/FireEffect.cpp"
        "threepp/extras/industrial/FactoryHall.cpp"
        "threepp/extras/industrial/Goods.cpp"
        "threepp/extras/industrial/GuardRail.cpp"
        "threepp/extras/industrial/HallFloor.cpp"
        "threepp/extras/industrial/Ladder.cpp"
        "threepp/extras/industrial/Packaging.cpp"
        "threepp/extras/industrial/Pallet.cpp"
        "threepp/extras/industrial/PalletRack.cpp"
        "threepp/extras/industrial/PalletStock.cpp"
        "threepp/extras/industrial/SafetyFence.cpp"
        "threepp/extras/industrial/Steelwork.cpp"
        "threepp/extras/industrial/Warehouse.cpp"
        "threepp/extras/industrial/WarehouseFittings.cpp"
        "threepp/extras/industrial/WarehouseLabels.cpp"
        "threepp/extras/industrial/WarehouseMarks.cpp"
        "threepp/extras/industrial/WarehousePlan.cpp"
        "threepp/extras/industrial/Woodwork.cpp"
        "threepp/extras/curves/CatmullRomCurve3.cpp"
        "threepp/extras/curves/CubicBezierCurve.cpp"
        "threepp/extras/curves/CubicBezierCurve3.cpp"
        "threepp/extras/curves/EllipseCurve.cpp"
        "threepp/extras/curves/LineCurve.cpp"
        "threepp/extras/curves/QuadraticBezierCurve.cpp"
        "threepp/extras/curves/QuadraticBezierCurve3.cpp"
        "threepp/extras/curves/SplineCurve.cpp"

        "threepp/geometries/BoxGeometry.cpp"
        "threepp/geometries/CapsuleGeometry.cpp"
        "threepp/geometries/CircleGeometry.cpp"
        "threepp/geometries/ConeGeometry.cpp"
        "threepp/geometries/ConvexGeometry.cpp"
        "threepp/geometries/CylinderGeometry.cpp"
        "threepp/geometries/DecalGeometry.cpp"
        "threepp/geometries/EdgesGeometry.cpp"
        "threepp/geometries/ExtrudeGeometry.cpp"
        "threepp/geometries/IcosahedronGeometry.cpp"
        "threepp/geometries/LatheGeometry.cpp"
        "threepp/geometries/OctahedronGeometry.cpp"
        "threepp/geometries/PlaneGeometry.cpp"
        "threepp/geometries/PolyhedronGeometry.cpp"
        "threepp/geometries/RingGeometry.cpp"
        "threepp/geometries/RoundedBoxGeometry.cpp"
        "threepp/geometries/ShapeGeometry.cpp"
        "threepp/geometries/SphereGeometry.cpp"
        "threepp/geometries/TextGeometry.cpp"
        "threepp/geometries/TorusGeometry.cpp"
        "threepp/geometries/TorusKnotGeometry.cpp"
        "threepp/geometries/TubeGeometry.cpp"
        "threepp/geometries/WireframeGeometry.cpp"

        "threepp/helpers/ArrowHelper.cpp"
        "threepp/helpers/AxesHelper.cpp"
        "threepp/helpers/Box3Helper.cpp"
        "threepp/helpers/BoxHelper.cpp"
        "threepp/helpers/CameraHelper.cpp"
        "threepp/helpers/CameraSensor.cpp"
        "threepp/helpers/DepthSensor.cpp"
        "threepp/helpers/EventCameraSensor.cpp"
        "threepp/helpers/LidarSensor.cpp"
        "threepp/helpers/SonarModel.cpp"
        "threepp/helpers/EchoSynthesis.cpp"
        "threepp/helpers/ImagingSonarModel.cpp"
        "threepp/helpers/MarineRadarModel.cpp"
        "threepp/helpers/LidarWaveform.cpp"
        "threepp/helpers/TracedRasterVisionSensor.cpp"
        "threepp/helpers/DirectionalLightHelper.cpp"
        "threepp/helpers/GridHelper.cpp"
        "threepp/helpers/HemisphereLightHelper.cpp"
        "threepp/helpers/PlaneHelper.cpp"
        "threepp/helpers/PointLightHelper.cpp"
        "threepp/helpers/PolarGridHelper.cpp"
        "threepp/helpers/SkeletonHelper.cpp"
        "threepp/helpers/SpotLightHelper.cpp"

        "threepp/input/PeripheralsEventSource.cpp"

        "threepp/loaders/AssetSource.cpp"
        "threepp/loaders/AsyncGroup.cpp"
        "threepp/loaders/ColladaLoader.cpp"
        "threepp/loaders/DDSLoader.cpp"
        "threepp/loaders/EXRLoader.cpp"
        "threepp/loaders/exr/PizDecode.cpp"
        "threepp/loaders/tiff/TiffDecode.cpp"
        "threepp/loaders/FontLoader.cpp"
        "threepp/loaders/GLTFLoader.cpp"
        "threepp/loaders/gltf/GLTFMaterials.cpp"
        "threepp/loaders/gltf/GLTFMeshes.cpp"
        "threepp/loaders/MaterialVariants.cpp"
        "threepp/loaders/ImageLoader.cpp"
        "threepp/loaders/RGBELoader.cpp"
        "threepp/loaders/MTLLoader.cpp"
        "threepp/loaders/ModelLoader.cpp"
        "threepp/loaders/ObjectExporter.cpp"
        "threepp/loaders/ObjectLoader.cpp"
        "threepp/loaders/ObjectLoaderResources.cpp"
        "threepp/loaders/OBJLoader.cpp"
        "threepp/loaders/STLLoader.cpp"
        "threepp/loaders/SogLoader.cpp"
        "threepp/loaders/SplatLoader.cpp"
        "threepp/loaders/SVGLoader.cpp"
        "threepp/loaders/CubeTextureLoader.cpp"
        "threepp/loaders/TextureLoader.cpp"
        "threepp/loaders/URDFLoader.cpp"

        "threepp/loaders/xacro/Diagnostics.cpp"
        "threepp/loaders/xacro/Expand.cpp"
        "threepp/loaders/xacro/Expr.cpp"
        "threepp/loaders/xacro/PackageResolver.cpp"
        "threepp/loaders/xacro/Scope.cpp"
        "threepp/loaders/xacro/Substitution.cpp"
        "threepp/loaders/xacro/Value.cpp"
        "threepp/loaders/xacro/Xacro.cpp"
        "threepp/loaders/xacro/YamlLite.cpp"

        "threepp/materials/LineBasicMaterial.cpp"
        "threepp/materials/LineDashedMaterial.cpp"
        "threepp/materials/Material.cpp"
        "threepp/materials/MeshBasicMaterial.cpp"
        "threepp/materials/MeshLambertMaterial.cpp"
        "threepp/materials/MeshNormalMaterial.cpp"
        "threepp/materials/MeshPhongMaterial.cpp"
        "threepp/materials/MeshPhysicalMaterial.cpp"
        "threepp/materials/MeshStandardMaterial.cpp"
        "threepp/materials/PointsMaterial.cpp"
        "threepp/materials/RawShaderMaterial.cpp"
        "threepp/materials/ShaderMaterial.cpp"
        "threepp/materials/SpriteMaterial.cpp"

        "threepp/math/Box2.cpp"
        "threepp/math/Box3.cpp"
        "threepp/math/Capsule.cpp"
        "threepp/math/Color.cpp"
        "threepp/math/Cylindrical.cpp"
        "threepp/math/Euler.cpp"
        "threepp/math/Frustum.cpp"
        "threepp/math/ImprovedNoise.cpp"
        "threepp/math/Interpolant.cpp"
        "threepp/math/Line3.cpp"
        "threepp/math/Lut.cpp"
        "threepp/math/MathUtils.cpp"
        "threepp/math/Matrix3.cpp"
        "threepp/math/Matrix4.cpp"
        "threepp/math/Plane.cpp"
        "threepp/math/Ray.cpp"
        "threepp/math/Sphere.cpp"
        "threepp/math/Spherical.cpp"
        "threepp/math/SphericalHarmonics3.cpp"
        "threepp/math/Triangle.cpp"
        "threepp/math/Vector2.cpp"
        "threepp/math/Vector3.cpp"
        "threepp/math/Quaternion.cpp"

        "threepp/lights/AmbientLight.cpp"
        "threepp/lights/DirectionalLight.cpp"
        "threepp/lights/HemisphereLight.cpp"
        "threepp/lights/Light.cpp"
        "threepp/lights/LightShadow.cpp"
        "threepp/lights/PointLight.cpp"
        "threepp/lights/PointLightShadow.cpp"
        "threepp/lights/RectAreaLight.cpp"
        "threepp/lights/RectAreaLightUniformsLib.cpp"
        "threepp/lights/ltc/ltc_data.cpp"
        "threepp/lights/SpotLight.cpp"
        "threepp/lights/SpotLightShadow.cpp"

        "threepp/scenes/Scene.cpp"
        "threepp/extras/environments/RoomEnvironment.cpp"
        "threepp/scenes/Fog.cpp"
        "threepp/scenes/FogExp2.cpp"
        "threepp/scenes/Downwash.cpp"
        "threepp/scenes/Weather.cpp"

        "threepp/objects/DisplacedMesh.cpp"
        "threepp/objects/Group.cpp"
        "threepp/objects/Line.cpp"
        "threepp/objects/LineLoop.cpp"
        "threepp/objects/LineSegments.cpp"
        "threepp/objects/LOD.cpp"
        "threepp/objects/InstancedMesh.cpp"
        "threepp/objects/Mesh.cpp"
        "threepp/objects/ObjectWithMaterials.cpp"
        "threepp/objects/Ocean.cpp"
        "threepp/objects/ParticleSprites.cpp"
        "threepp/objects/Plot.cpp"
        "threepp/objects/Points.cpp"
        "threepp/objects/Skeleton.cpp"
        "threepp/objects/SkinnedMesh.cpp"
        "threepp/objects/Sky.cpp"
        "threepp/objects/Windscreen.cpp"
        "threepp/objects/Sprite.cpp"
        "threepp/objects/Reflector.cpp"
        "threepp/objects/TextOverlay.cpp"
        "threepp/objects/TextSprite.cpp"
        "threepp/objects/Water.cpp"
        "threepp/objects/WaterWake.cpp"
        "threepp/objects/GrassMesh.cpp"
        "threepp/objects/Hair.cpp"
        "threepp/objects/HairModel.hpp"
        "threepp/objects/ParticleField.cpp"
        "threepp/objects/River.cpp"
        "threepp/objects/RiverCpu.hpp"
        "threepp/objects/RiverModel.hpp"
        "threepp/objects/SoftMesh.cpp"
        "threepp/objects/SoftMeshCutter.cpp"
        "threepp/objects/SoftMeshCutter.hpp"
        "threepp/objects/SoftMeshModel.hpp"
        "threepp/objects/SoftMeshTriangulation.hpp"
        "threepp/objects/SplatCloud.cpp"

        "threepp/splats/GridSurface.hpp"
        "threepp/splats/PointSurface.cpp"
        "threepp/splats/SplatData.cpp"
        "threepp/splats/SplatLod.cpp"

        "threepp/textures/Texture.cpp"
        "threepp/textures/DataTexture3D.cpp"
        "threepp/textures/DepthTexture.cpp"

        "threepp/utils/Base64.cpp"
        "threepp/utils/BufferGeometryUtils.cpp"
        "threepp/utils/BVH.cpp"
        "threepp/utils/ClusterBuilder.cpp"
        "threepp/utils/ImageUtils.cpp"
        "threepp/utils/Log.cpp"
        "threepp/utils/StbImageWrite.cpp"
        "threepp/utils/StringUtils.cpp"
        "threepp/utils/SystemMemory.cpp"
        "threepp/utils/TaskManager.cpp"
        "threepp/utils/TriangleIntersect.cpp"
        "threepp/utils/WebDownload.cpp"
        "threepp/utils/WebUpload.cpp"
        "threepp/utils/ZipReader.cpp"
        "threepp/utils/ZipWriter.cpp"

        "threepp/renderers/GLRenderer.cpp"
        "threepp/renderers/RenderTarget.cpp"
        "threepp/renderers/PlanarReflection.cpp"

        "threepp/postprocessing/BokehPass.cpp"
        "threepp/postprocessing/ClearPass.cpp"
        "threepp/postprocessing/EffectComposer.cpp"
        "threepp/postprocessing/GTAOPass.cpp"
        "threepp/postprocessing/GodRaysPass.cpp"
        "threepp/postprocessing/MaskPass.cpp"
        "threepp/postprocessing/OutlinePass.cpp"
        "threepp/postprocessing/OutputPass.cpp"
        "threepp/postprocessing/Pass.cpp"
        "threepp/postprocessing/RenderPass.cpp"
        "threepp/postprocessing/SSAARenderPass.cpp"
        "threepp/postprocessing/SavePass.cpp"
        "threepp/postprocessing/ShaderPass.cpp"
        "threepp/postprocessing/TexturePass.cpp"
        "threepp/postprocessing/UnrealBloomPass.cpp"

        # Backend-neutral HDRI sun detector. Both the GL PMREM and the Vulkan
        # env prefilter run it, on the same pixels, so the two backends light a
        # scene with the same one sun.
        "threepp/renderers/common/EnvSunExtract.cpp"
        # threepp::Sky's Preetham model on the CPU: its uniforms as a record,
        # the radiance along a direction, its sun as an EnvSunExtract. The
        # Vulkan backend bakes the model from it (vulkan/SkyBake).
        "threepp/renderers/common/PreethamSky.cpp"
        # Scene::fog and Scene::heightFog as the one air both renderers draw.
        "threepp/renderers/common/AirMedium.cpp"
        # The cloud layer's noise as two tiling volumes (VulkanRenderer::setClouds).
        "threepp/renderers/common/CloudNoise.cpp"
        "threepp/renderers/common/OceanFoamTile.cpp"
        "threepp/renderers/common/Lights.cpp"
        "threepp/renderers/common/WhiteBalance.cpp"
        "threepp/renderers/common/RenderLists.cpp"
        "threepp/renderers/common/RenderStates.cpp"
        # Pure-CPU BCn encode/decode. Only the Vulkan renderer consumes these,
        # but they have no Vulkan dependency and BC7Encode_test round-trips
        # them unconditionally — keeping them in every build lets CI without a
        # Vulkan SDK still pin the encoder/decoder conventions.
        "threepp/renderers/common/BC7Encode.cpp"
        "threepp/renderers/common/BCnDecode.cpp"

        "threepp/renderers/gl/GLAttributes.cpp"
        "threepp/renderers/gl/GLBackground.cpp"
        "threepp/renderers/gl/GLBindingStates.cpp"
        "threepp/renderers/gl/GLBufferRenderer.cpp"
        "threepp/renderers/gl/GLClipping.cpp"
        "threepp/renderers/gl/GLCubeMaps.cpp"
        "threepp/renderers/gl/GLGeometries.cpp"
        "threepp/renderers/gl/GLInfo.cpp"
        "threepp/renderers/gl/GLObjects.cpp"
        "threepp/renderers/gl/GLOcean.cpp"
        "threepp/renderers/gl/GLFogLight.cpp"
        "threepp/renderers/gl/GLHdrFrame.cpp"
        "threepp/renderers/gl/GLUiPass.cpp"
        "threepp/renderers/gl/GLParticleField.cpp"
        "threepp/renderers/gl/GLParticleVolumes.cpp"
        "threepp/renderers/gl/GLPMREM.cpp"
        "threepp/renderers/gl/GLProgram.cpp"
        "threepp/renderers/gl/GLPrograms.cpp"
        "threepp/renderers/gl/GLMaterials.cpp"
        "threepp/renderers/gl/GLMorphTargets.cpp"
        "threepp/renderers/gl/GLRenderLists.cpp"
        "threepp/renderers/gl/GLShadowMap.cpp"
        "threepp/renderers/gl/GLSensorStage.cpp"
        "threepp/renderers/gl/GLState.cpp"
        "threepp/renderers/gl/GLTextures.cpp"
        "threepp/renderers/gl/GLUniforms.cpp"
        "threepp/renderers/gl/ProgramParameters.cpp"
        "threepp/renderers/gl/PMREMGenerator.cpp"

        "threepp/renderers/shaders/ShaderLib.cpp"
        "threepp/renderers/shaders/UniformsLib.cpp"

)

if (THREEPP_WITH_USD)
    list(APPEND publicHeaders
            "threepp/loaders/USDLoader.hpp"
    )

    list(APPEND sources
            "threepp/loaders/USDLoader.cpp"
    )
endif ()

if (THREEPP_WITH_AUDIO)
    list(APPEND publicHeaders
            "threepp/audio/Acoustics.hpp"
            "threepp/audio/Audio.hpp"
    )

    list(APPEND sources
            "threepp/audio/Acoustics.cpp"
            "threepp/audio/Audio.cpp"
    )
endif ()

if (THREEPP_WITH_GLFW)
    list(APPEND publicHeaders
            "threepp/canvas/Canvas.hpp"
    )

    list(APPEND sources
            "threepp/canvas/Canvas.cpp"
            "threepp/plot/Window.cpp"
    )
    if (NOT EMSCRIPTEN AND NOT THREEPP_USE_EXTERNAL_GLFW)

        message("Using threepp's GLFW")

        # https://github.com/microsoft/vcpkg/blob/master/ports/glfw3/portfile.cmake
        if (UNIX AND NOT APPLE)
            message("GLFW3 currently requires the following libraries from the system package manager:
    xinerama
    xcursor
    xorg
    libglu1-mesa
    pkg-config

These can be installed on Ubuntu systems via sudo apt install libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev pkg-config
"
            )
        endif ()

        # https://github.com/raysan5/raylib/blob/master/cmake/GlfwImport.cmake
        set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
        if (BUILD_SHARED_LIBS)
            set(GLFW_LIBRARY_TYPE "SHARED" CACHE STRING "" FORCE)
        else()
            set(GLFW_LIBRARY_TYPE "OBJECT" CACHE STRING "" FORCE)
        endif()
        add_subdirectory("external/glfw")

        # Hide glfw's symbols when building a shared lib
        if (BUILD_SHARED_LIBS)
            set_property(TARGET glfw PROPERTY C_VISIBILITY_PRESET hidden)
        else ()
            list(APPEND sources $<TARGET_OBJECTS:glfw>)
        endif ()


    endif ()
else ()
    list(APPEND sources
            "threepp/canvas/NoFrontend.cpp"
    )
endif ()

if (THREEPP_WITH_VULKAN)
    list(APPEND publicHeaders
            "threepp/renderers/VulkanRenderer.hpp"
            # Validation-layer counters. Public, and free of every Vulkan header,
            # so a test (or a consumer) can assert spec-cleanliness without the
            # PRIVATE Vulkan/VMA include paths this target keeps to itself.
            "threepp/renderers/vulkan/ValidationReport.hpp"
            "threepp/helpers/PathTracedLidarSensor.hpp"
            "threepp/helpers/SonarSensor.hpp"
            "threepp/helpers/ImagingSonar.hpp"
            "threepp/helpers/MarineRadar.hpp"
            # Depth fusion of a splat scan into a triangle surface: it reads the
            # Vulkan depth AOV, so it lives with the renderer that exports it.
            "threepp/splats/SplatSurface.hpp"
    )
    list(APPEND privateHeaders
            "threepp/renderers/vulkan/VulkanContext.hpp"
            "threepp/renderers/vulkan/DxgiSwapchain.hpp"
            "threepp/renderers/vulkan/PresentDepth.hpp"
            "threepp/renderers/vulkan/BlasBuildPool.hpp"
            "threepp/renderers/vulkan/VulkanResources.hpp"
            "threepp/renderers/vulkan/PipelineJobs.hpp"
            "threepp/renderers/vulkan/AutoExposure.hpp"
            "threepp/renderers/vulkan/GbufResolve.hpp"
            "threepp/renderers/vulkan/LidarScanner.hpp"
            "threepp/renderers/vulkan/EnvPrefilter.hpp"
            "threepp/renderers/vulkan/EventCameraDetector.hpp"
            "threepp/renderers/vulkan/SkinningPipeline.hpp"
            "threepp/renderers/vulkan/TetSkinningPipeline.hpp"
            "threepp/renderers/vulkan/HairSolver.hpp"
            "threepp/renderers/vulkan/RiverSolver.hpp"
            "threepp/renderers/vulkan/RiverShare.hpp"
            "threepp/renderers/vulkan/SoftMeshSolver.hpp"
            "threepp/renderers/vulkan/GpuTimings.hpp"
            "threepp/renderers/vulkan/OverlayPass.hpp"
            "threepp/renderers/vulkan/UiPass.hpp"
            "threepp/renderers/vulkan/VulkanFrameTypes.hpp"
            # Types split out of the VulkanCoreImpl.hpp Impl header.
            "threepp/renderers/vulkan/VulkanImplCommon.hpp"
            "threepp/renderers/vulkan/VulkanGpuLayouts.hpp"
            "threepp/renderers/vulkan/VulkanGeometryState.hpp"
            "threepp/renderers/vulkan/VulkanSceneTypes.hpp"
            "threepp/renderers/vulkan/ParticleFieldPass.hpp"
            "threepp/renderers/vulkan/SmokeGrid.hpp"
            "threepp/renderers/vulkan/LiquidGrid.hpp"
            "threepp/renderers/vulkan/SpraySolver.hpp"
            "threepp/renderers/vulkan/VulkanViewContext.hpp"
            "threepp/renderers/vulkan/SceneBuildFrame.hpp"
            # The state groups VulkanRenderer::Impl inherits (state/*.hpp).
            "threepp/renderers/vulkan/state/StateCommon.hpp"
            "threepp/renderers/vulkan/state/CoreState.hpp"
            "threepp/renderers/vulkan/state/GeometryState.hpp"
            "threepp/renderers/vulkan/state/TlasState.hpp"
            "threepp/renderers/vulkan/state/EnvironmentState.hpp"
            "threepp/renderers/vulkan/state/OceanState.hpp"
            "threepp/renderers/vulkan/state/LodFadeState.hpp"
            "threepp/renderers/vulkan/state/SceneState.hpp"
            "threepp/renderers/vulkan/state/SensorState.hpp"
            "threepp/renderers/vulkan/state/RasterState.hpp"
            "threepp/renderers/vulkan/state/DeformState.hpp"
            "threepp/renderers/vulkan/state/ViewState.hpp"
            "threepp/renderers/vulkan/state/FieldBillboardState.hpp"
            "threepp/renderers/vulkan/state/PostChainState.hpp"
            "threepp/renderers/vulkan/state/SplatState.hpp"
            "threepp/renderers/vulkan/state/LensState.hpp"
            "threepp/renderers/vulkan/state/AtmosphereState.hpp"
            "threepp/renderers/vulkan/state/LightingState.hpp"
            "threepp/renderers/vulkan/state/GIState.hpp"
            "threepp/renderers/vulkan/state/OcclusionState.hpp"
            "threepp/renderers/vulkan/state/ParticleState.hpp"
            "threepp/renderers/vulkan/state/GpuDrivenState.hpp"
            "threepp/renderers/vulkan/state/DebugState.hpp"
            "threepp/renderers/vulkan/state/OverlayState.hpp"
            "threepp/renderers/vulkan/state/FrameLoopState.hpp"
            "threepp/renderers/vulkan/state/UploadState.hpp"
            "threepp/renderers/vulkan/state/IndirectDrawState.hpp"
            "threepp/renderers/vulkan/state/MaterialState.hpp"
            "threepp/renderers/vulkan/state/ExposureState.hpp"
            "threepp/renderers/vulkan/state/ShadowState.hpp"
            "threepp/renderers/vulkan/state/RenderGraphState.hpp"
            "threepp/renderers/vulkan/RenderGraph.hpp"
            "threepp/renderers/vulkan/AliasPacker.hpp"
            "threepp/renderers/vulkan/EdgeRefine.hpp"
            "threepp/renderers/vulkan/TransientPool.hpp"
            "threepp/renderers/vulkan/SpirvReflect.hpp"
            "threepp/renderers/vulkan/DescriptorShadow.hpp"
            "threepp/renderers/vulkan/TaaResolve.hpp"
            "threepp/renderers/vulkan/WaterDisplacePipeline.hpp"
            "threepp/renderers/vulkan/GrassWindPipeline.hpp"
            "threepp/renderers/vulkan/water/OceanFFT.hpp"
    )
    list(APPEND sources
            "threepp/renderers/VulkanRenderer.cpp"
            "threepp/helpers/PathTracedLidarSensor.cpp"
            "threepp/helpers/SonarSensor.cpp"
            "threepp/helpers/ImagingSonar.cpp"
            "threepp/helpers/MarineRadar.cpp"
            "threepp/splats/SplatSurface.cpp"
            "threepp/renderers/vulkan/VmaImpl.cpp"
            "threepp/renderers/vulkan/VulkanContext.cpp"
            "threepp/renderers/vulkan/DxgiSwapchain.cpp"
            "threepp/renderers/vulkan/BlasBuildPool.cpp"
            "threepp/renderers/vulkan/VulkanResources.cpp"
            "threepp/renderers/vulkan/RenderGraph.cpp"
            "threepp/renderers/vulkan/TransientPool.cpp"
            "threepp/renderers/vulkan/EdgeRefine.cpp"
            "threepp/renderers/vulkan/SpirvReflect.cpp"
            "threepp/renderers/vulkan/SpirvNoContraction.cpp"
            "threepp/renderers/vulkan/DescriptorShadow.cpp"
            "threepp/renderers/vulkan/VulkanCoreInit.cpp"
            "threepp/renderers/vulkan/VulkanCoreGeometry.cpp"
            "threepp/renderers/vulkan/VulkanCoreScene.cpp"
            "threepp/renderers/vulkan/VulkanCoreSlots.cpp"
            "threepp/renderers/vulkan/VulkanCoreSway.cpp"
            "threepp/renderers/vulkan/MaterialParts.cpp"
            "threepp/renderers/vulkan/EmitterTexture.cpp"
            "threepp/renderers/vulkan/EmitterGroups.cpp"
            "threepp/renderers/vulkan/VulkanCoreUploads.cpp"
            "threepp/renderers/vulkan/VulkanCoreClusters.cpp"
            "threepp/renderers/vulkan/VulkanCoreIndirect.cpp"
            "threepp/renderers/vulkan/VulkanCorePipelines.cpp"
            "threepp/renderers/vulkan/VulkanCoreDescriptors.cpp"
            "threepp/renderers/vulkan/VulkanCoreTextures.cpp"
            "threepp/renderers/vulkan/VulkanCoreRecord.cpp"
            "threepp/renderers/vulkan/VulkanCoreFrame.cpp"
            "threepp/renderers/vulkan/VulkanCoreShadows.cpp"
            "threepp/renderers/vulkan/LidarScanner.cpp"
            "threepp/renderers/vulkan/EnvPrefilter.cpp"
            "threepp/renderers/vulkan/SkyBake.cpp"
            "threepp/renderers/vulkan/EventCameraDetector.cpp"
            "threepp/renderers/vulkan/SkinningPipeline.cpp"
            "threepp/renderers/vulkan/TetSkinningPipeline.cpp"
            "threepp/renderers/vulkan/HairSolver.cpp"
            "threepp/renderers/vulkan/RiverSolver.cpp"
            "threepp/renderers/vulkan/RiverShare.cpp"
            "threepp/renderers/vulkan/SoftMeshSolver.cpp"
            "threepp/renderers/vulkan/GpuTimings.cpp"
            "threepp/renderers/vulkan/OverlayPass.cpp"
            "threepp/renderers/vulkan/UiPass.cpp"
            "threepp/renderers/vulkan/TaaResolve.cpp"
            "threepp/renderers/vulkan/AutoExposure.cpp"
            "threepp/renderers/vulkan/GbufResolve.cpp"
            "threepp/renderers/vulkan/BloomPass.cpp"
            "threepp/renderers/vulkan/BloomPyramid.cpp"
            "threepp/renderers/vulkan/BillboardGlowPass.cpp"
            "threepp/renderers/vulkan/BillboardHdrLayer.cpp"
            "threepp/renderers/vulkan/BillboardSoftDepth.cpp"
            "threepp/renderers/vulkan/PostComposite.cpp"
            "threepp/renderers/vulkan/DofPass.cpp"
            "threepp/renderers/vulkan/SensorPass.cpp"
            "threepp/renderers/vulkan/WindscreenPass.cpp"
            "threepp/renderers/vulkan/SplatPass.cpp"
            "threepp/renderers/vulkan/DeferredShade.cpp"
            "threepp/renderers/vulkan/ShadowMapPass.cpp"
            "threepp/renderers/vulkan/ProbeGI.cpp"
            "threepp/renderers/vulkan/PathTracer.cpp"
            "threepp/renderers/vulkan/HiZPyramid.cpp"
            "threepp/renderers/vulkan/VisibilityPass.cpp"
            "threepp/renderers/vulkan/OcclusionCull.cpp"
            "threepp/renderers/vulkan/InstanceExpand.cpp"
            "threepp/renderers/vulkan/DrawGen.cpp"
            "threepp/renderers/vulkan/ClusterPass.cpp"
            "threepp/renderers/vulkan/TlasGen.cpp"
            "threepp/renderers/vulkan/SwayPass.cpp"
            "threepp/renderers/vulkan/ParticleFieldPass.cpp"
            "threepp/renderers/vulkan/SmokeGrid.cpp"
            "threepp/renderers/vulkan/LiquidGrid.cpp"
            "threepp/renderers/vulkan/SpraySolver.cpp"
            "threepp/renderers/vulkan/WaterDisplacePipeline.cpp"
            "threepp/renderers/vulkan/WakeFieldPipeline.cpp"
            "threepp/renderers/vulkan/GrassWindPipeline.cpp"
            "threepp/renderers/vulkan/VertexSanitizePipeline.cpp"
            "threepp/renderers/vulkan/water/OceanFFT.cpp"
    )
    # AMD FidelityFX FSR 3.1 upscaler — compiled in only when enabled (it
    # includes the ffx-api headers). Replaces the built-in TAA upsampler at
    # runtime when the FSR context creates successfully; see FsrUpscaler.{hpp,cpp}.
    if (THREEPP_WITH_FSR)
        list(APPEND privateHeaders "threepp/renderers/vulkan/FsrUpscaler.hpp")
        list(APPEND sources        "threepp/renderers/vulkan/FsrUpscaler.cpp")
    endif ()
    # NVIDIA DLSS Super Resolution — compiled in only when enabled (it includes
    # the NGX headers). Replaces the built-in TAA upsampler (and outranks FSR)
    # at runtime when the NGX feature creates successfully; see DlssUpscaler.{hpp,cpp}.
    if (THREEPP_WITH_DLSS)
        list(APPEND privateHeaders "threepp/renderers/vulkan/DlssUpscaler.hpp")
        list(APPEND sources        "threepp/renderers/vulkan/DlssUpscaler.cpp")
    endif ()
endif ()

if (NOT DEFINED EMSCRIPTEN)
    list(APPEND privateHeaders
            "threepp/utils/LoadGlad.hpp"
    )
    list(APPEND sources
            "external/glad/glad.c"
            "threepp/utils/LoadGlad.cpp"
            # Deliberately NOT inside THREEPP_WITH_GLFW: a display-less EGL
            # context exists precisely because GLFW cannot make one. It reaches
            # libEGL through dlopen, so it adds no link-time dependency and
            # compiles to a throwing stub off Linux.
            "threepp/canvas/EglContext.cpp"
    )
endif ()

include("${PROJECT_SOURCE_DIR}/cmake/embed.cmake")

list(APPEND sources
        "${generatedSourcesDir}/threepp/EmbeddedFonts.cpp"
        "${generatedSourcesDir}/threepp/renderers/shaders/ShaderChunk.cpp"
)

# The embedded GL shader headers. Listed as target sources so their custom
# commands join the build graph — that is what makes editing a .glsl actually
# rebuild, instead of silently keeping the text embedded at configure time.
list(APPEND sources ${THREEPP_GENERATED_SHADER_HEADERS})

# threepp's own character (scripts/humanoid builds it), for HumanoidModel.
set(humanoidGlb "${PROJECT_SOURCE_DIR}/src/resources/humanoid.glb")
set(humanoidHeader "${generatedSourcesDir}/threepp/extras/character/HumanoidGlb.hpp")
add_custom_command(
        OUTPUT "${humanoidHeader}"
        COMMAND "${CMAKE_COMMAND}" "-DIN=${humanoidGlb}" "-DOUT=${humanoidHeader}" "-DNAME=HumanoidGlb"
                -P "${PROJECT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        DEPENDS "${humanoidGlb}" "${PROJECT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        COMMENT "Embedding humanoid.glb"
        VERBATIM)
list(APPEND sources "${humanoidHeader}")

add_library(threepp ${sources} ${privateHeaders} ${publicHeadersFull})
add_library(threepp::threepp ALIAS threepp)

# A shared threepp tells its consumers so: THREEPP_API (include/threepp/export.hpp)
# turns into dllimport for them and dllexport inside the library, which is the
# only way a static data member crosses a DLL boundary on Windows. PUBLIC, and
# never per-target, for the same ODR reason as THREEPP_WITH_AUDIO below.
if (BUILD_SHARED_LIBS)
    target_compile_definitions(threepp PUBLIC THREEPP_SHARED)
endif ()
# On Windows the DLL exports everything but the std:: template instantiations,
# which it has no room for (65 535 exports at most: LNK1189 from MSVC, "export
# ordinal too large" from MinGW) and no consumer ever resolves through it.
include(${PROJECT_SOURCE_DIR}/cmake/WindowsDllExports.cmake)
threepp_windows_dll_exports(threepp)
target_compile_features(threepp PUBLIC "cxx_std_20")

if (UNIX)
    target_link_libraries(threepp PRIVATE pthread dl)
endif ()

if (WIN32)
    # extras/sensors/RealSenseL515.cpp reads the L515's UVC interfaces through
    # Media Foundation and its calibration through WinUSB; these are Windows
    # system libraries.
    target_link_libraries(threepp PRIVATE mfplat mf mfreadwrite mfuuid ole32 winusb cfgmgr32)
endif ()

target_include_directories(threepp
        PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        PRIVATE
        "${generatedSourcesDir}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/earcut"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/nlohmann"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/quickhull"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/stb"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/pugixml"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/meshoptimizer"
)

# libwebp's internal includes are rooted at its package directory — vp8l_dec.c asks for
# "src/dec/vp8li_dec.h", not "vp8li_dec.h" — so the package directory itself goes on the
# include path, and BEFORE everything else so that no other root can answer a "src/..." query
# first. BEFORE has to precede the scope keyword: `PRIVATE BEFORE` parses BEFORE as a
# directory name and appends instead of prepending.
# The nested "src" entry is for the public header, which ImageLoader.cpp includes the way an
# outside consumer would, as "webp/decode.h".
target_include_directories(threepp BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/external/libwebp"
        "${CMAKE_CURRENT_SOURCE_DIR}/external/libwebp/src"
)

if (THREEPP_WITH_AUDIO)
    target_include_directories(threepp
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio"
    )
    # PUBLIC, unlike the other THREEPP_WITH_* macros: threepp/audio/Audio.hpp
    # and AudioPlaySession.hpp only EXIST in this configuration, so a consumer
    # (the editor) has to be able to ask. PUBLIC rather than per-target is also
    # what keeps the library and every consumer compiling AudioPlaySession.hpp
    # the same way — a per-target macro on a header branch is an ODR violation
    # waiting to happen (see the V-HACD note in apps/editor/CMakeLists.txt).
    target_compile_definitions(threepp PUBLIC THREEPP_WITH_AUDIO=1)
endif ()

if (THREEPP_WITH_USD)
    message("Using LightUSD: ${lightusd_SOURCE_DIR}")
    target_link_libraries(threepp PRIVATE tydra_next)
    target_include_directories(threepp PRIVATE
            "${lightusd_SOURCE_DIR}/src"
    )
    target_compile_definitions(threepp PRIVATE THREEPP_WITH_USD)
endif ()

if (NOT DEFINED EMSCRIPTEN)

    target_include_directories(threepp
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/external/glad"
    )

    if (THREEPP_USE_EXTERNAL_GLFW OR BUILD_SHARED_LIBS)
        # PUBLIC, not PRIVATE: a few consumers (the editor's window title, the
        # FPS demo's pointer lock) declare the GLFW entry points they need as
        # extern "C" and rely on them resolving at link time. In the static
        # build they come out of threepp itself, where GLFW's objects live; when
        # GLFW is its own library they have to link it, and this is the one
        # place that knows. The headers stay with the glfw target either way.
        target_link_libraries(threepp PUBLIC glfw)
    else ()
        target_include_directories(threepp SYSTEM BEFORE PRIVATE "external/glfw/include")
        if (APPLE)
            target_link_libraries(threepp PRIVATE "-framework IOKit")
            target_link_libraries(threepp PRIVATE "-framework Cocoa")
            target_link_libraries(threepp PRIVATE "-framework OpenGL")
        endif ()
    endif ()

endif ()

# EglContext.cpp calls dlopen/dlsym. Until now -ldl only ever reached the link
# line incidentally, via glfw and the PhysX SDK; on glibc 2.28 — the manylinux
# image the cluster's Python module is built in — dlopen still lives in
# libdl.so.2, so a build that drops those would fail to link a file that never
# declared what it needs. CMAKE_DL_LIBS is empty where it is not needed.
if (UNIX AND NOT APPLE AND NOT DEFINED EMSCRIPTEN)
    target_link_libraries(threepp PRIVATE ${CMAKE_DL_LIBS})
endif ()


if (THREEPP_WITH_VULKAN)
    find_package(Vulkan REQUIRED)
    # PUBLIC, because PUBLIC HEADERS branch on it: ImguiContext.hpp includes
    # imgui_impl_vulkan.h + VulkanRenderer.hpp behind it, RendererSettings.hpp
    # shows the Vulkan knobs behind it, and the header-only play sessions
    # (ParticleField, Granular, SplatSurface) drive the Vulkan backend behind it.
    # A consumer that does not see this macro therefore compiles a DIFFERENT
    # version of those headers than the library was built against — it silently
    # gets the OpenGL-only half, and two consumer targets in one binary that
    # disagree about it violate the ODR. Vulkan::Vulkan is already PUBLIC here,
    # so the include paths a consumer needs to compile those branches come along.
    target_compile_definitions(threepp PUBLIC THREEPP_WITH_VULKAN=1)
    target_link_libraries(threepp PUBLIC Vulkan::Vulkan)
    message(STATUS "Vulkan SDK: ${Vulkan_VERSION} (${Vulkan_LIBRARY})")

    # VMA single-header. SDK installs put it under <SDK>/Include/vma/, while
    # vcpkg's vulkan-memory-allocator port installs it directly at the
    # include root. Add the SDK's vma/ subdir if it exists so the source can
    # use the bare include "vk_mem_alloc.h" path either way.
    if (DEFINED ENV{VULKAN_SDK} AND EXISTS "$ENV{VULKAN_SDK}/Include/vma/vk_mem_alloc.h")
        target_include_directories(threepp PRIVATE "$ENV{VULKAN_SDK}/Include/vma")
        message(STATUS "VMA (SDK): $ENV{VULKAN_SDK}/Include/vma")
    elseif (Vulkan_INCLUDE_DIR AND EXISTS "${Vulkan_INCLUDE_DIR}/vma/vk_mem_alloc.h")
        target_include_directories(threepp PRIVATE "${Vulkan_INCLUDE_DIR}/vma")
        message(STATUS "VMA (Vulkan_INCLUDE_DIR): ${Vulkan_INCLUDE_DIR}/vma")
    else ()
        # Fall back to expecting <vk_mem_alloc.h> on the default include path
        # (vcpkg's vulkan-memory-allocator). find_path verifies it.
        find_path(VMA_INCLUDE_DIR vk_mem_alloc.h)
        if (NOT VMA_INCLUDE_DIR)
            message(FATAL_ERROR
                "Vulkan Memory Allocator (vk_mem_alloc.h) not found. "
                "Install Vulkan SDK with the VMA component, or "
                "`vcpkg install vulkan-memory-allocator`.")
        endif ()
        target_include_directories(threepp PRIVATE "${VMA_INCLUDE_DIR}")
        message(STATUS "VMA: ${VMA_INCLUDE_DIR}")
    endif ()

    # AMD FidelityFX FSR 3.1 upscaler (Windows-only, gated on THREEPP_WITH_FSR).
    # Fetches the SDK and links the prebuilt signed Vulkan ffx-api runtime; the
    # DLL ships every backend + precompiled shader, so there is no shader-build
    # step. The DLL is copied next to executables.
    if (THREEPP_WITH_FSR)
        include(${PROJECT_SOURCE_DIR}/cmake/FetchFidelityFX.cmake)
        target_include_directories(threepp PRIVATE "${FFX_INCLUDE_DIR}")
        # NB: the ffx-api entry points are resolved at runtime via LoadLibrary +
        # GetProcAddress (ffxLoadFunctions), NOT the import library — ffx_api.h
        # hard-codes __declspec(dllexport) for consumers, so linking + calling
        # directly produces a null forwarder (crash at address 0). Only the DLL
        # (copied below) is needed at runtime; the .lib is intentionally unused.
        target_compile_definitions(threepp PRIVATE THREEPP_WITH_FSR=1)

        if (WIN32 AND FFX_DLL)
            if (CMAKE_CONFIGURATION_TYPES)
                set(_ffx_dll_dest "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/$<CONFIG>")
            else ()
                set(_ffx_dll_dest "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
            endif ()
            add_custom_command(TARGET threepp POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${FFX_DLL}"
                    "${_ffx_dll_dest}/amd_fidelityfx_vk.dll"
                COMMENT "Copying amd_fidelityfx_vk.dll to output directory"
            )
        endif ()
    endif ()

    # NVIDIA DLSS Super Resolution (Windows-only, gated on THREEPP_WITH_DLSS).
    # Links the NGX static import lib (proper static linkage — no FFX-style
    # dllexport trap) and copies the signed production nvngx_dlss.dll next to
    # executables; the NGX runtime LoadLibrary's it at init (DlssUpscaler passes
    # the module directory as an explicit NGX search path for the .pyd case).
    if (THREEPP_WITH_DLSS)
        include(${PROJECT_SOURCE_DIR}/cmake/FetchDLSS.cmake)
        target_include_directories(threepp PRIVATE "${NGX_INCLUDE_DIR}")
        target_compile_definitions(threepp PRIVATE THREEPP_WITH_DLSS=1)
        # _d = dynamic CRT (/MD), matching threepp's default MSVC runtime;
        # the _dbg variant pairs with /MDd in Debug configs.
        target_link_libraries(threepp PRIVATE
            "$<IF:$<CONFIG:Debug>,${NGX_LIBRARY_DBG},${NGX_LIBRARY_REL}>")

        if (WIN32 AND NGX_DLSS_DLL)
            if (CMAKE_CONFIGURATION_TYPES)
                set(_ngx_dll_dest "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/$<CONFIG>")
            else ()
                set(_ngx_dll_dest "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
            endif ()
            add_custom_command(TARGET threepp POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${NGX_DLSS_DLL}"
                    "${_ngx_dll_dest}/nvngx_dlss.dll"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${NGX_DLSSD_DLL}"
                    "${_ngx_dll_dest}/nvngx_dlssd.dll"
                COMMENT "Copying nvngx_dlss.dll and nvngx_dlssd.dll to output directory"
            )
        endif ()
    endif ()

    include(${PROJECT_SOURCE_DIR}/cmake/CompileVulkanShaders.cmake)
    set(_vk_shaders "${CMAKE_CURRENT_SOURCE_DIR}/threepp/renderers/vulkan/shaders")
    # Compiled before a new device's other pipelines and never run
    # (primeShaderCompiler(), vulkan/VulkanResources.hpp).
    compile_vulkan_shader(threepp "${_vk_shaders}/first_compile.comp" kFirstCompileCompSpv)
    # Path-traced LIDAR scanner — private ray-tracing pipeline that emits
    # one beam per launched thread, evaluates the LIDAR equation in the
    # closest-hit shader, and writes per-beam returns back to the host
    # via a small SSBO. See vulkan/LidarScanner.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/lidar.rgen" kLidarRgenSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/lidar.rchit" kLidarRchitSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/lidar.rahit" kLidarRahitSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/lidar.rmiss" kLidarRmissSpv)
    # GPU event camera (DVS) detector — reads sceneCaptureBuf written by
    # the renderer's per-frame scene-capture path, updates per-pixel
    # log-luminance history, paints an RGBA8 accumulator image, copies
    # it into the host-visible readback ring.
    compile_vulkan_shader(threepp "${_vk_shaders}/event_detect.comp" kEventDetectCompSpv)
    # Fast deterministic shading for the event-camera pipeline. Reads the
    # raster G-buffer + material/light buffers, outputs a packed BGRA8
    # luma buffer matching the swapchain layout — feeds event_detect
    # without the deferred shade's stochastic noise.
    compile_vulkan_shader(threepp "${_vk_shaders}/event_shade.comp" kEventShadeCompSpv)
    # Debug-view resolve: samples one G-buffer channel and writes a readable
    # visualization to the swapchain (setHybridDebugView). Replaces a raw blit
    # that couldn't show the signed motion or integer ids attachments.
    compile_vulkan_shader(threepp "${_vk_shaders}/debug_resolve.comp" kDebugResolveCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/prefilter_env.comp" kPrefilterEnvCompSpv)
    # threepp::Sky on the deferred renderer: the Preetham model baked into mip 0
    # of the env image, in place, each frame its uniforms change
    # (vulkan/SkyBake.{hpp,cpp}); prefilter_env mips it.
    compile_vulkan_shader(threepp "${_vk_shaders}/sky_preetham.comp" kSkyPreethamCompSpv)
    # Post stack: progressive bloom pyramid (Jimenez 2014 — Karis 13-tap down
    # chain + 3x3 tent additive upsample, vulkan/BloomPass.{hpp,cpp}) + the
    # exposure/white-balance/tone-map/grade/sRGB composite that closes the
    # HDR path (vulkan/PostComposite.{hpp,cpp}).
    compile_vulkan_shader(threepp "${_vk_shaders}/bloom_down.comp" kBloomDownCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/bloom_up.comp" kBloomUpCompSpv)
    # Under DLSS / FSR the pyramid is built from the upscaled picture,
    # area-averaged back onto the render grid.
    compile_vulkan_shader(threepp "${_vk_shaders}/bloom_source.comp" kBloomSourceCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/post_composite.comp" kPostCompositeCompSpv)
    # Camera image formation: lens distortion + sensor noise on the FINISHED
    # frame, after the overlay pass so it covers everything the camera sees.
    # See vulkan/SensorPass.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/sensor_image.comp" kSensorImageCompSpv)
    # Thin-lens depth of field (layers by circle of confusion → mips and tile
    # radii → blur by lens share → full-res combine). See vulkan/DofPass.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_setup.comp" kDofSetupCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_down.comp" kDofDownCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_sparks.comp" kDofSparksCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_spark.vert" kDofSparkVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_spark.frag" kDofSparkFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_tile.comp" kDofTileCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_gather.comp" kDofGatherCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dof_combine.comp" kDofCombineCompSpv)
    # Gaussian-splat compute tile rasterizer (project -> prefix sum ->
    # deterministic expansion -> radix sort -> per-tile accumulation into
    # sceneHdr). See vulkan/SplatPass.{hpp,cpp} and shaders/splat_common.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_project.comp" kSplatProjectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_scan.comp" kSplatScanCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_scan_add.comp" kSplatScanAddCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_expand.comp" kSplatExpandCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_indirect.comp" kSplatIndirectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_radix_hist.comp" kSplatRadixHistCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_radix_scatter.comp" kSplatRadixScatterCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_range.comp" kSplatRangeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_raster.comp" kSplatRasterCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_checksum.comp" kSplatChecksumCompSpv)
    # Splat VOLUME BAKE — off the frame path entirely: one scatter + one resolve
    # recorded inside SplatPass::uploadCloud's staging one-shot, voxelizing a
    # rigid cloud once into the rgba16f medium that reflection legs march.
    # Own descriptor set layout (shaders/splat_bake_common.glsl), nothing shared
    # with the raster above. See plans/splat-volume-reflections.md.
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_bake_scatter.comp" kSplatBakeScatterCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_bake_resolve.comp" kSplatBakeResolveCompSpv)
    # Auto-exposure: log2-luma histogram over sceneHdr. See AutoExposure.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/lum_histogram.comp" kLumHistogramCompSpv)
    # LOCAL_CSE: the shade is the one shader whose optimization a build waits for.
    compile_vulkan_shader(threepp "${_vk_shaders}/deferred_shade.comp" kDeferredShadeCompSpv LOCAL_CSE)
    # No-ray-query variants (THREEPP_NO_RAY_QUERY, ray_query_stub.glsl): every
    # ray misses, for a device without VK_KHR_ray_query. DeferredShade picks
    # the set from VulkanContext::rayQuerySupported().
    compile_vulkan_shader(threepp "${_vk_shaders}/deferred_shade.comp" kDeferredShadeNoRtCompSpv
        VARIANT_SUFFIX nort DEFINES THREEPP_NO_RAY_QUERY LOCAL_CSE)
    # The frame's pixels sorted by what shading them takes, a list a class, each
    # drawn by a kernel of its own. See DeferredShade::recordSorted.
    compile_vulkan_shader(threepp "${_vk_shaders}/shade_sort.comp" kShadeSortCompSpv FOLD_FIRST)
    # The light points of an emitter list of many lamps, drawn beside the sort.
    compile_vulkan_shader(threepp "${_vk_shaders}/emitter_points.comp" kEmitterPointsCompSpv FOLD_FIRST)
    # Those kernels: deferred_shade.comp once for each class (kShadeClass*,
    # vulkan_shared.h, in this order). The class is a constant of the module, so
    # that what its pixels have no use for never reaches the driver's compiler.
    set(_shade_class 0)
    foreach (_name Sky Matte Glossy Water Special)
        math(EXPR _shade_class "${_shade_class} + 1")
        string(TOLOWER ${_name} _suffix)
        compile_vulkan_shader(threepp "${_vk_shaders}/deferred_shade.comp" kDeferredShade${_name}CompSpv
            VARIANT_SUFFIX ${_suffix} DEFINES SHADE_CLASS=${_shade_class}u FOLD_FIRST)
        # And without the rays for the fast mode (VulkanRenderer::setFastMode). Its
        # mirrors (the glossy class there), its special surfaces and the water whose
        # rays meet something (WATER_FEELERS, deferred_shade_00_common.glsl) keep the
        # ones above.
        if (_name MATCHES "^(Sky|Matte|Water)$")
            set(_no_rays THREEPP_NO_RAY_QUERY)
            if (_name STREQUAL "Water")
                list(APPEND _no_rays WATER_FEELERS)
            endif ()
            compile_vulkan_shader(threepp "${_vk_shaders}/deferred_shade.comp" kDeferredShadeFast${_name}CompSpv
                VARIANT_SUFFIX fast_${_suffix}
                DEFINES SHADE_CLASS=${_shade_class}u SHADE_FAST ${_no_rays} FOLD_FIRST)
        endif ()
    endforeach ()
    # The matte and glossy pixels' bounce ray under Ray Reconstruction, traced
    # ahead of their kernels by one that does nothing else.
    compile_vulkan_shader(threepp "${_vk_shaders}/gi_trace.comp" kGiTraceCompSpv FOLD_FIRST)
    # Demodulated-lighting filter + composite stages (formerly the two channels
    # of deferred_denoise.comp; shared pieces in deferred_filter_common.glsl,
    # picked up automatically by compile_vulkan_shader's *.glsl DEPENDS glob):
    #   deferred_gi_filter   — SVGF GI + soft-shadow ratio filter, recombine.
    #   deferred_refl_filter — reflection gloss reconstruction, recombine.
    compile_vulkan_shader(threepp "${_vk_shaders}/deferred_gi_filter.comp" kDeferredGiFilterCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/deferred_refl_filter.comp" kDeferredReflFilterCompSpv)
    # Clustered light culling (deferred): per-cell light index lists consumed
    # by deferred_shade's analytic direct split. See DeferredShade::recordClusterBuild.
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_build.comp" kClusterBuildCompSpv)
    # Froxel volumetric lighting (deferred): inject (per-froxel in-scatter of
    # the clustered point lights; no rays, so one blob for both modes) +
    # integrate (front-to-back LUT).
    compile_vulkan_shader(threepp "${_vk_shaders}/froxel_inject.comp" kFroxelInjectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/froxel_integrate.comp" kFroxelIntegrateCompSpv)
    # Particle billboard lighting (deferred): per-particle light field (sun ×
    # RT shadow, clustered lights, probe/env ambient) + camera→particle fog leg
    # for the overlay billboards. See DeferredShade::recordParticleLight.
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_light.comp" kParticleLightCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_light.comp" kParticleLightNoRtCompSpv
        VARIANT_SUFFIX nort DEFINES THREEPP_NO_RAY_QUERY)
    # Half-res volumetric cloud march (deferred): far-field raymarched cloud
    # deck + temporal reprojection. See DeferredShade::recordCloudMarch.
    compile_vulkan_shader(threepp "${_vk_shaders}/cloud_march.comp" kCloudMarchCompSpv)
    # Cloud shadow map (deferred): top-down cloud transmittance projected to the
    # ground. See DeferredShade::recordCloudShadow.
    compile_vulkan_shader(threepp "${_vk_shaders}/cloud_shadow.comp" kCloudShadowCompSpv)
    # The cloud layer as a panorama, for reflections and the sky past glass. See
    # DeferredShade::recordCloudSky.
    compile_vulkan_shader(threepp "${_vk_shaders}/cloud_sky.comp" kCloudSkyCompSpv)
    # Half-res ray-traced ambient occlusion + bent normals (deferred): short
    # cosine occlusion rays through the TLAS, temporally reprojected at half res.
    # See DeferredShade::recordRtao.
    compile_vulkan_shader(threepp "${_vk_shaders}/rtao.comp" kRtaoCompSpv)
    # The sun's fog march at half resolution, temporally accumulated (deferred):
    # the shade's own march over the shade's set. See DeferredShade::recordFogMarch.
    compile_vulkan_shader(threepp "${_vk_shaders}/fog_march.comp" kFogMarchCompSpv)
    # The diffuse GI gather at half resolution (deferred): the shade's own ray over
    # the shade's set, one thread per 2x2 block. See DeferredShade::recordGiGather.
    compile_vulkan_shader(threepp "${_vk_shaders}/gi_gather.comp" kGiGatherCompSpv)
    # The fast mode's light that no shadow map answers, at half resolution: the shade's
    # own lights over the shade's set. See DeferredShade::recordFastLight.
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_light.comp" kFastLightCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_light_even.comp" kFastLightEvenCompSpv)
    # And its sun, a ray at every pixel (DeferredShade::recordFastSun).
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_sun.comp" kFastSunCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_sun_even.comp" kFastSunEvenCompSpv)
    # And what its metals reflect, a ray at every pixel of theirs (DeferredShade::recordMetal).
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_metal.comp" kFastMetalCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/fast_metal_even.comp" kFastMetalEvenCompSpv)
    # The net of light under running water (deferred): the sun's rays through a River's
    # ripples, counted where they arrive. See DeferredShade::recordRiverNet.
    compile_vulkan_shader(threepp "${_vk_shaders}/river_net.comp" kRiverNetCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/probe_update.comp" kProbeUpdateCompSpv)
    # Progressive path trace of the current view (VulkanRenderer::pathTraceBegin) —
    # see PathTracer.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/path_trace.comp" kPathTraceCompSpv)
    # The same with its photons (the emitters' caustics), for a scene with
    # emitters and glass: compiled apart, so the camera paths of every other
    # scene carry none of its code.
    compile_vulkan_shader(threepp "${_vk_shaders}/path_trace.comp" kPathTracePhotonsCompSpv
        VARIANT_SUFFIX photons DEFINES PT_PHOTONS=1)
    compile_vulkan_shader(threepp "${_vk_shaders}/path_trace_resolve.comp" kPathTraceResolveCompSpv)
    # HiZ depth pyramid (occlusion-culling farthest-reduce) — see
    # HiZPyramid.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/hiz_build.comp" kHizBuildCompSpv)
    # Two-phase GPU occlusion culling (phase-1 filter + AABB-vs-HiZ test) —
    # see OcclusionCull.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/occl_cull.comp" kOcclCullCompSpv)
    # GPU per-instance world-matrix expansion (world = spanWorld ·
    # instanceMatrix[i]) — see InstanceExpand.{hpp,cpp} and
    # plans/gpu-driven-instances.md.
    compile_vulkan_shader(threepp "${_vk_shaders}/instance_expand.comp" kInstanceExpandCompSpv)
    # The G-buffer draw records of eligible instanced spans, written from the
    # expansion's world matrices (stage 2; DrawGen.{hpp,cpp}).
    compile_vulkan_shader(threepp "${_vk_shaders}/draw_gen.comp" kDrawGenCompSpv)
    # Virtualized geometry in the primary view (ClusterPass.{hpp,cpp},
    # plans/virtualized-geometry.md): cluster cull, the second phase's
    # recheck of what the last frame's depth hid, indirect args, places and
    # draw commands per 128 clusters, triangle expansion. The vertex shader is
    # gbuffer_indirect.vert with CLUSTER_MODE.
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_cull.comp" kClusterCullCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_recheck.comp" kClusterRecheckCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_args.comp" kClusterArgsCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_chunks.comp" kClusterChunksCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/cluster_expand.comp" kClusterExpandCompSpv)
    # The TLAS instance descriptors of eligible instanced spans (stage 5;
    # TlasGen.{hpp,cpp}).
    compile_vulkan_shader(threepp "${_vk_shaders}/tlas_gen.comp" kTlasGenCompSpv)
    # InstancedMesh::sway: the swaying instances' shear and the TLAS patch (SwayPass.{hpp,cpp}).
    compile_vulkan_shader(threepp "${_vk_shaders}/instance_sway.comp" kInstanceSwayCompSpv)
    # ParticleField density representation (plans/particle-field.md §3.3): one
    # thread per particle slot splats fixed-point sigma_t into a world-anchored
    # r32ui volume that every view's froxel pass then samples. See
    # ParticleFieldPass.{hpp,cpp} and shaders/particle_density.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_density_scatter.comp" kParticleDensityScatterCompSpv)
    # r32ui -> r16f mirror: hardware trilinear for the deferred shade's
    # per-pixel dust march (view-independent, unlike the froxel LUT read).
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_density_convert.comp" kParticleDensityConvertCompSpv)
    # ParticleField GRID SMOKE (ParticleField::GridSmoke): an Eulerian solver on the
    # device whose last pass writes the field's r32ui sigma_t volume, so the r16f
    # convert after it and everything downstream are the particle-dust code.
    # See SmokeGrid.{hpp,cpp} and shaders/smoke_common.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_forces.comp" kSmokeForcesCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_burn.comp" kSmokeBurnCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_predict.comp" kSmokePredictCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_curl.comp" kSmokeCurlCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_confine.comp" kSmokeConfineCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_advect.comp" kSmokeAdvectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_advect_fix.comp" kSmokeAdvectFixCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_diverge.comp" kSmokeDivergeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_jacobi.comp" kSmokeJacobiCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_project.comp" kSmokeProjectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_write.comp" kSmokeWriteCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_solid.comp" kSmokeSolidCompSpv)
    # A burning grid smoke's light: its glow summed per octant of the box, which
    # the renderer reads back and turns into point lights.
    compile_vulkan_shader(threepp "${_vk_shaders}/smoke_glow.comp" kSmokeGlowCompSpv)
    # ParticleField GRID LIQUID (ParticleField::GridLiquid): APIC water on a
    # staggered grid, every array a buffer by device address. See
    # LiquidGrid.{hpp,cpp} and shaders/liquid_common.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_solid.comp" kLiquidSolidCompSpv)
    # A body of any shape (GridLiquid::Body): its signed distance built from its triangles on a lattice round it.
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_body.comp" kLiquidBodyCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_seed.comp" kLiquidSeedCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_emit.comp" kLiquidEmitCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_p2g.comp" kLiquidP2gCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_bin.comp" kLiquidBinCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_pressure_args.comp" kLiquidPressureArgsCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_curvature.comp" kLiquidCurvatureCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_density_project.comp" kLiquidDensityProjectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_grid.comp" kLiquidGridCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_diverge.comp" kLiquidDivergeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_pressure.comp" kLiquidPressureCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_project.comp" kLiquidProjectCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_extrapolate.comp" kLiquidExtrapolateCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_g2p.comp" kLiquidG2pCompSpv)
    # The same with bodies in the box: what the solids take from the particles is summed (liquid_impulse.glsl).
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_g2p.comp" kLiquidG2pBodiesCompSpv
            VARIANT_SUFFIX bodies DEFINES BODY_IMPULSE)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_push.comp" kLiquidPushCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_splat.comp" kLiquidSurfaceSplatCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_band.comp" kLiquidSurfaceBandCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_sort.comp" kLiquidSortCompSpv)

    # Thrown water (ParticleField::Spray): SpraySolver.{hpp,cpp} and shaders/spray_common.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_break.comp" kSprayBreakCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_spawn.comp" kSpraySpawnCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_update.comp" kSprayUpdateCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_light.comp" kSprayLightCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_sort_hist.comp" kSpraySortHistCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_sort_scan.comp" kSpraySortScanCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_sort_scatter.comp" kSpraySortScatterCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/spray_publish.comp" kSprayPublishCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_resolve.comp" kLiquidSurfaceResolveCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_smooth.comp" kLiquidSurfaceSmoothCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_redistance.comp" kLiquidSurfaceRedistanceCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_surface_level.comp" kLiquidSurfaceLevelCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_white_count.comp" kLiquidWhiteCountCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_scan.comp" kLiquidScanCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_white_spawn.comp" kLiquidWhiteSpawnCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_white_update.comp" kLiquidWhiteUpdateCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_ocean_mark.comp" kLiquidOceanMarkCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_ocean_free.comp" kLiquidOceanFreeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_ocean_need.comp" kLiquidOceanNeedCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_ocean_spawn.comp" kLiquidOceanSpawnCompSpv)
    # The surface as a mesh: marching cubes into a scene mesh's own buffers.
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_mc_count.comp" kLiquidMcCountCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_mc_emit.comp" kLiquidMcEmitCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_blocks.comp" kLiquidBlocksCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_mc_bubbles.comp" kLiquidMcBubblesCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/liquid_mc_tail.comp" kLiquidMcTailCompSpv)
    # ParticleField DEVICE EMITTER (Ownership::Renderer,
    # plans/particle-atmosphere.md F-C): one thread per slot evaluates a
    # stateless closed-form trajectory and writes this frame's positions AND
    # the prevPositions the motion vectors reproject through, in one dispatch.
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_emit.comp" kParticleEmitCompSpv)
    # F5 surface interaction: a top-down height map of the static scene over one
    # field's footprint, one ray query per texel. The emitter solves its landing
    # against this map inside the closed form, so snow rests and rain splashes
    # with no collision pass and no per-particle state.
    compile_vulkan_shader(threepp "${_vk_shaders}/particle_height_bake.comp" kParticleHeightBakeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/skinning.comp" kSkinningCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/tet_skinning.comp" kTetSkinningCompSpv)
    # SoftMesh: SoftMeshSolver.{hpp,cpp} and shaders/soft_mesh_common.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/soft_mesh.comp" kSoftMeshCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/soft_mesh_fit.comp" kSoftMeshFitCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/soft_mesh_touch.comp" kSoftMeshTouchCompSpv)
    # River: RiverSolver.{hpp,cpp} and shaders/river_kernel.h, which the CPU shares.
    compile_vulkan_shader(threepp "${_vk_shaders}/river.comp" kRiverCompSpv)
    # Hair: HairSolver.{hpp,cpp} and shaders/hair_kernel.h, which the CPU shares.
    compile_vulkan_shader(threepp "${_vk_shaders}/hair.comp" kHairCompSpv)
    # FFT-based ocean (DisplacedMesh): Phillips spectrum, time-evolution,
    # IFFT (twiddle table + horizontal/vertical butterflies + permute) and
    # a vertex-displacement compute that writes into the BLAS vertex buffer.
    # Each shader is independent of the path tracer and only consumed by the
    # OceanFFT host classes (src/threepp/renderers/vulkan/water/).
    compile_vulkan_shader(threepp "${_vk_shaders}/phillips_spectrum.comp" kPhillipsSpectrumCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/dynamic_spectrum.comp" kDynamicSpectrumCompSpv)
    # The chop normals' variant (DisplacedMesh::Params::chopNormals): the same
    # source with its slope and displacement-gradient stores compiled in. The
    # plain compile above stays the shader the feature-off path has always run.
    compile_vulkan_shader(threepp "${_vk_shaders}/dynamic_spectrum.comp" kDynamicSpectrumChopCompSpv
        VARIANT_SUFFIX chop DEFINES OCEAN_CHOP=1)
    compile_vulkan_shader(threepp "${_vk_shaders}/ocean_chop_moments.comp" kOceanChopMomentsCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ifft_twiddle.comp" kIfftTwiddleCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ifft_horizontal.comp" kIfftHorizontalCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ifft_vertical.comp" kIfftVerticalCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ifft_permute.comp" kIfftPermuteCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ifft_shared.comp" kIfftSharedCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/water_displace.comp" kWaterDisplaceCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/water_displace.comp" kWaterDisplaceChopCompSpv
        VARIANT_SUFFIX chop DEFINES OCEAN_CHOP=1)
    # Crest foam (DisplacedMesh::Params::crestFoam): the deposit-and-decay pass
    # over the foam texture in the water's rest coordinates (water::CrestFoam).
    compile_vulkan_shader(threepp "${_vk_shaders}/foam_crest.comp" kFoamCrestCompSpv)
    # The wave climate's variant (DisplacedMesh::WaveClimate): the foam at three
    # sea states, for an ocean that has a climate map when its crest foam is made.
    compile_vulkan_shader(threepp "${_vk_shaders}/foam_crest.comp" kFoamCrestClimateCompSpv
        VARIANT_SUFFIX climate DEFINES OCEAN_CLIMATE_LEVELS=1)
    # The ocean's wake field (DisplacedMesh::WakeField): what propellers, jets
    # and paddles leave on the water, in world-anchored patches. See
    # WakeFieldPipeline.{hpp,cpp} and shaders/ocean_wake.glsl.
    compile_vulkan_shader(threepp "${_vk_shaders}/wake_field.comp" kWakeFieldCompSpv)
    # The tiles of a producer's patch its step writes (wake_tiles.comp).
    compile_vulkan_shader(threepp "${_vk_shaders}/wake_tiles.comp" kWakeTilesCompSpv)
    # Its ripples: a spectrum a patch, turned and forced (wake_ripple.comp),
    # through the ocean's own inverse FFT.
    compile_vulkan_shader(threepp "${_vk_shaders}/wake_ripple.comp" kWakeRippleCompSpv)
    # Its shore windows: the slice of the still scene at the waterline (ray
    # queries), the distance to it (jump flooding), and the foam the sea lays
    # where it drives into it.
    compile_vulkan_shader(threepp "${_vk_shaders}/shore_capture.comp" kShoreCaptureCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/shore_jfa.comp" kShoreJfaCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/shore_source.comp" kShoreSourceCompSpv)
    # ... the water along them near the camera, worked out as water (the shallow-water equations).
    compile_vulkan_shader(threepp "${_vk_shaders}/shore_wash.comp" kShoreWashCompSpv)
    # ... and the long waves' turn over the bed (the ray method, swept).
    compile_vulkan_shader(threepp "${_vk_shaders}/shore_refract.comp" kShoreRefractCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/grass_wind.comp" kGrassWindCompSpv)
    # Zero-copy vertex interop: finiteness repair over the EXPORTED position
    # buffer, the GPU stand-in for the CPU scan that guards every other BLAS
    # build (the host array is stale under interop). See VertexSanitizePipeline.
    compile_vulkan_shader(threepp "${_vk_shaders}/vertex_sanitize.comp" kVertexSanitizeCompSpv)
    # Raster G-buffer fragment stage — depth/normal/motion/IDs and the
    # material channels the deferred shade (deferred_shade.comp) starts
    # from instead of a primary ray.
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer.frag" kGbufferFragSpv)
    # Indirect-drawing variant of the G-buffer vertex shader. Reads per-mesh
    # data (model matrix, attribute buffer device addresses, flags) from an
    # SSBO indexed by gl_DrawIDEXT, fetches vertices via buffer references —
    # lets the whole gbuf pass ship as 1-3 vkCmdDrawIndirect calls instead
    # of N vkCmdDrawIndexed calls; see recordRasterGbufPass for the
    # dispatch side.
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_indirect.vert" kGbufferIndirectVertSpv)
    # Virtualized geometry: the same stage reading its triangle from the list ClusterPass wrote (a push-constant
    # address), the vertex stage of the cluster pipelines only. A define rather than a specialization constant, so
    # the module every other pipeline uses has no push constant in it at all.
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_indirect.vert" kGbufferIndirectClusterVertSpv
        VARIANT_SUFFIX cluster DEFINES CLUSTER_MODE)
    # The visibility pass (VisibilityPass): the same two vertex stages with the triangle's number as their one output,
    # the fragment stage that writes it, and the G-buffer's own fragment stage run once a pixel over the picture, its
    # inputs worked out from the triangle's corners.
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_indirect.vert" kGbufferVisVertSpv
        VARIANT_SUFFIX vis DEFINES VIS_MODE)
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_indirect.vert" kGbufferVisClusterVertSpv
        VARIANT_SUFFIX vis_cluster DEFINES VIS_MODE CLUSTER_MODE)
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_vis.frag" kGbufferVisFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer_vis.frag" kGbufferVisClusterFragSpv
        VARIANT_SUFFIX cluster DEFINES CLUSTER_MODE)
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuffer.frag" kGbufferResolveFragSpv
        VARIANT_SUFFIX resolve DEFINES VIS_RESOLVE)
    # ParticleField mesh representation: a SIBLING of gbuffer_indirect.vert
    # over the same render pass and the same fragment stage. It is separate
    # precisely because it breaks that file's one-instance-per-draw contract —
    # a field is one indirect draw whose instanceCount is the device-side live
    # count, so gl_InstanceIndex is the particle index there.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_gbuf.vert" kParticleFieldGbufVertSpv)
    # ParticleField BILLBOARD representation (plans/particle-atmosphere.md F-D):
    # a vertex-less camera-facing quad — one indirect draw of 4 vertices x the
    # device-side live count per field, corner from gl_VertexIndex and particle
    # from gl_InstanceIndex, everything else pulled by buffer_reference. Drawn
    # in the post-upscaler overlay slot, additive and unlit, so it needs neither
    # particle_light.comp nor a sort.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_billboard.vert" kParticleFieldBillboardVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_billboard.frag" kParticleFieldBillboardFragSpv)
    # The billboard HDR layer (BillboardHdrLayer): the field billboard
    # fragment stage writing LINEAR radiance into two rgba16f targets (the
    # alpha-over sprites and the additive ones), and the display-space
    # composite that tone-maps each target once (built-in TAA path, secondary
    # views; the DLSS/FSR path blends the layer in post_composite.comp).
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_billboard.frag" kParticleFieldBillboardLayerFragSpv
        VARIANT_SUFFIX layer DEFINES BB_HDR_LAYER)
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_hdr_layer.frag" kParticleFieldHdrLayerFragSpv)
    # The layer's own one-sample depth, copied (and, from a multisampled
    # overlay, reduced) from the overlay pass's depth.
    compile_vulkan_shader(threepp "${_vk_shaders}/billboard_layer_depth.frag" kBillboardLayerDepthFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/billboard_layer_depth.frag" kBillboardLayerDepthMsFragSpv
        VARIANT_SUFFIX ms DEFINES DEPTH_MS)
    # R8 of plans/particle-volumetric-sprites: the transmittance PREPASS. One
    # thread per slot marches the field's density volume toward the eye and
    # toward the sun and writes the pair packed into one uint, which the
    # billboard vertex stage then fetches. It used to march in that stage, four
    # times per particle (a quad has four vertices and the march origin is the
    # particle centre) — measured at +9.4 ms for 4M sprites.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_transmit.comp" kParticleFieldTransmitCompSpv)
    # The geometry half of T_sun: one ray query per particle toward the sun
    # against the scene TLAS, folded into the word the prepass above just
    # wrote. A separate module and not four lines in that one because a ray
    # query is a CAPABILITY — every volumetric field on every device compiles
    # the prepass, including devices with no ray query at all.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_sun_occlude.comp" kParticleFieldSunOccludeCompSpv)
    # F4 (1): the billboard-only bloom composite. The glow-enabled fields are
    # drawn a SECOND time into a small offscreen linear-HDR target, the shared
    # bloom_down/bloom_up pyramid runs on that target alone, and this fullscreen
    # pass adds the result into the swapchain inside the same overlay
    # render-pass instance the billboards always composited in — so they get a
    # bloom without the composite point moving out of the post-upscaler slot
    # that keeps them clear of TAA/DLSS/FSR entirely.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_glow.frag" kParticleFieldGlowFragSpv)
    # F4 (1), depth: the glow SOURCE target is half extent and the overlay's
    # depth is full extent, so the second draw of the glow-enabled fields has
    # nothing to depth-test against without a reduction. This fullscreen pass
    # writes that reduced buffer (compute cannot target a depth-aspect image).
    # Two variants because the overlay's depth is multisampled exactly when the
    # Canvas asked for antialiasing, and a sampler2D and a sampler2DMS are
    # different types in GLSL.
    compile_vulkan_shader(threepp "${_vk_shaders}/billboard_glow_depth.frag" kBillboardGlowDepthFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/billboard_glow_depth.frag" kBillboardGlowDepthMsFragSpv
        VARIANT_SUFFIX ms DEFINES DEPTH_MS)
    # BillboardRepr::softDistance: the scene's linear view depth, one float per
    # pixel in a buffer the billboard fragment stage reads by address, so a quad
    # through the ground fades into it instead of being cut along a line. Built
    # from the depth the sprites are tested against, which is multisampled
    # exactly when the overlay is, hence the same two variants as above.
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_soft_depth.comp" kParticleFieldSoftDepthCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/particlefield_soft_depth.comp" kParticleFieldSoftDepthMsCompSpv
        VARIANT_SUFFIX ms DEFINES DEPTH_MS)
    # MSAA G-buffer dominant-sample resolve (VulkanRenderer::setGbufferMsaa,
    # opt-in, default off). gbuf_resolve.comp picks the majority-covering
    # instance per pixel from the K raster samples and writes it into the
    # single-sample resolve targets every existing consumer already reads;
    # gbuf_resolve_depth.frag (over overlay_fullscreen.vert) is a companion
    # fullscreen pass that resolves depth (compute can't target a depth-aspect
    # image). See GbufResolve.{hpp,cpp}.
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuf_resolve.comp" kGbufResolveCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/gbuf_resolve_depth.frag" kGbufResolveDepthFragSpv)
    # Hybrid raster TAA: the temporal resolve after the post composite. The first pass
    # finds where the history no longer holds; the second averages taaInput into it →
    # swapchain + new history.
    compile_vulkan_shader(threepp "${_vk_shaders}/taa_change.comp" kTaaChangeCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/taa_resolve.comp" kTaaResolveCompSpv)
    # Post-TAA RCAS sharpen (FidelityFX-style) — restores detail the temporal
    # resolve softens. See vulkan/TaaResolve.cpp (folded into that pass).
    compile_vulkan_shader(threepp "${_vk_shaders}/rcas.comp" kRcasCompSpv)
    # Still-pixel average after DLSS Ray Reconstruction, also vulkan/TaaResolve.cpp.
    compile_vulkan_shader(threepp "${_vk_shaders}/rr_settle.comp" kRrSettleCompSpv)
    # Post-TAA motion blur (McGuire 2012 tile-max + reconstruction), also
    # folded into vulkan/TaaResolve.cpp. Opt-in via setMotionBlur.
    compile_vulkan_shader(threepp "${_vk_shaders}/motion_tilemax.comp" kMotionTilemaxCompSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/motion_blur.comp" kMotionBlurCompSpv)
    # FSR reactive-mask generator (G-buffer IDs flags -> R8). Shared by the
    # DLSS path as its bias-current-color mask (same deformer-flag input), so
    # compile it when either upscaler is enabled.
    if (THREEPP_WITH_FSR OR THREEPP_WITH_DLSS)
        compile_vulkan_shader(threepp "${_vk_shaders}/fsr_reactive.comp" kFsrReactiveCompSpv)
        compile_vulkan_shader(threepp "${_vk_shaders}/dlss_bias.comp" kDlssBiasCompSpv)
    endif ()
    # Hybrid raster overlay: wireframe + Line/LineSegments draw on top of
    # the post-TAA swapchain image. Depth-tested against the G-buffer's
    # depth attachment so overlays are correctly occluded by path-traced
    # geometry. Only runs when the scene has overlay objects.
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay.vert" kOverlayVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay.frag" kOverlayFragSpv)
    # Scene-inject for the hardware-MSAA overlay pass: a fullscreen triangle
    # that seeds the multisampled overlay target with the already-composited
    # scene (copied to a 1-sample scratch) before any overlay geometry draws.
    # Only used when Canvas antialiasing > 1.
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_fullscreen.vert" kOverlayFullscreenVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_inject.frag" kOverlayInjectFragSpv)
    # Overlay depth prepass — writes unjittered depth so the wireframe
    # overlay's depth test compares like-with-like (the main G-buffer
    # depth is jittered for TAA).
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_depth.vert" kOverlayDepthVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_depth.frag" kOverlayDepthFragSpv)
    # Overlay depth import — the G-buffer's depth resampled into the overlay
    # depth attachment when the only overlay content is ParticleField
    # billboards (no second rasterization of the scene for a few sprites).
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_depth_import.vert" kOverlayDepthImportVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_depth_import.frag" kOverlayDepthImportFragSpv)
    # Shadow maps (ShadowMapPass): the casters' depth, with the cutout test.
    compile_vulkan_shader(threepp "${_vk_shaders}/shadow_depth.vert" kShadowDepthVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/shadow_depth.frag" kShadowDepthFragSpv)
    # Splat depth stamp — the same depth buffer, written a second time from
    # the Gaussian-splat depth AOV, so the overlay is occluded by a cloud in
    # front of it (the compositor is compute and has no depth attachment).
    # Pairs with overlay_fullscreen.vert.
    compile_vulkan_shader(threepp "${_vk_shaders}/splat_overlay_depth.frag" kSplatOverlayDepthFragSpv)
    # Overlay variant with per-vertex color input — used by Line /
    # LineSegments when geometry has a "color" attribute AND material
    # has vertexColors=true (e.g. AxesHelper).
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_color.vert" kOverlayColorVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_color.frag" kOverlayColorFragSpv)
    # Overlay variant for Points objects — POINT_LIST topology, writes
    # gl_PointSize from the push constant, discards fragments outside
    # a unit-radius disk for round LIDAR-style dots.
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_point.vert" kOverlayPointVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_point.frag" kOverlayPointFragSpv)
    # Lit split-screen pane meshes — a secondary scissored render() draws its
    # meshes depth-tested and sun+ambient lit over a cleared background,
    # instead of the flat HUD fills (the editor's camera preview).
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_mesh_lit.vert" kOverlayMeshLitVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_mesh_lit.frag" kOverlayMeshLitFragSpv)
    # Lit pane sky — fullscreen equirect background for the lit pane, sampling
    # the same envImage the deferred primary miss shows (over
    # overlay_fullscreen.vert).
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_pane_sky.frag" kOverlayPaneSkyFragSpv)
    # threepp::Windscreen (WindscreenPass): the glass's tint and its drops,
    # drawn at the end of the overlay pass over a copy of the finished picture.
    compile_vulkan_shader(threepp "${_vk_shaders}/windscreen_pane.vert" kWindscreenPaneVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/windscreen_pane.frag" kWindscreenPaneFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/windscreen_film.frag" kWindscreenFilmFragSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/windscreen_drop.vert" kWindscreenDropVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/windscreen_drop.frag" kWindscreenDropFragSpv)
    # HUD sprite (TextSprite + Sprite) — alpha-blended quad with per-sprite
    # combined-image-sampler binding. Walked from the user's HUD scene during
    # the ortho overlay pass, after TAA, depth disabled.
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_sprite.vert" kOverlaySpriteVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/overlay_sprite.frag" kOverlaySpriteFragSpv)
    # The interface (threepp/ui), one instanced quad per primitive.
    compile_vulkan_shader(threepp "${_vk_shaders}/ui.vert" kUiVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/ui.frag" kUiFragSpv)
    # World-space particle billboards (ParticleSprites). The Vulkan backend has no
    # generic ShaderMaterial path, so the particle Mesh is drawn by a dedicated
    # billboard pass in the post-TAA overlay block — depth-tested against the
    # G-buffer depth, composited onto the swapchain. Two blend variants (alpha /
    # additive) selected per material at draw time.
    compile_vulkan_shader(threepp "${_vk_shaders}/particle.vert" kParticleVertSpv)
    compile_vulkan_shader(threepp "${_vk_shaders}/particle.frag" kParticleFragSpv)
    # World-space Sprite billboards (screenSpace == false) — perspective,
    # depth-tested counterpart to the ortho overlay_sprite HUD path. Shares
    # overlay_sprite.frag; only the vertex shader differs (perspective reverse-Z,
    # no GL z-remap). Drawn in the post-TAA overlay block.
    compile_vulkan_shader(threepp "${_vk_shaders}/sprite3d.vert" kSprite3dVertSpv)
endif ()


# MSVC compiles one file at a time unless told otherwise. MSBuild parallelises
# across PROJECTS, and threepp is a single project of ~640 sources, so without
# /MP the whole library is built by one cl.exe serially — on the Visual Studio
# generator, which is what scikit-build-core uses for the Python wheels and what
# the IDE uses locally. Measured on 12 cores: 7.32 min -> 1.96 min (3.7x), with a
# byte-for-byte identical threepp.lib, since /MP only changes how many compiler
# processes run, not what they emit.
#
# Set as a compile OPTION, not by overriding CMAKE_CXX_FLAGS: passing
# -DCMAKE_CXX_FLAGS=/MP replaces the platform defaults and silently drops /EHsc,
# which changes the exception model and shrank the library by 11% when measured.
#
# Harmless on Ninja, which already parallelises per file — cl.exe given /MP and a
# single input just compiles it. No PCH in this build, so no interaction there.
if (MSVC)
    target_compile_options(threepp PRIVATE /MP)

    # RelWithDebInfo is MSVC's /O2 /Ob1: full optimization, but only functions
    # marked `inline` are inlined. Everything else — the non-`inline` helpers
    # that make up most of the per-frame CPU work — stays a call. Release gets
    # /Ob2 and MinSizeRel deliberately keeps /Ob1 (that is what "min size"
    # means), so only the profile config needs correcting.
    #
    # This is the config every CPU-phase A/B in this tree is measured in, so
    # leaving it at /Ob1 does not just cost time — it measures the wrong
    # inliner. The same trap once cost a template-heavy RL example 10x until
    # it forced /Ob2.
    #
    # No float results move: /fp:precise on x64 has no x87 excess precision to
    # spill and the SSE2 baseline offers nothing to contract into, so an
    # inlining decision cannot change a rounded value. The cost is that
    # RelWithDebInfo stack traces get shallower.
    # Rewritten rather than appended: appending /Ob2 leaves /Ob1 on the command
    # line too, and while the last /Ob wins, cl reports D9025 for every single
    # translation unit. Editing the config flags here is directory-scoped, so it
    # reaches the library and nothing above it.
    string(REPLACE "/Ob1" "/Ob2" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
    if (NOT CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "/Ob2")
        # A toolchain file or preset replaced the stock flags; append instead.
        string(APPEND CMAKE_CXX_FLAGS_RELWITHDEBINFO " /Ob2")
    endif ()
endif ()

# A regular COFF object holds at most 32,767 sections, and MinGW GCC gives every
# inline function and template instantiation its own .text$, .xdata$, .pdata$ and,
# in Debug, .debug_frame$ section. Past the limit, linking the shared library
# fails with "relocation truncated to fit: IMAGE_REL_AMD64_SECREL". ObjectLoader
# crossed it as one file (~34k) and GLTFLoader was next (~25k); both are now split
# so that no part is past ~20k. Splitting fixes the files that were measured; this
# keeps the next one that grows from breaking the build, so it is set for the
# whole target. GLRenderer.cpp (~21k) is the largest left. It is the GNU assembler's
# equivalent of MSVC's /bigobj. GCC only: Clang's integrated assembler switches
# to big-obj by itself.
if (MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(threepp PRIVATE -Wa,-mbig-obj)
endif ()

if (THREEPP_TREAT_WARNINGS_AS_ERRORS)
    # Treat warnings as errors,
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(threepp PRIVATE "-Wall" "-Wextra")
        target_compile_options(threepp PRIVATE
                "-Wno-parentheses" "-Wno-reorder" "-Wno-reorder-ctor"
                "-Wno-missing-field-initializers" "-Wno-overloaded-virtual"
                "-Wno-unused-parameter" "-Wno-dollar-in-identifier-extension")
        target_compile_options(threepp PRIVATE "-Werror")
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_compile_options(threepp PRIVATE "/WX")
    endif ()
endif ()
