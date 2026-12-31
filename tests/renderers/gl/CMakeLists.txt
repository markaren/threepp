
add_test_executable(GLRenderLists_test)
add_test_executable(GLUniforms_test)

# Lights::setup's version, which tells a wired material its copy of the light
# state is stale: slot identity, not only the counts. No GL.
add_test_executable(LightsStateVersion_test)

# Source-level check on ProgramParameters::hash(); needs the two files at runtime.
add_test_executable(GLProgramCacheKey_test)
target_compile_definitions(GLProgramCacheKey_test PRIVATE
        PROGRAM_PARAMETERS_DIR="${PROJECT_SOURCE_DIR}/src/threepp/renderers/gl")

# End-to-end GL pixel tests. These construct a Canvas, so they need GLFW and a
# display server; xvfb-run is used when available so they work in headless CI.
# On a runner with no GL driver at all, Canvas construction throws — reported as
# skipped rather than failed.
if (THREEPP_WITH_GLFW)
    function(add_gl_render_test name)
        add_executable(${name} ${name}.cpp)
        target_link_libraries(${name} PRIVATE threepp Catch2::Catch2WithMain)
        target_include_directories(${name} PRIVATE
                "${PROJECT_SOURCE_DIR}/src"
                "${CMAKE_CURRENT_SOURCE_DIR}")
        target_compile_definitions(${name} PRIVATE DATA_FOLDER="${THREEPP_DATA_DIR}")

        find_program(XVFB_RUN xvfb-run)
        if (XVFB_RUN)
            add_test(NAME ${name} COMMAND ${XVFB_RUN} -a $<TARGET_FILE:${name}>)
        else ()
            add_test(NAME ${name} COMMAND ${name})
        endif ()

        set_tests_properties(${name} PROPERTIES
                SKIP_REGULAR_EXPRESSION "WGL: The driver does not appear to support OpenGL")
    endfunction()

    add_gl_render_test(GLRenderer_test)
    add_gl_render_test(GLUi_test)
    add_gl_render_test(GLRiver_test)
    add_gl_render_test(GLFurnace_test)
    add_gl_render_test(GLTransmissionTint_test)
    add_gl_render_test(GLEnvSun_test)
    add_gl_render_test(GLShadowMap_test)
    add_gl_render_test(GLBackgroundOrtho_test)
    add_gl_render_test(GLSensorScan_test)
    add_gl_render_test(GLToneMapping_test)
    add_gl_render_test(GLSpecularBRDF_test)
    add_gl_render_test(GLPostProcessing_test)
    add_gl_render_test(GLHdrFrame_test)
    add_gl_render_test(GLToneMapOutput_test)
    add_gl_render_test(GLReflector_test)
    add_gl_render_test(GLOcean_test)
    add_gl_render_test(GLParticleField_test)
    add_gl_render_test(GLParticleVolumes_test)
    add_gl_render_test(GLLabels_test)
    add_gl_render_test(GLWind_test)
    add_gl_render_test(GLLodFade_test)
    add_gl_render_test(GLRowGroups_test)
    add_gl_render_test(GLSplatCloud_test)
    add_gl_render_test(GLCylinderSeam_test)
    add_gl_render_test(GLLineDashed_test)
    add_gl_render_test(GLLightMap_test)
    add_gl_render_test(GLNormalMaterial_test)
    add_gl_render_test(GLCustomBlending_test)
    add_gl_render_test(GLCopyTextureAlignment_test)
    add_gl_render_test(GLFogToggle_test)
    add_gl_render_test(GLHeightFog_test)
    add_gl_render_test(GLPointShadowOrigin_test)
    add_gl_render_test(GLCubeMapLifetime_test)
    add_gl_render_test(GLGroupMaterialIndex_test)
    add_gl_render_test(GLMorphTargets_test)
    add_gl_render_test(GLFogColorSpace_test)
    add_gl_render_test(GLTextureNameReuse_test)
    # The image-space camera model (intrinsics, lens + overscan, vignetting,
    # chromatic aberration, sensor noise) against the closed forms.
    add_gl_render_test(GLSensorCamera_test)
    add_gl_render_test(GLProgramNameReuse_test)
    add_gl_render_test(GLUniformGuards_test)
    add_gl_render_test(GLFramebufferNameReuse_test)
    add_gl_render_test(GLReplacedAttribute_test)
    add_gl_render_test(GLSceneLights_test)
    add_gl_render_test(GLEnvironmentKnobs_test)
    add_gl_render_test(GLMaterialsR186_test)
    add_gl_render_test(GLSurveyFixes_test)
    add_gl_render_test(GLOnBeforeCompile_test)
    add_gl_render_test(GLParticleSprites_test)
    add_gl_render_test(GLGltfNormalMap_test)
    add_gl_render_test(GLMirroredNormalMap_test)
    add_gl_render_test(GLNumericLocale_test)
    add_gl_render_test(GLPlanarReflection_test)
    add_gl_render_test(GLUnknownMaterial_test)
    add_gl_render_test(CanvasAnimateOnce_test)

    # GLNumericLocale_test's one case skips where no comma-decimal locale is
    # installed, and Catch2 3.4 exits 4 when every case skipped, which CTest
    # reads as a failure. Not SKIP_RETURN_CODE 4: it also exits 4 on exactly
    # four failed assertions. The message appears only on a skip.
    set_property(TEST GLNumericLocale_test APPEND PROPERTY
            SKIP_REGULAR_EXPRESSION "no comma-decimal locale is installed")
endif ()
