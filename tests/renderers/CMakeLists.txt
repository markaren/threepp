
add_subdirectory(gl)

# First-party BC7 mode-6 encoder, round-tripped against the renderer's own
# BCnDecode — pins the palette weights / P-bit / anchor conventions the two
# sides must agree on.
add_test_executable(BC7Encode_test)

# CPU wave-height query of the FFT ocean against an analytic Gerstner wave: the
# choppy-displacement inversion and the cascade-1 rotation. No device needed.
add_test_executable(DisplacedMeshSampleHeight_test)

# marine::VesselWash (what a vessel leaves on the ocean's wake field)
# against the numbers of the Python class it is a port of. No device needed.
add_test_executable(VesselWash_test)

# Canvas manual placement, pre-window paths only: a requested position()
# surfaces through the getter, and setPosition() before the window exists
# records the request. The canvas is headless and never animated, so no window
# is created and no GPU or display is needed.
if (THREEPP_WITH_GLFW)
    add_test_executable(CanvasPosition_test)
    # Whether the GLFW being linked has the Null platform (3.4+). Without it a
    # display-less Linux box cannot construct a canvas at all — glfwInit fails
    # on X11 — and the test skips itself rather than reporting a defect in code
    # it never reached. Ubuntu 22.04's libglfw3-dev is 3.3.x, which is what the
    # ASan job (THREEPP_USE_EXTERNAL_GLFW=ON, no Xvfb) builds against.
    set(_null_platform 1)
    if (THREEPP_USE_EXTERNAL_GLFW AND glfw3_VERSION AND glfw3_VERSION VERSION_LESS 3.4)
        set(_null_platform 0)
    endif ()
    target_compile_definitions(CanvasPosition_test PRIVATE
            THREEPP_GLFW_HAS_NULL_PLATFORM=${_null_platform})
    unset(_null_platform)
    # On such a machine the guard above skips every case. Catch2 then exits 4,
    # but it also exits with the number of failed assertions, so that code would
    # read four failures as a skip. The guard's message appears only on a skip.
    set_tests_properties(CanvasPosition_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "predates the Null platform")
endif ()

# Vulkan deferred golden-image regression net. Plain exit-code program (not
# Catch2): renders fixed deterministic scenes and compares to committed PPM
# references via examples/libs/capture_util.hpp. Needs an RT-capable GPU at
# runtime → exits 42 (CTest "Skipped") where there isn't one. References are
# GPU-specific, so this is a local pre-push check, not a hard cross-hardware gate.
if (THREEPP_WITH_VULKAN AND THREEPP_WITH_GLFW)
    # The setup step of the fixture vulkan_pipelines, which every Vulkan test
    # here requires (the loop at the end of this block): it builds the
    # pipelines they share once, before any of them starts, so that after a
    # shader edit the cold compiles run there, in parallel, rather than in
    # whichever tests reach them first (VulkanPipelineWarmup.cpp has the
    # details). A few seconds when warm. CTest adds it to any run that selects
    # a test requiring it; `ctest -FS vulkan_pipelines` leaves it out.
    # A plain exit-code Vulkan test: <name>.cpp linked against threepp, run by
    # CTest, exit 42 (no Vulkan device) reported as Skipped. SRC includes src/
    # (the renderer's own headers); CAPTURE also examples/libs
    # (capture_util.hpp); DATA and PROJECT define DATA_FOLDER and
    # PROJECT_FOLDER; NORT registers <name minus _test>_nort_test too, the same
    # binary with THREEPP_VULKAN_NO_RT=1; TIMEOUT and ENVIRONMENT go on every
    # registration.
    function(add_vulkan_test name)
        cmake_parse_arguments(VT "SRC;CAPTURE;DATA;PROJECT;NORT" "TIMEOUT" "ENVIRONMENT" ${ARGN})
        add_executable(${name} ${name}.cpp)
        target_link_libraries(${name} PRIVATE threepp)
        if (VT_SRC OR VT_CAPTURE)
            target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/src")
        endif ()
        if (VT_CAPTURE)
            target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/examples/libs")
        endif ()
        if (VT_DATA)
            target_compile_definitions(${name} PRIVATE DATA_FOLDER="${THREEPP_DATA_DIR}")
        endif ()
        if (VT_PROJECT)
            target_compile_definitions(${name} PRIVATE PROJECT_FOLDER="${PROJECT_SOURCE_DIR}")
        endif ()
        set(_props SKIP_RETURN_CODE 42)
        if (VT_TIMEOUT)
            list(APPEND _props TIMEOUT ${VT_TIMEOUT})
        endif ()
        add_test(NAME ${name} COMMAND ${name})
        set_tests_properties(${name} PROPERTIES ${_props})
        if (VT_ENVIRONMENT)
            set_tests_properties(${name} PROPERTIES ENVIRONMENT "${VT_ENVIRONMENT}")
        endif ()
        if (VT_NORT)
            string(REGEX REPLACE "_test$" "_nort_test" _nort ${name})
            set(_nortEnv THREEPP_VULKAN_NO_RT=1 ${VT_ENVIRONMENT})
            add_test(NAME ${_nort} COMMAND ${name})
            set_tests_properties(${_nort} PROPERTIES ${_props} ENVIRONMENT "${_nortEnv}")
        endif ()
    endfunction()

    add_executable(VulkanPipelineWarmup VulkanPipelineWarmup.cpp)
    target_link_libraries(VulkanPipelineWarmup PRIVATE threepp)
    add_test(NAME VulkanPipelineWarmup COMMAND VulkanPipelineWarmup)
    set_tests_properties(VulkanPipelineWarmup PROPERTIES FIXTURES_SETUP vulkan_pipelines)

    # The validation layer. Two tests turn it on themselves, because the layer
    # is what detects their bug: VulkanValidation (and _nort) and FreedMesh. The
    # others check for zero validation errors only when it is on:
    # THREEPP_VULKAN_VALIDATION=1 (or a debug build) runs the suite that way. With
    # the layer on, each shade pipeline takes 4-7 s to create even from a warm
    # cache: the thirteen tests that forced it until 2026-11 took 386 s summed
    # with it and 173 s without (their 16 registrations, ctest -j4, warm cache,
    # RTX 4060 laptop).

    # The Depth AOV decoded to planar depth under perspective and orthographic
    # cameras (what Python's read_depth returns). Catch2; the end-to-end case
    # SKIPs without a ray-tracing device.
    add_test_executable(VulkanDepthAov_test)

    # The lidar behind glass, in all eight density volumes and in height fog,
    # and the event camera's shading, against closed forms.
    add_test_executable(VulkanSensorMedia_test)
    set_tests_properties(VulkanSensorMedia_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan (ray tracing )?device")

    # More ranging sensors than the scanner runs at a time, and the time and
    # pose of a colour camera's pictures in the editor's sensor session.
    add_test_executable(VulkanSensorLoop_test)
    target_link_libraries(VulkanSensorLoop_test PRIVATE threepp_editor_core)
    set_tests_properties(VulkanSensorLoop_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan (ray tracing )?device")

    # Pixels a small scene has to show, in values worked out by hand: counts,
    # lamp ranges, missing normals, layers, alpha maps, blending, area lights,
    # material groups, shadow maps, an edit as a view is added, split screens,
    # the stars of a night sky.
    # In three processes, each with and without ray tracing: a case makes a
    # renderer or two for DLSS and as many without it, and each leaves its
    # device to the OS (ExitPolicy.hpp), 117 MB of video memory. With some 27 of
    # them in one process the device was lost on an RTX 4060 laptop that ran at
    # reduced power.
    add_executable(VulkanPicture_test VulkanPicture_test.cpp)
    target_link_libraries(VulkanPicture_test PRIVATE threepp Catch2::Catch2WithMain)
    target_include_directories(VulkanPicture_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
    foreach (_part RANGE 0 2)
        add_test(NAME VulkanPicture_test_${_part}
                COMMAND VulkanPicture_test --shard-count 3 --shard-index ${_part})
        set_tests_properties(VulkanPicture_test_${_part} PROPERTIES
                SKIP_REGULAR_EXPRESSION "no Vulkan device")
        add_test(NAME VulkanPicture_nort_test_${_part}
                COMMAND VulkanPicture_test --shard-count 3 --shard-index ${_part})
        set_tests_properties(VulkanPicture_nort_test_${_part} PROPERTIES
                SKIP_REGULAR_EXPRESSION "no Vulkan device"
                ENVIRONMENT THREEPP_VULKAN_NO_RT=1)
    endforeach ()

    # Attributes replaced by new ones rather than edited (setFromPoints,
    # setAttribute, setIndex), on meshes, lines and points.
    add_test_executable(VulkanReplacedAttribute_test)
    set_tests_properties(VulkanReplacedAttribute_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan device")

    # Meshes and instances with a negative scale, against the box they mirror.
    add_test_executable(VulkanMirroredMesh_test)
    set_tests_properties(VulkanMirroredMesh_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan device")
    # ...and with shadow maps in place of traced shadows.
    add_test(NAME VulkanMirroredMesh_nort_test COMMAND VulkanMirroredMesh_test)
    set_tests_properties(VulkanMirroredMesh_nort_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan device"
            ENVIRONMENT THREEPP_VULKAN_NO_RT=1)

    # The G-buffer drawn as a visibility buffer against the one drawn straight,
    # over a scene with a mesh of every kind, and the rule that picks it.
    add_test_executable(VulkanVisibilityBuffer_test)
    set_tests_properties(VulkanVisibilityBuffer_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan device|cannot draw one")

    add_vulkan_test(VulkanGolden_test CAPTURE DATA PROJECT)

    # The cloud layer beyond its own pixels: its shadows on the ground, the
    # clouds in a mirror and through glass, and the ground under a closed deck.
    add_vulkan_test(VulkanCloudLayer_test NORT)

    # scene.environmentIntensity / backgroundIntensity / environmentRotation on
    # the Vulkan path (GLEnvironmentKnobs_test is the GL twin). Same plain
    # exit-code shape and skip code as the golden test.
    add_vulkan_test(VulkanEnvKnobs_test)

    # An environment that changes a little each frame keeps the temporal
    # histories; a jump restarts them once.
    add_vulkan_test(VulkanEnvAnimation_test)

    # An OrthographicCamera declared a 3D view takes the deferred path: the
    # nearest standard-material surface wins and the background shows, as
    # under a PerspectiveCamera. Same shape and skip code.
    add_vulkan_test(VulkanOrthoView_test)

    # The interface (threepp/ui), against DrawList::rasterize.
    add_vulkan_test(VulkanUi_test)

    # Multi-view deferred rendering: N cameras, one scene, one submission.
    # Parity against the primary, temporal-history independence, add/remove
    # lifecycle, the primary's overlay culling being immune to a secondary, and
    # per-view depth/instance-id AOVs. Same plain exit-code + skip-42 shape as
    # the goldens; the opt-in --bench / --sweep modes report timings and are not
    # part of the assertions.
    add_vulkan_test(VulkanMultiView_test CAPTURE)

    # Gaussian-splat compute tile rasterizer: bit-exact repeat-frame
    # determinism (the gate on the prefix-sum tile expansion — an atomic-append
    # expansion passes every visual check and fails this one), splat-behind-mesh
    # occlusion, and a golden image for a GENERATED cloud so the repo needs no
    # asset. Same plain exit-code + skip-42 shape as the goldens.
    add_vulkan_test(VulkanSplat_test SRC PROJECT)

    # Depth fusion of a splat scan into a triangle surface
    # (plans/splat-surface-bake.md P1): determinism of the bake, the metric
    # accuracy of a fused plane and sphere shell, the mesh's usability as a
    # cooked PhysX collider, and the floater defenses. Plain exit-code + skip-42
    # like the goldens; --sweep prints the weight-floor and guard tables that
    # placed the defaults and asserts nothing.
    #
    # The collider case needs the PhysX SDK, an optional vcpkg feature. Look for
    # it here rather than relying on tests/extras having done so — that subdir is
    # added after this one, and tests must configure standalone.
    add_executable(VulkanSplatSurface_test VulkanSplatSurface_test.cpp)
    target_link_libraries(VulkanSplatSurface_test PRIVATE threepp)
    target_include_directories(VulkanSplatSurface_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if (NOT TARGET unofficial::omniverse-physx-sdk::sdk)
        find_package(unofficial-omniverse-physx-sdk CONFIG QUIET)
    endif ()
    threepp_fix_physx_static_link_order()
    if (TARGET unofficial::omniverse-physx-sdk::sdk)
        target_link_libraries(VulkanSplatSurface_test PRIVATE unofficial::omniverse-physx-sdk::sdk)
        target_compile_definitions(VulkanSplatSurface_test PRIVATE THREEPP_TEST_WITH_PHYSX=1)
    endif ()
    add_test(NAME VulkanSplatSurface_test COMMAND VulkanSplatSurface_test)
    set_tests_properties(VulkanSplatSurface_test PROPERTIES SKIP_RETURN_CODE 42)

    # The cross-hardware gate. Asserts zero VALIDATION errors over a sequence of
    # reconfigurations (AOV resolves, view add/remove, render-scale and MSAA
    # realloc, swapchain recreate, entry-list churn) — a claim every conformant
    # driver must agree on, unlike the pixel goldens above, so it is the one
    # Vulkan test CI can run on a software rasteriser. Skips 42 when there is no
    # device OR no validation layer, since without the layer it proves nothing.
    # The timeout is generous: on lavapipe every frame is ray-traced deferred
    # shading on the CPU, and CTest's default 1500 s is not obviously enough on
    # a loaded runner. NORT runs the same sequence in the no-ray-tracing mode
    # (THREEPP_VULKAN_NO_RT=1): no acceleration structures, the no-ray-query
    # shader variants. Forced by the knob so RT hardware and RT-capable lavapipe
    # cover it too.
    add_vulkan_test(VulkanValidation_test SRC NORT TIMEOUT 2400)

    # GPU per-instance world matrices vs the CPU's, bit for bit. The gate on
    # stage 1 of plans/gpu-driven-instances.md: instance_expand.comp produces
    # what MeshEntry::worldMatrix holds, no consumer reads it yet, and the only
    # thing that makes the later stages safe is that the two are provably the
    # same numbers. Numeric (not pixel), so hardware-independent — but it needs
    # a device, hence the same skip code as the goldens.
    add_vulkan_test(VulkanInstanceExpand_test SRC)

    # The motion vectors of moving meshes and instances, pixel by pixel, against
    # the matrices they moved by; geometry in millimetres among them.
    add_vulkan_test(VulkanInstanceMotion_test)

    # Each kind of scene edit drawn as a new walk of the scene draws it.
    add_test_executable(VulkanSceneSync_test)
    set_tests_properties(VulkanSceneSync_test PROPERTIES TIMEOUT 600
            SKIP_REGULAR_EXPRESSION "no Vulkan device")

    # A large span's draw records, kept between frames, stay true to the entries
    # through every kind of row edit (THREEPP_VK_SPAN_RECORDS_CHECK).
    add_vulkan_test(VulkanSpanRecords_test)
    # The same with the rows shared out between threads, which at its instance
    # count they otherwise are not (CpuPar.hpp).
    add_test(NAME VulkanSpanRecords_chunks_test COMMAND VulkanSpanRecords_test)
    set_tests_properties(VulkanSpanRecords_chunks_test PROPERTIES SKIP_RETURN_CODE 42
            ENVIRONMENT "THREEPP_VK_CPU_PAR_MIN=4")

    # In-place geometry edits: every edited attribute (vertex color, uv)
    # reaches the GPU on the occasional and the per-frame refresh paths, and a
    # packed attribute edited out of its packed range is rebuilt, not clamped.
    add_vulkan_test(VulkanGeometryRefresh_test)

    # A static mesh keeps no copy of its positions, and gets one with its first
    # edit: the motion vectors on the frame of the edit and after it, on every
    # route an edit takes.
    add_vulkan_test(VulkanPreviousPositions_test SRC NORT)

    # Little device memory is reserved and unused after loading meshes at once, one
    # by one while running, and after removing them.
    add_vulkan_test(VulkanReservedMemory_test SRC NORT)

    # Object3D::visible / material visible toggles at run time: no structural
    # rebuild, and the hidden mesh is gone from the raster and the ray hits.
    add_vulkan_test(VulkanVisibilityToggle_test)

    # A frame draws the lights and sprites the scene holds at that render():
    # hidden groups, additions, removals, a second scene and a HUD in one frame.
    add_vulkan_test(VulkanSceneCensus_test)

    # A version bump of any one tracked geometry attribute (position, normal,
    # uv, uv2, color, index) is seen on a frame whose scene did not otherwise
    # change (the lean diff), with and without ray tracing.
    add_vulkan_test(VulkanAttributeEdit_test NORT)

    # Content streamed through the entry list the way CellStreamer and the
    # forest's LODs drive it (cells detached and re-attached, an InstancedMesh
    # count grown and shrunk, a never-shown mesh shown): what each event costs
    # its frame in structural rebuilds, history resets and milliseconds. The
    # gate of plans/gpu-driven-instances.md stage 2a (stable entry slots).
    # The milliseconds are printed here and asserted only with --bench, run by
    # hand with the GPU to itself.
    # Twice: ray traced where the GPU can, and in the no-ray-tracing mode.
    add_vulkan_test(VulkanEntryChurn_test NORT)

    # Stage 2 of plans/gpu-driven-instances.md: the G-buffer draw records
    # draw_gen.comp writes for instanced meshes against the CPU's, byte for
    # byte, while instances move, a count changes and the camera orbits.
    # Twice: ray traced where the GPU can, and in the no-ray-tracing mode.
    add_vulkan_test(VulkanDrawGen_test NORT)

    # RenderGraph barrier planning; CPU only (no device needed).
    add_test_executable(RenderGraph_test)
    # The raise of the cluster cut's error while the cull's lists run out
    # (ClusterErrorBoost), under a made-up demand with the renderer's read-back
    # lag: a cliff in the demand runs out a few times, not every few frames for
    # as long as the view stands; CPU only.
    add_test_executable(ClusterErrorBoost_test)
    # When the refitted TLAS is worth building anew (TlasDrift), against a plain
    # sum over all rows: the same strain whatever the order, zero after a build;
    # CPU only.
    add_test_executable(TlasDrift_test)
    # Many glowing surfaces in groups of groups (EmitterGroups): the fast mode's
    # walk over them against the plain sum over all of them; CPU only.
    add_test_executable(EmitterGroups_test)
    # The renderer's chunked parallel loop (vulkan::par::runIf): an exception
    # from a chunk reaches the caller once the chunks have let go, where on a
    # pool worker it ended the process; CPU only.
    add_test_executable(CpuPar_test)
    # How many pictures a window with vsync may have ahead of the screen
    # (PresentDepth); CPU only.
    add_test_executable(PresentDepth_test)
    # TransientPool placement (AliasPacker); CPU only.
    add_test_executable(TransientPool_test)
    # The displacementMap edge refinement (EdgeRefine): conforming, budgeted,
    # attributes carried. CPU only.
    add_test_executable(EdgeRefine_test)
    # The shading normals of a displaced mesh (DisplacedNormals): they follow
    # the displaced surface, stay smooth across seams and hard at creases. CPU only.
    add_test_executable(DisplacedNormals_test)
    # The ocean's traced patch triangles (water::lod::rtPatch): the drawn patch's
    # border, so the rays find no crack between levels. CPU only.
    add_test_executable(OceanLodProxy_test)
    # SPIR-V binding reflection against the embedded shaders; CPU only.
    add_test_executable(SpirvReflect_test)
    target_include_directories(SpirvReflect_test PRIVATE "${CMAKE_BINARY_DIR}/generated")
    # The NoContraction rewrite (vulkan::setNoContraction) on a hand-built
    # module and on embedded shaders: structure kept, every float arithmetic
    # result decorated once, nothing else; CPU only.
    add_test_executable(SpirvNoContraction_test)
    target_include_directories(SpirvNoContraction_test PRIVATE "${CMAKE_BINARY_DIR}/generated")

    # ParticleField phase 0: the entity must be ONE entry whatever its capacity.
    # Asserts the three O(entries) CPU phases stay flat from a 10k- to a
    # 300k-particle field (read straight out of the CPU phase profiler), that a
    # field adds exactly one entry, and that its buffer plumbing provokes no
    # validation errors. Needs a device, hence the same skip code as the goldens.
    add_vulkan_test(VulkanParticleField_test SRC)

    # ParticleField::Spray: a line throws at its rate and above itself, what it threw falls back and is gone, a run on a
    # pinned clock repeats, and a panel stops what comes against it. Strict validation sees the barriers of its passes.
    add_vulkan_test(VulkanSpray_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # SoftMesh on the GPU against the CPU solver: a held, flexing body follows the same motion node for node, is drawn
    # where its nodes are, and repeats to the bit. Strict validation sees the barriers of its passes.
    add_vulkan_test(VulkanSoftMesh_test NORT ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # River on the GPU against the CPU solver of the same site. Strict
    # validation for the same reason.
    add_vulkan_test(VulkanRiver_test NORT ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # Hair on the GPU against the same hair solved on the CPU. Strict validation
    # for the same reason.
    add_vulkan_test(VulkanHair_test NORT ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # ParticleField::GridSmoke, measured on the solver's own state (readGridSmoke):
    # the projection leaves no divergence the solve did not, a sealed box keeps its
    # smoke, walls keep their two sides apart, a symmetric plume stays symmetric,
    # still solids move nothing, and the plume does not depend on the grid.
    add_vulkan_test(VulkanGridSmoke_test)

    # ParticleField::GridLiquid's bodies (a closed mesh the water meets as it is), measured on the solver's own state
    # (readGridLiquid) against the shapes' exact distances: no water inside a still torus and its hole full, and none
    # inside a ball driven through the water a cell a step.
    add_vulkan_test(VulkanGridLiquid_test)

    # InstancedMesh::sway on the GPU is the picture of the same shear written
    # into the instance matrices (raster, traced or mapped shadows, motion
    # vectors, secondary view, overlay prepass, GPU producers); calm is the
    # scene at rest, byte for byte.
    add_vulkan_test(VulkanInstanceSway_test SRC NORT)

    # The shared-memory ocean IFFT equals the butterfly path it replaces (to
    # 1e-5 relative RMS) and the transform both have always computed, at every
    # ocean and ripple resolution. Drives water::IFFT directly on its own
    # context, so it sees the library's private include paths (VMA, the
    # compiled shader headers, GLFW). Same plain exit-code + skip-42 shape.
    add_executable(OceanFftShared_test OceanFftShared_test.cpp)
    target_link_libraries(OceanFftShared_test PRIVATE threepp)
    target_include_directories(OceanFftShared_test PRIVATE
            "${PROJECT_SOURCE_DIR}/src"
            $<TARGET_PROPERTY:threepp,INCLUDE_DIRECTORIES>)
    add_test(NAME OceanFftShared_test COMMAND OceanFftShared_test)
    set_tests_properties(OceanFftShared_test PROPERTIES SKIP_RETURN_CODE 42)

    # Programs that run at once keep each other's pipelines in the cache file on
    # disk: two contexts that save in turn and at the same moment, a file that is
    # locked, and one over the size cap. Its own contexts, as the test above, and
    # its own folder for the files.
    add_executable(VulkanPipelineCacheShare_test VulkanPipelineCacheShare_test.cpp)
    target_link_libraries(VulkanPipelineCacheShare_test PRIVATE threepp)
    target_include_directories(VulkanPipelineCacheShare_test PRIVATE
            "${PROJECT_SOURCE_DIR}/src"
            $<TARGET_PROPERTY:threepp,INCLUDE_DIRECTORIES>)
    add_test(NAME VulkanPipelineCacheShare_test COMMAND VulkanPipelineCacheShare_test)
    set_tests_properties(VulkanPipelineCacheShare_test PROPERTIES SKIP_RETURN_CODE 42)

    # The rotor downwash (VulkanRenderer::setDownwash): rings on a rippled
    # water's G-buffer normal along the radius, a rougher struck disc, grass
    # leaning out though its distance gate froze it, no motion while still,
    # and nothing at all on a scene or a material without it.
    add_vulkan_test(VulkanDownwash_test)

    # A dithered LOD crossfade (Mesh::setFade, InstancedMesh::setFadeAt): a
    # plain fade f and a complement fade 1 - f cover every pixel of two
    # coincident quads exactly once, in shares f and 1 - f, with a pattern
    # that moves every frame, and the temporal resolve settles on the blend.
    add_vulkan_test(VulkanLodDither_test)

    # A threepp::Sky is the environment on the deferred renderer, not a mesh:
    # its dome builds no entry, the sky it describes lights and backs the
    # scene, follows its sun in place, and yields to a scene.environment.
    add_vulkan_test(VulkanSky_test SRC)

    # The path-trace feature (pathTraceBegin / pathTraceRead): a furnace, the
    # session API, a lit scene against the deferred frame, no validation errors.
    add_vulkan_test(VulkanPathTrace_test SRC)

    # The path tracer's light counted once and in full: an emitter through a
    # thin pane, each fix against its switch's old way.
    add_vulkan_test(VulkanPathTraceLights_test)

    # Under an emissive map only what the map lights is a lamp: a mapped panel
    # against geometry of the same lit shape, path traced and in the frame.
    add_vulkan_test(VulkanEmissiveMap_test)

    # A room under 40 lamps and more, seen through a clear pane: block by block
    # as bright as its path trace.
    add_vulkan_test(VulkanManyLamps_test SRC)

    # A playing emissive screen redoes only its own light records, and they are
    # word for word those of a walk from nothing.
    add_vulkan_test(VulkanEmitterVideo_test)

    # A glTF normal map leans the surface up the picture with and without a
    # TANGENT attribute, and Texture::flipY turns it over as it does on GL
    # (GLGltfNormalMap_test). Twice: ray traced where the GPU can, and in the
    # no-ray-tracing mode.
    add_vulkan_test(VulkanGltfNormalMap_test SRC NORT)

    # A normal map leans the surface the way its picture says whichever way the
    # UVs run, mirrored too: the G-buffer both ways it is drawn, and the path
    # tracer (GLMirroredNormalMap_test holds GL to the same numbers).
    add_vulkan_test(VulkanMirroredNormalMap_test NORT)

    # A material edited after its first frame (a colour, an emission, a map's
    # offset, a map swapped, an edit while hidden) shows without needsUpdate(),
    # as under the GL renderer.
    add_vulkan_test(VulkanMaterialEdits_test NORT)

    # A mesh removed and freed between two frames: the calls that walk the last
    # frame's entries (setEmissiveCastsLight, setStableCorrespondence,
    # enableVertexInterop) never read it, and a freed skinned clone's GPU state
    # goes with it although its geometry lives on in the template.
    add_vulkan_test(VulkanFreedMesh_test)

    # A renderer destroyed (or disposed) while its canvas goes on animating: the
    # canvas's frame-end callback no longer reaches it, and a renderer made on
    # the same canvas afterwards presents through a callback of its own.
    add_vulkan_test(VulkanRendererLifetime_test)

    # The first render() after a resize draws at the new size, and what it drew
    # can be read back: pixels, scene capture, depth, deferred reads, a HUD and a
    # viewport, inside the canvas's loop and outside it (headless, validation on).
    add_vulkan_test(VulkanResize_test NORT)

    # A renderer whose construction fails (a headless canvas larger than any
    # storage image) throws, undoes the steps it had made, and a renderer made
    # afterwards draws (headless, validation on).
    add_vulkan_test(VulkanConstructFailure_test)

    # A SkinnedMesh's morph targets move its vertices, blended in bind space
    # before the skin (three.js's order), in the BLAS and the raster alike,
    # when only the weights change and when only the bones do.
    add_vulkan_test(VulkanSkinnedMorph_test)

    # An unskinned morphed Mesh is drawn and traced at the new pose in the frame
    # that changes its weights, also when that frame rebuilds the scene.
    add_vulkan_test(VulkanMorphPose_test)

    # ParticleSprites on Vulkan's particle pass: drawn square on a wide canvas, and its
    # anisotropy reaches the particle lighting (gl/GLParticleSprites_test is the GL twin).
    add_vulkan_test(VulkanParticleSprites_test)

    # The overlay draws what BufferGeometry::drawRange names: meshes (HUD and
    # lit split pane), lines and points (headless).
    add_vulkan_test(VulkanOverlayDrawRange_test)

    # A mesh, geometry and material that are freed and recreated between two
    # frames come back at the same addresses, at version 0 again. The scene sync
    # compared exactly those, took the unchanged fast path, and went on rendering
    # the PREVIOUS material. Gates the unique-id compare that tells them apart.
    add_vulkan_test(VulkanRecycledAddress_test SRC)

    # The wake field's sparse step (wake_tiles.comp) leaves what a step over
    # every texel leaves (THREEPP_WAKE_DENSE), texel for texel: a ship's
    # thickness, a boat that jumps, a kayak's paddles, an empty patch, breaking
    # ripples and a stalled step.
    add_vulkan_test(VulkanWakeSparse_test)

    # What the wake field holds fades by the clock: foam, air and lane against
    # their lives' formulas, at 60, 240 and 960 steps a second.
    add_vulkan_test(VulkanWakeFade_test)

    # What the sea takes for ground: decks and sheets over the water are none, open
    # hills are, and boulders with no top make no holes in one.
    add_vulkan_test(VulkanShoreGround_test)

    # A mesh coloured by its vertices looks as one coloured by its material does: in a
    # mirror, behind and inside glass, in the sea, and in the light it throws back.
    add_vulkan_test(VulkanHitVertexColor_test)

    # The light that comes through a leaf, where a ray meets the leaf: on the floor under
    # it, in a mirror and behind a pane.
    add_vulkan_test(VulkanLeafBounce_test)

    # The sun in the haze outside, on a floor nothing else lights: as the path tracer has it.
    add_vulkan_test(VulkanHazeBounce_test)

    # Camera-model geometry: film gauge / focal length round-trip and the
    # reported cameraIntrinsics() checked against the renderer's own
    # projection. Numeric (not pixel) claims, so unlike the goldens this is
    # hardware-independent — but it still needs a device to construct the
    # renderer, hence the same skip code.
    add_vulkan_test(VulkanCameraModel_test SRC)

    # setMotionBlur widens the edges of a turning picture by the same amount
    # whether DLSS, FSR or the TAA resolves the frame, leaves a still one byte
    # for byte as it is, and stays out of secondary views.
    add_vulkan_test(VulkanMotionBlur_test)

    # In the depth of field, a card slightly nearer than the focus plane has as
    # soft an edge before a wall far out of focus as before one in focus, and the
    # far wall's blur is even right up to it.
    add_vulkan_test(VulkanDofNearEdge_test)

    # A body gets its true motion vector as soon as a camera can see it move,
    # through a lens of a few degrees too, and none for a tremble at rest.
    add_vulkan_test(VulkanSettledMotion_test)

    # Occlusion culling keeps what shows through a hole in something near, at
    # picture sizes where the depth pyramid's levels end in three texels too.
    add_vulkan_test(VulkanOcclusionHole_test)

    # Textures prepared on worker threads ahead of the first frame draw the same.
    add_vulkan_test(VulkanPrepareTextures_test)

    # Into the fast mode and out of it with a window's background compiles: no
    # frame compiles a shade kernel itself.
    add_vulkan_test(VulkanFastSwitch_test)

    # DLSS at every render scale while the scale changes, and what a frame shows
    # when NGX refuses it. That last part drives the upscaler on a context of its
    # own, so it sees the library's private include paths, as OceanFftShared_test.
    if (THREEPP_WITH_DLSS)
        add_vulkan_test(VulkanDlssScale_test SRC)
        target_include_directories(VulkanDlssScale_test PRIVATE
                $<TARGET_PROPERTY:threepp,INCLUDE_DIRECTORIES>)
    endif ()

    # The sensor pass's camera realism: vignetting (cos^4 + mechanical), lateral
    # chromatic aberration (red/blue magnification, green bit-identical) and the
    # rolling shutter (row lean = motion x readout, labels lean with it), each
    # against its closed form, plus byte-identity while they are off.
    add_vulkan_test(VulkanSensorRealism_test SRC)

    # A vision sensor's near/far must bound the same quantity on both backends.
    # Both backends in ONE process, the Vulkan canvas first: that is what it
    # takes to compare a GL scan against a Vulkan one without serialising
    # through a file. The same order guards Canvas's window-hint reset
    # (f56e26821): a Vulkan canvas sets GLFW_CLIENT_API=GLFW_NO_API, and before
    # the reset a GL canvas made after it got a window with no context and the
    # process exited with no traceback.
    add_executable(SensorBackendParity_test SensorBackendParity_test.cpp)
    target_link_libraries(SensorBackendParity_test PRIVATE threepp)
    target_include_directories(SensorBackendParity_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
    add_test(NAME SensorBackendParity_test COMMAND SensorBackendParity_test)
    set_tests_properties(SensorBackendParity_test PROPERTIES
            SKIP_RETURN_CODE 42
            SKIP_REGULAR_EXPRESSION "WGL: The driver does not appear to support OpenGL")

    # The image-space camera model gives the same image on both backends: the
    # GL sensor stage (gl/GLSensorStage) against the Vulkan sensor pass, one
    # scene through the same lens, vignette, aberration and noise settings.
    # Both backends in one process, the Vulkan canvas first.
    add_executable(SensorStageParity_test SensorStageParity_test.cpp)
    target_link_libraries(SensorStageParity_test PRIVATE threepp)
    target_include_directories(SensorStageParity_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
    add_test(NAME SensorStageParity_test COMMAND SensorStageParity_test)
    set_tests_properties(SensorStageParity_test PROPERTIES
            SKIP_RETURN_CODE 42
            SKIP_REGULAR_EXPRESSION "WGL: The driver does not appear to support OpenGL")

    # Every test above that opens a Vulkan device waits for the warm-up. The
    # CPU-only ones (RenderGraph, TransientPool, EdgeRefine, the SPIR-V and
    # ocean CPU checks) do not need it and start at once.
    get_property(_vk_tests DIRECTORY PROPERTY TESTS)
    foreach (_vk_test IN LISTS _vk_tests)
        if (_vk_test MATCHES "^(Vulkan|SensorBackendParity|OceanFftShared)"
                AND NOT _vk_test STREQUAL "VulkanPipelineWarmup")
            set_tests_properties(${_vk_test} PROPERTIES FIXTURES_REQUIRED vulkan_pipelines)
        endif ()
    endforeach ()
    unset(_vk_tests)
endif ()
