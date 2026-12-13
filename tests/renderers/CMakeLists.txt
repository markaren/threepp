
add_subdirectory(gl)

# First-party BC7 mode-6 encoder, round-tripped against the renderer's own
# BCnDecode — pins the palette weights / P-bit / anchor conventions the two
# sides must agree on.
add_test_executable(BC7Encode_test)

# CPU wave-height query of the FFT ocean against an analytic Gerstner wave: the
# choppy-displacement inversion and the cascade-1 rotation. No device needed.
add_test_executable(DisplacedMeshSampleHeight_test)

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

    # The validation layer. Four tests turn it on themselves, because the layer
    # is what detects their bug: VulkanValidation (and _nort), FreedMesh,
    # SplatViewGrow and SpriteTextureReuse. The others check for zero
    # validation errors only when it is on: THREEPP_VULKAN_VALIDATION=1 (or a
    # debug build) runs the suite that way. With the layer on, each shade
    # pipeline takes 4-7 s to create even from a warm cache: the thirteen tests
    # that forced it until 2026-11 took 386 s summed with it and 173 s without
    # (their 16 registrations, ctest -j4, warm cache, RTX 4060 laptop).

    # The probe GI at four cascades: their per-frame update and scroll reset
    # dispatches (VulkanProbeCascades_test.cpp has the why). Catch2; without a
    # ray-tracing device it SKIPs, which only the message tells from a failure.
    add_test_executable(VulkanProbeCascades_test)
    set_tests_properties(VulkanProbeCascades_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan ray tracing device")

    # The Depth AOV decoded to planar depth under perspective and orthographic
    # cameras (what Python's read_depth returns). Catch2; the end-to-end case
    # SKIPs without a ray-tracing device.
    add_test_executable(VulkanDepthAov_test)

    # The lidar behind glass, in all eight density volumes and in height fog,
    # and the event camera's shading, against closed forms.
    add_test_executable(VulkanSensorMedia_test)
    set_tests_properties(VulkanSensorMedia_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "no Vulkan (ray tracing )?device")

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

    add_vulkan_test(VulkanGolden_test CAPTURE DATA PROJECT)

    # The cloud layer beyond its own pixels: its shadows on the ground, and the
    # clouds in a mirror and through glass.
    add_vulkan_test(VulkanCloudLayer_test NORT)

    # scene.environmentIntensity / backgroundIntensity / environmentRotation on
    # the Vulkan path (GLEnvironmentKnobs_test is the GL twin). Same plain
    # exit-code shape and skip code as the golden test.
    add_vulkan_test(VulkanEnvKnobs_test)

    # A glowing surface casts a shadow like any other (the sun's, and a lamp's
    # it encloses); setRayCastShadow(false) is how a housing lets its lamp out.
    # Twice: ray traced where the GPU can, and in the no-ray-tracing mode.
    add_vulkan_test(VulkanGlowShadow_test NORT)

    # A flame before a plain background colour is tone-mapped as it is before a
    # wall, and the colour itself stays as authored.
    add_vulkan_test(VulkanSolidBackground_test)

    # Under DLSS or FSR the bloom is built from the upscaled picture: a small
    # highlight glows steadily instead of pulsing with the camera jitter. Skips
    # without an upscaler.
    add_vulkan_test(VulkanUpscaledBloom_test)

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

    # Does a cloud OCCLUDE the post-resolve overlay? Measures the plain path's
    # correctness on the kSnapUiBlend fill route (an untextured transparent
    # MeshBasicMaterial), which is where the auto-latch has to fire for the
    # stamp to run at all. Plain exit-code + skip-42 like the goldens, without a
    # stored image: the overlay behind the cloud goes, the part beside it stays.
    add_vulkan_test(SplatOverlayOcclusion_probe SRC)

    # Gaussian-splat compute tile rasterizer: bit-exact repeat-frame
    # determinism (the gate on the prefix-sum tile expansion — an atomic-append
    # expansion passes every visual check and fails this one), splat-behind-mesh
    # occlusion, and a golden image for a GENERATED cloud so the repo needs no
    # asset. Same plain exit-code + skip-42 shape as the goldens.
    add_vulkan_test(VulkanSplat_test SRC PROJECT)

    # Splats in the mirror (plans/splat-volume-reflections.md, test-ladder items
    # 3 and 4): the two claims only a rendered frame can settle — a cloud shows
    # up in the water below it (grazing pose; face-on Fresnel is ~0.02 and hides
    # the whole feature), and a cloud with NO reflector in the scene changes
    # nothing, because the primary leg never marches the volume. Region
    # statistics against a same-scene control, not a stored reference: an Ocean
    # advances on the wall clock and is never byte-reproducible.
    #
    # REGISTERED TWICE, and the pair IS the A/B: the .off run asserts the
    # opposite of what the default run asserts, so the effect is pinned to
    # svLeg rather than to "the image changed".
    add_vulkan_test(VulkanSplatVolume_test CAPTURE DATA PROJECT)
    add_test(NAME VulkanSplatVolume_test.off COMMAND VulkanSplatVolume_test)
    set_tests_properties(VulkanSplatVolume_test.off PROPERTIES
            SKIP_RETURN_CODE 42
            ENVIRONMENT "THREEPP_VK_SPLATVOL_OFF=1")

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

    # setShadowCacheStaleFrames: a cached cascade waits for its redraw after
    # the static casters change, and no shadow goes missing meanwhile.
    add_vulkan_test(VulkanShadowCacheStale_test)

    # An instance-matrix edit makes only the changed instances moving
    # (TlasStats::movingEntries), not the whole InstancedMesh.
    add_vulkan_test(VulkanMovedInstances_test)
    # The same with the rows shared out between threads, which at its 1024
    # instances they otherwise are not (CpuPar.hpp).
    add_test(NAME VulkanMovedInstances_chunks_test COMMAND VulkanMovedInstances_test)
    set_tests_properties(VulkanMovedInstances_chunks_test PROPERTIES SKIP_RETURN_CODE 42
            ENVIRONMENT "THREEPP_VK_CPU_PAR_MIN=4")

    # Instances that end up far from where the acceleration structure was built
    # get a new one, at once when a pool's rows go to other places and in time
    # when they walk there, and a refit serves the rest (TlasStats::driftRebuilds).
    add_vulkan_test(VulkanTlasDrift_test)
    # The same with the rows shared out between threads, as above.
    add_test(NAME VulkanTlasDrift_chunks_test COMMAND VulkanTlasDrift_test)
    set_tests_properties(VulkanTlasDrift_chunks_test PROPERTIES SKIP_RETURN_CODE 42
            ENVIRONMENT "THREEPP_VK_CPU_PAR_MIN=4")

    # The motion vectors of moving meshes and instances, pixel by pixel, against
    # the matrices they moved by; geometry in millimetres among them.
    add_vulkan_test(VulkanInstanceMotion_test)

    # The sky visibility's history stays on its surface (rtao.comp): no smudges
    # behind moving edges, no drift in a still picture.
    add_vulkan_test(VulkanSkyVisibility_test)

    # A large span's draw records, kept between frames, stay true to the entries
    # through every kind of row edit (THREEPP_VK_SPAN_RECORDS_CHECK).
    add_vulkan_test(VulkanSpanRecords_test)
    # The same with the rows shared out between threads, as above.
    add_test(NAME VulkanSpanRecords_chunks_test COMMAND VulkanSpanRecords_test)
    set_tests_properties(VulkanSpanRecords_chunks_test PROPERTIES SKIP_RETURN_CODE 42
            ENVIRONMENT "THREEPP_VK_CPU_PAR_MIN=4")

    # InstancedMesh::setColorAt tints each instance (per-entry MaterialDesc
    # albedo), set before the first frame, created late, and edited in place.
    add_vulkan_test(VulkanInstanceColor_test)

    # In-place geometry edits: every edited attribute (vertex color, uv)
    # reaches the GPU on the occasional and the per-frame refresh paths, and a
    # packed attribute edited out of its packed range is rebuilt, not clamped.
    add_vulkan_test(VulkanGeometryRefresh_test)

    # A geometry only overlay meshes draw (wireframe, overlay layer) gets no
    # acceleration structure: it still draws, no ray meets it, its edits record
    # no BLAS refit, and a solid mesh that comes to share it is traced.
    add_vulkan_test(VulkanOverlayBlas_test)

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

    # marine::VesselWash (what a vessel leaves on the ocean's wake field)
    # against the numbers of the Python class it is a port of. No device needed.
    add_test_executable(VesselWash_test)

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
    # The renderer's chunked parallel loop (vulkan::par::runIf): an exception
    # from a chunk reaches the caller once the chunks have let go, where on a
    # pool worker it ended the process; CPU only.
    add_test_executable(CpuPar_test)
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

    # More than 65,535 entries: the entry added last must still shade with its
    # own material (the ids attachment's index channel wrapped at 16 bits).
    add_vulkan_test(VulkanInstanceIdRange_test)

    # ParticleField phase 0: the entity must be ONE entry whatever its capacity.
    # Asserts the three O(entries) CPU phases stay flat from a 10k- to a
    # 300k-particle field (read straight out of the CPU phase profiler), that a
    # field adds exactly one entry, and that its buffer plumbing provokes no
    # validation errors. Needs a device, hence the same skip code as the goldens.
    add_vulkan_test(VulkanParticleField_test SRC)

    # A ninth density field, with one parked and so holding its sets, is refused
    # once (one warning, no images made and destroyed every frame) and has its
    # volume when a field is destroyed. 8^3 volumes: no memory to speak of.
    add_vulkan_test(VulkanDensityPool_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # ParticleField::Spray: a line throws at its rate and above itself, what it threw falls back and is gone, a run on a
    # pinned clock repeats, and a panel stops what comes against it. Strict validation sees the barriers of its passes.
    add_vulkan_test(VulkanSpray_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # ParticleField::GridSmoke, measured on the solver's own state (readGridSmoke):
    # the projection leaves no divergence the solve did not, a sealed box keeps its
    # smoke, walls keep their two sides apart, a symmetric plume stays symmetric,
    # still solids move nothing, and the plume does not depend on the grid.
    add_vulkan_test(VulkanGridSmoke_test)

    # ParticleField::GridLiquid's bodies (a closed mesh the water meets as it is), measured on the solver's own state
    # (readGridLiquid) against the shapes' exact distances: no water inside a still torus and its hole full, and none
    # inside a ball driven through the water a cell a step.
    add_vulkan_test(VulkanGridLiquid_test)

    # BillboardRepr::softDistance: a sprite through the ground fades into it
    # instead of being cut along a line, off is unchanged, and a sprite with
    # only sky behind it is byte-identical. Twice: the multisampled overlay (the
    # Canvas default, a sampler2DMS depth source) and one sample.
    add_executable(VulkanBillboardSoft_test VulkanBillboardSoft_test.cpp)
    target_link_libraries(VulkanBillboardSoft_test PRIVATE threepp)
    add_test(NAME VulkanBillboardSoft_test COMMAND VulkanBillboardSoft_test)
    add_test(NAME VulkanBillboardSoft_test_aa1 COMMAND VulkanBillboardSoft_test --aa 1)
    set_tests_properties(VulkanBillboardSoft_test VulkanBillboardSoft_test_aa1 PROPERTIES SKIP_RETURN_CODE 42)

    # The depth of field composites without seams: no thin dark lines along
    # the gather's tile borders around the focus band, none across a bright
    # emissive just in front of the focus plane; a flat ground stays flat.
    add_vulkan_test(VulkanDofSeam_test)

    # A strong spot light's beam in fog: smooth per frame, as bright settled as
    # the frames carry, and no grainier than the clear sky beside it (the march
    # is clipped to the cone and sampled equi-angularly about the lamp).
    add_vulkan_test(VulkanSpotBeamFog_test)

    # A GrassMesh's motion vectors are its sway since the last frame: zero when
    # time is frozen or the distance gate freezes it, the wind's step when it
    # sways (TAA and the upscalers reproject the grass through them).
    add_vulkan_test(VulkanGrassMotion_test)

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

    # A material's aoMap (glTF occlusionTexture) darkens its indirect light,
    # never a light's: a split map under a uniform environment and under a
    # sun, the glTF strength, a map of 1, an unlit surface. Twice: ray traced
    # where the GPU can, and in the no-ray-tracing mode.
    add_vulkan_test(VulkanAoMap_test NORT)

    # A glTF normal map leans the surface up the picture with and without a
    # TANGENT attribute, and Texture::flipY (GLRenderer's, see
    # GLGltfNormalMap_test) leaves the Vulkan frame as it is. Twice: ray
    # traced where the GPU can, and in the no-ray-tracing mode.
    add_vulkan_test(VulkanGltfNormalMap_test SRC NORT)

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

    # A renderer whose construction fails (a headless canvas larger than any
    # storage image) throws, undoes the steps it had made, and a renderer made
    # afterwards draws (headless, validation on).
    add_vulkan_test(VulkanConstructFailure_test)

    # The GPU event camera's stream and visualisation readbacks, from the first
    # frames after it is switched on, regrown or resized: no events and no
    # overflow where the GPU has written nothing yet.
    add_vulkan_test(VulkanEventCamera_test)

    # A SkinnedMesh with no skeleton is plain geometry to the TLAS on every
    # frame (the structural build and the lean fill agree on its instance).
    add_vulkan_test(VulkanSkinnedNoSkeleton_test)

    # A SkinnedMesh's morph targets move its vertices, blended in bind space
    # before the skin (three.js's order), in the BLAS and the raster alike,
    # when only the weights change and when only the bones do.
    add_vulkan_test(VulkanSkinnedMorph_test)

    # An unskinned morphed Mesh is drawn and traced at the new pose in the frame
    # that changes its weights, also when that frame rebuilds the scene.
    add_vulkan_test(VulkanMorphPose_test)

    # A SkinnedMesh posed before its first frame and then held still is where
    # the ray tracer looks for it (the TLAS is refit once after its first skin),
    # not where its bind pose stood.
    add_vulkan_test(VulkanSkinnedStillPose_test)

    # A morphed or skinned mesh handed a larger geometry, the old one still
    # alive, draws and traces the new one (its deform state is built again).
    add_vulkan_test(VulkanDeformerGeometrySwap_test)

    # A geometry whose normals compressAttributes() narrowed takes a position
    # edit, and an edit of those normals, like any other.
    add_vulkan_test(VulkanCompressedPositionEdit_test)

    # A float setter given NaN or an infinity (setRenderScale, the bloom,
    # exposure, fog and cloud settings, ...) leaves its setting as it was, says
    # so once, and the frames after it are fine (strict validation: a render
    # extent of NaN used to reach an allocation).
    add_vulkan_test(VulkanNonFiniteSetters_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # The screenshot path's sizing. writeFramebuffer used to take w/h from the
    # canvas's requested window size while the pixels came from the swapchain;
    # a window the platform clamped (Windows work-area clamp) then over-read
    # the readback buffer by the difference and crashed. Gates the odd-height
    # case and the requested-vs-actual case, both against framebufferSize().
    add_vulkan_test(VulkanFramebufferWrite_test SRC)

    # readRGBPixels across a resize: the frame rendered, or nothing (headless).
    add_vulkan_test(VulkanReadbackResize_test)

    # A secondary view bigger than the primary turns splats on; the primary's
    # splat sets must follow the grown tile-range buffer (headless). Only the
    # validation layer sees a set naming a destroyed buffer, so it runs strict.
    add_vulkan_test(VulkanSplatViewGrow_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # A splat cloud over the tile-expansion budget, with a small cloud drawn
    # after it, gets the budget grown and is drawn whole (headless).
    add_vulkan_test(VulkanSplatTwoClouds_test)

    # setViewSplats asked again every frame costs nothing (no boundary work, so no
    # device wait), a view refused a slot says so once, and takes the next one
    # that is freed (headless).
    add_vulkan_test(VulkanViewSplatsRepeat_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # A sprite texture freed and a new one made at its address draws the new
    # one; the world-sprite and HUD caches free dead textures' images and keep
    # live ones (headless). Strict validation catches an image freed too early.
    # ParticleSprites on Vulkan's particle pass: drawn square on a wide canvas, and its
    # anisotropy reaches the particle lighting (gl/GLParticleSprites_test is the GL twin).
    add_vulkan_test(VulkanParticleSprites_test)

    add_vulkan_test(VulkanSpriteTextureReuse_test ENVIRONMENT THREEPP_VULKAN_VALIDATION=1 THREEPP_VULKAN_STRICT_VALIDATION=1)

    # A standalone ortho render() (the 2D overlay path) clears to the scene's
    # background colour, and screen-space sprites sit at their pixel position
    # whatever the ortho or HUD camera's units (headless).
    add_vulkan_test(VulkanOrthoOverlayBackground_test)

    # The overlay draws what BufferGeometry::drawRange names: meshes (HUD and
    # lit split pane), lines and points (headless).
    add_vulkan_test(VulkanOverlayDrawRange_test)

    # A mesh, geometry and material that are freed and recreated between two
    # frames come back at the same addresses, at version 0 again. The scene sync
    # compared exactly those, took the unchanged fast path, and went on rendering
    # the PREVIOUS material. Gates the unique-id compare that tells them apart.
    add_vulkan_test(VulkanRecycledAddress_test SRC)

    # setEmissiveCastsLight shared a GeometryDesc.flags bit with "the index buffer
    # is uint16": switching a mesh back to a light made every ray that hit it read
    # its indices at the wrong width and fetch vertices far out of bounds (device
    # lost), and switching one with uint32 indices to glow-only crumpled it in
    # every reflection.
    add_vulkan_test(VulkanEmissiveCastsLight_test SRC)

    # Material::fog = false keeps scene.fog / setHeightFog and the murk off a
    # surface's own light (an additive sky layer 3 km out was fogged into one
    # flat tint, and its emissive map blamed), what an additive layer lets
    # through keeps the sky's own fog, and an additive emissive map is read per
    # uv as an opaque one is (headless).
    add_vulkan_test(VulkanUnfoggedMaterial_test)

    # BillboardRepr::fog scales the camera leg's fog on a field's sprites: glow
    # sprites 2 km out under a light haze keep ~2 % of their light at the default
    # 1, ~70 % at 0.1, all of it at 0; with no fog the knob changes no byte.
    add_vulkan_test(VulkanBillboardFog_test)

    # The wake field's sparse step (wake_tiles.comp) leaves what a step over
    # every texel leaves (THREEPP_WAKE_DENSE), texel for texel: a ship's
    # thickness, a boat that jumps, a kayak's paddles, an empty patch, breaking
    # ripples and a stalled step.
    add_vulkan_test(VulkanWakeSparse_test)

    # The specular light of an emissive mesh on a glossy floor: a light whose
    # NEE strata are too sparse for the lobe is drawn by the reflection ray (its
    # mirrored image, where the strata drew one highlight each), and a moving
    # light keeps its strata count (floor(extra * P / P) was extra or extra - 1
    # by the bit pattern of its power, which changes every frame).
    add_vulkan_test(VulkanEmitterSpecular_test SRC)

    # Glass with ior exactly 1.0 (glTF sample SunglassesKhronos, lens front) was
    # taken for a flat alpha blend at opacity 0, whose marker WAS ior = 1, and not
    # drawn. Also gates the thin film on glass, which the glass Fresnel ignored.
    add_vulkan_test(VulkanIorOneGlass_test SRC)

    # A dielectric's reflectance follows its ior: ((n-1)/(n+1))^2, not the constant
    # 0.04 the deferred shade used at every site (glTF sample IORTestGrid).
    add_vulkan_test(VulkanDielectricIor_test SRC)

    # A lamp is dimmed by the glass it shines through with the denoiser off too:
    # the inline lamp loops took the opaque shadow test alone, so a floor under
    # a smoked pane took a tenth of a point lamp denoised and all of it without.
    add_vulkan_test(VulkanLampGlass_test SRC)

    # What a ray hits is lit by every lamp of the scene, not only the eight
    # strongest point and spot lights of the lights UBO: a wall under a ninth
    # lamp shows in a mirror, bounces its light (per-pixel gather and probes)
    # and is lit in a path trace. Needs ray tracing.
    add_vulkan_test(VulkanHitLamps_test)

    # The indirect rays and alpha-tested cutouts (setIndirectOpaqueCutouts): a
    # half-open checkerboard roof over grey ground under a uniform sky, the
    # ground under it read with the GI, probe and AO rays taking the cards as
    # solid (the default) and alpha-testing them.
    add_vulkan_test(VulkanIndirectCutouts_test SRC)

    # Camera-model geometry: film gauge / focal length round-trip and the
    # reported cameraIntrinsics() checked against the renderer's own
    # projection. Numeric (not pixel) claims, so unlike the goldens this is
    # hardware-independent — but it still needs a device to construct the
    # renderer, hence the same skip code.
    add_vulkan_test(VulkanCameraModel_test SRC)

    # cameraIntrinsics() puts pixel centres on integers like OpenCV: balls put
    # on chosen pixels through the reported intrinsics (centred, off-centre
    # sensor, Brown-Conrady lens) must be rendered where those intrinsics
    # project them. The check VulkanCameraModel_test's algebra cannot make: a
    # principal point counted from the pixel edge agrees with a matrix that is
    # counted from the edge, and is half a pixel off in every image.
    add_vulkan_test(VulkanIntrinsicsPixelCentre_test SRC)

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
        if (_vk_test MATCHES "^(Vulkan|SensorBackendParity|SplatOverlayOcclusion|OceanFftShared)"
                AND NOT _vk_test STREQUAL "VulkanPipelineWarmup")
            set_tests_properties(${_vk_test} PROPERTIES FIXTURES_REQUIRED vulkan_pipelines)
        endif ()
    endforeach ()
    unset(_vk_tests)
endif ()
