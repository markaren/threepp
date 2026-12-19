
# The imgui static library is declared under examples/external. The editor is
# not an example, so pull that directory in on its own when the examples are not
# being built — nothing else about the examples tree is needed.
if (NOT TARGET imgui)
    add_subdirectory("${PROJECT_SOURCE_DIR}/examples/external" "${CMAKE_BINARY_DIR}/imgui")
endif ()

# <output>.cpp with a function <name>Script() in `namespace` for every <name>.py of
# `directory`: the file's text. In pieces, since MSVC takes no string literal over
# 16 KB; a changed .py file runs CMake again.
function(threepp_embed_scripts output namespace directory)
    set(code "// Written by CMake from ${directory}/*.py.\n\n#include <string>\n\nnamespace ${namespace} {\n")
    foreach (name ${ARGN})
        set(file "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/${name}.py")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
        file(READ "${file}" text)
        string(APPEND code "\n    const char* ${name}Script() {\n\n        static const std::string text = std::string()")
        string(LENGTH "${text}" length)
        set(at 0)
        while (at LESS length)
            string(SUBSTRING "${text}" ${at} 8000 piece)
            string(APPEND code " +\n            R\"PY(${piece})PY\"")
            math(EXPR at "${at} + 8000")
        endwhile ()
        string(APPEND code ";\n        return text.c_str();\n    }\n")
    endforeach ()
    string(APPEND code "\n}// namespace ${namespace}\n")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${code}" @ONLY)
endfunction()

threepp_embed_scripts("${CMAKE_CURRENT_BINARY_DIR}/DroneRaceScripts.cpp" threepp::editor::drone_race drone_race drone gate race)

# The shipped example scenes. Their own library so the headless test opens the same
# ones File ▸ Open Example does without linking the app; nothing in it depends on
# ImGui, PhysX or Python.
#
# ExampleScenes.cpp is the registry. ExampleSceneTimberYard.cpp is GENERATED, a
# document as JSON, by the author program at the bottom of this file;
# ExampleSceneDroneRace.cpp builds its scene when it is opened.
add_library(threepp_editor_examples STATIC
        ExampleScenes.cpp
        ExampleSceneDroneRace.cpp
        ExampleSceneTimberYard.cpp
        "${CMAKE_CURRENT_BINARY_DIR}/DroneRaceScripts.cpp")
target_link_libraries(threepp_editor_examples PUBLIC threepp threepp_editor_core)
target_include_directories(threepp_editor_examples PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/drone_race")
target_compile_features(threepp_editor_examples PUBLIC cxx_std_20)

add_executable(threepp_editor
        main.cpp
        ConveyorOverlay.cpp
        DebugDrawOverlay.cpp
        EditorApp.cpp
        EditorSelfTest.cpp
        EditorTheme.cpp
        ExternalScriptEdit.cpp
        FileBrowser.cpp
        ParticleOverlay.cpp
        PhysicsDebugOverlay.cpp
        SensorOverlay.cpp
        SplatSurfaceOverlay.cpp
        SplineOverlay.cpp
        TerrainSculptTool.cpp
        ToolPalette.cpp
        TreeOverlay.cpp
        NativeUi.cpp
        ViewGizmo.cpp
        ViewportMarkers.cpp
        VulkanViewPane.cpp
        panels/AssetPanel.cpp
        panels/HierarchyPanel.cpp
        panels/InspectorPanel.cpp
        panels/MenuBar.cpp
        panels/ScriptEditorPanel.cpp
        panels/SensorsPanel.cpp
        panels/StatusBar.cpp
)

target_link_libraries(threepp_editor PRIVATE threepp threepp_editor_core imgui::imgui threepp_editor_examples)
target_include_directories(threepp_editor PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if (MSVC)
    # EditorApp.cpp includes every play session's header and exceeds the
    # default COFF section limit.
    set_source_files_properties(EditorApp.cpp PROPERTIES COMPILE_OPTIONS /bigobj)
endif ()

# --vulkan's compile-time gates (the renderer choice, the particle previews) come
# from THREEPP_WITH_VULKAN, which is PUBLIC on the threepp target — linking the
# library is what carries it. Nothing to restate here.

# Where "Edit in VS Code" points Pylance: the PEP 561 stub package that ships
# with the Python bindings (python/threepp/threepp/*.pyi). Baked in at build
# time because the editor has no other way to know where it came from; a binary
# that has moved away from its source tree is put right with the environment
# variable THREEPP_PYTHON_STUBS, which wins over this.
target_compile_definitions(threepp_editor
        PRIVATE THREEPP_EDITOR_PYTHON_STUBS="${PROJECT_SOURCE_DIR}/python/threepp")

# PhysX is an optional vcpkg dependency (feature "physx"). Found here rather
# than relying on the examples having looked for it, so the editor configures
# standalone.
if (NOT TARGET unofficial::omniverse-physx-sdk::sdk)
    find_package(unofficial-omniverse-physx-sdk CONFIG QUIET)
endif ()
threepp_fix_physx_static_link_order()

if (TARGET unofficial::omniverse-physx-sdk::sdk)
    target_link_libraries(threepp_editor PRIVATE unofficial::omniverse-physx-sdk::sdk)
    target_compile_definitions(threepp_editor PRIVATE THREEPP_EDITOR_WITH_PHYSX=1)
    # V-HACD convex decomposition (defined at the top level, gated on the same
    # SDK). Linking it flips on the compound/decomposed collider paths in
    # PhysicsPlaySession via the library's INTERFACE THREEPP_EDITOR_WITH_VHACD.
    # The scripting library below ALSO includes PhysicsPlaySession.hpp, so it
    # must link this too or the two would compile the header differently (ODR).
    if (TARGET threepp_convex_decomp)
        target_link_libraries(threepp_editor PRIVATE threepp_convex_decomp)
    endif ()
    message(STATUS "threepp_editor: PhysX play session enabled")

    if (WIN32 AND TARGET unofficial::omniverse-physx-sdk::gpu-library)
        add_custom_command(TARGET threepp_editor POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:unofficial::omniverse-physx-sdk::gpu-library>
                $<TARGET_FILE_DIR:threepp_editor>)
    endif ()
    if (WIN32 AND TARGET unofficial::omniverse-physx-sdk::gpu-device-library)
        add_custom_command(TARGET threepp_editor POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:unofficial::omniverse-physx-sdk::gpu-device-library>
                $<TARGET_FILE_DIR:threepp_editor>)
    endif ()
else ()
    message(STATUS "threepp_editor: physx not found, Play runs without a physics session")
endif ()

# --- Python scripting -------------------------------------------------------
# MonoBehaviour-style .py scripts attached to scene objects. Gated like PhysX
# above: everything is found here so the editor configures standalone, and the
# editor still builds and runs without it (the inspector then authors
# ScriptConfig but cannot discover a class's fields).
#
# ON by default and quietly self-disabling, so nobody has to opt in to get it —
# but explicit, because embedding CPython is a deployment decision: the binary
# then needs that exact Python installation on every machine it runs on.
# Never on the web: a page cannot embed CPython.
if (DEFINED EMSCRIPTEN)
    set(THREEPP_EDITOR_WITH_PYTHON OFF)
else ()
    option(THREEPP_EDITOR_WITH_PYTHON "Build the editor's Python scripting support" ON)
endif ()

if (THREEPP_EDITOR_WITH_PYTHON)
    # Development.Embed, not Development.Module: the editor EMBEDS CPython
    # rather than being imported by it, so it needs the interpreter library
    # itself, not just the headers an extension module gets.
    find_package(Python3 QUIET COMPONENTS Interpreter Development.Embed)
endif ()

if (THREEPP_EDITOR_WITH_PYTHON AND Python3_FOUND)
    # pybind11 is already fetched by python/CMakeLists.txt when
    # -DTHREEPP_WITH_PYTHON=ON; reuse it rather than fetching a second copy.
    if (NOT TARGET pybind11::headers)
        include(FetchContent)
        # Keep pybind11's own Python search on the interpreter we just found,
        # so the headers and the library we link cannot come from two installs.
        set(Python_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "" FORCE)
        FetchContent_Declare(
                pybind11
                GIT_REPOSITORY https://github.com/pybind/pybind11.git
                GIT_TAG v3.0.4 # 3.0.x is the first line that supports CPython 3.14's C-API
                GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(pybind11)
    endif ()
endif ()

if (THREEPP_EDITOR_WITH_PYTHON AND Python3_FOUND AND TARGET pybind11::headers)

    # Its own library so the headless test can link the same code the editor
    # runs. The bind_*.cpp files are the SAME translation units the Python wheel
    # is built from — that is the whole point: one type registry, shared by the
    # module the scripts import and the objects the editor hands them.
    add_library(threepp_editor_scripting STATIC
            scripting/ScriptHost.cpp
            scripting/ScriptModule.cpp
            scripting/ScriptPlaySession.cpp
            scripting/ScriptTasks.cpp
            "${PROJECT_SOURCE_DIR}/python/src/bind_math.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_textures.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_core.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_geometries.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_curves.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_editor.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_editor_authoring.cpp"
            # threepp.editor.Camera / camera_from_object. Up here rather than in
            # the PhysX block below because a colour frame is a renderer product:
            # gating it on the physics SDK would mean a PhysX-free editor could
            # author and aim a camera it could never read.
            "${PROJECT_SOURCE_DIR}/python/src/bind_editor_camera.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_editor_sound.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_materials.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_objects.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_animation.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_cameras.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_lights.cpp"
            # TextureLoader / RGBELoader / EXRLoader / ModelLoader and friends. Without this a
            # script could reach scene.environment — writable, and the assignment works — with
            # nothing in the module able to produce a texture to assign, since bind_textures
            # binds Texture with no constructor from data either. So the ONLY way to light a
            # scene with an HDRI was File > Set Environment, a UI action: not scriptable, and
            # unreachable from a headless --screenshot run. Costs no new dependency; every
            # loader in here is part of threepp already.
            "${PROJECT_SOURCE_DIR}/python/src/bind_loaders.cpp"
            "${PROJECT_SOURCE_DIR}/python/src/bind_robot.cpp")

    # The physics and sensor halves of threepp.editor: handles onto the bodies
    # the play session is simulating and the sensors it is running. Gated on the
    # SDK the same way the play sessions themselves are, so a build without
    # PhysX simply does not have the names.
    #
    # bind_editor_sensors.cpp reads only the PhysX-FREE SensorPlaySession (the
    # retained readings live there on purpose), so it is gated for what it means
    # — no PhysX, no body sensors to read — not for what it includes.
    if (TARGET unofficial::omniverse-physx-sdk::sdk)
        target_sources(threepp_editor_scripting
                PRIVATE "${PROJECT_SOURCE_DIR}/python/src/bind_editor_physics.cpp"
                "${PROJECT_SOURCE_DIR}/python/src/bind_editor_sensors.cpp"
                # The GENERAL physics bindings — PhysxWorld itself, the same TU the
                # wheel builds. The editor withheld these for a real reason (a
                # script must not stand up a SECOND world beside the one the play
                # session is stepping), but withholding the whole type was a blunt
                # way to say it: threepp.editor.world() now hands back the running
                # world, and PhysxWorld's own constructor raises in this build. So a
                # script spawning a body writes what a standalone threepp program
                # writes. THREEPP_PY_HAS_PHYSX is what activates the file's body,
                # exactly as python/CMakeLists.txt defines it for the wheel.
                "${PROJECT_SOURCE_DIR}/python/src/bind_physx.cpp")
        target_link_libraries(threepp_editor_scripting PRIVATE unofficial::omniverse-physx-sdk::sdk)
        target_compile_definitions(threepp_editor_scripting
                PRIVATE THREEPP_EDITOR_WITH_PHYSX=1 THREEPP_PY_HAS_PHYSX)
        # bind_editor_physics.cpp includes PhysicsPlaySession.hpp, whose inline
        # methods branch on THREEPP_EDITOR_WITH_VHACD. This library is linked into
        # threepp_editor (which links V-HACD) AND into the script tests, so it and
        # every consumer must compile the header the SAME way or they disagree in
        # one binary (ODR). Linking V-HACD PUBLIC carries its INTERFACE macro out
        # to every consumer of this library, keeping all the definitions identical.
        if (TARGET threepp_convex_decomp)
            target_link_libraries(threepp_editor_scripting PUBLIC threepp_convex_decomp)
        endif ()
    endif ()

    # threepp_editor_core PUBLIC: the Script* sources and the bind_editor* TUs
    # include the document model and play sessions, and so do the headers this
    # library hands its consumers (ScriptPlaySession.hpp) — the tests that link
    # this target compile them too.
    target_link_libraries(threepp_editor_scripting PUBLIC threepp threepp_editor_core pybind11::headers Python3::Python)
    target_include_directories(threepp_editor_scripting
            PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/scripting"
            PRIVATE "${PROJECT_SOURCE_DIR}/python/src")
    target_compile_features(threepp_editor_scripting PUBLIC cxx_std_20)
    target_compile_definitions(threepp_editor_scripting PUBLIC THREEPP_EDITOR_WITH_PYTHON=1)
    if (MSVC)
        # bind_math.cpp and bind_objects.cpp exceed the default section limit.
        target_compile_options(threepp_editor_scripting PRIVATE /bigobj)
    endif ()

    target_link_libraries(threepp_editor PRIVATE threepp_editor_scripting)

    # The program that authors the Timber Yard document and writes its generated
    # translation unit. Not part of the editor, and not a test: it is the scene's
    # SOURCE, kept in the tree so the example can be changed by changing code
    # rather than by hand-editing a hundred KB of JSON. Gated here because a
    # document whose point is its scripts wants an interpreter to have been
    # present when it was built.
    add_executable(timber_yard_author tools/TimberYardAuthor.cpp)
    target_link_libraries(timber_yard_author PRIVATE threepp threepp_editor_scripting)

    message(STATUS "threepp_editor: Python scripting enabled (${Python3_VERSION})")
elseif (THREEPP_EDITOR_WITH_PYTHON)
    message(STATUS "threepp_editor: Python3 Development.Embed not found, scripting disabled")
else ()
    message(STATUS "threepp_editor: Python scripting disabled by option")
endif ()

# --- Web (Emscripten) --------------------------------------------------------
# The editor as a page: the examples' WebGL2 link flags and shell, plus room the
# examples do not need. ImGui, the document JSON and the importers recurse far
# deeper than Emscripten's 64 KB default stack, and a scene with imported models
# outgrows a small first heap. PhysX comes with the wasm-physx preset; Python
# never does.
if (DEFINED EMSCRIPTEN)
    target_link_options(threepp_editor PRIVATE
            --bind -sUSE_GLFW=3 -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB
            -sNO_DISABLE_EXCEPTION_CATCHING -sWASM=1
            "-sEXPORTED_RUNTIME_METHODS=[requestFullscreen,HEAPF32]"
            -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2 -sFULL_ES3
            -sSTACK_SIZE=8MB -sINITIAL_MEMORY=256MB
            "--shell-file=${PROJECT_SOURCE_DIR}/examples/emshell.html"
            "$<$<CONFIG:Debug>:-sASSERTIONS>")
    # The editor recovers from a bad file by catching what the loaders throw;
    # Emscripten compiles catch blocks away unless asked.
    target_compile_options(threepp_editor PRIVATE -fexceptions)
    target_compile_options(threepp_editor_core PRIVATE -fexceptions)
    # The library too: its loaders answer questions by catching their own
    # throws (SogLoader::isSog is "did resolve() throw?"), and with the catch
    # compiled away the throw escaped into the editor as an import failure -
    # every dropped .glb was "not a SOG asset". Only in a build that asked for
    # the editor, so the examples' pages keep the lighter no-exceptions code.
    target_compile_options(threepp PRIVATE -fexceptions)
    # File ▸ Open and Save move files through the browser (WebFiles).
    target_sources(threepp_editor PRIVATE WebFiles.cpp)
    target_link_options(threepp_editor PRIVATE -sFORCE_FILESYSTEM)
    set_target_properties(threepp_editor PROPERTIES SUFFIX ".html")
endif ()
