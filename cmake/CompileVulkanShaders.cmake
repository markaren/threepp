# compile_vulkan_shader(<target> <shader_src> <var_name>
#                       [VARIANT_SUFFIX <suffix>] [DEFINES <macro>...] [LOCAL_CSE] [FOLD_FIRST])
#
# Compile a GLSL shader to SPIR-V with glslangValidator (from VULKAN_SDK or
# vcpkg's glslang port), optimize it with spirv-opt (same SDK / vcpkg's
# spirv-tools port) and emit a C++ header with the SPIR-V embedded as a
# `const uint32_t <var_name>[]` array (cmake/EmbedSpirv.cmake). The generated
# header is placed under the project build dir at
# threepp/renderers/vulkan/shaders/<basename>[.<suffix>].spv.h and added to
# <target> as a generated source, which is what orders it before the target's
# C++.
#
# VARIANT_SUFFIX names a second compile of the same source (deferred_shade.comp
# with and without ray query, say) so the outputs do not collide; DEFINES become
# -D<macro> flags to glslangValidator. LOCAL_CSE swaps the optimizer's global
# redundancy elimination for the local one; FOLD_FIRST propagates constants
# before anything is inlined (see the pass lists).

if (NOT GLSLANG_VALIDATOR)
    find_program(GLSLANG_VALIDATOR
        NAMES glslangValidator glslang-validator
        HINTS
            "$ENV{VULKAN_SDK}/Bin"
            "$ENV{VULKAN_SDK}/bin"
        DOC "Path to glslangValidator (Vulkan SDK or vcpkg glslang)")
    if (NOT GLSLANG_VALIDATOR)
        message(FATAL_ERROR
            "glslangValidator not found. Install the Vulkan SDK or `vcpkg install glslang` "
            "and ensure glslangValidator is on PATH or VULKAN_SDK is set.")
    endif ()
    message(STATUS "Vulkan shader compiler: ${GLSLANG_VALIDATOR}")
endif ()

if (NOT SPIRV_OPT)
    get_filename_component(_glslang_dir "${GLSLANG_VALIDATOR}" DIRECTORY)
    find_program(SPIRV_OPT
        NAMES spirv-opt
        HINTS
            "${_glslang_dir}"
            "$ENV{VULKAN_SDK}/Bin"
            "$ENV{VULKAN_SDK}/bin"
        DOC "Path to spirv-opt (Vulkan SDK or vcpkg spirv-tools[tools])")
    if (NOT SPIRV_OPT)
        message(FATAL_ERROR
            "spirv-opt not found. Install the Vulkan SDK or `vcpkg install spirv-tools[tools]` "
            "and ensure spirv-opt is on PATH or VULKAN_SDK is set.")
    endif ()
    message(STATUS "Vulkan shader optimizer: ${SPIRV_OPT}")
endif ()

# Captured here, at include time: inside the function CMAKE_CURRENT_LIST_DIR
# is the caller's directory.
set(_THREEPP_EMBED_SPIRV "${CMAKE_CURRENT_LIST_DIR}/EmbedSpirv.cmake")

# The optimization recipe, spelled out pass by pass instead of asking
# glslangValidator for -Os.
#
# This is the pass list glslang's -Os ran up to glslang 16.4 (SpvTools.cpp,
# SpirvToolsTransform), reproduced through spirv-opt's command line, with
# one addition explained below. glslang 16.5.0 (2026-07-31, in Vulkan SDK
# 1.4.363) replaced that list with spirv-opt's own size recipe
# (RegisterSizePasses), which fully unrolls loops and runs SSA construction
# on the whole inlined module before any dead-code pass. On
# deferred_shade.comp that recipe runs out of SPIR-V ids ("ID overflow. Try
# running compact-ids." at the universal limit of 4,194,303) and the build
# stops; with the limit lifted it takes three minutes per compile. Pinning
# the recipe here makes the embedded SPIR-V the same whichever SDK builds it.
#
# The addition, --private-to-local: spirv-opt's command line hands every
# pass preserve_interface = true with no flag to turn it off (tools/opt/
# opt.cpp), so its aggressive DCE keeps every global the entry point lists
# and every store into one, where glslang's library call (preserve_interface
# = false) dropped the unused ones. --private-to-local, which spirv-opt's own
# -O and -Os recipes run at the same point, turns the shaders' Private
# globals (the gXxx state of the deferred shade) into function-scope
# variables the local passes then promote to SSA values or delete, and
# --remove-unused-interface-variables drops the bindings nothing references.
# Against the old -Os the shade comes out 2% fewer instructions and 80%
# fewer stores, the no-ray-query variant marginally smaller, and the rest
# of the shaders byte-identical or down to the interface list's order.
#
# Why optimize at all: the passes are FP-bit-preserving (no reassociation,
# no reordering of floating-point arithmetic), so the image is unchanged,
# and the inlined module is what the driver compiles fastest. Measured
# 2026-10-14 on deferred_shade.comp (RTX 4070, cold driver cache): optimized
# 3.7 MB, 160 s; unoptimized 0.6 MB, 405 s; the output is byte-identical
# either way. So the smaller module is not the cheaper one, and -Os stays.
#
# LOCAL_CSE (the deferred shade): local redundancy elimination in place of the
# global one. There the global pass takes 10 of spirv-opt's 30 s and the driver
# compiles either output as fast (2026-12-11, RTX 5080: 65.7 s and 67.9 s,
# within its run-to-run spread). It is not bit-exact (the golden fog_froxels
# moves one level on a few pixels), and no other shader has build time worth
# that. Shorter lists cost the driver: inlining, SSA and DCE alone 81 s,
# inlining alone 84 s.
#
# Skipped for Debug builds so shader stepping in Nsight / RenderDoc sees
# unoptimized SPIR-V (spirv-opt with no passes writes the module unchanged);
# enabled for the optimized configs (Release, RelWithDebInfo, MinSizeRel).
# Gated with $<CONFIG>, not CMAKE_BUILD_TYPE, so multi-config generators
# (Visual Studio, which scikit-build-core uses for Windows wheels) also
# optimize; a single-config build with empty/unset build type stays
# unoptimized as before. Note the output header is shared across configs, so
# switching config in an existing build tree reuses the last-built SPIR-V
# until a dependency touches it.
#
# --skip-validation: glslang's -Os never validated either, and the validator
# rejects the lights UBO's scalar-layout arrays unless told the device
# enables uniformBufferStandardLayout (which the renderer does).
set(_THREEPP_SPIRV_OPT_PASSES
    --wrap-opkill
    --eliminate-dead-branches
    --merge-return
    --inline-entry-points-exhaustive
    --eliminate-dead-functions
    --private-to-local
    --remove-unused-interface-variables
    --scalar-replacement=100
    --convert-local-access-chains
    --eliminate-local-single-block
    --eliminate-local-single-store
    --simplify-instructions
    --eliminate-dead-code-aggressive
    --vector-dce
    --eliminate-dead-inserts
    --eliminate-dead-code-aggressive
    --eliminate-dead-branches
    --merge-blocks
    --eliminate-local-multi-store
    --if-conversion
    --simplify-instructions
    --eliminate-dead-code-aggressive
    --vector-dce
    --eliminate-dead-inserts
    --redundancy-elimination
    --eliminate-dead-input-components
    --remove-unused-interface-variables
    --eliminate-dead-code-aggressive
    --cfg-cleanup)

# FOLD_FIRST (the shade's kernels by pixel class): a module whose DEFINES turn most
# of the source off. The list above inlines first and folds after, and by then a
# condition that is constant through a variable is spread over every copy of the
# function behind it: of the matte kernel it left 2.8 MB with 119 ray queries.
# Folded while the functions are still whole, the calls go before they are copied:
# 0.9 MB, 42 ray queries, in 6 s for 34 (2026-12-24). A second round takes what the
# first one's dead branches held constant.
#
# No --private-to-local here: it makes a global that one function alone uses a local
# of that function, which is right once everything is in main() and wrong before. A
# global that keeps a value from one call to the next (emPickSample's gEmPickAtE)
# would lose it.
set(_THREEPP_SPIRV_FOLD_PASSES
    --eliminate-dead-branches
    --merge-return
    --eliminate-local-single-block
    --eliminate-local-single-store
    --eliminate-local-multi-store
    --ccp
    --simplify-instructions
    --eliminate-dead-branches
    --merge-blocks
    --eliminate-dead-code-aggressive
    --eliminate-dead-functions
    --eliminate-local-multi-store
    --ccp
    --simplify-instructions
    --eliminate-dead-branches
    --eliminate-dead-code-aggressive
    --eliminate-dead-functions)

function(compile_vulkan_shader target shader_src var_name)
    cmake_parse_arguments(ARG "LOCAL_CSE;FOLD_FIRST" "VARIANT_SUFFIX" "DEFINES" ${ARGN})
    if (ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "compile_vulkan_shader(${shader_src}): unexpected arguments "
                "'${ARG_UNPARSED_ARGUMENTS}' (the output-header argument was removed)")
    endif ()

    get_filename_component(_name "${shader_src}" NAME)
    get_filename_component(_src_dir "${shader_src}" DIRECTORY)
    set(_gen_dir "${CMAKE_BINARY_DIR}/generated/threepp/renderers/vulkan/shaders")
    if (ARG_VARIANT_SUFFIX)
        set(_stem "${_gen_dir}/${_name}.${ARG_VARIANT_SUFFIX}")
    else()
        set(_stem "${_gen_dir}/${_name}")
    endif()
    set(_out_header "${_stem}.spv.h")
    set(_raw_spv "${_stem}.raw.spv")
    set(_opt_spv "${_stem}.spv")
    file(MAKE_DIRECTORY "${_gen_dir}")

    set(_define_flags "")
    foreach(_d ${ARG_DEFINES})
        list(APPEND _define_flags "-D${_d}")
    endforeach()

    # $<SEMICOLON> keeps the list inside the genex until it is evaluated;
    # a bare ';' is split by COMMAND_EXPAND_LISTS first and tears the genex
    # apart ("$<1:--wrap-opkill" ... "--cfg-cleanup>").
    set(_passes ${_THREEPP_SPIRV_OPT_PASSES})
    if (ARG_LOCAL_CSE)
        list(TRANSFORM _passes REPLACE "^--redundancy-elimination$" "--local-redundancy-elimination")
    endif ()
    # These run in every configuration, Debug too: without them each module for a
    # class of pixels is the whole shade, and the driver compiles all of it.
    set(_fold_passes "")
    if (ARG_FOLD_FIRST)
        set(_fold_passes ${_THREEPP_SPIRV_FOLD_PASSES})
    endif ()
    string(REPLACE ";" "$<SEMICOLON>" _opt_pass_list "${_passes}")
    set(_opt_passes "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:${_opt_pass_list}>")

    # Two steps, so that an edit reaches only what it changes.
    #
    # 1. glslangValidator, with the files this shader actually #includes
    #    (transitively, under its own DEFINES) taken from the depfile it writes.
    #    An edit to an include recompiles the shaders that include it and no
    #    others. The depfile names the raw module as its target, which is why
    #    this step has that one output and nothing else. The first build has no
    #    depfile yet and runs every step anyway; a new #include is only reached
    #    by editing a file already on the list, which reruns the step and
    #    rewrites the list.
    add_custom_command(
        OUTPUT  "${_raw_spv}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3
                "-I${_src_dir}"
                ${_define_flags}
                "${shader_src}"
                -o   "${_raw_spv}"
                --depfile "${_raw_spv}.d"
        DEPFILE "${_raw_spv}.d"
        DEPENDS "${shader_src}"
        COMMENT "Compiling Vulkan shader ${_name} -> ${var_name}"
        VERBATIM)

    # 2. spirv-opt and the embed. EmbedSpirv.cmake leaves the header untouched
    #    when its bytes would not change (a comment edit, say: no -g, so the
    #    module carries no line info), and Ninja's restat then skips the C++
    #    units that include it.
    add_custom_command(
        OUTPUT  "${_out_header}"
        BYPRODUCTS "${_opt_spv}"
        COMMAND "${SPIRV_OPT}" --target-env=vulkan1.3 --skip-validation
                ${_fold_passes}
                ${_opt_passes}
                "${_raw_spv}"
                -o   "${_opt_spv}"
        COMMAND "${CMAKE_COMMAND}"
                "-DIN=${_opt_spv}"
                "-DOUT=${_out_header}"
                "-DVAR=${var_name}"
                -P "${_THREEPP_EMBED_SPIRV}"
        DEPENDS "${_raw_spv}" "${_THREEPP_EMBED_SPIRV}"
        COMMENT "Optimizing and embedding Vulkan shader ${_name}"
        VERBATIM
        # Required so the _opt_passes genex expands to one argument per pass,
        # and vanishes (instead of becoming a literal "" argument) in configs
        # where it evaluates empty.
        COMMAND_EXPAND_LISTS)

    target_sources(${target} PRIVATE "${_out_header}")
    target_include_directories(${target} PRIVATE "${CMAKE_BINARY_DIR}/generated")
endfunction()
