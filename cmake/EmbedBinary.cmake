# Embed one binary file into a C++ header as a byte array. Script mode, run by a
# build-time custom command like EmbedGlsl.cmake, so that a changed file is embedded again.
#
#   cmake -DIN=<file> -DOUT=<file.hpp> -DNAME=<identifier> -P EmbedBinary.cmake

if (NOT IN OR NOT OUT OR NOT NAME)
    message(FATAL_ERROR "EmbedBinary.cmake: IN, OUT and NAME are all required")
endif ()

file(READ "${IN}" bytes HEX)
string(REGEX REPLACE "(................................................................)" "\\1\n" bytes "${bytes}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${bytes}")

file(WRITE "${OUT}"
        "#ifndef THREEPP_EMBEDDED_${NAME}_HPP\n"
        "#define THREEPP_EMBEDDED_${NAME}_HPP\n\n"
        "namespace threepp::embedded {\n\n"
        "const unsigned char ${NAME}[] = {\n${bytes}};\n\n"
        "}\n\n#endif\n")
