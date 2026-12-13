// Draws a ui::DrawList: one instanced quad per primitive, the shapes in
// ui_shapes.glsl.

#ifndef THREEPP_GLUIPASS_HPP
#define THREEPP_GLUIPASS_HPP

#include "threepp/ui/DrawList.hpp"

#include <cstdint>

namespace threepp::gl {

    struct GLState;
    class GLTextures;

    class GLUiPass {

    public:
        // Into the bound framebuffer, over all of the viewport. Leaves the
        // vertex array, blending and texture bindings its own: the caller
        // restores what it keeps track of.
        void draw(const ui::DrawList& list, GLState& state, GLTextures& textures);

        void dispose(GLState& state);

    private:
        unsigned int program_{0}, vao_{0}, buffer_{0}, atlas_{0};
        int sizeLocation_{-1};
        std::size_t capacity_{0};

        const ui::GlyphAtlas* atlasOf_{nullptr};
        unsigned int atlasVersion_{0}, atlasGeneration_{0};
        int atlasHeight_{0};

        void create();
        void uploadAtlas(const ui::GlyphAtlas& atlas, GLState& state);
    };

}// namespace threepp::gl

#endif//THREEPP_GLUIPASS_HPP
