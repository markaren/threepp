// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLBackground.js

#ifndef THREEPP_GLBACKGROUND_HPP
#define THREEPP_GLBACKGROUND_HPP

#include "threepp/constants.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/scenes/Scene.hpp"

#include <functional>
#include <optional>

namespace threepp {

    class Mesh;
    class GLRenderer;

    namespace gl {

        struct GLState;
        class GLObjects;
        class GLCubeMaps;
        struct GLRenderList;

        struct GLBackground {

            GLBackground(GLRenderer& renderer, GLCubeMaps& cubemaps, GLState& state, GLObjects& objects, bool premultipliedAlpha);

            void render(GLRenderList& renderList, Object3D* scene);

            [[nodiscard]] const Color& getClearColor() const;

            // Whether this is the mesh a background texture is drawn with.
        [[nodiscard]] bool draws(const Object3D* object) const;

        void setClearColor(const Color& color, float alpha = 1);

            [[nodiscard]] float getClearAlpha() const;

            void setClearAlpha(float alpha);

            // Re-encode the current clear colour for whatever render target is
            // bound now. Called when the bound target changes: the encode
            // depends on the target's colour space, so the value glClearColor
            // holds goes stale on every bind.
            void refreshClear();

            // The colour to clear to where the bound target holds light that is
            // still to be shown (GLHdrFrame); null where a clear is encoded for it.
            std::function<std::optional<Color>(const Color&)> lightOf;


        private:
            GLRenderer& renderer;
            GLCubeMaps& cubemaps;
            GLState& state;
            GLObjects& objects;

            bool premultipliedAlpha;

            Color clearColor = Color(0x000000);
            float clearAlpha = 0;

            std::unique_ptr<Mesh> boxMesh = nullptr;
            // Full-screen quad for a plain 2D texture background (three.js
            // WebGLBackground planeMesh).
            std::unique_ptr<Mesh> planeMesh = nullptr;
            // The texture the box/plane program was last built for: switching
            // between a cube and the PMREM atlas (a blurred background) changes
            // the program, so it must invalidate the material.
            Texture* currentResolved = nullptr;
            bool currentSrgb = false;

            Background* currentBackground = nullptr;
            unsigned int currentBackgroundVersion = 0;
            std::optional<ToneMapping> currentTonemapping;

            void setClear(const Color& color, float alpha);
        };

    }// namespace gl

}// namespace threepp

#endif//THREEPP_GLBACKGROUND_HPP
