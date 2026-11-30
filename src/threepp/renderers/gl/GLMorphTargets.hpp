// https://github.com/mrdoob/three.js/blob/r186/src/renderers/webgl/WebGLMorphtargets.js

#ifndef THREEPP_GLMORPHTARGETS_HPP
#define THREEPP_GLMORPHTARGETS_HPP

#include "threepp/core/EventDispatcher.hpp"

#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp {

    class BufferAttribute;
    class BufferGeometry;
    class Material;
    class Object3D;
    class Texture;

    namespace gl {

        struct GLProgram;
        struct GLTextures;

        // The morphing a program is compiled for when a material draws a
        // geometry. Default constructed: none.
        struct MorphLayout {

            // Targets the vertex shader loops over (MORPHTARGETS_COUNT).
            int count = 0;
            // Texels a vertex takes in a target's layer
            // (MORPHTARGETS_TEXTURE_STRIDE): its position, then its normal
            // when the geometry has morph normals.
            int stride = 0;
            // The material asks for morph normals and the geometry has them.
            bool normals = false;

            static MorphLayout of(Material& material, const BufferGeometry& geometry);

            bool operator==(const MorphLayout&) const = default;
        };

        // Morph targets live in a float texture array, one layer per target,
        // which the vertex shader reads by gl_VertexID. Every target with a
        // non-zero influence applies; the count is bounded by the texture
        // layers and vertex uniforms the GPU has, not by vertex attributes.
        class GLMorphTargets {

        public:
            explicit GLMorphTargets(GLTextures& textures);

            GLMorphTargets(const GLMorphTargets&) = delete;
            GLMorphTargets& operator=(const GLMorphTargets&) = delete;

            // Binds the geometry's morph texture and loads the object's
            // influences into `program`, which must be in use and compiled for
            // `layout` (count > 0). Takes a texture unit.
            void update(Object3D& object, BufferGeometry& geometry, const MorphLayout& layout, GLProgram& program);

            void dispose();

            ~GLMorphTargets();

        private:
            // An attribute a texture was filled from, and its version then.
            struct Source {
                const BufferAttribute* attribute;
                std::weak_ptr<BufferAttribute> alive;
                unsigned int version;
            };

            struct Entry {
                std::shared_ptr<Texture> texture;
                std::vector<Source> sources;
                MorphLayout layout;
                int vertexCount = 0;
                bool relative = false;
            };

            struct OnGeometryDispose: EventListener {

                explicit OnGeometryDispose(GLMorphTargets* scope): scope_(scope) {}

                void onEvent(Event& event) override;

            private:
                GLMorphTargets* scope_;
            };

            GLTextures& textures_;
            OnGeometryDispose onGeometryDispose_{this};
            std::unordered_map<BufferGeometry*, Entry> entries_;

            // Reused between draws, so that a draw allocates nothing.
            std::vector<const std::shared_ptr<BufferAttribute>*> current_;
            std::vector<float> influences_;

            // The geometry's texture, filled again if anything it was filled
            // from has changed since.
            Texture& textureFor(BufferGeometry& geometry, const MorphLayout& layout);

            void fill(Entry& entry, BufferGeometry& geometry);

            void release(BufferGeometry* geometry);
        };

    }// namespace gl

}// namespace threepp

#endif//THREEPP_GLMORPHTARGETS_HPP
