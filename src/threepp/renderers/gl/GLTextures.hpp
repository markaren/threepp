// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLTextures.js

#ifndef THREEPP_GLTEXTURES_HPP
#define THREEPP_GLTEXTURES_HPP

#include "threepp/renderers/gl/GLInfo.hpp"
#include "threepp/renderers/gl/GLProperties.hpp"
#include "threepp/renderers/gl/GLState.hpp"

#include "threepp/renderers/GLRenderTarget.hpp"


namespace threepp::gl {

    struct GLTextures {

        const int maxTextures;
        const int maxCubemapSize;
        const int maxTextureSize;
        const int maxSamples;

        GLTextures(GLState& state, GLProperties& properties, GLInfo& info);

        void generateMipmap(unsigned int target, Texture& texture, unsigned int width, unsigned int height);

        void setTextureParameters(unsigned int textureType, Texture& texture);

        void initTexture(TextureProperties* textureProperties, Texture& texture);

        void uploadTexture(TextureProperties* textureProperties, Texture& texture, unsigned int slot);

        void uploadCubeTexture(TextureProperties* textureProperties, Texture& texture, unsigned int slot);

        // Fills `texture` as a float RGBA 2D array texture, for texelFetch. The
        // data lives on the GPU only: `texture` is a handle without images,
        // binding it uploads nothing, and disposing it frees the GL texture.
        void uploadDataArray(Texture& texture, int width, int height, int layers, const float* rgba);

        void deallocateTexture(Texture* texture);

        void deallocateRenderTarget(GLRenderTarget* renderTarget);

        void resetTextureUnits();

        int allocateTextureUnit();

        void setTexture2D(Texture& texture, unsigned int slot);

        void setTexture2DArray(Texture& texture, unsigned int slot);

        void setTexture3D(Texture& texture, unsigned int slot);

        void setTextureCube(Texture& texture, unsigned int slot);

        // What a sampler uniform binds when its value is null: a 1x1 black
        // texture of the sampler's kind (three.js's emptyTexture,
        // emptyArrayTexture, emptyTexture3d and emptyCubeTexture), so the
        // shader reads black rather than whatever the unit held last. Owned
        // here, per renderer, so they are uploaded and freed with its other
        // textures.
        Texture& emptyTexture2D();
        Texture& emptyTexture2DArray();
        Texture& emptyTexture3D();
        Texture& emptyTextureCube();

        // Setup storage for target texture and bind it to correct framebuffer
        void setupFrameBufferTexture(unsigned int framebuffer, GLRenderTarget* renderTarget, Texture& texture, unsigned int attachment, unsigned int textureTarget);

        void setupRenderBufferStorage(unsigned int renderbuffer, GLRenderTarget* renderTarget, bool isMultisample = false);

        void setupDepthTexture(unsigned int framebuffer, GLRenderTarget* renderTarget);

        // Setup GL resources for a non-texture depth buffer
        void setupDepthRenderbuffer(GLRenderTarget* renderTarget);

        // Set up GL resources for the render target
        void setupRenderTarget(GLRenderTarget* renderTarget);

        void updateRenderTargetMipmap(GLRenderTarget* renderTarget);

        // Resolve a multisampled target's renderbuffers into the texture the
        // rest of the pipeline samples. No-op for single-sampled targets.
        void updateMultisampleRenderTarget(GLRenderTarget* renderTarget);

        // Sample count actually used for a target: its request, clamped to what
        // the driver supports. 0 means single-sampled.
        [[nodiscard]] int getRenderTargetSamples(const GLRenderTarget* renderTarget) const;

        [[nodiscard]] std::optional<unsigned int> getGlTexture(Texture& texture) const;

    private:
        struct TextureEventListener: EventListener {

            explicit TextureEventListener(GLTextures* scope): scope_(scope) {}

            void onEvent(Event& event) override;

        private:
            GLTextures* scope_;
        };

        struct RenderTargetEventListener: EventListener {

            explicit RenderTargetEventListener(GLTextures* scope): scope_(scope) {}

            void onEvent(Event& event) override;

        private:
            GLTextures* scope_;
        };

        void watchTexture(Texture& texture);

        GLInfo* info;
        GLState* state;
        GLProperties* properties;

        TextureEventListener onTextureDispose_;
        RenderTargetEventListener onRenderTargetDispose_;

        std::shared_ptr<Texture> emptyTexture2D_;
        std::shared_ptr<Texture> emptyTexture2DArray_;
        std::shared_ptr<Texture> emptyTexture3D_;
        std::shared_ptr<Texture> emptyTextureCube_;

        int textureUnits = 0;
    };

}// namespace threepp::gl

#endif//THREEPP_GLTEXTURES_HPP
