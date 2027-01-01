
#include "threepp/renderers/GLRenderer.hpp"

#include <array>
#include <cstring>

#include "threepp/renderers/RenderTarget.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/vulkan/RiverShare.hpp"
#endif
#include "threepp/renderers/gl/GLAttributes.hpp"
#include "threepp/renderers/gl/GLBackground.hpp"
#include "threepp/renderers/gl/GLBindingStates.hpp"
#include "threepp/renderers/gl/GLBufferRenderer.hpp"
#include "threepp/renderers/gl/GLCubeMaps.hpp"
#include "threepp/renderers/gl/GLGeometries.hpp"
#include "threepp/renderers/gl/GLMaterials.hpp"
#include "threepp/renderers/gl/GLMorphTargets.hpp"
#include "threepp/renderers/gl/GLObjects.hpp"
#include "threepp/renderers/gl/GLOcean.hpp"
#include "threepp/renderers/gl/GLUiPass.hpp"
#include "threepp/renderers/gl/GLParticleField.hpp"
#include "threepp/renderers/gl/GLParticleVolumes.hpp"
#include "threepp/renderers/gl/GLPrograms.hpp"
#include "threepp/renderers/gl/GLRenderLists.hpp"
#include "threepp/renderers/gl/GLFogLight.hpp"
#include "threepp/renderers/gl/GLHdrFrame.hpp"
#include "threepp/renderers/gl/GLSensorStage.hpp"
#include "threepp/renderers/gl/GLTextures.hpp"
#include "threepp/renderers/gl/GLLog.hpp"
#include "threepp/renderers/gl/GLUtils.hpp"

#include "threepp/renderers/common/EnvSunExtract.hpp"
#include "threepp/renderers/common/PreethamSky.hpp"
#include "threepp/renderers/common/RenderStates.hpp"
#include "threepp/renderers/common/RendererCapabilities.hpp"
#include "threepp/renderers/common/ShadowConfig.hpp"

#include "threepp/lights/DirectionalLight.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/canvas/Monitor.hpp"
#include "threepp/core/Clock.hpp"
#include "threepp/lights/RectAreaLightUniformsLib.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/materials/ShadowMaterial.hpp"
#include "threepp/postprocessing/Pass.hpp"

#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/SwayMotion.hpp"
#include "threepp/core/InstancedBufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/ParticleSprites.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Hair.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/objects/SoftMesh.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/objects/Water.hpp"

#include "threepp/utils/ImageUtils.hpp"
#include "threepp/utils/ScopeExit.hpp"
#include "threepp/utils/ThreadPool.hpp"
#include "threepp/utils/TypeCast.hpp"

#ifndef __EMSCRIPTEN__
#include "threepp/utils/LoadGlad.hpp"
#else
#include <GLES3/gl32.h>
#endif

// stb_image_write - implementation is compiled in utils/StbImageWrite.cpp.
#include "stb_image_write.h"

#include <cmath>
#include <set>
#include <string>


using namespace threepp;


struct GLRenderer::Impl {

    struct OnMaterialDispose: EventListener {

        explicit OnMaterialDispose(Impl* scope): scope_(scope) {}

        void onEvent(Event& event) override {

            const auto material = std::any_cast<Material*>(event.target);

            material->removeEventListener("dispose", *this);

            scope_->deallocateMaterial(material);
        }

    private:
        Impl* scope_;
    };

    GLRenderer& scope;

    gl::GLState state;


    std::unique_ptr<Scene> _emptyScene;

    OnMaterialDispose onMaterialDispose;

    gl::GLRenderList* currentRenderList = nullptr;
    RenderState* currentRenderState = nullptr;

    // Screen-space sprite overlay queue. Collected during the outermost
    // render's projectObject when a Sprite has screenSpace=true; drained after the regular
    // opaque/transparent passes by renderScreenSpaceSprites. Empty list =
    // zero overhead for scenes without screen-space content.
    std::vector<Sprite*> screenSpaceSprites_;
    // Internal ortho camera the screen-space pass projects through. Lazy-
    // created on first use; bounds rebuilt each frame from getSize() so
    // window resize is implicit.
    std::shared_ptr<OrthographicCamera> screenSpaceCam_;
    bool drawingScreenSpace_ = false;

    // Scene::wind of the render under way, as the shaders take it (wind_pars_vertex.glsl).
    struct Wind {
        Vector4 gustSin, gustCos, air;
        Matrix4 waves;
        float strength = 0.f;

        void set(const SceneWind& wind) {
            const auto now = sway::instantAt(wind);
            gustSin.set(now.gustSin[0], now.gustSin[1], now.gustSin[2], now.gustSin[3]);
            gustCos.set(now.gustCos[0], now.gustCos[1], now.gustCos[2], now.gustCos[3]);
            air.set(now.dir[0], now.dir[1], now.push, now.quiver);
            strength = now.strength;
            float gusts[4][4];
            sway::waves(wind, gusts);
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < 4; ++k) waves.elements[j * 4 + k] = gusts[j][k];
            }
        }
    } wind_;
    std::vector<std::pair<unsigned int, unsigned int>> runs_;// findRuns()
    // Set while the shadow maps are drawn: a LOD fade is whole instances there.
    bool shadowPass_ = false;

    // The oceans of the renders under way, which wait for their render's lights.
    std::vector<gl::GLOcean*> oceans_;
    // The waves' clock while no sim time is set.
    Clock oceanClock_;
    // Likewise the particle fields whose sprites the lights shine on.
    std::vector<gl::GLParticleField*> litParticles_;
    // The marched media of each render under way: a mirror's, nested in the frame's, has its own.
    std::vector<std::unique_ptr<gl::GLParticleVolumes>> volumes_;
    // What the frame holds when the media are marched (copyFrame).
    std::shared_ptr<DepthTexture> depthCopy_;
    std::shared_ptr<Texture> colorCopy_;

    // What renderFlow's water looks into, while it is drawn
    struct FlowFrame {
        Texture* color = nullptr;
        Texture* depth = nullptr;
        Vector4 rect;
        bool white = false;// its white water is being drawn into the frame, for the rest to be seen through and mirror
    };
    FlowFrame flowFrame_;
#ifdef THREEPP_WITH_VULKAN
    std::optional<std::unique_ptr<vulkan::RiverShare>> riverShare_;// made when the first River is drawn; null if it cannot be
#endif
    GLuint frameCopyFbo_ = 0;
    // The light a Sky sends down, and the Sky it was summed for.
    std::optional<Color> skyAir_;
    PreethamSkyParams skyAirOf_;
    std::optional<bool> screenStencil_;// whether the default framebuffer carries one

    // Objects by Object3D::id: the labels set on them, and the ones handed out.
    std::unordered_map<unsigned int, std::uint32_t> instanceIds_;
    std::unordered_map<unsigned int, std::uint32_t> classIds_;
    std::unordered_map<unsigned int, std::uint32_t> ownInstanceIds_;
    std::uint32_t nextInstanceId_ = Renderer::kFirstOwnInstanceId;

    // A render that draws labels: every object in its own number, from 1.
    struct LabelPass {
        std::vector<const Object3D*> objects;// label n is objects[n - 1]
        std::unordered_map<const Object3D*, std::uint32_t> numbers;
        std::unordered_map<const Object3D*, const Object3D*> standsFor;// what is drawn in an object's place
        Vector4 color;
        float cutoff = -1.f;
    };
    LabelPass* labelPass_ = nullptr;
    std::unique_ptr<RenderTarget> labelTarget_;
    std::shared_ptr<Material> bareMaterial_;// draws the label of a mesh whose shader cannot

    // The numbers of a view's pixels, rows from the bottom, as GL reads them.
    struct LabelNumbers {
        std::vector<std::uint32_t> at;
        int width = 0, height = 0;

        // At a place in the image, (0, 0) its top left and (1, 1) its bottom right corner.
        [[nodiscard]] std::uint32_t nearest(float u, float v) const {
            const auto pixel = [](float at, int n) {
                return static_cast<size_t>(std::clamp(std::isfinite(at) ? std::floor(at * static_cast<float>(n)) : 0.f, 0.f, static_cast<float>(n - 1)));
            };
            return at[(static_cast<size_t>(height - 1) - pixel(v, height)) * static_cast<size_t>(width) + pixel(u, width)];
        }
    };
    LabelNumbers labelNumbers_;

    std::vector<gl::GLRenderList*> renderListStack;
    std::vector<RenderState*> renderStateStack;

    int _currentActiveCubeFace = 0;
    int _currentActiveMipmapLevel = 0;
    RenderTarget* _currentRenderTarget = nullptr;
    std::optional<unsigned int> _currentMaterialId;

    Camera* _currentCamera = nullptr;
    Vector4 _currentViewport;
    Vector4 _currentScissor;
    std::optional<bool> _currentScissorTest;
    // The scissor test the bound target asks for: a render target's own, or
    // setScissorTest's for the window. What a pass that turns the test off for
    // itself (the interface, a blit) turns it back to. _currentScissorTest is
    // only filled by setRenderTarget, so for a window that never had a target
    // bound it is unset (and was read as false: a split screen with an
    // interface over it lost its scissor after the first frame).
    [[nodiscard]] bool scissorTestNow() const {
        return _currentRenderTarget ? _currentScissorTest.value_or(false) : _scissorTest;
    }

    //

    WindowSize _size;

    // Deferred readback (readRGBPixelsDeferred): a ring of two pixel pack
    // buffers. A call queues this frame's read into one and maps the other,
    // which holds the frame queued the call before, so the GPU is still
    // drawing while the caller works on the previous frame.
    std::array<GLuint, 2> _readbackPbo{0, 0};
    std::array<size_t, 2> _readbackPboBytes{0, 0};
    std::array<bool, 2> _readbackPending{false, false};
    std::array<std::pair<int, int>, 2> _readbackDims{};
    int _readbackIndex = 0;

    float _pixelRatio = 1;

    Vector4 _viewport;
    Vector4 _scissor;
    bool _scissorTest = false;

    std::vector<unsigned int> _currentDrawBuffers;

    // frustum

    Frustum _frustum;

    // clipping

    bool _clippingEnabled = false;
    bool _localClippingEnabled = false;

    // camera matrices cache

    Matrix4 _projScreenMatrix;

    Vector3 _vector3;

    gl::GLInfo _info;

    gl::GLProperties properties;

    gl::GLBindingStates bindingStates;
    gl::GLUiPass uiPass_;
    gl::GLAttributes attributes;
    gl::GLGeometries geometries;

    gl::GLClipping clipping;
    gl::GLTextures textures;
    gl::GLMaterials materials;
    RenderStates renderStates;
    gl::GLRenderLists renderLists;
    gl::GLObjects objects;
    gl::GLMorphTargets morphTargets;
    gl::GLPrograms programCache;
    gl::GLCubeMaps cubemaps;
    gl::GLBackground background;

    std::unique_ptr<RenderTarget> _transmissionRenderTarget;

    std::unique_ptr<gl::GLBufferRenderer> bufferRenderer;
    std::unique_ptr<gl::GLIndexedBufferRenderer> indexedBufferRenderer;

    gl::GLShadowMap shadowMap;

    // ── The frame of linear light (gl/GLHdrFrame.hpp) ──────────────────────
    gl::GLHdrFrame hdrFrame_;
    gl::GLFogLight fogLight_;
    gl::GLFogLight::Terms fogAir_ = gl::GLFogLight::even(Color(1, 1, 1));// the fog of the scene being drawn, lit
    gl::GLFogLight::Layer fogLayer_;                                      // and how it lies
    RenderTarget* hdrTarget_ = nullptr;// while a scene for the screen is drawn into it
    bool premultipliedAlpha_ = false;
    bool hdrClears_ = false;           // that render clears the window, too
    std::vector<RenderItem*> shownItems_;// solid, but drawn over the picture once it is shown
    std::vector<RenderItem*> mediaItems_;// smoke, which is part of the light
    // The window since it was last cleared: a scene drawn where nothing is yet
    // is a picture of its own, one drawn over another is laid on it as it is.
    bool windowCleared_ = false;
    std::vector<Vector4> windowDrawn_;
    // lightShownAs() of the few colours a frame asks for again and again.
    struct Shown {
        Color shown, light;
        ToneMapping toneMapping{ToneMapping::None};
        float exposure = 0.f;
    };
    std::vector<Shown> shownLights_;

    // ── The image-space camera model (gl/GLSensorStage.hpp) ─────────────────
    // Declared last so it goes first: its material and snapshot texture are
    // released while the managers above can still hear about it.
    gl::GLSensorStage sensor_;
    GLuint sensorFbo_ = 0;  // the snapshot texture as a blit target
    GLuint sensorFboTex_ = 0;// the GL texture sensorFbo_ has attached
    bool inSensorStage_ = false;
    // The OUTPUT camera's projection terms and the sensor rect, recorded by
    // every outermost render into the default framebuffer (cameraIntrinsics).
    float intrP_[4] = {1.f, 1.f, 0.f, 0.f};
    uint32_t intrW_ = 0, intrH_ = 0;

    // ── One-sun policy state (see Renderer::EnvSunPolicy) ──────────────────
    // envSun_ is whatever the detector found in the current scene's
    // environment, refreshed at the top of every render; envSunLight_ is the
    // renderer-owned, shadowless DirectionalLight that carries the energy the
    // PMREM's glossy strips gave up. It lives outside the scene graph on
    // purpose: the shadow pass must never see it (the scene's own sun owns the
    // shadow), and the user's scene must not gain a light they did not add.
    Renderer::EnvSunPolicy envSunPolicy_ = Renderer::EnvSunPolicy::Auto;
    EnvSunExtract envSun_;
    std::shared_ptr<DirectionalLight> envSunLight_;

    Impl(GLRenderer& scope, const std::pair<int, int>& size, const Parameters& parameters)
        : scope(scope),
          _emptyScene(std::make_unique<Scene>()),
          onMaterialDispose(this),
          _size(size),
          _currentDrawBuffers{GL_BACK},
          bindingStates(attributes),
          geometries(attributes, _info, bindingStates),
          clipping(properties),
          textures(state, properties, _info),
          materials(properties),
          objects(geometries, attributes, _info),
          morphTargets(textures),
          programCache(state, bindingStates, clipping),
          cubemaps(scope),
          background(scope, cubemaps, state, objects, parameters.premultipliedAlpha),
          bufferRenderer(std::make_unique<gl::GLBufferRenderer>(_info)),
          indexedBufferRenderer(std::make_unique<gl::GLIndexedBufferRenderer>(_info)),
          shadowMap(objects, textures),
          premultipliedAlpha_(parameters.premultipliedAlpha) {

        background.lightOf = [this](const Color& color) {
            return drawsShownLight() ? std::optional<Color>(lightOf(color)) : std::nullopt;
        };

        this->setViewport(0, 0, _size.width(), _size.height());
        this->setScissor(0, 0, _size.width(), _size.height());

#ifdef __APPLE__
        const auto [xScale, yScale] = monitor::contentScale();
        if (xScale != 1 && xScale == yScale) {
            setPixelRatio(xScale);
        }
#endif

    }

    void setPixelRatio(float value) {

        _pixelRatio = value;
        setSize(_size);
    }

    void setSize(const std::pair<int, int>& size) {

        _size = size;

        this->setViewport(0, 0, size.first, size.second);
    }

    [[nodiscard]] std::optional<unsigned int> getGlTextureId(Texture& texture) const {

        return textures.getGlTexture(texture);
    }

    [[nodiscard]] std::optional<unsigned int> getGlBufferId(BufferAttribute& attribute) const {

        if (!attributes.has(attribute)) return std::nullopt;

        return attributes.get(&attribute).buffer;
    }

    void deallocateMaterial(Material* material) {

        releaseMaterialProgramReferences(material);

        properties.materialProperties.remove(material);
    }

    void releaseMaterialProgramReferences(Material* material) {

        auto& programs = properties.materialProperties.get(material)->programs;

        if (!programs.empty()) {

            for (auto& [key, program] : programs) {

                programCache.releaseProgram(program);
            }
        }
    }

    // Refresh envSun_ from the root scene's environment map. Anything that is
    // not a Scene with an environment (the PMREM prefilter's own quad renders,
    // shadow passes, render targets fed a bare Object3D) leaves envSun_ empty,
    // which is what keeps nested renders from injecting a second sun.
    void resolveEnvSun(Object3D* root) {

        envSun_ = {};
        if (envSunPolicy_ == Renderer::EnvSunPolicy::Off) return;

        auto* asScene = root->as<Scene>();
        if (!asScene || !asScene->environment) return;

        cubemaps.getPMREM(asScene->environment.get());
        if (const auto* sun = cubemaps.envSun(asScene->environment.get())) {
            envSun_ = *sun;
            // The sun is part of scene.environment, so it follows the same two
            // knobs the IBL does: environmentIntensity scales its irradiance and
            // environmentRotation turns it (env -> world is the rotation itself;
            // the shaders use its transpose for world -> env). Kept in world
            // space here, so envSunDirection()/envSunColor() report what is lit.
            const float k = asScene->environmentIntensity;
            for (float& c : envSun_.colorE) c *= k;
            const auto& r = asScene->environmentRotation;
            if (static_cast<float>(r.x) != 0 || static_cast<float>(r.y) != 0 || static_cast<float>(r.z) != 0) {
                Matrix4 m;
                m.makeRotationFromEuler(r);
                Vector3 d(envSun_.dir[0], envSun_.dir[1], envSun_.dir[2]);
                d.applyMatrix4(m);
                envSun_.dir[0] = d.x;
                envSun_.dir[1] = d.y;
                envSun_.dir[2] = d.z;
            }
        }
    }

    // Re-inject the energy the PMREM's glossy/rough strips gave up, as ONE
    // analytic directional light. Auto stands down when the scene pushed a
    // DirectionalLight of its own: that light is the scene's sun (it owns the
    // shadow map, which an env map cannot cast), and adding a second one is
    // exactly the double-sun that made GL read brighter and warmer than Vulkan.
    void injectEnvSunLight() {

        if (!envSun_.found || envSunPolicy_ == Renderer::EnvSunPolicy::Off) return;

        if (envSunPolicy_ == Renderer::EnvSunPolicy::Auto) {
            for (auto* light : currentRenderState->getLightsArray()) {
                if (light->as<DirectionalLight>()) return;
            }
        }

        if (!envSunLight_) {
            envSunLight_ = DirectionalLight::create();
            envSunLight_->name = "threepp.envSun";
            envSunLight_->castShadow = false;
        }
        // colorE is Σ L·dΩ over the removed disc, i.e. exactly the irradiance
        // the env lost. Lights::setup packs color * intensity and the raster
        // BRDF uses irradiance = NdotL * color, so it goes in unscaled and
        // unconverted (setRGB would run a working-colour-space transform).
        envSunLight_->color.r = envSun_.colorE[0];
        envSunLight_->color.g = envSun_.colorE[1];
        envSunLight_->color.b = envSun_.colorE[2];
        envSunLight_->intensity = 1.f;
        // Direction is carried by position - target, and the default target
        // sits at the origin with an identity matrixWorld.
        envSunLight_->position.set(envSun_.dir[0], envSun_.dir[1], envSun_.dir[2]);
        envSunLight_->updateMatrixWorld(true);

        currentRenderState->pushLight(envSunLight_.get());
    }

    void render(Object3D* scene, Camera* camera) {

        // One nested in a labels' render (a prefiltered environment's) draws colours.
        LabelPass* const labelsOutside = labelPass_;
        if (!renderListStack.empty()) labelPass_ = nullptr;
        utils::ScopeExit leaveNested([this, labelsOutside] { labelPass_ = labelsOutside; });
        LabelPass* const labels = labelPass_;

        // update scene graph

        if (auto _scene = scene->as<Scene>()) {
            if (_scene->autoUpdate) scene->updateMatrixWorld();
        }

        // Resolve the environment's sun BEFORE any of this frame's state is set
        // up. Building the PMREM runs a NESTED render (the prefilter strips),
        // which would otherwise clobber _frustum / _clippingEnabled /
        // currentRenderList halfway through the frame. It is cached, so every
        // frame after the first is a map lookup.
        resolveEnvSun(scene);

        // update camera matrices and frustum

        if (camera->parent == nullptr) camera->updateMatrixWorld();

        //
        //    if ( scene.isScene === true ) scene.onBeforeRender( _this, scene, camera, _currentRenderTarget );

        // What a render leaves behind on every way out, a throw included (an
        // onBeforeRender callback, a program that fails to build): the next
        // frame must not start a level down the stacks, with depth or colour
        // writes masked off, or with this frame's overlay queue.
        const auto stateDepth = renderStateStack.size();
        const auto listDepth = renderListStack.size();
        const auto firstOcean = oceans_.size();
        const auto firstLitParticles = litParticles_.size();
        // A render nested in this one (a pass of its own scene) leaves this wind as it was.
        const Wind outerWind = wind_;
        const auto outerFogAir = fogAir_;
        const auto outerFogLayer = fogLayer_;
        if (const auto* asScene = scene->as<Scene>()) wind_.set(asScene->wind);
        utils::ScopeExit finish([this, stateDepth, listDepth, firstOcean, firstLitParticles, outerWind, outerFogAir, outerFogLayer] {
            wind_ = outerWind;
            fogAir_ = outerFogAir;
            fogLayer_ = outerFogLayer;
            oceans_.resize(firstOcean);
            litParticles_.resize(firstLitParticles);

            // Ensure depth buffer writing is enabled so it can be cleared on next render

            state.depthBuffer.setTest(true);
            state.depthBuffer.setMask(true);
            state.colorBuffer.setMask(true);
            //
            state.setPolygonOffset(false);

            _currentMaterialId = std::nullopt;
            _currentCamera = nullptr;

            renderStateStack.resize(stateDepth);
            currentRenderState = renderStateStack.empty() ? nullptr : renderStateStack.back();

            renderListStack.resize(listDepth);
            currentRenderList = renderListStack.empty() ? nullptr : renderListStack.back();

            if (renderListStack.empty()) screenSpaceSprites_.clear();
        });

        currentRenderState = renderStates.get(scene, renderStateStack.size());
        currentRenderState->init();

        renderStateStack.emplace_back(currentRenderState);

        _projScreenMatrix.multiplyMatrices(camera->projectionMatrix, camera->matrixWorldInverse);
        _frustum.setFromProjectionMatrix(_projScreenMatrix);

        _localClippingEnabled = scope.localClippingEnabled;
        _clippingEnabled = clipping.init(scope.clippingPlanes, _localClippingEnabled, camera);

        currentRenderList = renderLists.get(scene, renderListStack.size());
        currentRenderList->init();

        renderListStack.emplace_back(currentRenderList);

        const auto level = renderListStack.size();
        if (volumes_.size() >= level) volumes_[level - 1]->clear();

        projectObject(scene, camera, 0, scope.sortObjects);

        // Numbered before they are sorted, so that no camera decides which
        // object gets which id.
        if (labels) {
            for (const auto* list : {&currentRenderList->opaque, &currentRenderList->transmissive, &currentRenderList->transparent}) {
                for (const auto* item : *list) {
                    if (labelled(item->object, item->material)) labelOf(*labels, item->object);
                }
            }
        }

        // Null when this render marches no media.
        auto* volumes = !labels && volumes_.size() >= level && volumesInView(*volumes_[level - 1], scene, camera) ? volumes_[level - 1].get() : nullptr;
        if (volumes) {
            for (auto* layer : {&volumes->veil(), &volumes->glow()}) {
                currentRenderList->push(layer, objects.update(layer), layer->material().get(), volumes->groupOrder(), volumes->z(), std::nullopt);
            }
        }

        currentRenderList->finish();

        if (scope.sortObjects) {

            currentRenderList->sort();
        }

        // not a render inside the frame, for a mirror or an environment
        const bool hdr = hdrTarget_ && _currentRenderTarget == hdrTarget_ && renderListStack.size() == 1;
        if (hdr) takeShownItems(scene);

        // The scene's own lights are all in the render state now, so the Auto
        // policy can tell whether the scene already has a sun. Pushed before
        // setupLights and never into shadowsArray, so the shadow pass below
        // stays untouched.
        injectEnvSunLight();

        // Before the shadows, too: prefiltering a background is a render of its own.
        std::optional<gl::GLParticleVolumes::Air> fogSky;
        if (const auto* asScene = scene->as<Scene>(); asScene && gl::fogKindOf(*asScene) != 0 && !labels) fogSky = airOf(scene);

        if (firstOcean < oceans_.size()) {
            const auto air = airOf(scene);
            for (auto i = firstOcean; i < oceans_.size(); ++i) {
                oceans_[i]->light(currentRenderState->getLightsArray());
                oceans_[i]->air(air);
            }
        }
        for (auto i = firstLitParticles; i < litParticles_.size(); ++i) litParticles_[i]->light(currentRenderState->getLightsArray(), scope.useLegacyLights);

        //

        if (_clippingEnabled) clipping.beginShadows();

        auto& shadowsArray = currentRenderState->getShadowsArray();

        if (!labels) {
            shadowPass_ = true;
            utils::ScopeExit leave([this] { shadowPass_ = false; });
            shadowMap.render(scope, shadowsArray, scene, camera);
        }

        currentRenderState->setupLights();
        currentRenderState->setupLightsView(camera);
        if (fogSky) lightFog(*scene->as<Scene>(), *fogSky);

        if (_clippingEnabled) clipping.endShadows();

        //

        if (this->_info.autoReset) this->_info.reset();

        //

        if (labels) {
            for (const auto* list : {&currentRenderList->opaque, &currentRenderList->transmissive, &currentRenderList->transparent}) {
                drawLabels(*labels, *list, scene, camera);
            }
            screenSpaceSprites_.clear();
            return;
        }

        if (hdr && !hdrClears_) {
            // cleared by the program itself, which cannot know of this frame
            background.refreshClear();
            scope.clear(true, true, true);
        }
        background.render(*currentRenderList, scene);

        // render scene

        auto& opaqueObjects = currentRenderList->opaque;
        auto& transmissiveObjects = currentRenderList->transmissive;
        auto& transparentObjects = currentRenderList->transparent;
        //
        renderSolid(opaqueObjects, scene, camera);
        if (!transmissiveObjects.empty()) {
            const auto glass = std::stable_partition(transmissiveObjects.begin(), transmissiveObjects.end(), [](const RenderItem* item) {
                const auto* standard = dynamic_cast<const MeshStandardMaterial*>(item->material);
                return standard && standard->flow > 0.f && standard->normalMap;
            });
            if (glass != transmissiveObjects.begin()) renderFlow({transmissiveObjects.begin(), glass}, scene, camera);
            if (glass != transmissiveObjects.end()) renderTransmissiveObjects(opaqueObjects, {glass, transmissiveObjects.end()}, scene, camera);
        }
        if (volumes) marchVolumes(*volumes, scene, camera);

        if (hdr) {
            if (!mediaItems_.empty()) renderObjects(mediaItems_, scene, camera);
            showHdrFrame(scene);
            if (!shownItems_.empty()) renderObjects(shownItems_, scene, camera);
        }
        if (!transparentObjects.empty()) renderObjects(transparentObjects, scene, camera);

        // Screen-space sprite overlay. Drained after the main passes so
        // these draws sit visually on top of all 3D content. List is
        // populated during projectObject when a Sprite has screenSpace=true,
        // by the outermost render only. A pass that draws everything with one
        // override material (a depth or normal pre-pass) leaves it out.
        if (renderListStack.size() == 1 && !screenSpaceSprites_.empty()) {
            const auto* asScene = scene->as<Scene>();
            if (!asScene || !asScene->overrideMaterial) renderScreenSpaceSprites();
            screenSpaceSprites_.clear();
        }

        //

        if (_currentRenderTarget) {

            // Resolve multisample renderbuffers into the target's texture
            // before anything samples it. Must precede the mipmap generation
            // below, which reads that texture.

            textures.updateMultisampleRenderTarget(_currentRenderTarget);

            // Generate mipmap if we're using any kind of mipmap filtering

            textures.updateRenderTargetMipmap(_currentRenderTarget);
        }

        //

        //    if ( scene.isScene === true ) scene.onAfterRender( _this, scene, camera );

        // finish: the state resets and stack pops are in `finish` above.
    }

    // Of a mesh with groups of rows: the rows this camera, a shadow's too, is to draw, as runs (first, count). False: none.
    bool findRuns(const InstancedMesh& mesh, const Camera& camera) {

        runs_.clear();
        const auto rows = static_cast<unsigned int>(mesh.count());
        Matrix4 view;
        view.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(*mesh.matrixWorld);
        Frustum frustum;// in the mesh's own frame
        frustum.setFromProjectionMatrix(view);
        for (const auto& group : *mesh.rowGroups) {

            if (group.first >= rows || group.count == 0 || !frustum.intersectsSphere(group.sphere)) continue;
            const auto count = std::min(group.count, rows - group.first);
            if (!runs_.empty() && runs_.back().first + runs_.back().second == group.first) {
                runs_.back().second += count;
            } else {
                runs_.emplace_back(group.first, count);
            }
        }
        return !runs_.empty();
    }

    void renderBufferDirect(Camera* camera, Object3D* _scene, BufferGeometry* geometry, Material* material, Object3D* object, std::optional<GeometryGroup> group) {

        auto scene = _scene;

        if (!scene) {
            scene = _emptyScene.get();
        }

        const auto instanced = utils::typeCast<InstancedMesh>(object);
        const bool grouped = instanced && instanced->rowGroups;
        const bool seen = !grouped || findRuns(*instanced, *camera);
        // With no row in view its shader is still made, once, so that the first one to come into view does not wait for it.
        if (!seen && properties.materialProperties.get(material)->currentProgram) return;

        bool isMesh = utils::typeCast<Mesh>(object) != nullptr;
        const auto frontFaceCW = (isMesh && object->matrixWorld->determinant() < 0);

        auto program = setProgram(camera, scene, geometry, material, object);
        if (!seen) return;

        state.setMaterial(material, frontFaceCW);
        if (labelPass_) state.setBlending(Blending::None);

        //

        auto index = geometry->getIndex();
        // only an unindexed draw reads it, and finding it is a name lookup and a cast
        const auto position = index ? nullptr : geometry->getAttribute<float>("position");

        //

        if (index == nullptr) {

            if (!geometry->hasAttribute("position") || position->count() == 0) return;

        } else if (index->count() == 0) {

            return;
        }

        //

        int rangeFactor = 1;

        auto wireframeMaterial = utils::typeCast<MaterialWithWireframe>(material);
        bool isWireframeMaterial = wireframeMaterial != nullptr;

        if (isWireframeMaterial && wireframeMaterial->wireframe) {

            index = geometries.getWireframeAttribute(geometry);
            rangeFactor = 2;
        }

        bindingStates.setup(object, material, program, geometry, index);

        gl::BufferRenderer* renderer = bufferRenderer.get();

        if (index != nullptr) {

            const auto& attribute = attributes.get(index);

            renderer = indexedBufferRenderer.get();
            indexedBufferRenderer->setIndex(attribute);
        }

        //

        const auto dataCount = (index != nullptr) ? index->count() : position->count();

        const auto rangeStart = geometry->drawRange.start * rangeFactor;
        const auto rangeCount = geometry->drawRange.count * rangeFactor;

        const auto groupStart = group ? group->start * rangeFactor : 0;
        const auto groupCount = group ? group->count * rangeFactor : std::numeric_limits<int>::max();

        const auto drawStart = std::max(rangeStart, groupStart);
        const auto drawEnd = std::min(dataCount, std::min(rangeStart + rangeCount, groupStart + groupCount)) - 1;

        const auto drawCount = std::max(0, drawEnd - drawStart + 1);

        if (drawCount == 0) return;

        //

        if (isMesh) {

            if (isWireframeMaterial && wireframeMaterial->wireframe) {

                state.setLineWidth(wireframeMaterial->wireframeLinewidth * static_cast<float>(scope.getTargetPixelRatio()));
                renderer->setMode(GL_LINES);

            } else {

                renderer->setMode(GL_TRIANGLES);
            }

        } else if (utils::typeCast<Line>(object)) {

            float lineWidth = 1;
            if (auto lw = utils::typeCast<MaterialWithLineWidth>(material)) {
                lineWidth = lw->linewidth;
            }

            state.setLineWidth(lineWidth * static_cast<float>(scope.getTargetPixelRatio()));

            if (utils::typeCast<LineSegments>(object)) {

                renderer->setMode(GL_LINES);

            } else if (utils::typeCast<LineLoop>(object)) {

                renderer->setMode(GL_LINE_LOOP);

            } else {

                renderer->setMode(GL_LINE_STRIP);
            }

        } else if (utils::typeCast<Points>(object)) {

            renderer->setMode(GL_POINTS);

        } else if (utils::typeCast<Sprite>(object)) {

            renderer->setMode(GL_TRIANGLES);
        }

        if (grouped) {

            unsigned int at = 0;// where setup() left it
            for (const auto& [first, count] : runs_) {

                if (first != at) bindingStates.startAtRow(object, program, geometry, first);
                at = first;
                renderer->renderInstances(drawStart, drawCount, static_cast<int>(count));
            }

        } else if (instanced) {

            renderer->renderInstances(drawStart, drawCount, instanced->count());

        } else if (auto ig = utils::typeCast<InstancedBufferGeometry>(geometry)) {

            // No _maxInstanceCount clamp, unlike three.js: that exists to guard
            // an instanceCount raised past what the instanced attributes were
            // allocated for, and here the attributes and the count are set
            // together by the geometry's owner. An empty one draws nothing.
            if (ig->instanceCount > 0) {

                renderer->renderInstances(drawStart, drawCount, static_cast<int>(ig->instanceCount));
            }

        } else {

            renderer->render(drawStart, drawCount);
        }
    }

    void projectObject(Object3D* object, Camera* camera, int groupOrder, bool sortObjects) {
        if (!object->visible) return;

        bool visible = object->layers.test(camera->layers);

        if (visible) {

            if (utils::typeCast<Group>(object)) {

                groupOrder = object->renderOrder;

            } else if (auto ocean = utils::typeCast<Ocean>(object)) {

                // GL displaces no mesh: a Water stands in for the ocean. It is
                // laid by the outermost render, and a mirror's render nested in
                // that one draws it as it lies.
                auto& standIn = gl::GLOcean::of(*ocean);
                if ((renderListStack.size() == 1 && !labelPass_) || !standIn.surface()) {
                    const double pinned = scope.simTime();
                    const float time = pinned >= 0 ? static_cast<float>(pinned) : oceanClock_.getElapsedTime();
                    standIn.update(*ocean, *camera, time);
                    oceans_.push_back(&standIn);
                }
                if (labelPass_) labelPass_->standsFor[standIn.surface()] = ocean;
                projectObject(standIn.surface(), camera, groupOrder, sortObjects);

            } else if (auto field = utils::typeCast<ParticleField>(object)) {

                // Sprites write no depth, so what is drawn after them covers
                // them: they go last among the transparent objects.
                if (labelPass_) {

                    // Particles have none.

                } else if (gl::GLParticleField::draws(*field)) {
                    auto& standIn = gl::GLParticleField::of(*field);
                    standIn.update(*field);
                    if (field->billboardRepr().lit) litParticles_.push_back(&standIn);
                    auto* sprites = standIn.sprites();
                    currentRenderList->push(sprites, objects.update(sprites), sprites->material().get(), groupOrder, -1.f, std::nullopt);

                } else if (gl::GLParticleDensity::draws(*field)) {

                    while (volumes_.size() < renderListStack.size()) volumes_.emplace_back(std::make_unique<gl::GLParticleVolumes>());
                    volumes_[renderListStack.size() - 1]->add(*field, groupOrder);
                }

            } else if (auto lod = utils::typeCast<LOD>(object)) {

                if (lod->autoUpdate) lod->update(*camera);

            } else if (auto light = utils::typeCast<Light>(object)) {

                currentRenderState->pushLight(light);

                if (light->castShadow) {

                    currentRenderState->pushShadow(light);
                }

            } else if (auto sprite = utils::typeCast<Sprite>(object)) {

                // Screen-space sprites bypass the regular opaque/transparent
                // lists — they're drawn after main rendering through an
                // internal ortho camera, with their world matrix synthesised
                // from screenAnchor + viewport + position at draw time. They
                // don't need frustum culling or sort-by-depth since they're
                // overlaid 2D. They belong to the outermost render only: one
                // nested in it (a mirror's, started from an onBeforeRender)
                // must neither draw them into its target nor drain them.
                if (sprite->screenSpace) {
                    if (renderListStack.size() == 1 && scope.screenSpaceOverlay && sprite->material() && sprite->material()->visible) {
                        screenSpaceSprites_.push_back(sprite);
                    }
                } else if (!object->frustumCulled || _frustum.intersectsSprite(*sprite)) {

                    if (sortObjects) {

                        _vector3.setFromMatrixPosition(*sprite->matrixWorld)
                                .applyMatrix4(_projScreenMatrix);
                    }

                    const auto geometry = objects.update(object);
                    const auto material = sprite->material().get();

                    if (material->visible) {

                        currentRenderList->push(object, geometry, material, groupOrder, _vector3.z, std::nullopt);
                    }
                }

            } else if (utils::typeCast<Mesh>(object) || utils::typeCast<Line>(object) || utils::typeCast<Points>(object)) {

                if (auto skinned = utils::typeCast<SkinnedMesh>(object)) {

                    // update skeleton only once in a frame

                    if (skinned->skeleton->frame != static_cast<int>(_info.render.frame)) {

                        skinned->skeleton->update();
                        skinned->skeleton->frame = _info.render.frame;
                    }
                }

                // what its step() asked for since it was last drawn, on the CPU
                if (auto soft = utils::typeCast<SoftMesh>(object)) soft->solve();
                if (auto river = utils::typeCast<River>(object)) solveRiver(*river);
                if (auto hair = utils::typeCast<Hair>(object)) hair->solve(*camera, static_cast<float>(_currentViewport.w));

                if (!object->frustumCulled || _frustum.intersectsObject(*object)) {

                    const auto geometry = objects.update(object);

                    if (sortObjects) {

                        // three.js r152 (#25913, #25974, #28571): sort on the
                        // bounding-sphere centre in clip space, not on the
                        // object origin, so geometry built far from its origin
                        // still sorts where it is drawn. An InstancedMesh uses
                        // the sphere around all its instances (#28125).
                        std::optional<Sphere>* sphere = nullptr;
                        if (auto instanced = utils::typeCast<InstancedMesh>(object)) {
                            if (!instanced->boundingSphere) instanced->computeBoundingSphere();
                            sphere = &instanced->boundingSphere;
                        } else if (geometry) {
                            if (!geometry->boundingSphere) geometry->computeBoundingSphere();
                            sphere = &geometry->boundingSphere;
                        }
                        if (sphere && *sphere) {
                            _vector3.copy((*sphere)->center);
                        } else {
                            _vector3.set(0, 0, 0);
                        }
                        _vector3.applyMatrix4(*object->matrixWorld)
                                .applyMatrix4(_projScreenMatrix);
                    }
                    const auto& materials = utils::typeCast<ObjectWithMaterials>(object)->materials();

                    if (materials.size() > 1) {

                        const auto& groups = geometry->groups;

                        for (const auto& group : groups) {

                            // r129 indexes with [], which yields undefined for a
                            // group whose materialIndex runs past the list, and
                            // then skips it on the null test below. .at() throws
                            // first, so the null test could never fire and a
                            // geometry with more groups than materials — routine
                            // in imported models, and in any code that adds a
                            // group before its material — took the render down
                            // with std::out_of_range instead of drawing the
                            // groups that do have a material.
                            if (group.materialIndex >= materials.size()) continue;

                            const auto groupMaterial = materials[group.materialIndex].get();

                            if (groupMaterial && groupMaterial->visible) {

                                currentRenderList->push(object, geometry, groupMaterial, groupOrder, _vector3.z, group);
                            }
                        }

                    } else if (materials.front()->visible) {

                        currentRenderList->push(object, geometry, materials.front().get(), groupOrder, _vector3.z, std::nullopt);
                    }
                }
            }
        }

        for (const auto& child : object->children) {

            projectObject(child, camera, groupOrder, sortObjects);
        }
    }

    // Whether this render marches media. One that draws everything in one
    // material (a depth or normal pre-pass) has none.
    bool volumesInView(gl::GLParticleVolumes& volumes, Object3D* scene, Camera* camera) {

        const auto* asScene = scene->as<Scene>();
        if (asScene && asScene->overrideMaterial) return false;
        if (!volumes.prepare(*camera)) return false;

        volumes.air(airOf(scene));
        return true;
    }

    // The light of an environment on what has no surface, turned and scaled as
    // the scene says. Without a map where the environment cannot be prefiltered.
    gl::GLParticleVolumes::Air airOf(Texture& environment, const Scene& scene) {

        gl::GLParticleVolumes::Air air;
        air.intensity = scene.environmentIntensity;
        auto* prefiltered = cubemaps.getBackgroundPMREM(&environment);
        if (prefiltered && prefiltered->mapping == Mapping::CubeUVReflection) {
            Matrix4 turn;
            turn.makeRotationFromEuler(scene.environmentRotation);
            air.toMap.setFromMatrix4(turn).transpose();
            air.map = prefiltered;
        }
        return air;
    }

    // The light the sky sends into marched media, from what the Vulkan renderer
    // takes it: the environment, a Sky, the background's texture or its colour.
    gl::GLParticleVolumes::Air airOf(Object3D* scene) {

        gl::GLParticleVolumes::Air air;
        auto* asScene = scene->as<Scene>();
        if (!asScene) return air;

        air.intensity = asScene->environmentIntensity;
        auto* source = asScene->environment.get();
        if (!source) {

            Sky* sky = nullptr;
            scene->traverseVisible([&](Object3D& o) {
                if (!sky) sky = utils::typeCast<Sky>(&o);
            });
            if (sky) {
                const auto params = preethamParamsFromSky(*sky);
                if (!skyAir_ || params != skyAirOf_) {
                    skyAirOf_ = params;
                    skyAir_ = preethamSkyLight(params);
                }
                air.light.copy(*skyAir_).multiplyScalar(air.intensity);
                return air;
            }
            if (asScene->background.isTexture()) source = asScene->background.texture().get();
        }
        if (source) return airOf(*source, *asScene);
        air.light.copy(asScene->background.isColor() ? asScene->background.color() : background.getClearColor());
        air.light.multiplyScalar(air.intensity);
        return air;
    }

    // The fog's colour in the light of the lights and of the sky, `sky`, and how it lies.
    void lightFog(Scene& scene, const gl::GLParticleVolumes::Air& sky) {

        const auto& lights = currentRenderState->getLights().state;
        // an ambient light's colour is irradiance, as the materials take it
        const float share = scope.useLegacyLights ? 1.f : 1.f / math::PI;
        Color ambient = lights.ambient;
        for (const auto* hemisphere : lights.hemi) {
            Color both = std::get<Color>(hemisphere->at("skyColor"));
            ambient.add(both.add(std::get<Color>(hemisphere->at("groundColor"))).multiplyScalar(0.5f));
        }
        // A sun's as well, but in the open: haze scatters it evenly, a 4 pi-th each way.
        for (const auto* sun : lights.directional) {
            Color light = std::get<Color>(sun->at("color"));
            ambient.add(light.multiplyScalar(0.25f));
        }
        ambient.multiplyScalar(share);

        const auto texture = sky.map ? properties.textureProperties.get(sky.map)->glTexture : std::nullopt;
        fogAir_ = texture ? fogLight_.sky(*texture, sky.map->id, sky.toMap, sky.intensity) : gl::GLFogLight::even(sky.light);
        fogLayer_.medium = airMediumOf(scene);
        if (fogLayer_.medium.noisyTop()) fogLayer_.topOffset = topNoiseOffset(*fogLayer_.medium.layer, kLayerWind, airSeconds(scope.simTime()));
        const Color& colour = fogLayer_.medium.colour;
        for (size_t i = 0; i < fogAir_.size(); ++i) {
            auto& term = fogAir_[i];
            if (i < 2) term.add({ambient.r, ambient.g, ambient.b});
            term.multiply({colour.r, colour.g, colour.b});
        }
    }

    // The solid objects, and first what the scene has behind everything, with its
    // fog before it: a floor that writes no depth would pass for background later.
    void renderSolid(const std::vector<RenderItem*>& items, Object3D* scene, Camera* camera) {

        const auto* asScene = scene->as<Scene>();
        if (!asScene || gl::fogKindOf(*asScene) == 0 || asScene->overrideMaterial || labelPass_) {
            if (!items.empty()) renderObjects(items, scene, camera);
            return;
        }
        std::vector<RenderItem*> behind, solid;
        for (auto* item : items) (background.draws(item->object) || item->object->is<Sky>() ? behind : solid).emplace_back(item);
        if (!behind.empty()) renderObjects(behind, scene, camera);
        hazeBackground(*asScene, camera);
        if (!solid.empty()) renderObjects(solid, scene, camera);
    }

    void hazeBackground(const Scene& scene, Camera* camera) {

        // Nothing behind it: a page or a picture shows through.
        const bool own = !scene.background.empty() || scope.autoClear || (hdrTarget_ && _currentRenderTarget == hdrTarget_);
        if (!own || (scene.background.empty() && background.getClearAlpha() < 1.f)) return;

        const bool toScreen = !_currentRenderTarget || _currentRenderTarget->displayTarget;
        fogLight_.hazeBackground(fogAir_, fogLayer_.medium, *camera,
                                 toScreen ? scope.toneMapping : ToneMapping::None, scope.toneMappingExposure,
                                 currentOutputColorSpace(), state);
        bindingStates.reset();
        _currentMaterialId = std::nullopt;
    }

    // The light `color` is shown as at the end of the frame.
    Color lightOf(const Color& color) {

        if (scope.toneMapping == ToneMapping::None) return color;
        const float exposure = scope.toneMappingExposure;
        for (const auto& known : shownLights_) {
            if (known.shown.equals(color) && known.toneMapping == scope.toneMapping && known.exposure == exposure) return known.light;
        }
        if (shownLights_.size() >= 8) shownLights_.clear();
        shownLights_.push_back({color, gl::lightShownAs(color, scope.toneMapping, exposure), scope.toneMapping, exposure});
        return shownLights_.back().light;
    }

    // Whether what is drawn now is light the frame will show: the frame itself,
    // and what its glass refracts. Not a mirror's or an environment's own render.
    [[nodiscard]] bool drawsShownLight() const {

        return hdrTarget_ && renderListStack.size() <= 1 && _currentRenderTarget &&
               (_currentRenderTarget == hdrTarget_ || _currentRenderTarget == _transmissionRenderTarget.get());
    }

    // ProgramParameters::shown for a material now.
    int shownBy(Material* material) {

        if (labelPass_ || material->is<RawShaderMaterial>()) return 0;
        if (!drawsShownLight()) {
            const bool toScreen = !_currentRenderTarget || _currentRenderTarget->displayTarget;
            return toScreen && !material->toneMapped && material->fog && !drawingScreenSpace_ && scope.toneMapping != ToneMapping::None ? 3 : 0;
        }

        // their shaders write the screen's colours, as three.js's do
        if (material->is<MeshNormalMaterial>() || material->is<MeshDepthMaterial>()) return 2;

        if (const auto* shader = material->as<ShaderMaterial>()) {
            auto* known = properties.materialProperties.get(material);
            if (!known->encodes || known->encodesVersion != material->version()) {
                // the marched media blend what the frame already holds
                known->encodes = shader->fragmentShader.find("encodings_fragment") != std::string::npos ||
                                 shader->fragmentShader.find("linearToOutputTexel") != std::string::npos ||
                                 material->name.rfind("ParticleVolume", 0) == 0;
                known->encodesVersion = material->version();
            }
            if (!*known->encodes) return 2;
        }
        return !material->toneMapped && scope.toneMapping != ToneMapping::None ? 1 : 0;
    }

    // What does not go the way of its list: a shader nothing can be added to
    // writes the screen's colours, and smoke is lit like what is solid. The rest
    // of what is transparent is laid over the picture, as in the Vulkan renderer.
    void takeShownItems(Object3D* scene) {

        shownItems_.clear();
        mediaItems_.clear();
        const auto* asScene = scene->as<Scene>();
        if (asScene && asScene->overrideMaterial) return;

        const auto take = [](std::vector<RenderItem*>& list, std::vector<RenderItem*>& into, auto&& taken) {
            const auto from = std::stable_partition(list.begin(), list.end(), [&](const RenderItem* item) { return !taken(*item->material); });
            into.assign(from, list.end());
            list.erase(from, list.end());
        };
        take(currentRenderList->opaque, shownItems_, [](const Material& m) { return m.is<RawShaderMaterial>(); });
        take(currentRenderList->transparent, mediaItems_, [](const Material& m) { return m.name.rfind("ParticleVolume", 0) == 0; });
    }

    // The end of the frame's light: through the curve and onto the window, which
    // is bound afterwards.
    void showHdrFrame(Object3D* scene) {

        auto* asScene = scene->as<Scene>();
        const bool plain = asScene && !asScene->background.empty() && asScene->background.isColor();
        const Color& color = plain ? asScene->background.color() : background.getClearColor();
        const float alpha = plain ? 1.f : background.getClearAlpha();

        gl::GLHdrFrame::Backdrop backdrop;
        backdrop.light = lightOf(color);
        backdrop.shown.copy(color);
        if (premultipliedAlpha_) {
            backdrop.light.multiplyScalar(alpha);
            backdrop.shown.multiplyScalar(alpha);
        }

        hdrTarget_ = nullptr;
        setRenderTarget(nullptr, 0, 0);

        const int x = static_cast<int>(_currentViewport.x), y = static_cast<int>(_currentViewport.y);
        const int width = static_cast<int>(_currentViewport.z), height = static_cast<int>(_currentViewport.w);
        state.depthBuffer.setMask(true);
        state.colorBuffer.setMask(true);
        const auto [fullWidth, fullHeight] = windowPixels();
        if (hdrClears_ && (x > 0 || y > 0 || x + width < fullWidth || y + height < fullHeight)) {
            // what the clear reaches beside the picture
            Color beside = backdrop.shown;
            ColorManagement::workingToColorSpace(beside, scope.outputColorSpace);
            state.colorBuffer.setClear(beside.r, beside.g, beside.b, alpha);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        }

        hdrFrame_.present(x, y, width, height, backdrop, scope.toneMapping, scope.toneMappingExposure, scope.outputColorSpace, state);

        bindingStates.reset();
        state.depthBuffer.setTest(true);
        state.depthBuffer.setMask(true);
        _currentMaterialId = std::nullopt;
        background.refreshClear();
    }

    [[nodiscard]] std::pair<int, int> windowPixels() const {

        return {static_cast<int>(std::floor(static_cast<float>(_size.width()) * _pixelRatio)),
                static_cast<int>(std::floor(static_cast<float>(_size.height()) * _pixelRatio))};
    }

    // A render that puts a picture on the window.
    void renderToWindow(Object3D* scene, Camera* camera) {

        const auto* asScene = scene->as<Scene>();
        const bool plain = asScene && !asScene->background.empty() && asScene->background.isColor();
        const bool clears = (scope.autoClear || plain) && scope.autoClearColor && scope.autoClearDepth;
        if (clears && !scissorTestNow()) {
            windowCleared_ = true;
            windowDrawn_.clear();
        }

        const Vector4 view = _currentViewport;
        const auto meets = [&](const Vector4& other) {
            return view.x < other.x + other.z && other.x < view.x + view.z && view.y < other.y + other.w && other.y < view.y + view.w;
        };
        const bool first = clears || (windowCleared_ && std::none_of(windowDrawn_.begin(), windowDrawn_.end(), meets));
        if (std::none_of(windowDrawn_.begin(), windowDrawn_.end(), [&](const Vector4& other) { return view.equals(other); })) {
            windowDrawn_.emplace_back(view);
        }

        RenderTarget* target = nullptr;
        if (asScene && first && !labelPass_ && view.z > 0 && view.w > 0) {
            const auto [width, height] = windowPixels();
            target = hdrFrame_.prepare(width, height, state, properties);
        }
        if (!target) {
            render(scene, camera);
            return;
        }

        target->viewport.copy(_currentViewport);
        target->scissor.copy(_currentScissor);
        target->scissorTest = scissorTestNow();
        hdrTarget_ = target;
        hdrClears_ = clears;
        utils::ScopeExit window([this] {
            shownItems_.clear();
            mediaItems_.clear();
            hdrTarget_ = nullptr;
            if (_currentRenderTarget) setRenderTarget(nullptr, 0, 0);
        });
        setRenderTarget(target, 0, 0);
        render(scene, camera);
    }

    // The march, between the opaque objects it ends at and the transparent
    // ones its result is drawn among.
    void marchVolumes(gl::GLParticleVolumes& volumes, Object3D* scene, Camera* camera) {

        auto* frame = _currentRenderTarget;
        const int face = _currentActiveCubeFace;
        const int level = _currentActiveMipmapLevel;
        const int x = static_cast<int>(_currentViewport.x);
        const int y = static_cast<int>(_currentViewport.y);
        const int width = static_cast<int>(_currentViewport.z);
        const int height = static_cast<int>(_currentViewport.w);
        if (width <= 0 || height <= 0) return;

        const auto copy = copyFrame(x, y, width, height, !frame || frame->displayTarget);
        volumes.depth(copy.depth);
        volumes.picture(copy.color);

        setRenderTarget(&volumes.target(x, y, width, height), 0, 0);
        auto& march = volumes.march();
        renderObject(&march, scene, camera, objects.update(&march), march.material().get(), std::nullopt);
        setRenderTarget(frame, face, level);
    }

    // What the current framebuffer holds in a rectangle, as textures a shader
    // can read.
    struct FrameCopy {
        Texture* depth = nullptr;// null when it has none
        Texture* color = nullptr;// null unless asked for
    };

    // A blit, as it also resolves a multisampled framebuffer, and into the very
    // same formats, or it is refused.
    FrameCopy copyFrame(int x, int y, int width, int height, bool withColor) {

        auto* frame = _currentRenderTarget;
        const bool withDepth = !frame || frame->depthBuffer;

        if (withDepth) {
            auto type = Type::UnsignedInt;
            bool stencil = false;
            if (!frame) {
                if (!screenStencil_) {
                    GLint bits = 0;
                    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE, &bits);
                    screenStencil_ = bits > 0;
                }
                stencil = *screenStencil_;
            } else if (const auto& own = frame->depthTexture) {
                stencil = own->format == Format::DepthStencil;
                type = own->type;
            } else {
                stencil = frame->stencilBuffer;
            }
            if (stencil) type = Type::UnsignedInt248;
            const auto format = stencil ? Format::DepthStencil : Format::Depth;
            if (!depthCopy_ || depthCopy_->type != type || depthCopy_->format != format) {
                depthCopy_ = DepthTexture::create(type, format);
            }
        }
        if (withColor) {
            const auto type = frame ? frame->texture->type : Type::UnsignedByte;
            const auto format = frame ? frame->texture->format : Format::RGBA;
            if (!colorCopy_ || colorCopy_->type != type || colorCopy_->format != format) {
                colorCopy_ = Texture::create(Image(noTexels(type), 0, 0));
                colorCopy_->type = type;
                colorCopy_->format = format;
                colorCopy_->generateMipmaps = false;
                colorCopy_->magFilter = colorCopy_->minFilter = Filter::Linear;
            }
        }

        const auto sized = [&](Texture& texture) {
            auto& image = texture.image();
            if (image.width() != static_cast<unsigned int>(width) || image.height() != static_cast<unsigned int>(height)) {
                image = Image(noTexels(texture.type), width, height);
                texture.needsUpdate();
            }
            textures.setTexture2D(texture, 0);
            return textures.getGlTexture(texture).value_or(0);
        };
        const GLuint depth = withDepth ? sized(*depthCopy_) : 0;
        const GLuint color = withColor ? sized(*colorCopy_) : 0;
        state.unbindTexture();

        const bool scissorWas = scissorTestNow();
        state.setScissorTest(false);// the blit is scissored like a draw
        if (!frameCopyFbo_) glGenFramebuffers(1, &frameCopyFbo_);
        // Past GLState, which has no word for a split read and draw, and whole again
        // after it (GLTextures::updateMultisampleRenderTarget).
        const auto source = framebufferOf(frame, _currentActiveCubeFace);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, source);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, frameCopyFbo_);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
        const GLenum drawn = color ? GL_COLOR_ATTACHMENT0 : GL_NONE;
        glDrawBuffers(1, &drawn);
        glBlitFramebuffer(x, y, x + width, y + height, 0, 0, width, height,
                          (depth ? GL_DEPTH_BUFFER_BIT : 0) | (color ? GL_COLOR_BUFFER_BIT : 0), GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, source);
        state.setScissorTest(scissorWas);

        return {depth ? depthCopy_.get() : nullptr, color ? colorCopy_.get() : nullptr};
    }

    // What the river's step() asked for since it was last drawn: on the GPU, straight into its vertex buffers, or on the CPU
    // where the GPU cannot.
    void solveRiver(River& river) {
#ifdef THREEPP_WITH_VULKAN
        if (!riverShare_) riverShare_ = vulkan::RiverShare::create();
        if (auto& share = *riverShare_) {
            const auto geometry = objects.update(&river);
            std::array<unsigned int, 4> buffers{};
            std::size_t i = 0;
            for (const char* name : {"position", "normal", "uv", "uv2"}) buffers[i++] = attributes.get(geometry->getAttribute(name)).buffer;
            share->solve(river, buffers);
            return;
        }
#endif
        river.solve();
    }

    // Clear running water (MeshStandardMaterial::flow). What is seen through it and in it comes from a copy of the frame
    // as it stands, with the opaque objects in it: they are not drawn a second time. The falls and the foam go into it
    // first, as opaque as they are, or a pool would not mirror what falls into it.
    void renderFlow(const std::vector<RenderItem*>& water, Object3D* scene, Camera* camera) {

        const auto  x = static_cast<int>(_currentViewport.x), y = static_cast<int>(_currentViewport.y);
        const auto  width = static_cast<int>(_currentViewport.z), height = static_cast<int>(_currentViewport.w);
        if (width <= 0 || height <= 0) return;

        utils::ScopeExit done([this] { flowFrame_ = {}; });
        flowFrame_.white = true;
        renderObjects(water, scene, camera);
        const auto copy = copyFrame(x, y, width, height, true);
        flowFrame_ = {copy.color, copy.depth, _currentViewport};
        _currentMaterialId = std::nullopt;// the same material, with other uniforms
        renderObjects(water, scene, camera);
    }

    // An image without texels, of the kind the upload asks a type for: storage for a copy.
    static ImageData noTexels(Type type) {

        if (type == Type::HalfFloat) return std::vector<std::uint16_t>{};
        if (type == Type::Float) return std::vector<float>{};
        return std::vector<unsigned char>{};
    }

    void renderTransmissiveObjects(
            const std::vector<RenderItem*>& opaqueObjects,
            const std::vector<RenderItem*>& transmissiveObjects,
            Object3D* scene, Camera* camera) {

        if (!_transmissionRenderTarget) {

            RenderTarget::Options options;
            options.generateMipmaps = true;
            options.minFilter = Filter::LinearMipmapLinear;
            options.magFilter = Filter::Nearest;
            options.wrapS = TextureWrapping::ClampToEdge;
            options.wrapT = TextureWrapping::ClampToEdge;
            // What refracts through glass is scene-linear HDR now that targets
            // are not tone-mapped (three.js r154+); half float, as three.js
            // r186, so it is neither clipped at 1 nor banded in the darks.
            options.type = Type::HalfFloat;

            _transmissionRenderTarget = RenderTarget::create(1024*2, 1024*2, options);
        }

        auto currentRenderTarget = _currentRenderTarget;
        setRenderTarget(_transmissionRenderTarget.get(), 0, 0);
        // The last opaque draw left its write masks set, and a clear honours them.
        state.depthBuffer.setMask(true);
        state.colorBuffer.setMask(true);
        scope.clear(true, true, true);

        renderSolid(opaqueObjects, scene, camera);

        textures.updateRenderTargetMipmap(_transmissionRenderTarget.get());

        setRenderTarget(currentRenderTarget, 0, 0);

        renderObjects(transmissiveObjects, scene, camera);
    }

    // Drain screenSpaceSprites_, drawing each through an internal ortho
    // camera sized to the current viewport. Sprite world matrices are
    // synthesised from screenAnchor + viewport + position (Sprite.hpp). Depth
    // test is disabled for the duration of the pass so screen-space sprites
    // always sit visually on top of 3D content regardless of what's in
    // the depth buffer. They are no part of the scene's light: drawn without
    // its fog and without tone mapping, as the Vulkan overlay draws them.
    void renderScreenSpaceSprites() {
        // On screen, the pixels of the viewport this call draws into (a
        // split-screen pane). A render target keeps the canvas size, which is
        // what keeps a composer's sprites the same size on a HiDPI display.
        const float w = _currentRenderTarget ? static_cast<float>(_size.width()) : _viewport.z;
        const float h = _currentRenderTarget ? static_cast<float>(_size.height()) : _viewport.w;
        if (w <= 0.f || h <= 0.f) return;

        if (!screenSpaceCam_) {
            screenSpaceCam_ = OrthographicCamera::create(0.f, w, h, 0.f, 0.1f, 10.f);
            screenSpaceCam_->position.z = 1.f;
        } else {
            screenSpaceCam_->left   = 0.f;
            screenSpaceCam_->right  = w;
            screenSpaceCam_->top    = h;
            screenSpaceCam_->bottom = 0.f;
        }
        screenSpaceCam_->updateProjectionMatrix();
        screenSpaceCam_->updateMatrixWorld(true);

        std::stable_sort(screenSpaceSprites_.begin(), screenSpaceSprites_.end(),
                         [](const Sprite* a, const Sprite* b) { return a->renderOrder < b->renderOrder; });

        // Disable depth test for the pass — sprites always on top.
        state.depthBuffer.setTest(false);

        drawingScreenSpace_ = true;
        utils::ScopeExit sceneAgain([this] { drawingScreenSpace_ = false; });

        for (auto* sprite : screenSpaceSprites_) {
            if (!sprite->visible) continue;

            // Synthesise pixel-space world matrix from anchor + position.
            // Save the user's matrixWorld and restore after the draw so the
            // sprite's state is unchanged from external observers.
            const float pxX = sprite->screenAnchor.x * w + static_cast<float>(sprite->position.x);
            const float pxY = sprite->screenAnchor.y * h + static_cast<float>(sprite->position.y);
            Matrix4 saved = *sprite->matrixWorld;
            sprite->matrixWorld->compose(Vector3(pxX, pxY, 0.f),
                                         sprite->quaternion,
                                         sprite->scale);

            const auto geometry = objects.update(sprite);
            auto* material = sprite->material().get();
            if (material && material->visible) {
                renderObject(sprite, _emptyScene.get(), screenSpaceCam_.get(),
                             geometry, material, std::nullopt);
            }

            *sprite->matrixWorld = saved;
        }

        // Re-enable depth test for downstream / next-frame work.
        state.depthBuffer.setTest(true);
    }

    void renderObjects(const std::vector<RenderItem*>& renderList, Object3D* scene, Camera* camera) {

        Material* overrideMaterial = nullptr;
        if (auto _scene = scene->as<Scene>()) {
            if (_scene->overrideMaterial) overrideMaterial = _scene->overrideMaterial.get();
        }

        for (const auto& renderItem : renderList) {

            auto object = renderItem->object;
            auto geometry = renderItem->geometry;
            auto material = overrideMaterial == nullptr ? renderItem->material : overrideMaterial;
            auto group = renderItem->group;

            renderObject(object, scene, camera, geometry, material, group);
        }
    }

    void renderObject(Object3D* object, Object3D* scene, Camera* camera, BufferGeometry* geometry, Material* material, std::optional<GeometryGroup> group) {

        if (object->onBeforeRender) {

            object->onBeforeRender.value()(&scope, scene, camera, geometry, material, group);

            // The attributes went up when the object was collected. What the
            // callback wrote since goes up now: a SplatCloud's draw order is
            // for this camera, and decides how many splats there are to draw.
            geometries.update(geometry);
        }

        object->modelViewMatrix.multiplyMatrices(camera->matrixWorldInverse, *object->matrixWorld);
        object->normalMatrix.getNormalMatrix(object->modelViewMatrix);

        // three.js r130 (#21967) / r149 (#25239): a transparent double-sided
        // material draws its back faces first, then its front faces, so the
        // far side of a glass shell shows through the near side. three.js marks
        // the material needsUpdate for each side; here setProgram notices the
        // side change itself and swaps in the program it already resolved for
        // that side (MaterialProperties::variants), so neither pass pays a
        // program resolve.
        if (material->transparent && material->side == Side::Double && !material->forceSinglePass) {

            // Double again on every way out, a throw from either draw included.
            utils::ScopeExit restoreSide([material] { material->side = Side::Double; });

            material->side = Side::Back;
            renderBufferDirect(camera, scene, geometry, material, object, group);

            material->side = Side::Front;
            renderBufferDirect(camera, scene, geometry, material, object, group);

        } else {

            renderBufferDirect(camera, scene, geometry, material, object, group);
        }

        if (object->onAfterRender) {

            object->onAfterRender.value()(&scope, scene, camera, geometry, material, group);
        }
    }

    std::uint32_t instanceIdOf(const Object3D& object) {

        if (const auto given = instanceIds_.find(object.id); given != instanceIds_.end()) return given->second;
        const auto [own, first] = ownInstanceIds_.try_emplace(object.id, nextInstanceId_);
        if (first && nextInstanceId_ < kMaxInstanceId) ++nextInstanceId_;
        return own->second;
    }
    static constexpr std::uint32_t kMaxInstanceId = 0x7FFFFFFFu;

    // Whether a drawn object has a label (Renderer::readLabels).
    static bool labelled(Object3D* object, const Material* material) {

        if (!utils::typeCast<Mesh>(object) || utils::typeCast<Sky>(object) || utils::typeCast<SplatCloud>(object)) return false;
        if (material->name == kParticleMaterialName || material->is<ShadowMaterial>()) return false;
        // A decal, by the signature the Vulkan renderer knows one by.
        if (material->transparent && !material->depthWrite && material->polygonOffset) return false;
        return !material->transparent || material->opacity > 0.01f;
    }

    static std::uint32_t labelOf(LabelPass& labels, Object3D* object) {

        const auto it = labels.standsFor.find(object);
        const Object3D* owner = it == labels.standsFor.end() ? object : it->second;
        const auto [number, first] = labels.numbers.try_emplace(owner, static_cast<std::uint32_t>(labels.objects.size()) + 1u);
        if (first) labels.objects.push_back(owner);
        return number->second;
    }

    void drawLabels(LabelPass& labels, const std::vector<RenderItem*>& list, Object3D* scene, Camera* camera) {

        for (const auto* item : list) {

            auto* object = item->object;
            auto* material = item->material;
            if (!labelled(object, material)) continue;

            const auto number = labelOf(labels, object);
            const auto byte = [number](unsigned shift) { return static_cast<float>((number >> shift) & 255u) / 255.f; };
            labels.color.set(byte(0), byte(8), byte(16), byte(24));
            labels.cutoff = material->transparent ? 0.5f * material->opacity : -1.f;

            if (material->is<RawShaderMaterial>()) {
                if (!bareMaterial_) bareMaterial_ = MeshBasicMaterial::create();
                bareMaterial_->side = material->side;
                labels.cutoff = -1.f;
                material = bareMaterial_.get();
            }
            object->modelViewMatrix.multiplyMatrices(camera->matrixWorldInverse, *object->matrixWorld);
            object->normalMatrix.getNormalMatrix(object->modelViewMatrix);
            renderBufferDirect(camera, scene, item->geometry, material, object, item->group);
        }
    }

    // Renders the labels of a view at a size, and adds its objects to `labels`.
    void labelNumbers(LabelPass& labels, Object3D* scene, Camera* camera, int width, int height, LabelNumbers& numbers) {

        const auto w = static_cast<unsigned int>(width), h = static_cast<unsigned int>(height);
        if (!labelTarget_) {
            RenderTarget::Options options;
            options.minFilter = options.magFilter = Filter::Nearest;
            options.stencilBuffer = true;// a material may test it
            labelTarget_ = RenderTarget::create(w, h, options);
        } else if (labelTarget_->width != w || labelTarget_->height != h) {
            labelTarget_->setSize(w, h);
        }
        setRenderTarget(labelTarget_.get(), 0, 0);
        state.colorBuffer.setMask(true);
        state.depthBuffer.setMask(true);
        state.stencilBuffer.setMask(0xffffffff);
        state.colorBuffer.setClear(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

        labelPass_ = &labels;
        utils::ScopeExit leave([this] { labelPass_ = nullptr; });
        render(scene, camera);

        // Red is the lowest byte of the number, and of a texel in memory.
        numbers.width = width;
        numbers.height = height;
        numbers.at.resize(static_cast<size_t>(width) * height);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, numbers.at.data());
    }

    bool readLabels(Object3D* scene, Camera* camera, std::optional<std::pair<int, int>> size, LabelImage& out) {

        auto* frame = _currentRenderTarget;
        const int face = _currentActiveCubeFace;
        const int level = _currentActiveMipmapLevel;
        const int width = size ? size->first : static_cast<int>(_currentViewport.z);
        const int height = size ? size->second : static_cast<int>(_currentViewport.w);
        if (width <= 0 || height <= 0) {
            out = {};
            return false;
        }

        // A frame of its own to what is uploaded once a frame, but not to the
        // statistics of the one it belongs to.
        const auto statistics = _info.render;
        const bool autoResetWas = _info.autoReset;
        _info.autoReset = true;
        // Prefiltering an environment takes renders of its own.
        resolveEnvSun(scene);
        utils::ScopeExit restore([&] {
            const auto drawn = _info.render.frame;
            _info.render = statistics;
            _info.render.frame = drawn;
            _info.autoReset = autoResetWas;
            setRenderTarget(frame, face, level);
        });

        LabelPass labels;
        out.width = width;
        out.height = height;
        out.instanceIds.resize(static_cast<size_t>(width) * height);
        out.classIds.resize(out.instanceIds.size());

        // From a pixel's place to the number there, and from that to the labels.
        const auto fill = [&](auto&& numberAt) {
            std::vector<std::uint32_t> instances{0}, classes{0};
            for (const auto* object : labels.objects) {
                instances.push_back(instanceIdOf(*object));
                const auto it = classIds_.find(object->id);
                classes.push_back(it == classIds_.end() ? 0u : it->second);
            }
            ThreadPool::shared().parallelFor(0, height, [&](int y) {
                const auto row = static_cast<size_t>(y) * width;
                for (int x = 0; x < width; ++x) {
                    const std::uint32_t number = numberAt(x, y);
                    const auto n = number < instances.size() ? number : 0u;
                    out.instanceIds[row + x] = instances[n];
                    out.classIds[row + x] = classes[n];
                }
            });
        };
        if (!size && !frame && !camera->is<OrthographicCamera>() && sensor_.lens.active()) {

            fillLabelsThroughLens(labels, scene, camera, width, height, fill);

        } else {

            labelNumbers(labels, scene, camera, width, height, labelNumbers_);
            fill([&](int x, int y) { return labelNumbers_.at[static_cast<size_t>(height - 1 - y) * width + x]; });
        }
        return true;
    }

    // As the sensor stage lays the picture out (GLSensorStage), nearest sampled:
    // a label between two objects would be of neither.
    template<class Fill>
    void fillLabelsThroughLens(LabelPass& labels, Object3D* scene, Camera* camera, int width, int height, const Fill& fill) {

        const auto& e = camera->projectionMatrix.elements;
        const float normK[4]{0.5f * e[0], 0.5f * e[5], 0.5f * (1.f - e[8]), 0.5f * (1.f + e[9])};
        const auto u = [&](int x) { return (static_cast<float>(x) + 0.5f) / static_cast<float>(width); };
        const auto v = [&](int y) { return (static_cast<float>(y) + 0.5f) / static_cast<float>(height); };

        if (sensor_.rigWanted(*camera)) {

            const auto faces = sensor_.prepareRig(*camera, normK, width, height);
            const auto rig = sensor_.rigLayout();
            labelNumbers(labels, scene, camera, width, height, labelNumbers_);
            std::array<LabelNumbers, lensrig::kFaceCount> sides;
            for (const auto& f : faces) {
                labelNumbers(labels, scene, f.camera, static_cast<int>(f.target->width), static_cast<int>(f.target->height), sides[f.face]);
            }
            fill([&](int x, int y) {
                float direction[3], su = 0.f, sv = 0.f;
                lensrig::fisheyeDirection(sensor_.lens, (u(x) - normK[2]) / normK[0], (v(y) - normK[3]) / normK[1], direction);
                const int face = lensrig::owner(rig, direction, su, sv);
                const auto& view = face < 0 ? labelNumbers_ : sides[face];
                return view.at.empty() ? 0u : view.nearest(su, sv);
            });
            return;
        }

        // The picture is rendered through a frustum the overscan widens (renderFrame).
        const float overscan = sensor_.effectiveOverscan(true);
        {
            const Matrix4 projection = camera->projectionMatrix;
            const Matrix4 inverse = camera->projectionMatrixInverse;
            utils::ScopeExit restore([&] {
                camera->projectionMatrix.copy(projection);
                camera->projectionMatrixInverse.copy(inverse);
            });
            camera->projectionMatrix.elements[0] /= overscan;
            camera->projectionMatrix.elements[5] /= overscan;
            camera->projectionMatrixInverse.copy(camera->projectionMatrix).invert();
            labelNumbers(labels, scene, camera, width, height, labelNumbers_);
        }
        fill([&](int x, int y) {
            float xi = 0.f, yi = 0.f;
            lensUndistort(sensor_.lens, (u(x) - normK[2]) / normK[0], (v(y) - normK[3]) / normK[1], xi, yi);
            return labelNumbers_.nearest(normK[2] + xi * normK[0] / overscan, normK[3] + yi * normK[1] / overscan);
        });
    }

    // Colour space a fragment shader must encode into right now: the bound
    // render target's, or the renderer's output space when drawing to the
    // screen. Mirrors WebGLPrograms, which reads the current target's texture
    // encoding for exactly this reason — an offscreen pass is an intermediate,
    // not a display.
    [[nodiscard]] ColorSpace currentOutputColorSpace() const {

        return _currentRenderTarget ? _currentRenderTarget->texture->colorSpace : scope.outputColorSpace;
    }

    // Tone mapping a material applies inline right now. As three.js r154+
    // (#26371): only when drawing to the screen. A render target holds
    // scene-linear HDR, so what reads it (post-processing, reflections,
    // environment captures, transmission) works on the light the scene
    // actually has, and whatever finally shows it (OutputPass, the Reflector
    // and Water shaders) tone-maps once. A target flagged displayTarget is the
    // exception, the counterpart of three.js's XR render target: it IS the
    // picture, so it is tone-mapped like the screen.
    [[nodiscard]] ToneMapping currentToneMapping(const Material* material) const {

        if (!material->toneMapped || drawingScreenSpace_) return ToneMapping::None;
        if (_currentRenderTarget && !_currentRenderTarget->displayTarget) return ToneMapping::None;
        return scope.toneMapping;
    }

    gl::GLProgram* getProgram(Material* material, Object3D* _scene, Object3D* object, const gl::MorphLayout& morph) {

        auto* scene = utils::typeCast<Scene>(_scene);
        if (!scene) scene = _emptyScene.get();// scene could be a Mesh, Line, Points, ...

        auto materialProperties = properties.materialProperties.get(material);

        auto& lights = currentRenderState->getLights();
        auto& shadowsArray = currentRenderState->getShadowsArray();

        auto lightsStateVersion = lights.state.version;

        ShadowConfig shadowCfg{shadowMap.enabled, shadowMap.type};
        auto& glCaps = gl::GLCapabilities::instance();
        RendererCapabilities caps;
        caps.vertexTextures = glCaps.vertexTextures;
        caps.floatVertexTextures = glCaps.floatVertexTextures;
        caps.logarithmicDepthBuffer = glCaps.logarithmicDepthBuffer;
        caps.maxVertexUniforms = glCaps.maxVertexUniforms;

        // Resolve envMap through the PMREM pipeline BEFORE building program parameters.
        // Mirrors three.js WebGLPrograms, which calls cubeuvmaps.get() inline when reading
        // material.envMap — so parameters.envMapMode reflects the *resolved* mapping
        // (e.g. CubeUVReflection for equirect sources), not the source equirect mapping.
        // three.js r184 (#32795): Phong reads scene.environment too.
        materialProperties->environment = (material->is<MeshStandardMaterial>() || material->is<MeshPhongMaterial>() || material->is<MeshLambertMaterial>())
                                                  ? scene->environment.get()
                                                  : nullptr;
        materialProperties->fogKind = gl::fogKindOf(*scene);
        auto materialWithEnvMap = material->as<MaterialWithEnvMap>();
        if (materialWithEnvMap && materialWithEnvMap->envMap) {
            materialProperties->envMap = cubemaps.getPMREM(materialWithEnvMap->envMap.get());
        } else {
            materialProperties->envMap = cubemaps.getPMREM(materialProperties->environment);
        }

        auto parameters = gl::GLPrograms::getParameters(scope, shadowCfg, caps, clipping, material, lights.state, shadowsArray.size(), scene, object, materialProperties->envMap, currentOutputColorSpace(), currentToneMapping(material), morph);
        parameters.labels = labelPass_ != nullptr;
        parameters.shown = shownBy(material);
        if (parameters.shown != 0) {
            parameters.shownThrough = scope.toneMapping;
            parameters.shownEncoding = scope.outputColorSpace;
        }
        auto programCacheKey = gl::GLPrograms::getProgramCacheKey(scope, parameters);

        auto& programs = materialProperties->programs;

        if (programs.empty()) {

            // new material

            material->addEventListener("dispose", onMaterialDispose);
        }

        gl::GLProgram* program = nullptr;

        if (programs.contains(programCacheKey)) {

            program = programs.at(programCacheKey);

            if (materialProperties->currentProgram == program && materialProperties->lightsStateVersion == lightsStateVersion) {

                updateCommonMaterialProperties(material, parameters);

                return program;
            }

        } else {

            parameters.uniforms = gl::GLPrograms::getUniforms(*material);

            // material.onBuild( parameters, this );

            if (material->onBeforeCompile) {
                Shader shader;
                if (parameters.uniforms) shader.uniforms = *parameters.uniforms;
                for (const auto& [name, u] : material->customUniforms) shader.uniforms.insert_or_assign(name, u);
                shader.vertexShader = parameters.vertexShader;
                shader.fragmentShader = parameters.fragmentShader;
                material->onBeforeCompile(shader);
                parameters.vertexShader = std::move(shader.vertexShader);
                parameters.fragmentShader = std::move(shader.fragmentShader);
                // The built-in maps are shared by every material of a type, so the hook's own
                // uniforms live on the material; values already set there are kept.
                for (auto& [name, u] : shader.uniforms) {
                    if (!parameters.uniforms || !parameters.uniforms->contains(name)) {
                        material->customUniforms.try_emplace(name, u);
                    }
                }
            }

            program = programCache.acquireProgram(scope, parameters, programCacheKey);
            programs[programCacheKey] = program;

            materialProperties->uniforms = parameters.uniforms;
        }

        auto& uniforms = *materialProperties->uniforms;

        // `clipping` lives on the MaterialWithClipping mixin (ShaderMaterial).
        // The base Material used to carry a second, shadowed copy that only
        // this test read, so a shader material asking for clipping never got
        // its planes.
        const auto* clipMat = material->as<MaterialWithClipping>();
        if ((!material->is<ShaderMaterial>() && !material->is<RawShaderMaterial>()) || (clipMat && clipMat->clipping)) {

            uniforms["clippingPlanes"] = clipping.uniform;
        }

        updateCommonMaterialProperties(material, parameters);

        // store the light setup it was created for

        materialProperties->needsLights = materialNeedsLights(material);
        materialProperties->lightsStateVersion = lightsStateVersion;

        if (materialProperties->needsLights) {

            wireLights(uniforms, lights.state, material->is<ShaderMaterial>());
        }

        // a shader material that includes the fog has its uniforms, but not these
        if (materialProperties->fogKind != 0 && material->fog) {
            if (!uniforms.contains("fogAir")) uniforms["fogAir"].setValue(std::vector<Vector3>(6));
            if (!uniforms.contains("fogLayer")) uniforms["fogLayer"].setValue(Vector4());
            if (!uniforms.contains("fogTop")) uniforms["fogTop"].setValue(Vector2());
            if (!uniforms.contains("fogTopOffset")) uniforms["fogTopOffset"].setValue(Vector3());
        }

        auto progUniforms = program->getUniforms();
        auto uniformsList = gl::GLUniforms::seqWithValue(progUniforms->seq, *materialProperties->uniforms);

        materialProperties->currentProgram = program;
        materialProperties->uniformsList = uniformsList;

        return materialProperties->currentProgram;
    }

    // Points a material's uniforms at the light state it is to be drawn with.
    //
    // A built-in material has no uniform map of its own: all of its type, in
    // every scene and every renderer, read the one the shader library keeps. So
    // the map may hold another scene's lights by the time a material is drawn,
    // whatever the material itself was last resolved with, and those may not
    // even exist any more. The map's own record says whose it holds; the
    // version is unique over every light state there is (see Lights.cpp). A
    // ShaderMaterial's map is the user's, and is wired each time.
    static void wireLights(UniformMap& uniforms, const Lights::LightState& state, bool ownMap) {

        static std::unordered_map<const UniformMap*, unsigned int> wired;

        if (!ownMap) {

            const auto [it, fresh] = wired.try_emplace(&uniforms, state.version);
            if (!fresh && it->second == state.version) return;
            it->second = state.version;
        }

        uniforms.at("ambientLightColor").setValue(state.ambient);
        uniforms.at("lightProbe").setValue(state.probe);
        uniforms.at("directionalLights").setValue(state.directional);
        uniforms.at("directionalLightShadows").setValue(state.directionalShadow);
        uniforms.at("spotLights").setValue(state.spot);
        uniforms.at("spotLightShadows").setValue(state.spotShadow);
        uniforms.at("pointLights").setValue(state.point);
        uniforms.at("pointLightShadows").setValue(state.pointShadow);
        uniforms.at("rectAreaLights").setValue(state.rectArea);
        uniforms.at("hemisphereLights").setValue(state.hemi);

        uniforms.at("directionalShadowMap").setValue(state.directionalShadowMap);
        uniforms.at("directionalShadowMatrix").setValue(state.directionalShadowMatrix);
        uniforms.at("spotShadowMap").setValue(state.spotShadowMap);
        uniforms.at("spotShadowMatrix").setValue(state.spotShadowMatrix);
        uniforms.at("pointShadowMap").setValue(state.pointShadowMap);
        uniforms.at("pointShadowMatrix").setValue(state.pointShadowMatrix);

        if (!state.rectArea.empty()) {
            auto& ltcLib = RectAreaLightUniformsLib::instance();
            ltcLib.init();
            uniforms.at("ltc_1").setValue(ltcLib.ltc_1().get());
            uniforms.at("ltc_2").setValue(ltcLib.ltc_2().get());
        }
    }

    void updateCommonMaterialProperties(Material* material, gl::ProgramParameters& parameters) {

        auto materialProperties = properties.materialProperties.get(material);

        materialProperties->outputEncoding = parameters.outputEncoding;
        materialProperties->instancing = parameters.instancing;
        materialProperties->instancingColor = parameters.instancingColor;
        materialProperties->instanceSway = parameters.instanceSway;
        materialProperties->grassWind = parameters.grassWind;
        materialProperties->lodFade = parameters.lodFade;
        materialProperties->skinning = parameters.skinning;
        materialProperties->numClippingPlanes = parameters.numClippingPlanes;
        materialProperties->numIntersection = parameters.numClipIntersection;
        materialProperties->vertexAlphas = parameters.vertexAlphas;
        materialProperties->morph = {parameters.morphTargetsCount, parameters.morphTextureStride, parameters.morphNormals};
        materialProperties->shadowMapEnabled = parameters.shadowMapEnabled;
        materialProperties->shadowMapType = parameters.shadowMapType;
        materialProperties->toneMapping = parameters.toneMapping;
        materialProperties->useLegacyLights = parameters.useLegacyLights;
        materialProperties->labels = parameters.labels;
        materialProperties->shown = shownKey(parameters.shown);
    }

    // A variant for each way back into light, and for each curve it goes through.
    [[nodiscard]] int shownKey(int shown) const {

        return shown == 0 ? 0 : (scope.outputColorSpace == ColorSpace::sRGB ? 64 : 0) + shown * 16 + as_integer(scope.toneMapping);
    }

    gl::GLProgram* setProgram(Camera* camera, Object3D* _scene, BufferGeometry* geometry, Material* material, Object3D* object) {

        auto* scene = utils::typeCast<Scene>(_scene);
        if (!scene) scene = _emptyScene.get();// scene could be a Mesh, Line, Points, ...

        const auto& type = material->type();
        bool isMeshBasicMaterial = type == "MeshBasicMaterial";
        bool isMeshLambertMaterial = type == "MeshLambertMaterial";
        bool isMeshToonMaterial = type == "MeshToonMaterial";
        bool isMeshPhongMaterial = type == "MeshPhongMaterial";
        bool isMeshStandardMaterial = type == "MeshStandardMaterial" || type == "MeshPhysicalMaterial";
        bool isShadowMaterial = type == "ShadowMaterial";
        bool isShaderMaterial = utils::typeCast<ShaderMaterial>(material) != nullptr;
        auto materialWithEnvMap = utils::typeCast<MaterialWithEnvMap>(material);
        bool isEnvMap = materialWithEnvMap && materialWithEnvMap->envMap;

        textures.resetTextureUnits();

        const int fogKind = material->fog ? gl::fogKindOf(*scene) : 0;
        // three.js r184 (#32791, #32795): Lambert and Phong read scene.environment too.
        // no shared_ptr copy: this runs on every draw
        Texture* environment = (isMeshStandardMaterial || isMeshPhongMaterial || isMeshLambertMaterial) ? scene->environment.get() : nullptr;
        ColorSpace encoding = currentOutputColorSpace();

        Texture* envMap;
        if (materialWithEnvMap && materialWithEnvMap->envMap) {
            envMap = cubemaps.getPMREM(materialWithEnvMap->envMap.get());
        } else {
            envMap = cubemaps.getPMREM(environment);
        }
        // ParticleSprites take the environment as light and not as an envMap.
        // Looked up here, since prefiltering one is a render of its own.
        const bool isSprites = isShaderMaterial && material->name == kParticleMaterialName;
        gl::GLParticleVolumes::Air spriteAir;
        if (isSprites && scene->environment) spriteAir = airOf(*scene->environment, *scene);

        // Untyped lookup — the typed getter is null for narrowed color attributes.
        bool vertexAlphas = material->vertexColors &&
                            object->geometry() &&
                            object->geometry()->hasAttribute("color") &&
                            object->geometry()->getAttribute("color")->itemSize() == 4;

        auto materialProperties = properties.materialProperties.get(material);
        auto& lights = currentRenderState->getLights();

        if (_clippingEnabled) {

            if (_localClippingEnabled || camera != _currentCamera) {

                bool useCache = camera == _currentCamera && material->id == _currentMaterialId.value_or(-1);

                // we might want to call this function with some ClippingGroup
                // object instead of the material, once it becomes feasible
                // (#8465, #8379)
                clipping.setState(material, camera, useCache);
            }
        }

        //

        bool needsProgramChange = false;
        // Only the output target (colour space, tone mapping) or the
        // geometry's morph targets differ from the current program's: a switch
        // between two programs the material has already been drawn with, served
        // from MaterialProperties::variants.
        bool variantChanged = false;
        const auto& objectType = object->type();
        bool isInstancedMesh = objectType == "InstancedMesh";
        bool isSkinnedMesh = objectType == "SkinnedMesh";
        const auto toneMapping = currentToneMapping(material);
        const auto morph = gl::MorphLayout::of(*material, *geometry);
        const bool labels = labelPass_ != nullptr;
        const int shown = shownKey(shownBy(material));

        if (material->version() == materialProperties->version) {

            if (materialProperties->needsLights && (materialProperties->lightsStateVersion != lights.state.version)) {

                needsProgramChange = true;

            } else if (isInstancedMesh && !materialProperties->instancing) {

                needsProgramChange = true;

            } else if (!isInstancedMesh && materialProperties->instancing) {

                needsProgramChange = true;

            } else if (materialProperties->instancingColor != gl::ProgramParameters::coloursInstances(object)) {

                needsProgramChange = true;

            } else if (materialProperties->instanceSway != gl::ProgramParameters::sways(object, material) ||
                       materialProperties->grassWind != gl::ProgramParameters::bends(object, material) ||
                       materialProperties->lodFade != gl::ProgramParameters::fades(object, material)) {

                needsProgramChange = true;

            } else if (isSkinnedMesh && !materialProperties->skinning) {

                needsProgramChange = true;

            } else if (!isSkinnedMesh && materialProperties->skinning) {

                needsProgramChange = true;

            } else if (materialProperties->envMap != envMap) {

                needsProgramChange = true;

            } else if (material->fog && fogKind != materialProperties->fogKind) {

                // USE_FOG is a compile-time define, so the program has to be
                // rebuilt when a scene's fog APPEARS or DISAPPEARS, not only when
                // one fog is swapped for a different one. Requiring both sides to
                // be engaged — as this did — is blind to exactly those two
                // transitions: assigning Scene::fog to a scene that had none left
                // USE_FOG undefined and the fog never showed up, and clearing it
                // left the old program in place so the fog never went away.
                // r129 compares `materialProperties.fog !== fog`, either side
                // nullable: the fog's identity, which a change of its colour or
                // range leaves alone. What the program holds of the fog is that
                // it is there (USE_FOG) and its kind (FOG_EXP2, FOG_LAYER,
                // FOG_TOP_NOISE); its values are uniforms that refreshFogUniforms
                // writes each frame, so only presence and kind are compared. Comparing the values resolved
                // the program of every fogged material on each frame a fog was
                // animated.
                needsProgramChange = true;

            } else if (materialProperties->numClippingPlanes &&
                       (materialProperties->numClippingPlanes.value() != static_cast<int>(clipping.numPlanes) ||
                        materialProperties->numIntersection != static_cast<int>(clipping.numIntersection))) {

                needsProgramChange = true;

            } else if (materialProperties->vertexAlphas != vertexAlphas) {

                needsProgramChange = true;

            } else if (materialProperties->shadowMapEnabled !=
                       (shadowMap.enabled && !currentRenderState->getShadowsArray().empty())) {

                // USE_SHADOWMAP is a compile-time define, so toggling
                // Renderer::shadowMap().enabled has to rebuild the program.
                // Without this the shadow pass stopped running but the material
                // kept sampling the shadow map, leaving the last-rendered
                // shadows frozen on screen instead of disappearing.
                needsProgramChange = true;

            } else if (materialProperties->shadowMapEnabled && materialProperties->shadowMapType != shadowMap.type) {

                // Likewise SHADOWMAP_TYPE_* — switching Basic/PCF/PCF-soft/VSM
                // changes the sampling code, not a uniform.
                needsProgramChange = true;

            } else if (materialProperties->useLegacyLights != scope.useLegacyLights) {

                needsProgramChange = true;

            } else if (materialProperties->outputEncoding != encoding || materialProperties->toneMapping != toneMapping ||
                       materialProperties->morph != morph || materialProperties->labels != labels ||
                       materialProperties->shown != shown) {

                // The output colour space, TONE_MAPPING and the operator are
                // compiled into the program, and they depend on what is bound
                // (see currentOutputColorSpace / currentToneMapping): a material
                // drawn into a target and then to the screen in one frame
                // switches between two cached programs here. So does one shared
                // by geometries with different morph targets. Checked last, so
                // that these are the ONLY differences when the switch is served
                // from the variant cache below.
                variantChanged = true;
            }

        } else {

            needsProgramChange = true;
            materialProperties->version = material->version();
        }

        //

        gl::GLProgram* program = materialProperties->currentProgram;
        const bool sideChanged = materialProperties->currentSide != material->side;
        const auto variantKey = gl::MaterialProperties::variantKey(material->side, encoding, toneMapping, morph, labels, shown);

        if (needsProgramChange) {

            // whatever changed, changed the program of every variant
            materialProperties->variants.clear();

        } else if (sideChanged || variantChanged) {

            // Only the side, the output target and/or the morph targets changed
            // (the two-pass draw of a transparent double-sided material changes
            // the side twice an object; a frame that draws into a target and
            // then to the screen changes the target once a material a pass):
            // the program and the uniforms list already resolved for this
            // variant, or a resolve if there is none yet. The lights,
            // environment, fog, clipping and shadow state are those of the
            // current program, since nothing else differs.
            const auto cached = materialProperties->variants.find(variantKey);
            if (cached != materialProperties->variants.end()) {

                program = cached->second.program;
                materialProperties->currentProgram = program;
                materialProperties->uniformsList = cached->second.uniformsList;
                materialProperties->outputEncoding = encoding;
                materialProperties->toneMapping = toneMapping;
                materialProperties->morph = morph;
                materialProperties->labels = labels;
                materialProperties->shown = shown;

            } else {

                needsProgramChange = true;
            }
        }

        if (needsProgramChange) {

            program = getProgram(material, scene, object, morph);
            materialProperties->variants[variantKey] = {program, materialProperties->uniformsList};
        }

        materialProperties->currentSide = material->side;

        bool refreshProgram = false;
        bool refreshMaterial = false;
        bool refreshLights = false;

        auto p_uniforms = program->getUniforms();
        auto& m_uniforms = *materialProperties->uniforms;

        if (state.useProgram(program->program)) {

            refreshProgram = true;
            refreshMaterial = true;
            refreshLights = true;
        }

        if (material->id != _currentMaterialId.value_or(-1)) {

            _currentMaterialId = material->id;

            refreshMaterial = true;
        }

        // A hook's uniforms change between frames with no other sign, so a hooked material
        // re-uploads every draw (the built-in ones too: their texture units are reassigned
        // in the same pass).
        if (!material->customUniforms.empty()) {

            refreshMaterial = true;
        }

        if (refreshProgram || _currentCamera != camera) {

            p_uniforms->setValue("projectionMatrix", camera->projectionMatrix);

            if (gl::GLCapabilities::instance().logarithmicDepthBuffer) {

                p_uniforms->setValue("logDepthBufFC", 2.f / (std::log(camera->farPlane + 1.f) / math::LN2));
            }

            if (_currentCamera != camera) {

                _currentCamera = camera;

                // lighting uniforms depend on the camera so enforce an update
                // now, in case this material supports lights - or later, when
                // the next material that does gets activated:

                refreshMaterial = true;// set to true on material change
                refreshLights = true;  // remains set until update done
            }

            // load material specific uniforms
            // (shader material also gets them for the sake of genericity)

            if (isShaderMaterial ||
                isMeshPhongMaterial ||
                isMeshToonMaterial ||
                isMeshStandardMaterial ||
                isEnvMap ||
                fogKind != 0) {

                if (p_uniforms->map.contains("cameraPosition")) {

                    auto& uCamPos = p_uniforms->map.at("cameraPosition");
                    _vector3.setFromMatrixPosition(*camera->matrixWorld);
                    uCamPos->setValue(_vector3);
                }
            }

            if (isMeshPhongMaterial ||
                isMeshToonMaterial ||
                isMeshLambertMaterial ||
                isMeshBasicMaterial ||
                isMeshStandardMaterial ||
                isShaderMaterial) {

                p_uniforms->setValue("isOrthographic", camera->is<OrthographicCamera>());
            }

            if (isMeshPhongMaterial ||
                isMeshToonMaterial ||
                isMeshLambertMaterial ||
                isMeshBasicMaterial ||
                isMeshStandardMaterial ||
                isShaderMaterial ||
                isShadowMaterial ||
                fogKind != 0 ||
                utils::typeCast<SkinnedMesh>(object)) {

                p_uniforms->setValue("viewMatrix", camera->matrixWorldInverse);
            }
        }

        // The wind's, like the skinning ones, change with the object and not the material.
        if (materialProperties->instanceSway) {

            const auto instanced = utils::typeCast<InstancedMesh>(object);
            p_uniforms->setValue("viewMatrix", camera->matrixWorldInverse);
            p_uniforms->setValue("swayGustSin", wind_.gustSin);
            p_uniforms->setValue("swayGustCos", wind_.gustCos);
            p_uniforms->setValue("swayAir", wind_.air);
            p_uniforms->setValue("swayStrength", wind_.strength);
            p_uniforms->setValue("swayWaves", wind_.waves);
            p_uniforms->setValue("swayPivot", instanced->sway->pivot);
        }

        if (materialProperties->lodFade) {

            p_uniforms->setValue("lodFadeShadow", shadowPass_);
            if (materialProperties->lodFade == 1) {
                const auto mesh = utils::typeCast<Mesh>(object);
                p_uniforms->setValue("meshFade", Vector2(mesh->fade(), mesh->fadeComplement() ? 1.f : 0.f));
            }
        }

        if (materialProperties->grassWind) {

            const auto& p = utils::typeCast<GrassMesh>(object)->params;
            p_uniforms->setValue("grassWind", Vector4(p.windDir.x, p.windDir.y, p.windStrength, p.time));
        }

        // skinning uniforms must be set even if material didn't change
        // auto-setting of texture unit for bone texture must go before other textures
        // otherwise textures used for skinning can take over texture units reserved for other material textures

        if (auto skinned = utils::typeCast<SkinnedMesh>(object)) {

            const auto& bindMatrix = skinned->bindMatrix;
            const auto& bindMatrixInverse = skinned->bindMatrixInverse;

            p_uniforms->setValue("bindMatrix", bindMatrix);
            p_uniforms->setValue("bindMatrixInverse", bindMatrixInverse);

            auto& skeleton = skinned->skeleton;

            if (skeleton) {

                if (gl::GLCapabilities::instance().floatVertexTextures) {

                    if (!skeleton->boneTexture) skeleton->computeBoneTexture();

                    p_uniforms->setValue("boneTexture", skeleton->boneTexture.get(), &textures);
                    p_uniforms->setValue("boneTextureSize", skeleton->boneTextureSize);

                } else {

                    const auto& boneMatrices = skeleton->boneMatrices;
                    if (!boneMatrices.empty()) {
                        p_uniforms->setValue("boneMatrices", boneMatrices);
                    }
                }
            }
        }

        // Tet-skinning: bind the (per-frame updated) tet-position texture. Like the
        // bone texture, set every frame since its contents change with the sim.
        if (material->tetSkinning && material->tetTexture) {
            p_uniforms->setValue("tetTexture", material->tetTexture.get(), &textures);
            p_uniforms->setValue("tetTextureSize", material->tetTextureSize);
        }

        // Morph targets too: their texture takes its unit here, before the
        // material's textures.
        if (morph.count > 0) {
            morphTargets.update(*object, *geometry, morph, *program);
        }

        if (refreshMaterial || materialProperties->receiveShadow != object->receiveShadow) {

            materialProperties->receiveShadow = object->receiveShadow;
            p_uniforms->setValue("receiveShadow", object->receiveShadow);
        }

        if (refreshMaterial) {

            p_uniforms->setValue("toneMappingExposure", scope.toneMappingExposure);

            // [threepp] hack to solve #162
            if (_clippingEnabled) {
                m_uniforms["clippingPlanes"] = clipping.uniform;
            }

            if (materialProperties->needsLights) {

                // the current material requires lighting info

                wireLights(m_uniforms, lights.state, isShaderMaterial);

                // the lighting uniforms reference the renderer's state for
                // their values: use the current material's .needsUpdate flags
                // to set the GL state when required

                markUniformsLightsNeedsUpdate(m_uniforms, refreshLights);
            }

            // refresh uniforms common to several materials

            if (fogKind != 0) {

                // for a shader with a fog of its own, a layer without one is as dense everywhere as at its base
                FogVariant fog = scene->fog ? *scene->fog : Fog(fogLayer_.medium.colour, 0.f, 1.f / std::max(fogLayer_.medium.density, 1e-6f));
                // and it has to come out as the colour the scene gave it
                if (drawsShownLight()) std::visit([this](auto& f) { f.color = lightOf(f.color); }, fog);
                materials.refreshFogUniforms(m_uniforms, fog, fogAir_, fogLayer_, currentOutputColorSpace());
            }

            materials.refreshMaterialUniforms(m_uniforms, material, _pixelRatio, _size.height(), _transmissionRenderTarget.get());

            if (isSprites) {
                m_uniforms["airMap"].setValue(spriteAir.map);
                m_uniforms["airToMap"].setValue(spriteAir.toMap);
                m_uniforms["airIntensity"].setValue(spriteAir.map ? spriteAir.intensity : 0.f);
            }

            if (m_uniforms.contains("flowScene")) {
                // null while there is none: the last frame's may be gone
                m_uniforms.at("flowScene").setValue(flowFrame_.color);
                m_uniforms.at("flowSceneDepth").setValue(flowFrame_.depth);
                m_uniforms.at("flowSceneRect").value<Vector4>().copy(flowFrame_.rect);
                m_uniforms.at("flowSceneEncoded").value<float>() = currentOutputColorSpace() == ColorSpace::sRGB ? 1.f : 0.f;
                m_uniforms.at("flowWhite").value<float>() = flowFrame_.white ? 1.f : 0.f;
            }

            // three.js r162 envMapRotation / r163 environmentIntensity. When the
            // env comes from scene.environment (the material has no envMap of its
            // own) its lookups turn with scene.environmentRotation and its IBL is
            // scaled by scene.environmentIntensity. r186 REPLACES
            // envMapIntensity with environmentIntensity there; threepp MULTIPLIES
            // them, so a scene that already tuned material.envMapIntensity under
            // scene.environment keeps its look (identical at the defaults).
            // ShaderMaterials (the background box) own their uniforms.
            if (envMap && !isShaderMaterial && m_uniforms.contains("envMapRotation")) {
                const bool fromEnvironment = environment && !isEnvMap;
                Matrix3 rotation;
                if (fromEnvironment) {
                    Matrix4 m;
                    m.makeRotationFromEuler(scene->environmentRotation);
                    // Orthonormal, so the transpose is the inverse: world -> env.
                    rotation.setFromMatrix4(m).transpose();
                    if (materialWithEnvMap && m_uniforms.contains("envMapIntensity")) {
                        m_uniforms.at("envMapIntensity").value<float>() =
                                materialWithEnvMap->envMapIntensity * scene->environmentIntensity;
                    }
                    // r186 blends the mirror env into Phong (material.combine)
                    // only for a cube envMap, never for a PMREM, so
                    // scene.environment gives Phong diffuse IBL and no
                    // multiply-blended reflection. Here every env is a PMREM
                    // (the blend has to keep working for a material's own
                    // equirect envMap), so the blend is switched off through
                    // its weight instead.
                    if ((isMeshPhongMaterial || isMeshLambertMaterial) && m_uniforms.contains("reflectivity")) {
                        m_uniforms.at("reflectivity").value<float>() = 0.f;
                    }
                }
                m_uniforms.at("envMapRotation").value<Matrix3>().copy(rotation);
            }

            gl::GLUniforms::upload(materialProperties->uniformsList, m_uniforms, &textures);

            if (!material->customUniforms.empty()) {
                auto customList = gl::GLUniforms::seqWithValue(p_uniforms->seq, material->customUniforms);
                gl::GLUniforms::upload(customList, material->customUniforms, &textures);
            }
        }

        if (isShaderMaterial) {

            auto m = utils::typeCast<ShaderMaterial>(material);
            if (m->uniformsNeedUpdate) {

                gl::GLUniforms::upload(materialProperties->uniformsList, m_uniforms, &textures);
                m->uniformsNeedUpdate = false;
            }
        }

        if (utils::typeCast<SpriteMaterial>(material)) {

            if (auto sprite = utils::typeCast<Sprite>(object)) p_uniforms->setValue("center", sprite->center);
        }

        if (labelPass_) {

            p_uniforms->setValue("labelColor", labelPass_->color);
            p_uniforms->setValue("labelCutoff", labelPass_->cutoff);
        }

        // common matrices

        p_uniforms->setObjectMatrices(object->modelViewMatrix, object->normalMatrix, *object->matrixWorld);

        return program;
    }

    void markUniformsLightsNeedsUpdate(UniformMap& uniforms, bool value) {
        // Built once: this runs on every material switch, and a temporary for
        // each of the longer names was a heap allocation.
        static const std::array<std::string, 10> names{
                "ambientLightColor", "lightProbe",
                "directionalLights", "directionalLightShadows",
                "pointLights", "pointLightShadows",
                "spotLights", "spotLightShadows",
                "rectAreaLights", "hemisphereLights"};

        for (const auto& name : names) uniforms.at(name).needsUpdate = value;
    }

    bool materialNeedsLights(Material* material) {
        const auto& type = material->type();
        bool isMeshLambertMaterial = type == "MeshLambertMaterial";
        bool isMeshToonMaterial = type == "MeshToonMaterial";
        bool isMeshPhongMaterial = type == "MeshPhongMaterial";
        bool isMeshStandardMaterial = type == "MeshStandardMaterial";
        bool isMeshPhysicalMaterial = type == "MeshPhysicalMaterial";
        bool isShadowMaterial = type == "ShadowMaterial";
        bool isShaderMaterial = material->is<ShaderMaterial>();
        bool lights = false;

        if (auto materialWithLights = material->as<MaterialWithLights>()) {
            lights = materialWithLights->lights;
        }

        return isMeshLambertMaterial || isMeshToonMaterial || isMeshPhongMaterial ||
               isMeshStandardMaterial || isMeshPhysicalMaterial || isShadowMaterial ||
               (isShaderMaterial && lights);
    }

    // The framebuffer draws into a target go to; the default one for none.
    unsigned int framebufferOf(RenderTarget* renderTarget, int activeCubeFace) {

        if (!renderTarget) return 0;

        const auto* rtProps = properties.renderTargetProperties.get(renderTarget);
        if (rtProps->glCubeFramebuffers) return (*rtProps->glCubeFramebuffers)[activeCubeFace];
        // Draws go to the multisampled attachments; the texture-backed
        // framebuffer receives the resolve at the end of render().
        if (rtProps->glMultisampledFramebuffer) return *rtProps->glMultisampledFramebuffer;
        return *rtProps->glFramebuffer;
    }

    void setRenderTarget(RenderTarget* renderTarget, int activeCubeFace, int activeMipmapLevel) {

        // The screen, to a callback inside the frame, is the frame.
        if (!renderTarget && hdrTarget_) renderTarget = hdrTarget_;

        _currentRenderTarget = renderTarget;
        _currentActiveCubeFace = activeCubeFace;
        _currentActiveMipmapLevel = activeMipmapLevel;

        if (renderTarget && !properties.renderTargetProperties.get(renderTarget)->glFramebuffer) {

            textures.setupRenderTarget(renderTarget);
        }

        const unsigned int framebuffer = framebufferOf(renderTarget, activeCubeFace);

        if (renderTarget) {

            _currentViewport.copy(renderTarget->viewport);
            _currentScissor.copy(renderTarget->scissor);
            _currentScissorTest = renderTarget->scissorTest;

        } else {

            _currentViewport.copy(_viewport).multiplyScalar(static_cast<float>(_pixelRatio)).floor();
            _currentScissor.copy(_scissor).multiplyScalar(static_cast<float>(_pixelRatio)).floor();
            _currentScissorTest = _scissorTest;
        }

        const bool framebufferBound = state.bindFramebuffer(GL_FRAMEBUFFER, framebuffer) && framebuffer;

        if (framebufferBound && gl::GLCapabilities::instance().drawBuffers) {

            bool needsUpdate = false;

            if (renderTarget) {

                if (_currentDrawBuffers.size() != 1 || _currentDrawBuffers.front() != GL_COLOR_ATTACHMENT0) {

                    _currentDrawBuffers[0] = GL_COLOR_ATTACHMENT0;
                    _currentDrawBuffers.resize(1);

                    needsUpdate = true;
                }

            } else {

                if (_currentDrawBuffers.size() != 1 || _currentDrawBuffers.front() != GL_BACK) {

                    _currentDrawBuffers.clear();
                    _currentDrawBuffers.emplace_back(GL_BACK);

                    needsUpdate = true;
                }
            }

            if (needsUpdate) {

                glDrawBuffers(static_cast<int>(_currentDrawBuffers.size()), _currentDrawBuffers.data());
            }
        }

        state.viewport(_currentViewport);
        state.scissor(_currentScissor);
        state.setScissorTest(_currentScissorTest.value_or(false));

        // The clear colour is encoded for the target it will be cleared into
        // (GLBackground::setClear), so the value glClearColor holds belongs to
        // the target that was bound when it was set. Re-encode it here, or a
        // clear() issued straight after a bind — which is what RenderPass does —
        // uses the previous target's encode.
        background.refreshClear();
    }

    void copyFramebufferToTexture(const Vector2& position, Texture& texture, int level) {

        const auto levelScale = std::pow(2, -level);
        const auto width = static_cast<int>(texture.image().width() * levelScale);
        const auto height = static_cast<int>(texture.image().height() * levelScale);

        textures.setTexture2D(texture, 0);

        glCopyTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, static_cast<int>(position.x), static_cast<int>(position.y), width, height);

        state.unbindTexture();
    }

    std::vector<unsigned char> readRGBPixels() {

        // glReadPixels reads from the BOUND framebuffer: the current
        // RenderTarget's FBO when one is set, else the default framebuffer —
        // so the dimensions must come from the same source.
        const int width  = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->width) : _size.width();
        const int height = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->height) : _size.height();

        std::vector<unsigned char> data(static_cast<size_t>(width) * height * 3);

        readPixels({0, 0}, {width, height}, Format::RGB, data.data());

        return data;
    }

    // The frame queued into pack buffer j, if one is; empty otherwise.
    Pixels takeDeferredRGBPixels(int j) {

        Pixels out;
        if (!_readbackPending[j]) return out;
        _readbackPending[j] = false;
        out.width = _readbackDims[j].first;
        out.height = _readbackDims[j].second;
        out.rgb.resize(_readbackPboBytes[j]);
#ifndef __EMSCRIPTEN__
        glBindBuffer(GL_PIXEL_PACK_BUFFER, _readbackPbo[j]);
        if (auto* mapped = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, static_cast<GLsizeiptr>(out.rgb.size()), GL_MAP_READ_BIT)) {
            std::memcpy(out.rgb.data(), mapped, out.rgb.size());
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
#endif
        return out;
    }

    Pixels readRGBPixelsDeferred() {

#ifdef __EMSCRIPTEN__
        // WebGL has no glMapBufferRange: read synchronously, as the frame before
        // never queued, and the caller's bookkeeping still holds.
        Pixels now;
        now.rgb = readRGBPixels();
        now.width = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->width) : _size.width();
        now.height = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->height) : _size.height();
        return now;
#else
        const int width  = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->width) : _size.width();
        const int height = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->height) : _size.height();
        const auto bytes = static_cast<size_t>(width) * height * 3;

        const int i = _readbackIndex, j = 1 - i;
        if (!_readbackPbo[i]) glGenBuffers(1, &_readbackPbo[i]);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, _readbackPbo[i]);
        if (_readbackPboBytes[i] != bytes) {
            glBufferData(GL_PIXEL_PACK_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_STREAM_READ);
            _readbackPboBytes[i] = bytes;
        }
        // With a pack buffer bound, glReadPixels takes an offset into it and
        // returns at once; the alignment and multisample handling are readPixels'.
        readPixels({0, 0}, {width, height}, Format::RGB, nullptr);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        _readbackPending[i] = true;
        _readbackDims[i] = {width, height};
        _readbackIndex = j;

        return takeDeferredRGBPixels(j);
#endif
    }

    Pixels flushDeferredRGBPixels() {

        return takeDeferredRGBPixels(1 - _readbackIndex);
    }

    void readPixels(const Vector2& position, const std::pair<int, int>& size, Format format, unsigned char* data) {

        const auto glFormat = gl::toGLFormat(format);

        // Callers pass tightly packed buffers (width * height * channels). The
        // default GL_PACK_ALIGNMENT of 4 pads each destination row to a 4-byte
        // boundary, so any format/width whose row stride isn't 4-aligned (RGB
        // at width 1366 = 4098 bytes) drifts 2 bytes per row — the output
        // skews diagonally and the per-row channel rotation grays the colors.
        GLint prevAlign = 4;
        glGetIntegerv(GL_PACK_ALIGNMENT, &prevAlign);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);

        // glReadPixels on a multisampled framebuffer is an error, and that is
        // what a multisampled target has bound. Read the resolve framebuffer
        // instead — render() has already blitted into it. Raw binds, and put
        // back afterwards, so GLState's cache stays true (see
        // GLTextures::updateMultisampleRenderTarget).
        const bool multisampled = _currentRenderTarget && textures.getRenderTargetSamples(_currentRenderTarget) > 0;
        if (multisampled) {
            const auto* rtProps = properties.renderTargetProperties.get(_currentRenderTarget);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, *rtProps->glFramebuffer);
        }

        // this was size.width(), size.width() before refactor.. I assume it was an error
        glReadPixels(static_cast<int>(position.x), static_cast<int>(position.y), size.first, size.second, glFormat, GL_UNSIGNED_BYTE, data);

        if (multisampled) {
            const auto* rtProps = properties.renderTargetProperties.get(_currentRenderTarget);
            glBindFramebuffer(GL_FRAMEBUFFER, *rtProps->glMultisampledFramebuffer);
        }

        glPixelStorei(GL_PACK_ALIGNMENT, prevAlign);
    }

#ifndef __EMSCRIPTEN__
    // `image`'s buffer as exactly `bytes` bytes of T, for GL to write into. `holdsT`
    // says whether it is a buffer of T already; a render target starts with an empty
    // byte buffer whatever its type.
    template<class T>
    static void* readbackBuffer(Image& image, bool holdsT, size_t bytes) {

        if (!holdsT) image.setData(std::vector<T>{});
        auto& data = image.data<T>();
        data.resize(bytes / sizeof(T));
        return data.data();
    }
#endif

    void copyTextureToImage(Texture& texture) {
        textures.setTexture2D(texture, 0);

        auto& image = texture.image();

#ifdef __EMSCRIPTEN__
        auto& data = image.data();
        const auto channels = gl::numChannels(texture.format);
        data.resize(static_cast<size_t>(image.width()) * image.height() * channels);

        // WebGL lacks glGetTexImage; use a temporary FBO and glReadPixels instead.
        // glReadPixels in WebGL only reliably supports GL_RGBA/GL_UNSIGNED_BYTE.
        const auto texId = textures.getGlTexture(texture);
        if (!texId) {
            state.unbindTexture();
            return;
        }

        // Unbind the texture from all texture units before attaching it to the
        // temporary FBO.  WebGL2's framebuffer-completeness rules treat having
        // the same texture simultaneously bound to a texture unit AND attached
        // to the draw framebuffer as a feedback loop, which makes the FBO
        // incomplete and causes glReadPixels to fail silently (all zeros).
        state.unbindTexture();

        // Through the state cache, and put back below. A raw bind left the
        // cache naming the previous target, so the next setRenderTarget to
        // it was skipped as redundant and drew into the default framebuffer.
        const unsigned int prevFbo = state.currentBoundFramebuffers.contains(GL_FRAMEBUFFER)
                                             ? state.currentBoundFramebuffers.at(GL_FRAMEBUFFER)
                                             : 0u;
        GLuint fbo;
        glGenFramebuffers(1, &fbo);
        state.bindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *texId, 0);

        const int npixels = static_cast<int>(image.width()) * static_cast<int>(image.height());

        if (channels == 4) {
            glReadPixels(0, 0, image.width(), image.height(), GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        } else if (channels == 3) {
            std::vector<unsigned char> rgba(npixels * 4);
            glReadPixels(0, 0, image.width(), image.height(), GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
            for (int i = 0; i < npixels; ++i) {
                data[i * 3 + 0] = rgba[i * 4 + 0];
                data[i * 3 + 1] = rgba[i * 4 + 1];
                data[i * 3 + 2] = rgba[i * 4 + 2];
            }
        } else {
            // GL_RG/GL_RED readback is not guaranteed by WebGL2.
            // Use the guaranteed RGBA path and pack into the target channel count.
            std::vector<unsigned char> rgba(npixels * 4);
            glReadPixels(0, 0, image.width(), image.height(), GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
            for (int i = 0; i < npixels; ++i) {
                for (int c = 0; c < channels; ++c) {
                    data[i * channels + c] = rgba[i * 4 + c];
                }
            }
        }

        state.bindFramebuffer(GL_FRAMEBUFFER, prevFbo);
        glDeleteFramebuffers(1, &fbo);
#else
        // glGetTexImage is asked for the texture's own type, so the buffer has to be
        // sized by it, and held the way the upload path takes that type: floats, raw
        // half bits, or bytes. The types nothing uploads from the CPU
        // (the integer, packed and depth-stencil ones) come back as raw bytes.
        const size_t bytes = static_cast<size_t>(image.width()) * image.height() *
                             gl::bytesPerTexel(texture.format, texture.type);
        const bool holdsBytes = !image.isFloat() && !image.isHalfFloat();
        void* pixels = texture.type == Type::Float       ? readbackBuffer<float>(image, image.isFloat(), bytes)
                       : texture.type == Type::HalfFloat ? readbackBuffer<std::uint16_t>(image, image.isHalfFloat(), bytes)
                                                         : readbackBuffer<unsigned char>(image, holdsBytes, bytes);

        // Same trap readPixels documents above, and worse here: the buffer is tightly
        // packed, so with the default GL_PACK_ALIGNMENT of 4 any row stride that is
        // not 4-aligned (RGB at any odd width) makes glGetTexImage pad every row and
        // write PAST the end of the vector, as well as skewing what does land in it.
        GLint prevAlign = 4;
        glGetIntegerv(GL_PACK_ALIGNMENT, &prevAlign);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);

        glGetTexImage(GL_TEXTURE_2D, 0, gl::toGLFormat(texture.format), gl::toGLType(texture.type), pixels);

        glPixelStorei(GL_PACK_ALIGNMENT, prevAlign);
#endif

        state.unbindTexture();
    }

    void setViewport(int x, int y, int width, int height) {

        _viewport.set(static_cast<float>(x), static_cast<float>(y), static_cast<float>(width), static_cast<float>(height));

        state.viewport(_currentViewport.copy(_viewport).multiplyScalar(static_cast<float>(_pixelRatio)).floor());
    }

    void setScissor(int x, int y, int width, int height) {

        _scissor.set(static_cast<float>(x), static_cast<float>(y), static_cast<float>(width), static_cast<float>(height));

        state.scissor(_currentScissor.copy(_scissor).multiplyScalar(static_cast<float>(_pixelRatio)).floor());
    }

    void writeFramebuffer(const std::filesystem::path& filename) {
        auto ext = filename.extension().string();
        std::ranges::transform(ext, ext.begin(), ::tolower);
        std::vector<unsigned char> data;
        const int width  = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->width) : _size.width();
        const int height = _currentRenderTarget ? static_cast<int>(_currentRenderTarget->height) : _size.height();
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
            data = readRGBPixels();
            flipImage(data, 3, width, height);
        } else {
            throw std::runtime_error("Unsupported file format");
        }
        if (filename.has_parent_path() && !exists(filename.parent_path())) {
            std::error_code ec;
            create_directories(filename.parent_path(), ec);
            if (ec) {
                THREEPP_LOG(gl::kLogRenderer, Error) << "Cannot create the folder " << filename.parent_path().string() << ": " << ec.message();
            }
        }
        bool sucess = false;
        if (ext == ".png") {
            sucess = stbi_write_png(filename.string().c_str(), width, height, 3, data.data(), width * 3);
        }
        if (ext == ".jpg" || ext == ".jpeg") {
            sucess = stbi_write_jpg(filename.string().c_str(), width, height, 3, data.data(), 100);
        }
        if (ext == ".bmp") {
            sucess = stbi_write_bmp(filename.string().c_str(), width, height, 3, data.data());
        }
        if (!sucess) {
            throw std::runtime_error("GLRenderer: failed to write framebuffer to " + filename.string());
        }
    }

    void dispose() {

        for (int k = 0; k < 2; ++k) {
            if (_readbackPbo[k]) glDeleteBuffers(1, &_readbackPbo[k]);
            _readbackPbo[k] = 0;
            _readbackPboBytes[k] = 0;
            _readbackPending[k] = false;
        }

        renderLists.dispose();
        renderStates.dispose();
        // Before properties: properties.dispose() walks a COPY of its texture
        // keys and disposes each one, and disposing an equirect source makes the
        // cube-map cache drop the render targets built from it. Their textures
        // die on the spot while the copy still lists them, and the walk would go
        // on to call dispose() on freed memory. Emptied first, the cache has
        // already unsubscribed and its targets are already gone from the keys.
        disposeSensorStage();
#ifdef THREEPP_WITH_VULKAN
        riverShare_.reset();
#endif
        volumes_.clear();
        labelTarget_.reset();
        hdrFrame_.dispose(state, properties);
        fogLight_.dispose(state);
        bareMaterial_.reset();
        depthCopy_.reset();
        colorCopy_.reset();
        if (frameCopyFbo_) {
            glDeleteFramebuffers(1, &frameCopyFbo_);
            state.purgeFramebuffer(frameCopyFbo_);
            frameCopyFbo_ = 0;
        }
        cubemaps.dispose();
        morphTargets.dispose();
        properties.dispose();
        objects.dispose();
        bindingStates.dispose();
        uiPass_.dispose(state);
    }

    // GLRenderer::render's entry: the scene render, plus the sensor stage when
    // an effect is on and the frame goes to the default framebuffer.
    void renderFrame(Object3D* scene, Camera* camera) {

        // Outermost renders into the default framebuffer only: render targets
        // (CameraSensor, EffectComposer's intermediate passes, PMREM) and
        // nested renders are none of the sensor's business.
        const bool toScreen = _currentRenderTarget == nullptr && renderListStack.empty() && !inSensorStage_;
        if (!toScreen) {
            render(scene, camera);
            return;
        }

        const bool perspective = !camera->is<OrthographicCamera>();
        const int vpX = static_cast<int>(_currentViewport.x);
        const int vpY = static_cast<int>(_currentViewport.y);
        const int vpW = static_cast<int>(_currentViewport.z);
        const int vpH = static_cast<int>(_currentViewport.w);

        // A parallel projection has no lens: the intrinsics keep describing
        // the last perspective camera (as Vulkan's field of view does).
        if (perspective) {
            const auto& e = camera->projectionMatrix.elements;
            intrP_[0] = e[0];
            intrP_[1] = e[5];
            intrP_[2] = e[8];
            intrP_[3] = e[9];
            intrW_ = static_cast<uint32_t>(std::max(vpW, 0));
            intrH_ = static_cast<uint32_t>(std::max(vpH, 0));
        }

        // The fisheye rig's side views exist only while a fisheye is on.
        const bool rig = perspective && sensor_.rigWanted(*camera) && vpW > 0 && vpH > 0;
        if (!rig) sensor_.disposeRig();

        if (!sensor_.active(perspective) || vpW <= 0 || vpH <= 0) {
            renderToWindow(scene, camera);
            return;
        }

        // The OUTPUT camera's normalised intrinsics (top-left edge origin), as
        // Vulkan's buildSensorParams.
        float normK[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        if (perspective) {
            normK[0] = 0.5f * intrP_[0];
            normK[1] = 0.5f * intrP_[1];
            normK[2] = 0.5f * (1.f - intrP_[2]);
            normK[3] = 0.5f * (1.f + intrP_[3]);
        }

        // 0. A fisheye's side views (gl/GLSensorStage.hpp), each one more
        //    scene render into its own display-referred target. The shadow
        //    maps do not depend on the camera: the first of this frame's
        //    renders updates them and the others reuse them.
        const bool shadowAutoWas = shadowMap.autoUpdate;
        const bool infoAutoResetWas = _info.autoReset;
        utils::ScopeExit restoreShared([&] {
            shadowMap.autoUpdate = shadowAutoWas;
            _info.autoReset = infoAutoResetWas;
        });
        if (rig) renderRigFaces(scene, camera, normK, vpW, vpH);

        // 1. The scene, through a frustum widened by the overscan so the lens
        //    gathers real geometry into the output corners. Overscan does not
        //    move the principal point, so only [0] and [5] change. A fisheye
        //    takes none: its primary renders as the camera describes it.
        const float osc = sensor_.effectiveOverscan(perspective);
        if (osc != 1.f) {
            const Matrix4 savedProj = camera->projectionMatrix;
            const Matrix4 savedInv = camera->projectionMatrixInverse;
            utils::ScopeExit restore([&] {
                camera->projectionMatrix.copy(savedProj);
                camera->projectionMatrixInverse.copy(savedInv);
            });
            camera->projectionMatrix.elements[0] /= osc;
            camera->projectionMatrix.elements[5] /= osc;
            camera->projectionMatrixInverse.copy(camera->projectionMatrix).invert();
            renderToWindow(scene, camera);
        } else {
            renderToWindow(scene, camera);
        }

        // 2. Snapshot the sensor rect. A blit rather than glCopyTexSubImage2D:
        //    it also resolves a multisampled default framebuffer, which the
        //    copy refuses.
        bool resized = false;
        Texture& snap = sensor_.snapshot(vpW, vpH, resized);
        // GL may give the new texture the deleted one's name, which the framebuffer
        // still has attached: the name alone does not say it is the same texture.
        if (resized) sensorFboTex_ = 0;
        textures.setTexture2D(snap, 0);
        const auto glTex = textures.getGlTexture(snap);
        state.unbindTexture();
        if (!glTex) return;
        if (sensorFbo_ == 0 || sensorFboTex_ != *glTex) {
            if (sensorFbo_ == 0) glGenFramebuffers(1, &sensorFbo_);
            state.bindFramebuffer(GL_DRAW_FRAMEBUFFER, sensorFbo_);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *glTex, 0);
            sensorFboTex_ = *glTex;
        }
        const bool scissorWas = scissorTestNow();
        state.setScissorTest(false);// the blit is scissored like a draw
        state.bindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        state.bindFramebuffer(GL_DRAW_FRAMEBUFFER, sensorFbo_);
        glBlitFramebuffer(vpX, vpY, vpX + vpW, vpY + vpH, 0, 0, vpW, vpH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        state.bindFramebuffer(GL_FRAMEBUFFER, 0);
        state.setScissorTest(scissorWas);

        // 3. One full-screen pass over the sensor rect. The OUTPUT camera's
        //    normalised intrinsics (top-left edge origin), as Vulkan's
        //    buildSensorParams.
        gl::GLSensorStage::Frame frame;
        frame.viewportX = vpX;
        frame.viewportY = vpY;
        frame.width = vpW;
        frame.height = vpH;
        frame.perspective = perspective;
        for (int i = 0; i < 4; ++i) frame.normK[i] = normK[i];
        frame.outputColorSpace = scope.outputColorSpace;
        frame.rig = rig;
        auto& quad = sensor_.prepare(frame);

        // The pass is drawn through render() like any FullScreenQuad, so it
        // must not clear, reset the frame's draw statistics or forget the
        // scene's environment sun.
        const bool autoClearWas = scope.autoClear;
        const bool autoResetWas = _info.autoReset;
        const EnvSunExtract envSunWas = envSun_;
        inSensorStage_ = true;
        scope.autoClear = false;
        _info.autoReset = false;
        utils::ScopeExit after([&] {
            inSensorStage_ = false;
            scope.autoClear = autoClearWas;
            _info.autoReset = autoResetWas;
            envSun_ = envSunWas;
        });
        quad.render(scope);
    }

    // The fisheye rig's side views for this frame: each face's camera renders
    // the scene into its own target through the normal render(). Never
    // throws: a face that fails leaves the frame's mask (the resample reads
    // the primary's nearest edge there) and is logged once. Leaves the
    // default framebuffer bound with the sensor rect's viewport and scissor.
    void renderRigFaces(Object3D* scene, Camera* camera, const float normK[4], int width, int height) {

        std::vector<gl::GLSensorStage::RigFace> faces;
        try {
            faces = sensor_.prepareRig(*camera, normK, width, height);
        } catch (const std::exception& e) {
            for (int f = 0; f < lensrig::kFaceCount; ++f) sensor_.rigFaceFailed(f, e.what());
            return;
        }
        if (faces.empty()) return;

        // One frame, several renders: the statistics are reset (and the frame
        // counter advanced) once, BEFORE the first of them. render() checks
        // the counter (GLObjects' once-per-frame geometry upload) before its
        // own reset, so leaving the reset to the first face would let the
        // next frame's first face see this frame's count and skip uploading
        // changed or new geometry. renderFrame restores autoReset.
        if (_info.autoReset) {
            _info.reset();
            _info.autoReset = false;
        }

        const bool autoClearWas = scope.autoClear;
        const bool overlayWas = scope.screenSpaceOverlay;
        utils::ScopeExit restore([&] {
            setRenderTarget(nullptr, 0, 0);
            scope.autoClear = autoClearWas;
            scope.screenSpaceOverlay = overlayWas;
        });
        scope.autoClear = true;// a face target is always cleared
        scope.screenSpaceOverlay = false;// it lies on the picture, not beside it
        for (const auto& face : faces) {
            try {
                setRenderTarget(face.target, 0, 0);
                if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                    sensor_.rigFaceFailed(face.face, "incomplete framebuffer");
                    continue;
                }
                render(scene, face.camera);
            } catch (const std::exception& e) {
                sensor_.rigFaceFailed(face.face, e.what());
            }
            // The first render of the frame updated the shadow maps; the rest
            // reuse them (renderFrame restores the flag).
            if (shadowMap.enabled) shadowMap.autoUpdate = false;
        }
    }

    [[nodiscard]] CameraIntrinsics cameraIntrinsics() const {

        return intrinsicsFromProjection(intrP_[0], intrP_[1], intrP_[2], intrP_[3], intrW_, intrH_);
    }

    void windowClearedBy(bool color, bool depth) {

        if (_currentRenderTarget || !renderListStack.empty() || !color || !depth || scissorTestNow()) return;
        windowCleared_ = true;
        windowDrawn_.clear();
    }

    void disposeSensorStage() {

        sensor_.disposeRig();
        if (sensorFbo_) {
            glDeleteFramebuffers(1, &sensorFbo_);
            state.purgeFramebuffer(sensorFbo_);
            sensorFbo_ = 0;
            sensorFboTex_ = 0;
        }
    }

    void reset() {
        state.reset(_size);
        bindingStates.reset();
    }

    void renderUi(const ui::DrawList& list) {

        const Vector4 all = _currentRenderTarget
                                    ? Vector4(0.f, 0.f, static_cast<float>(_currentRenderTarget->width), static_cast<float>(_currentRenderTarget->height))
                                    : Vector4(0.f, 0.f, std::floor(static_cast<float>(_size.width()) * static_cast<float>(_pixelRatio)), std::floor(static_cast<float>(_size.height()) * static_cast<float>(_pixelRatio)));
        state.viewport(all);
        state.setScissorTest(false);

        uiPass_.draw(list, state, textures);

        bindingStates.reset();
        state.unbindTexture();
        state.depthBuffer.setTest(true);
        state.depthBuffer.setMask(true);
        state.viewport(_currentViewport);
        state.setScissorTest(scissorTestNow());
        _currentMaterialId = std::nullopt;

        if (_currentRenderTarget) {
            textures.updateMultisampleRenderTarget(_currentRenderTarget);
            textures.updateRenderTargetMipmap(_currentRenderTarget);
        }
    }

    ~Impl() {
        dispose();
    };

    friend struct gl::ProgramParameters;
    friend struct gl::GLShadowMap;
};

GLRenderer::GLRenderer(Canvas& canvas, const Parameters& parameters) {

    canvas.initWindow(GraphicsAPI::OpenGL);

#ifndef __EMSCRIPTEN__
    loadGlad();
#endif

    pimpl_ = std::make_unique<Impl>(*this, canvas.size(), parameters);
}

GLRenderer::GLRenderer(std::pair<int, int> size, const Parameters& parameters) {

#ifndef __EMSCRIPTEN__
    // No canvas, so nothing has created a context on our behalf: whoever built
    // one (EglContext, or a host application) has already made it current, and
    // loadGlad throws with that exact message if they have not. An EglContext
    // has also already filled GLAD in through eglGetProcAddress, which is the
    // loader we WANT — so ask first rather than resolving again through the
    // GLX dispatch.
    if (!gladLoaded()) loadGlad();

    // Canvas turns GL_PROGRAM_POINT_SIZE on when it makes its window; a context
    // that did not come from a Canvas has had nobody do it. Without it a core
    // profile rasterises every point at glPointSize (1 px) and ignores the
    // gl_PointSize the points shader writes, so PointsMaterial.size does nothing.
    glEnable(GL_PROGRAM_POINT_SIZE);
#endif

    pimpl_ = std::make_unique<Impl>(*this, size, parameters);
}


const gl::GLInfo& GLRenderer::info() {

    return pimpl_->_info;
}

gl::GLShadowMap& GLRenderer::shadowMap() {

    return pimpl_->shadowMap;
}

const gl::GLShadowMap& GLRenderer::shadowMap() const {

    return pimpl_->shadowMap;
}

gl::GLState& GLRenderer::state() {

    return pimpl_->state;
}

float GLRenderer::getTargetPixelRatio() const {

    return pimpl_->_pixelRatio;
}

void GLRenderer::setPixelRatio(float value) {

    pimpl_->setPixelRatio(value);
}

WindowSize GLRenderer::size() const {

    return pimpl_->_size;
}

void GLRenderer::setSize(const std::pair<int, int>& size) {

    pimpl_->setSize(size);
}

void GLRenderer::getDrawingBufferSize(Vector2& target) const {

    target.set(static_cast<float>(pimpl_->_size.width() * pimpl_->_pixelRatio), static_cast<float>(pimpl_->_size.height() * pimpl_->_pixelRatio)).floor();
}

void GLRenderer::setDrawingBufferSize(const std::pair<int, int>& size, int pixelRatio) {

    pimpl_->_size = size;

    pimpl_->_pixelRatio = pixelRatio;

    this->setViewport(0, 0, size.first, size.second);
}

void GLRenderer::getCurrentViewport(Vector4& target) const {

    target.copy(pimpl_->_currentViewport);
}

void GLRenderer::getViewport(Vector4& target) const {

    target.copy(pimpl_->_viewport);
}

void GLRenderer::setViewport(const Vector4& v) {

    pimpl_->setViewport(v.x, v.y, v.z, v.w);
}

void GLRenderer::setViewport(int x, int y, int width, int height) {

    pimpl_->setViewport(x, y, width, height);
}

void GLRenderer::setViewport(const std::pair<int, int>& pos, const std::pair<int, int>& size) {

    pimpl_->setViewport(pos.first, pos.second, size.first, size.second);
}

void GLRenderer::getScissor(Vector4& target) {

    target.copy(pimpl_->_scissor);
}

void GLRenderer::setScissor(const Vector4& v) {

    pimpl_->setScissor(v.x, v.y, v.z, v.w);
}

void GLRenderer::setScissor(int x, int y, int width, int height) {

    pimpl_->setScissor(x, y, width, height);
}

void GLRenderer::setScissor(const std::pair<int, int>& pos, const std::pair<int, int>& size) {

    pimpl_->setScissor(pos.first, pos.second, size.first, size.second);
}

bool GLRenderer::getScissorTest() const {

    return pimpl_->_scissorTest;
}

void GLRenderer::setScissorTest(bool boolean) {

    pimpl_->_scissorTest = boolean;

    pimpl_->state.setScissorTest(pimpl_->_scissorTest);
}

void GLRenderer::getClearColor(Color& target) const {

    target.copy(pimpl_->background.getClearColor());
}

void GLRenderer::setClearColor(const Color& color, float alpha) {

    pimpl_->background.setClearColor(color, alpha);
}

float GLRenderer::getClearAlpha() const {

    return pimpl_->background.getClearAlpha();
}

void GLRenderer::setClearAlpha(float clearAlpha) {

    pimpl_->background.setClearAlpha(clearAlpha);
}

void GLRenderer::clear(bool color, bool depth, bool stencil) {

    GLbitfield bits = 0;

    if (color) bits |= GL_COLOR_BUFFER_BIT;
    if (depth) bits |= GL_DEPTH_BUFFER_BIT;
    if (stencil) bits |= GL_STENCIL_BUFFER_BIT;

    glClear(bits);
    pimpl_->windowClearedBy(color, depth);
}

void GLRenderer::clearColor() { clear(true, false, false); }

void GLRenderer::clearDepth() { clear(false, true, false); }

void GLRenderer::clearStencil() { clear(false, false, true); }

void GLRenderer::dispose() {

    pimpl_->dispose();
}

void GLRenderer::render(Object3D& scene, Camera& camera) {

    pimpl_->renderFrame(&scene, &camera);
}

// ── Camera model ────────────────────────────────────────────────────────────
// The setters sanitise with cameras/SensorModel.hpp's rules, the same ones
// VulkanRenderer applies; a value that is not finite is ignored and warned
// about once per setter.

namespace {

    void warnNonFinite(bool nonFinite, const char* setter) {

        if (!nonFinite) return;
        static std::set<std::string> said;
        if (said.emplace(setter).second) {
            THREEPP_LOG(gl::kLogRenderer, Warn) << setter << ": a value that is not finite (NaN or infinity) is ignored, "
                                                << "the setting stays as it was";
        }
    }

}// namespace

CameraIntrinsics GLRenderer::cameraIntrinsics() const {

    return pimpl_->cameraIntrinsics();
}

void GLRenderer::setLensDistortion(const LensDistortion& distortion) {

    bool bad = false;
    pimpl_->sensor_.lens = sensormodel::sanitized(distortion, pimpl_->sensor_.lens, bad);
    warnNonFinite(bad, "setLensDistortion");
}

LensDistortion GLRenderer::lensDistortion() const {

    return pimpl_->sensor_.lens;
}

void GLRenderer::setLensOverscan(float factor) {

    bool bad = false;
    pimpl_->sensor_.overscan = sensormodel::sanitizedOverscan(factor, pimpl_->sensor_.overscan, bad);
    warnNonFinite(bad, "setLensOverscan");
}

float GLRenderer::lensOverscan() const {

    return pimpl_->sensor_.overscan;
}

void GLRenderer::setSensorNoise(const SensorNoise& noise) {

    auto& stage = pimpl_->sensor_;
    bool bad = false;
    const SensorNoise n = sensormodel::sanitized(noise, stage.noise, bad);
    warnNonFinite(bad, "setSensorNoise");
    if (sensormodel::restartsNoise(n, stage.noise)) stage.noiseFrame = 0u;
    stage.noise = n;
}

SensorNoise GLRenderer::sensorNoise() const {

    return pimpl_->sensor_.noise;
}

void GLRenderer::resetSensorNoise() {

    pimpl_->sensor_.noiseFrame = 0u;
}

void GLRenderer::setVignetting(const Vignetting& vignetting) {

    bool bad = false;
    pimpl_->sensor_.vignetting = sensormodel::sanitized(vignetting, pimpl_->sensor_.vignetting, bad);
    warnNonFinite(bad, "setVignetting");
}

Vignetting GLRenderer::vignetting() const {

    return pimpl_->sensor_.vignetting;
}

void GLRenderer::setChromaticAberration(const ChromaticAberration& aberration) {

    bool bad = false;
    pimpl_->sensor_.aberration = sensormodel::sanitized(aberration, pimpl_->sensor_.aberration, bad);
    warnNonFinite(bad, "setChromaticAberration");
}

ChromaticAberration GLRenderer::chromaticAberration() const {

    return pimpl_->sensor_.aberration;
}

void GLRenderer::setLensSoftness(const LensSoftness& softness) {

    bool bad = false;
    pimpl_->sensor_.softness = sensormodel::sanitized(softness, pimpl_->sensor_.softness, bad);
    warnNonFinite(bad, "setLensSoftness");
}

LensSoftness GLRenderer::lensSoftness() const {

    return pimpl_->sensor_.softness;
}

void GLRenderer::setEnvSunPolicy(EnvSunPolicy policy) {

    if (pimpl_->envSunPolicy_ == policy) return;
    const bool wasOff = pimpl_->envSunPolicy_ == EnvSunPolicy::Off;
    const bool isOff = policy == EnvSunPolicy::Off;
    pimpl_->envSunPolicy_ = policy;
    // Auto <-> Always only changes whether the light is pushed, so the atlases
    // stay valid. Toggling Off changes what the strips were PREFILTERED FROM,
    // so they have to be rebuilt from the right source.
    if (wasOff != isOff) {
        pimpl_->cubemaps.envSunExtraction = !isOff;
        pimpl_->cubemaps.disposePMREMs();
    }
}

Renderer::EnvSunPolicy GLRenderer::envSunPolicy() const {

    return pimpl_->envSunPolicy_;
}

bool GLRenderer::envSunFound() const {

    return pimpl_->envSun_.found;
}

Vector3 GLRenderer::envSunDirection() const {

    const auto& s = pimpl_->envSun_;
    return {s.dir[0], s.dir[1], s.dir[2]};
}

Vector3 GLRenderer::envSunColor() const {

    const auto& s = pimpl_->envSun_;
    return {s.colorE[0], s.colorE[1], s.colorE[2]};
}

void GLRenderer::setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) {

    pimpl_->instanceIds_[object.id] = std::min(instanceId, Impl::kMaxInstanceId);
}

void GLRenderer::setObjectClassId(const Object3D& object, std::uint32_t classId) {

    pimpl_->classIds_[object.id] = std::min(classId, 255u);
}

bool GLRenderer::readLabels(Object3D& scene, Camera& camera, LabelImage& out) {

    return pimpl_->readLabels(&scene, &camera, std::nullopt, out);
}

bool GLRenderer::readLabels(Object3D& scene, Camera& camera, int width, int height, LabelImage& out) {

    return pimpl_->readLabels(&scene, &camera, std::pair{width, height}, out);
}

void GLRenderer::renderBufferDirect(Camera* camera, Scene* scene, BufferGeometry* geometry, Material* material, Object3D* object, std::optional<GeometryGroup> group) {

    pimpl_->renderBufferDirect(camera, scene, geometry, material, object, group);
}

void GLRenderer::setRenderTarget(RenderTarget* renderTarget, int activeCubeFace, int activeMipmapLevel) {

    pimpl_->setRenderTarget(renderTarget, activeCubeFace, activeMipmapLevel);
}

void GLRenderer::copyFramebufferToTexture(const Vector2& position, Texture& texture, int level) {

    pimpl_->copyFramebufferToTexture(position, texture, level);
}

GLRenderer::Pixels GLRenderer::readRGBPixelsDeferred() {

    return pimpl_->readRGBPixelsDeferred();
}

GLRenderer::Pixels GLRenderer::flushDeferredRGBPixels() {

    return pimpl_->flushDeferredRGBPixels();
}

std::vector<unsigned char> GLRenderer::readRGBPixels() {

    return pimpl_->readRGBPixels();
}

void GLRenderer::readPixels(const Vector2& position, const std::pair<int, int>& size, Format format, unsigned char* data) {

    pimpl_->readPixels(position, size, format, data);
}

void GLRenderer::copyTextureToImage(Texture& texture) {

    pimpl_->copyTextureToImage(texture);
}

void GLRenderer::setDepthMask(bool flag) {

    pimpl_->state.depthBuffer.setMask(flag);
}

void GLRenderer::resetState() {

    pimpl_->reset();
}

void GLRenderer::renderUi(const ui::DrawList& list, bool /*last*/) {// what is drawn last is last

    pimpl_->renderUi(list);
}

const gl::GLInfo& GLRenderer::info() const {

    return pimpl_->_info;
}

int GLRenderer::getActiveCubeFace() const {

    return pimpl_->_currentActiveCubeFace;
}

int GLRenderer::getActiveMipmapLevel() const {

    return pimpl_->_currentActiveMipmapLevel;
}

RenderTarget* GLRenderer::getRenderTarget() {

    return pimpl_->_currentRenderTarget;
}

std::optional<unsigned int> GLRenderer::getGlTextureId(Texture& texture) const {

    return pimpl_->getGlTextureId(texture);
}

std::optional<unsigned int> GLRenderer::getGlBufferId(BufferAttribute& buffer) const {

    return pimpl_->getGlBufferId(buffer);
}

void GLRenderer::writeFramebuffer(const std::filesystem::path& filename) {

    pimpl_->writeFramebuffer(filename);
}

GLRenderer::~GLRenderer() = default;
