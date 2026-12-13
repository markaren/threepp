
#include "threepp/renderers/gl/GLBindingStates.hpp"

#include "threepp/renderers/gl/GLUtils.hpp"

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/materials/materials.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/utils/TypeCast.hpp"

#ifdef __EMSCRIPTEN__
#include <GLES3/gl32.h>

#include <variant>
#endif

using namespace threepp;
using namespace threepp::gl;

typedef std::unordered_map<bool, std::shared_ptr<GLBindingState>> StateMap;
typedef std::unordered_map<int, StateMap> ProgramMap;

struct GLBindingStates::Impl {

    GLAttributes& attributes_;
    unsigned int maxVertexAttributes_;

    const std::shared_ptr<GLBindingState> defaultState_;
    std::shared_ptr<GLBindingState> currentState_;

    std::unordered_map<unsigned int, ProgramMap> bindingStates;

    explicit Impl(GLAttributes& attributes)
        : attributes_(attributes),
          maxVertexAttributes_(glGetParameteri(GL_MAX_VERTEX_ATTRIBS)),
          defaultState_(createBindingState(std::nullopt)),
          currentState_(defaultState_) {}


    void setup(Object3D* object, Material* material, GLProgram* program, BufferGeometry* geometry, BufferAttribute* index) {

        auto state = getBindingState(geometry, program, material);

        if (!(currentState_ == state)) {

            currentState_ = state;
            bindVertexArrayObject(*currentState_->object);
        }

        bool updateBuffers = needsUpdate(geometry, index);

        if (updateBuffers) {
            saveCache(geometry, index);
        }

        if (utils::typeCast<InstancedMesh>(object)) {

            updateBuffers = true;
        }

        if (index) {

            attributes_.update(index, GL_ELEMENT_ARRAY_BUFFER);
        }

        if (updateBuffers) {

            setupVertexAttributes(object, material, program, geometry);

            if (index) {

                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, attributes_.get(index).buffer);
            }
        }
    }

    [[nodiscard]] GLuint createVertexArrayObject() const {

        GLuint vao;
        glGenVertexArrays(1, &vao);
        return vao;
    }

    void bindVertexArrayObject(GLuint vao) const {

        glBindVertexArray(vao);
    }

    void deleteVertexArrayObject(GLuint vao) {

        glDeleteVertexArrays(1, &vao);
    }

    std::shared_ptr<GLBindingState> getBindingState(BufferGeometry* geometry, GLProgram* program, Material* material) {

        bool wireframe = false;

        auto wm = utils::typeCast<MaterialWithWireframe>(material);
        if (wm) {
            wireframe = wm->wireframe;
        }

        auto& programMap = bindingStates[geometry->id];

        auto& stateMap = programMap[program->id];

        if (!stateMap.contains(wireframe)) {

            stateMap[wireframe] = createBindingState(createVertexArrayObject());
        }

        return stateMap.at(wireframe);
    }

    [[nodiscard]] std::shared_ptr<GLBindingState> createBindingState(std::optional<GLuint> vao) const {

        return std::make_shared<GLBindingState>(
                std::vector<int>(maxVertexAttributes_),
                std::vector<int>(maxVertexAttributes_),
                std::vector<int>(maxVertexAttributes_),
                vao);
    }

    bool needsUpdate(BufferGeometry* geometry, BufferAttribute* index) const {

        const auto& cachedAttributes = currentState_->attributes;
        const auto& geometryAttributes = geometry->getAttributes();

        int attributesNum = 0;

        for (const auto& [key, value] : geometryAttributes) {

            const auto cached = cachedAttributes.find(key);

            if (cached == cachedAttributes.end()) return true;

            if (cached->second != value->id) return true;

            //          if (cachedAttribute.data != geometryAttribute.data) return true;

            ++attributesNum;
        }

        if (currentState_->attributesNum != attributesNum) return true;

        if (currentState_->index != (index ? index->id : 0)) return true;

        return false;
    }

    void saveCache(BufferGeometry* geometry, BufferAttribute* index) const {

        std::unordered_map<std::string, std::uint64_t> cache;
        const auto& attributes = geometry->getAttributes();
        int attributesNum = 0;

        for (const auto& [key, attribute] : attributes) {

            cache[key] = attribute->id;

            ++attributesNum;
        }

        currentState_->attributes = cache;
        currentState_->attributesNum = attributesNum;

        currentState_->index = index ? index->id : 0;
    }

    void initAttributes() const {

        auto& newAttributes = currentState_->newAttributes;

        for (int& newAttribute : newAttributes) {

            newAttribute = 0;
        }
    }

    void enableAttribute(int attribute) {

        enableAttributeAndDivisor(attribute, 0);
    }

    void enableAttributeAndDivisor(int attribute, int meshPerAttribute) const {

        auto& newAttributes = currentState_->newAttributes;
        auto& enabledAttributes = currentState_->enabledAttributes;
        auto& attributeDivisors = currentState_->attributeDivisors;

        newAttributes[attribute] = 1;

        if (enabledAttributes.at(attribute) == 0) {

            glEnableVertexAttribArray(attribute);
            enabledAttributes[attribute] = 1;
        }

        if (attributeDivisors[attribute] != meshPerAttribute) {

            glVertexAttribDivisor(attribute, meshPerAttribute);
            attributeDivisors[attribute] = meshPerAttribute;
        }
    }

    void disableUnusedAttributes() const {

        const auto& newAttributes = currentState_->newAttributes;
        auto& enabledAttributes = currentState_->enabledAttributes;

        for (unsigned i = 0, il = enabledAttributes.size(); i < il; ++i) {

            if (enabledAttributes[i] != newAttributes[i]) {

                glDisableVertexAttribArray(i);
                enabledAttributes[i] = 0;
            }
        }
    }

    void vertexAttribPointer(GLuint index, GLint size, GLenum type, bool normalized, GLsizei stride, size_t offset) {

        if (type == GL_INT || type == GL_UNSIGNED_INT) {

            glVertexAttribIPointer(index, size, type, stride, reinterpret_cast<void*>(offset));

        } else {

            glVertexAttribPointer(index, size, type, normalized, stride, reinterpret_cast<void*>(offset));
        }
    }

    void setupVertexAttributes(Object3D* object, Material* material, GLProgram* program, BufferGeometry* geometry) {

        initAttributes();

        auto& geometryAttributes = geometry->getAttributes();

        const auto& programAttributes = program->getAttributes();

        auto& materialDefaultAttributeValues = material->defaultAttributeValues;

        for (const auto& [name, programAttribute] : programAttributes) {

            if (programAttribute >= 0) {

                if (geometryAttributes.contains(name)) {

                    auto& geometryAttribute = geometryAttributes.at(name);

                    const auto normalized = geometryAttribute->normalized();
                    const auto size = geometryAttribute->itemSize();

                    auto attribute = attributes_.get(geometryAttribute.get());

                    const auto buffer = attribute.buffer;
                    const auto type = attribute.type;
                    const auto bytesPerElement = attribute.bytesPerElement;

                    if (utils::typeCast<InterleavedBufferAttribute>(geometryAttribute.get())) {

                        auto attr = utils::typeCast<InterleavedBufferAttribute>(geometryAttribute.get());
                        auto data = attr->data;
                        const auto stride = data->stride();
                        const auto offset = attr->offset;

                        if (false /*data && data.isInstancedInterleavedBuffer*/) {

                            //                        enableAttributeAndDivisor( programAttribute, data.meshPerAttribute );
                            //
                            //                        if ( geometry._maxInstanceCount === undefined ) {
                            //
                            //                            geometry._maxInstanceCount = data.meshPerAttribute * data.count;
                            //
                            //                        }

                        } else {

                            enableAttribute(programAttribute);
                        }

                        glBindBuffer(GL_ARRAY_BUFFER, buffer);
                        vertexAttribPointer(programAttribute, size, type, normalized, stride * bytesPerElement, offset * bytesPerElement);

                    } else {

                        if (auto* instanced = utils::typeCast<InstancedBufferAttribute>(geometryAttribute.get())) {

                            // Per-instance: advance once every meshPerAttribute
                            // instances rather than once per vertex. The instance
                            // COUNT comes from the geometry (InstancedBufferGeometry),
                            // not from here — this only sets the stepping.
                            enableAttributeAndDivisor(programAttribute, instanced->meshPerAttribute);

                        } else {

                            enableAttribute(programAttribute);
                        }

                        glBindBuffer(GL_ARRAY_BUFFER, buffer);
                        vertexAttribPointer(programAttribute, size, type, normalized, 0, 0);
                    }

                } else if (name == "instanceMatrix") {

                    auto attribute = attributes_.get(utils::typeCast<InstancedMesh>(object)->instanceMatrix());

                    auto buffer = attribute.buffer;
                    auto type = attribute.type;

                    enableAttributeAndDivisor(programAttribute + 0, 1);
                    enableAttributeAndDivisor(programAttribute + 1, 1);
                    enableAttributeAndDivisor(programAttribute + 2, 1);
                    enableAttributeAndDivisor(programAttribute + 3, 1);

                    glBindBuffer(GL_ARRAY_BUFFER, buffer);

                    glVertexAttribPointer(programAttribute + 0, 4, type, false, 64, reinterpret_cast<void*>(0));
                    glVertexAttribPointer(programAttribute + 1, 4, type, false, 64, reinterpret_cast<void*>(16));
                    glVertexAttribPointer(programAttribute + 2, 4, type, false, 64, reinterpret_cast<void*>(32));
                    glVertexAttribPointer(programAttribute + 3, 4, type, false, 64, reinterpret_cast<void*>(48));

                } else if (name == "instanceFade") {

                    // Uploaded here too: the first fade may be newer than the collect.
                    const auto fades = utils::typeCast<InstancedMesh>(object)->instanceFade();
                    attributes_.update(fades, GL_ARRAY_BUFFER);
                    auto attribute = attributes_.get(fades);

                    enableAttributeAndDivisor(programAttribute, 1);

                    glBindBuffer(GL_ARRAY_BUFFER, attribute.buffer);

                    glVertexAttribPointer(programAttribute, 2, attribute.type, false, 8, nullptr);

                } else if (name == "instanceSway") {

                    // Uploaded here too: `sway` may have been set since the object was collected.
                    const auto draws = utils::typeCast<InstancedMesh>(object)->updateSwayDraws();
                    attributes_.update(draws, GL_ARRAY_BUFFER);
                    auto attribute = attributes_.get(draws);

                    enableAttributeAndDivisor(programAttribute, 1);

                    glBindBuffer(GL_ARRAY_BUFFER, attribute.buffer);

                    glVertexAttribPointer(programAttribute, 4, attribute.type, false, 16, nullptr);

                } else if (name == "instanceColor") {

                    auto attribute = attributes_.get(utils::typeCast<InstancedMesh>(object)->instanceColor());

                    auto buffer = attribute.buffer;
                    auto type = attribute.type;

                    enableAttributeAndDivisor(programAttribute, 1);

                    glBindBuffer(GL_ARRAY_BUFFER, buffer);

                    glVertexAttribPointer(programAttribute, 3, type, false, 12, 0);

                } else if (!materialDefaultAttributeValues.empty()) {

                    // r129: an attribute the program wants but the geometry lacks
                    // takes the material's default as a constant (the array stays
                    // disabled, so glVertexAttrib*f supplies the value). The port
                    // looked up the literal string "name" here, so ShaderMaterial's
                    // color/uv defaults were never applied.
                    if (const auto it = materialDefaultAttributeValues.find(name); it != materialDefaultAttributeValues.end()) {

                        const auto index = static_cast<GLuint>(programAttribute);
                        const auto& value = it->second;
                        if (const auto* f = std::get_if<float>(&value)) {
                            glVertexAttrib1f(index, *f);
                        } else if (const auto* v2 = std::get_if<Vector2>(&value)) {
                            glVertexAttrib2f(index, v2->x, v2->y);
                        } else if (const auto* v3 = std::get_if<Vector3>(&value)) {
                            glVertexAttrib3f(index, v3->x, v3->y, v3->z);
                        } else if (const auto* c = std::get_if<Color>(&value)) {
                            glVertexAttrib3f(index, c->r, c->g, c->b);
                        } else if (const auto* v4 = std::get_if<Vector4>(&value)) {
                            glVertexAttrib4f(index, v4->x, v4->y, v4->z, v4->w);
                        }
                    }
                }
            }
        }

        disableUnusedAttributes();
    }

    void dispose() {

        reset();

        for (auto geoIt = bindingStates.begin(); geoIt != bindingStates.end();) {
            auto& programMap = geoIt->second;

            for (auto progIt = programMap.begin(); progIt != programMap.end();) {
                auto& stateMap = progIt->second;

                for (auto it = stateMap.begin(); it != stateMap.end();) {
                    // const auto& wireframe = *it;

                    deleteVertexArrayObject(*it->second->object);

                    it = stateMap.erase(it);
                }

                progIt = programMap.erase(progIt);
            }

            geoIt = bindingStates.erase(geoIt);
        }
    }

    void releaseStatesOfGeometry(BufferGeometry* geometry) {

        if (!bindingStates.contains(geometry->id)) return;

        ProgramMap& programMap = bindingStates[geometry->id];

        for (const auto& programId : programMap) {

            StateMap& stateMap = programMap.at(programId.first);

            for (const auto& wireframe : stateMap) {

                deleteVertexArrayObject(*stateMap.at(wireframe.first)->object);
            }

            stateMap.clear();
        }

        programMap.clear();

        bindingStates.erase(geometry->id);
    }

    void releaseStatesOfProgram(GLProgram& program) {

        for (const auto& geometryId : bindingStates) {

            auto& programMap = bindingStates[geometryId.first];

            if (!programMap.contains(program.id)) continue;

            auto& stateMap = programMap.at(program.id);

            for (const auto& wireframe : stateMap) {

                auto& value = stateMap.at(wireframe.first);
                deleteVertexArrayObject(*value->object);
            }
            stateMap.clear();

            programMap.erase(program.id);
        }
    }

    void reset() {

        if (currentState_ == defaultState_) return;

        currentState_ = defaultState_;
        bindVertexArrayObject(currentState_->object.value_or(0));
    }
};

GLBindingStates::GLBindingStates(GLAttributes& attributes)
    : pimpl_(std::make_unique<Impl>(attributes)) {
}

void GLBindingStates::setup(Object3D* object, Material* material, GLProgram* program, BufferGeometry* geometry, BufferAttribute* index) {

    pimpl_->setup(object, material, program, geometry, index);
}

void GLBindingStates::initAttributes() {

    pimpl_->initAttributes();
}

void GLBindingStates::enableAttribute(int attribute) {

    pimpl_->enableAttribute(attribute);
}

void GLBindingStates::disableUnusedAttributes() {

    pimpl_->disableUnusedAttributes();
}

void GLBindingStates::dispose() {

    pimpl_->dispose();
}

void GLBindingStates::releaseStatesOfGeometry(BufferGeometry* geometry) {

    pimpl_->releaseStatesOfGeometry(geometry);
}

void GLBindingStates::releaseStatesOfProgram(GLProgram& program) {

    pimpl_->releaseStatesOfProgram(program);
}

void GLBindingStates::reset() {

    pimpl_->reset();
}

GLBindingStates::~GLBindingStates() = default;
