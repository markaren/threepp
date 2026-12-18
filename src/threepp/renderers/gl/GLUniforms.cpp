
#include "threepp/renderers/gl/GLUniforms.hpp"

#include "threepp/renderers/gl/UniformUtils.hpp"
#include "threepp/utils/StringUtils.hpp"

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GL/glew.h>
#endif

#include <algorithm>
#include "threepp/renderers/gl/GLLog.hpp"
#include <regex>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // helper type for the visitor
    template<class... Ts>
    struct overloaded: Ts... {
        using Ts::operator()...;
    };
    // explicit deduction guide (not needed as of C++20)
    template<class... Ts>
    overloaded(Ts...) -> overloaded<Ts...>;

    struct ActiveUniformInfo {

        int size;
        unsigned int type;
        std::string name;

        ActiveUniformInfo(unsigned int program, unsigned int index) {

            int length;
            char nameBuffer[256];
            glGetActiveUniform(program, index, 256, &length, &size, &type, nameBuffer);
            name.assign(nameBuffer, length);
        }
    };

    struct SingleUniform: UniformObject {

        explicit SingleUniform(std::string id, ActiveUniformInfo activeInfo, int addr)
            : UniformObject(std::move(id)),
              addr(addr),
              activeInfo(std::move(activeInfo)),
              setValueFun(getSingularSetter()) {
        }

        void setValue(const UniformValue& value, GLTextures* textures) override {
            setValueFun(value, textures);
        }

        bool setMatrix(const std::array<float, 16>& elements) override {
            if (activeInfo.type != 0x8b5c) return false;// _MAT4
            setValueM4Helper(elements);
            return true;
        }

        bool setMatrix(const std::array<float, 9>& elements) override {
            if (activeInfo.type != 0x8b5b) return false;// _MAT3
            setValueM3Helper(elements);
            return true;
        }

    private:
        int addr;
        std::vector<float> cache;
        ActiveUniformInfo activeInfo;
        std::function<void(const UniformValue&, GLTextures*)> setValueFun;

        std::function<void(const UniformValue&, GLTextures*)> getSingularSetter() {

            switch (activeInfo.type) {

                case 0x1406:// FLOAT
                    return [&](const UniformValue& value, GLTextures*) { setValueV1f(value); };

                case 0x8b50:// _VEC2
                    return [&](const UniformValue& value, GLTextures*) { setValueV2f(value); };

                case 0x8b51:// _VEC3
                    return [&](const UniformValue& value, GLTextures*) { setValueV3f(value); };

                case 0x8b52:// _VEC4
                    return [&](const UniformValue& value, GLTextures*) { setValueV4f(value); };

                case 0x8b5b:// _MAT3
                    return [&](const UniformValue& value, GLTextures*) { setValueM3(value); };

                case 0x8b5c:// _MAT4
                    return [&](const UniformValue& value, GLTextures*) { setValueM4(value); };

                case 0x8b5e:// SAMPLER_2D
                case 0x8d66:// SAMPLER_EXTERNAL_OES
                case 0x8dca:// INT_SAMPLER_2D
                case 0x8dd2:// UNSIGNED_INT_SAMPLER_2D
                case 0x8b62:// SAMPLER_2D_SHADOW
                    return [&](const UniformValue& value, GLTextures* textures) { setValueT1(value, textures); };

                case 0x8dc1:// SAMPLER_2D_ARRAY
                    return [&](const UniformValue& value, GLTextures* textures) { setValueT2DArray1(value, textures); };

                case 0x8b5f:// SAMPLER_3D
                case 0x8dcb:// INT_SAMPLER_3D
                case 0x8dd3:// UNSIGNED_INT_SAMPLER_3D
                    return [&](const UniformValue& value, GLTextures* textures) { setValueT3D1(value, textures); };

                case 0x8b60:// SAMPLER_CUBE
                case 0x8dcc:// INT_SAMPLER_CUBE
                case 0x8dd4:// UNSIGNED_INT_SAMPLER_CUBE
                case 0x8dc5:// SAMPLER_CUBE_SHADOW
                    return [&](const UniformValue& value, GLTextures* textures) { setValueT6(value, textures); };

                case 0x1404:// INT, BOOL
                case 0x8b56:
                    return [&](const UniformValue& value, GLTextures*) { setValueV1i(value); };

                default:
                    return [&](const UniformValue&, GLTextures*) {
                        THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' has GL type 0x" << std::hex
                                                            << activeInfo.type << ", which threepp cannot set; it keeps its default";
                    };
            }
        }

        // Single texture (2D / 2D array / 3D / Cube). A null value binds the empty texture
        // of the sampler's kind, as three.js does (`v || emptyTexture`): a pass
        // whose input is assigned after its first render reads black, rather
        // than dereferencing null.

        void setValueT1(const UniformValue& value, GLTextures* textures) const {
            const auto unit = textures->allocateTextureUnit();
            glUniform1i(addr, unit);
            auto tex = std::get<Texture*>(value);
            textures->setTexture2D(tex ? *tex : textures->emptyTexture2D(), unit);
        }

        void setValueT2DArray1(const UniformValue& value, GLTextures* textures) const {
            const auto unit = textures->allocateTextureUnit();
            glUniform1i(addr, unit);
            auto tex = std::get<Texture*>(value);
            textures->setTexture2DArray(tex ? *tex : textures->emptyTexture2DArray(), unit);
        }

        void setValueT3D1(const UniformValue& value, GLTextures* textures) const {
            const auto unit = textures->allocateTextureUnit();
            glUniform1i(addr, unit);
            auto tex = std::get<Texture*>(value);
            textures->setTexture3D(tex ? *tex : textures->emptyTexture3D(), unit);
        }

        void setValueT6(const UniformValue& value, GLTextures* textures) const {
            const auto unit = textures->allocateTextureUnit();
            glUniform1i(addr, unit);
            auto tex = std::get<Texture*>(value);
            textures->setTextureCube(tex ? *tex : textures->emptyTextureCube(), unit);
        }

        void setValueV1i(const UniformValue& value) const {

            if (std::holds_alternative<bool>(value)) {
                bool b = std::get<bool>(value);
                glUniform1i(addr, b);
            } else if (std::holds_alternative<int>(value)) {
                int i = std::get<int>(value);
                glUniform1i(addr, i);
            } else {
                throw std::runtime_error("Illegal variant index: " + std::to_string(value.index()));
            }
        }

        void setValueV1f(const UniformValue& value) {

            float f;
            if (std::holds_alternative<bool>(value)) {
                f = std::get<bool>(value);
            } else if (std::holds_alternative<float>(value)) {
                f = std::get<float>(value);
            } else {
                throw std::runtime_error("Illegal variant index: " + std::to_string(value.index()));
            }

            ensureCapacity(cache, 1);
            if (cache[0] == f) return;

            glUniform1f(addr, f);
            cache[0] = f;
        }

        template<class ArrayLike>
        void setValueV2fHelper(ArrayLike& value) {

            float x = value[0];
            float y = value[1];

            ensureCapacity(cache, 2);
            if (uniformCacheDiffers(cache, {x, y})) {

                glUniform2f(addr, x, y);

                cache[0] = x;
                cache[1] = y;
            }
        }

        void setValueV2f(const UniformValue& value) {

            std::visit(overloaded{
                               [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a vec2, but was given another type (variant " << value.index() << "); it keeps its value"; },
                               [&](Vector2 arg) { setValueV2fHelper(arg); },
                       },
                       value);
        }

        template<class ArrayLike>
        void setValueV3fHelper(ArrayLike& value) {

            float x = value[0];
            float y = value[1];
            float z = value[2];

            ensureCapacity(cache, 3);
            if (uniformCacheDiffers(cache, {x, y, z})) {

                glUniform3f(addr, x, y, z);

                cache[0] = x;
                cache[1] = y;
                cache[2] = z;
            }
        }

        void setValueV3f(const UniformValue& value) {

            std::visit(overloaded{
                               [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a vec3, but was given another type (variant " << value.index() << "); it keeps its value"; },
                               [&](Vector3 arg) { setValueV3fHelper(arg); },
                               [&](Vector3* arg) { setValueV3fHelper(*arg); },
                               [&](Color arg) { setValueV3fHelper(arg); },
                       },
                       value);
        }

        template<class ArrayLike>
        void setValueV4fHelper(ArrayLike& value) {

            float x = value[0];
            float y = value[1];
            float z = value[2];
            float w = value[3];

            ensureCapacity(cache, 4);
            if (uniformCacheDiffers(cache, {x, y, z, w})) {

                glUniform4f(addr, x, y, z, w);

                cache[0] = x;
                cache[1] = y;
                cache[2] = z;
                cache[3] = w;
            }
        }

        void setValueV4f(const UniformValue& value) {

            std::visit(overloaded{
                               [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a vec4, but was given another type (variant " << value.index() << "); it keeps its value"; },
                               [&](Vector4 arg) { setValueV4fHelper(arg); },
                               [&](Quaternion arg) { setValueV4fHelper(arg); },
                       },
                       value);
        }

        template<class ArrayLike>
        void setValueM3Helper(ArrayLike& value) {

            if (arraysEqual(cache, value)) return;

            glUniformMatrix3fv(addr, 1, false, value.data());

            ensureCapacity(cache, 9);
            copyArray(cache, value);
        }

        void setValueM3(const UniformValue& value) {

            std::visit(overloaded{
                               [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a mat3, but was given another type (variant " << value.index() << "); it keeps its value"; },
                               [&](Matrix3 arg) { setValueM3Helper(arg.elements); },
                       },
                       value);
        }

        template<class ArrayLike>
        void setValueM4Helper(ArrayLike& value) {

            if (arraysEqual(cache, value)) return;

            glUniformMatrix4fv(addr, 1, false, value.data());

            ensureCapacity(cache, 16);
            copyArray(cache, value);
        }

        void setValueM4(const UniformValue& value) {

            std::visit(overloaded{
                               [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a mat4, but was given another type (variant " << value.index() << "); it keeps its value"; },
                               [&](Matrix4 arg) { setValueM4Helper(arg.elements); },
                               [&](Matrix4* arg) { setValueM4Helper(arg->elements); }},
                       value);
        }
    };

    struct PureArrayUniform: UniformObject {

        explicit PureArrayUniform(std::string id, ActiveUniformInfo activeInfo, int addr)
            : UniformObject(std::move(id)),
              addr(addr),
              activeInfo(std::move(activeInfo)),
              setValueFun(getPureArraySetter()) {}

        void setValue(const UniformValue& value, GLTextures* textures) override {
            setValueFun(value, textures);
        }

        [[nodiscard]] std::function<void(const UniformValue&, GLTextures*)> getPureArraySetter() const {

            switch (activeInfo.type) {

                case 0x1406:// FLOAT
                    return [&](const UniformValue& value, GLTextures*) {
                        auto& data = std::get<std::vector<float>>(value);
                        glUniform1fv(addr, count(data.size()), data.data());
                    };
                case 0x8b50:// VEC2
                    return [&](const UniformValue& value, GLTextures*) {
                        auto& data = std::get<std::vector<Vector2>>(value);
                        const auto n = count(data.size());
                        glUniform2fv(addr, n, flatten(data, n, 2).data());
                    };
                case 0x8b51:// VEC3
                    return [&](const UniformValue& value, GLTextures*) {
                        auto& data = std::get<std::vector<Vector3>>(value);
                        const auto n = count(data.size());
                        glUniform3fv(addr, n, flatten(data, n, 3).data());
                    };
                case 0x8b52:// VEC4
                    return [&](const UniformValue& value, GLTextures*) {
                        auto& data = std::get<std::vector<float>>(value);
                        glUniform4fv(addr, count(data.size() / 4), data.data());
                    };

                case 0x8b5b:// MAT3
                    return [&](const UniformValue& value, GLTextures*) {
                        auto& data = std::get<std::vector<Matrix3>>(value);
                        const auto n = count(data.size());
                        glUniformMatrix3fv(addr, n, false, flatten(data, n, 9).data());
                    };
                case 0x8b5c:// MAT4
                    return [&](const UniformValue& value, GLTextures*) {
                        std::visit(overloaded{
                                           [&](auto) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Uniform '" << activeInfo.name << "' is a mat4, but was given another type (variant " << value.index() << "); it keeps its value"; },
                                           [&](const std::vector<float>& arg) { glUniformMatrix4fv(addr, count(arg.size() / 16), false, arg.data()); },
                                           [&](const std::vector<Matrix4>& arg) {
                                               const auto n = count(arg.size());
                                               glUniformMatrix4fv(addr, n, false, flatten(arg, n, 16).data());
                                           },
                                           [&](const std::vector<Matrix4*>& arg) {
                                               const auto n = count(arg.size());
                                               glUniformMatrix4fv(addr, n, false, flattenP(arg, n, 16).data());
                                           }},
                                   value);
                    };
                case 0x8b5e:// SAMPLER_2D
                case 0x8d66:// SAMPLER_EXTERNAL_OES
                case 0x8dca:// INT_SAMPLER_2D
                case 0x8dd2:// UNSIGNED_INT_SAMPLER_2D
                case 0x8b62:// SAMPLER_2D_SHADOW
                    return [&](const UniformValue& value, GLTextures* textures) {
                        auto& data = std::get<std::vector<Texture*>>(value);
                        const auto n = count(data.size());
                        auto units = allocTexUnits(*textures, n);

                        glUniform1iv(addr, n, units.data());

                        for (int i = 0; i != n; ++i) {
                            textures->setTexture2D(data[i] ? *data[i] : textures->emptyTexture2D(), units[i]);
                        }
                    };
                case 0x8b5f:// SAMPLER_3D
                    return [&](const UniformValue& value, GLTextures* textures) {
                        auto& data = std::get<std::vector<Texture*>>(value);
                        const auto n = count(data.size());
                        auto units = allocTexUnits(*textures, n);

                        glUniform1iv(addr, n, units.data());

                        for (int i = 0; i != n; ++i) {
                            textures->setTexture3D(data[i] ? *data[i] : textures->emptyTexture3D(), units[i]);
                        }
                    };
                case 0x8b60:// SAMPLER_CUBE
                case 0x8dc5:// SAMPLER_CUBE_SHADOW
                    // Point-light shadow maps: an array of cube depth textures.
                    return [&](const UniformValue& value, GLTextures* textures) {
                        auto& data = std::get<std::vector<Texture*>>(value);
                        const auto n = count(data.size());
                        auto units = allocTexUnits(*textures, n);

                        glUniform1iv(addr, n, units.data());

                        for (int i = 0; i != n; ++i) {
                            textures->setTextureCube(data[i] ? *data[i] : textures->emptyTextureCube(), units[i]);
                        }
                    };
                default:
                    return [&](const UniformValue&, GLTextures*) {
                        THREEPP_LOG_ONCE(kLogUniform, Warn) << "Array uniform '" << activeInfo.name << "' has GL type 0x" << std::hex
                                                            << activeInfo.type << ", which threepp cannot set; it keeps its default";
                    };
            }
        }

    private:
        int addr;
        ActiveUniformInfo activeInfo;
        std::function<void(const UniformValue&, GLTextures*)> setValueFun;

        // How many elements to load: the shader's array length, capped by what
        // the caller supplied. Loading the full length from a shorter vector
        // read past it (three.js's flatten reads `undefined` there, harmless);
        // a short vector now loads a partial array, as glUniform*v allows.
        [[nodiscard]] int count(size_t supplied) const {
            return static_cast<int>(std::min(static_cast<size_t>(activeInfo.size), supplied));
        }
    };

    struct StructuredUniform: UniformObject, Container {

        explicit StructuredUniform(std::string id, ActiveUniformInfo activeInfo)
            : UniformObject(std::move(id)),
              activeInfo(std::move(activeInfo)) {}

        using Fields = std::unordered_map<std::string, NestedUniformValue>;

        // The struct's members, by name. A member the caller did not supply
        // is skipped (three.js loads `undefined` there): a struct uniform of
        // a user ShaderMaterial need not fill every field, and `at` threw
        // out of render() when one was missing.
        void setFields(const Fields& fields, GLTextures* textures) {

            for (auto& u : seq) {
                const auto it = fields.find(u->id);
                if (it == fields.end()) continue;
                std::visit(overloaded{
                                   [&](const auto&) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Struct uniform '" << activeInfo.name << "', member '" << u->id << "': the value has a type a struct member cannot take; the member is not set"; },
                                   [&](int arg) { u->setValue(arg, textures); },
                                   [&](float arg) { u->setValue(arg, textures); },
                                   [&](const Vector2& arg) { u->setValue(arg, textures); },
                                   [&](const Vector3& arg) { u->setValue(arg, textures); },
                                   [&](const Color& arg) { u->setValue(arg, textures); }},
                           it->second);
            }
        }

        void setValue(const UniformValue& value, GLTextures* textures) override {

            // The map alternatives are taken by reference: by value, each
            // light's map was deep-copied, string keys and all, on every
            // material refresh.
            std::visit(
                    overloaded{
                            [&](const auto&) { THREEPP_LOG_ONCE(kLogUniform, Warn) << "Struct uniform '" << activeInfo.name << "' was given a value that is not a struct (variant " << value.index() << "); it is not set"; },
                            [&](const Fields& fields) { setFields(fields, textures); },
                            [&](const std::vector<Fields*>& arg) {
                                for (auto& u : seq) {
                                    const auto index = utils::parseInt(u->id);
                                    // The null test below is r129's tolerance for a
                                    // sequence shorter than the one the program was
                                    // compiled for — in JS, arg[index] is simply
                                    // undefined. Indexing a vector past its end is
                                    // not: it reads out of bounds and then tests
                                    // whatever that was as a pointer, so the guard
                                    // could never do its job.
                                    if (index < 0 || static_cast<size_t>(index) >= arg.size()) continue;
                                    auto value = arg[index];
                                    if (!value) continue;
                                    // The elements are the structs "0", "1", ... this
                                    // container was built from. Handing them the map
                                    // directly avoids wrapping it in a UniformValue,
                                    // which copied it once per element.
                                    if (auto s = dynamic_cast<StructuredUniform*>(u.get())) {
                                        s->setFields(*value, textures);
                                    } else {
                                        u->setValue(*value, textures);
                                    }
                                }
                            }},
                    value);
        }

    private:
        ActiveUniformInfo activeInfo;
    };

    void addUniform(Container* container, std::unique_ptr<UniformObject> uniformObject) {

        const auto id = uniformObject->id;
        container->seq.emplace_back(std::move(uniformObject));
        container->map[id] = container->seq.back().get();
    }

    void parseUniform(ActiveUniformInfo& activeInfo, int addr, Container* container) {

        const auto path = parseUniformPath(activeInfo.name);
        if (path.leaf.empty()) return;

        for (const auto& id : path.containers) {

            if (!container->map.contains(id)) {
                addUniform(container, std::make_unique<StructuredUniform>(id, activeInfo));
            }

            container = dynamic_cast<Container*>(container->map.at(id));
        }

        if (path.leafIsArray) {
            addUniform(container, std::make_unique<PureArrayUniform>(path.leaf, activeInfo, addr));
        } else {
            addUniform(container, std::make_unique<SingleUniform>(path.leaf, activeInfo, addr));
        }
    }


}// namespace


UniformPath gl::parseUniformPath(const std::string& path) {

    // three.js r129 RePathPart: /(\w+)(\])?(\[|\.)?/g
    static const std::regex rex(R"(([\w\d_]+)(\])?(\[|\.)?)");

    const auto pathLength = path.size();
    UniformPath r;

    for (std::sregex_iterator it(path.cbegin(), path.cend(), rex), end; it != end; ++it) {

        const std::smatch& match = *it;

        // Where this part ends within the whole name (three.js: lastIndex).
        // The part's length alone equals that only for the first part, and
        // the bottom-level-array test below compares against the name's
        // length, so with the length a nested array such as "s.pts[0]" was
        // read as the struct "pts" holding a scalar named "0".
        const size_t matchEnd = match.position() + match.length();

        std::string id = match[1];
        const bool isIndex = match[2] == "]";
        const std::string subscript = match[3];

        if (isIndex) id = std::to_string(utils::parseInt(id) | 0);

        if (!match[3].matched || (subscript == "[" && matchEnd + 2 == pathLength)) {

            // bare name or "pure" bottom-level array "[0]" suffix
            r.leaf = std::move(id);
            r.leafIsArray = match[3].matched;
            break;
        }

        r.containers.emplace_back(std::move(id));
    }

    return r;
}


GLUniforms::GLUniforms(unsigned int program) {

    int n{};
    glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &n);

    for (int i = 0; i < n; ++i) {

        ActiveUniformInfo info(program, i);
        GLint addr = glGetUniformLocation(program, info.name.c_str());

        parseUniform(info, addr, dynamic_cast<Container*>(this));
    }

    const auto find = [this](std::string_view name) -> UniformObject* {
        const auto it = map.find(name);
        return it == map.end() ? nullptr : it->second;
    };
    modelViewMatrix_ = find("modelViewMatrix");
    normalMatrix_ = find("normalMatrix");
    modelMatrix_ = find("modelMatrix");
}

void GLUniforms::setObjectMatrices(const Matrix4& modelView, const Matrix3& normal, const Matrix4& model) {

    // one declared as something else takes the ordinary way in, which says so
    const auto set = [](UniformObject* uniform, const auto& matrix) {
        if (uniform && !uniform->setMatrix(matrix.elements)) uniform->setValue(matrix);
    };
    set(modelViewMatrix_, modelView);
    set(normalMatrix_, normal);
    set(modelMatrix_, model);
}

void GLUniforms::setValue(std::string_view name, const UniformValue& value, GLTextures* textures) {

    if (const auto it = map.find(name); it != map.end()) {

        it->second->setValue(value, textures);
    }
}

void GLUniforms::upload(std::vector<UniformObject*>& seq, UniformMap& values, GLTextures* textures) {

    for (const auto& u : seq) {

        Uniform& v = values.at(u->id);

        // Declared, value still to come (three.js `{ value: null }`): nothing
        // to load, and Uniform::value() on an empty optional is undefined.
        if (!v.hasValue()) continue;

        if (!v.needsUpdate || (v.needsUpdate && v.needsUpdate.value())) {

            u->setValue(v.value(), textures);
        }
    }
}

std::vector<UniformObject*> GLUniforms::seqWithValue(const std::vector<std::unique_ptr<UniformObject>>& seq, UniformMap& values) {

    std::vector<UniformObject*> r;

    for (const auto& u : seq) {

        if (values.contains(u->id)) r.emplace_back(u.get());
    }

    return r;
}
