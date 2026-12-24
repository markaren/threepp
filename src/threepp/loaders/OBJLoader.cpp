
#include "threepp/loaders/OBJLoader.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/loaders/MTLLoader.hpp"
#include "threepp/loaders/NumberText.hpp"
#include "threepp/materials/materials.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <map>
#include "threepp/utils/Log.hpp"
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {
    constinit threepp::log::Category kLog{"loader.obj"};
}

using namespace threepp;

namespace {

    // A file has a line or more per vertex and per triangle, so `v` and `f` lines
    // are read as views into the file's text: no stream and no string per field.

    // The helpers run once or more per character or field, and are marked inline
    // so that a build that inlines nothing else (/Ob1) inlines them.

    // What std::isspace takes in the "C" locale: space, \t \n \v \f \r.
    constexpr bool isSpace(char c) {
        return c == ' ' || (c >= '\t' && c <= '\r');
    }

    constexpr bool isSpaceOrTab(char c) {
        return c == ' ' || c == '\t';
    }

    inline std::string_view trimmed(std::string_view s) {
        while (!s.empty() && isSpace(s.front())) s.remove_prefix(1);
        while (!s.empty() && isSpace(s.back())) s.remove_suffix(1);
        return s;
    }

    // Takes the next field off `rest`, whose fields are separated by runs of what
    // `isSeparator` takes. Empty when there is none left.
    template<bool (*isSeparator)(char)>
    inline std::string_view nextField(std::string_view& rest) {
        size_t begin = 0;
        while (begin < rest.size() && isSeparator(rest[begin])) ++begin;
        size_t end = begin;
        while (end < rest.size() && !isSeparator(rest[end])) ++end;
        const auto field = rest.substr(begin, end - begin);
        rest.remove_prefix(end);
        return field;
    }

    // A face vertex: "v", "v/vt", "v//vn" or "v/vt/vn". A part that is not there
    // is empty.
    struct FaceVertex {
        std::string_view v, vt, vn;
    };

    inline FaceVertex splitFaceVertex(std::string_view token) {
        const auto takePart = [&token] {
            const auto slash = token.find('/');
            const auto part = token.substr(0, slash);
            token.remove_prefix(slash == std::string_view::npos ? token.size() : slash + 1);
            return part;
        };
        FaceVertex vertex;
        vertex.v = takePart();
        vertex.vt = takePart();
        vertex.vn = takePart();
        return vertex;
    }

    // 0, which no element has, for a token that is not a number.
    inline int parseIndex(std::string_view token) {
        int value{};
        std::from_chars(token.data(), token.data() + token.size(), value);
        return value;
    }

    // What from_chars does not take: a number with a leading '+' or out of a
    // float's range, or no number, which reads as 0. Apart from the fast path,
    // which is inlined.
    float unusualCoordinate(std::string_view token, bool& unreadable) {
        float value{};
        if (!detail::parseNumber(token, value)) unreadable = true;
        return value;
    }

    inline float parseCoordinate(std::string_view token, bool& unreadable) {
#if defined(__cpp_lib_to_chars)// libc++ lacks float from_chars (see ColladaLoader.cpp)
        float value{};
        if (std::from_chars(token.data(), token.data() + token.size(), value).ec == std::errc()) return value;
#endif
        return unusualCoordinate(token, unreadable);
    }

    // std::getline over a file read in large blocks: a line is a view into the
    // block, good until the next call. A UTF-8 byte order mark is passed over.
    class LineReader {

    public:
        explicit LineReader(const std::filesystem::path& path): in_(path, std::ios::binary) {
            std::array<char, 3> mark{};
            in_.read(mark.data(), mark.size());
            if (std::string_view(mark.data(), mark.size()) != "\xEF\xBB\xBF") {
                in_.clear();
                in_.seekg(0);
            }
        }

        bool next(std::string_view& line) {
            for (;;) {
                if (const auto end = buffer_.find('\n', pos_); end != std::string::npos) {
                    line = std::string_view(buffer_).substr(pos_, end - pos_);
                    pos_ = end + 1;
                    return true;
                }

                // No whole line left: drop the ones handed out and read on.
                buffer_.erase(0, pos_);
                pos_ = 0;
                const auto kept = buffer_.size();
                buffer_.resize(kept + blockSize);
                in_.read(buffer_.data() + kept, blockSize);
                buffer_.resize(kept + static_cast<size_t>(in_.gcount()));

                if (in_.gcount() == 0) {// the end; the last line may have no '\n'
                    if (buffer_.empty()) return false;
                    line = buffer_;
                    pos_ = buffer_.size();
                    return true;
                }
            }
        }

    private:
        static constexpr size_t blockSize = 1 << 16;

        std::ifstream in_;
        std::string buffer_;
        size_t pos_ = 0;
    };

    // Resolve an OBJ face index into a flat offset into a tightly-packed array
    // of `stride` floats per element.
    //
    // OBJ indices are 1-based, and negative values are relative to the end
    // (-1 = last element declared so far). Both forms come straight out of the
    // file, so both must be range-checked: a truncated or hand-edited .obj can
    // easily name element 999999 of a 3-element array, and the callers index
    // with operator[]. Returns nullopt for anything that does not address a
    // real element (including 0, which is never a valid OBJ index) so the
    // caller can drop the face instead of reading out of bounds.
    std::optional<size_t> resolveIndex(std::string_view value, size_t arraySize, size_t stride) {

        const int index = parseIndex(value);
        if (index == 0) return std::nullopt;

        const auto count = static_cast<long long>(arraySize / stride);
        const long long i = index > 0 ? index - 1 : count + index;

        if (i < 0 || i >= count) return std::nullopt;

        return static_cast<size_t>(i) * stride;
    }

    std::optional<size_t> parseVertexOrNormalIndex(std::string_view value, size_t len) {
        return resolveIndex(value, len, 3);
    }

    std::optional<size_t> parseUvIndex(std::string_view value, size_t len) {
        return resolveIndex(value, len, 2);
    }

    struct OBJGeometry {
        std::string type;
        std::vector<float> vertices;
        std::vector<float> normals;
        std::vector<float> colors;
        std::vector<float> uvs;
    };

    struct OBJMaterial {
        std::optional<size_t> index;
        std::string name;
        std::string mtlib;
        bool smooth = false;
        int groupStart = 0;
        int groupEnd = -1;
        int groupCount = -1;
        bool inherited = false;
    };

    struct OBJObject {
        std::string name;
        bool fromDeclaration;

        bool smooth = false;

        OBJGeometry geometry;
        std::vector<std::shared_ptr<OBJMaterial>> materials;

        OBJObject(std::string name, bool fromDeclaration, bool smooth)
            : name(std::move(name)),
              fromDeclaration(fromDeclaration),
              smooth(smooth) {}

        std::shared_ptr<OBJMaterial> currentMaterial() {
            if (materials.empty()) return nullptr;
            return materials.back();
        }

        std::shared_ptr<OBJMaterial> startMaterial(const std::string& mname, const std::vector<std::string>& libraries) {

            auto previous = finalize(false);

            if (previous) {
                if (previous->inherited || previous->groupCount <= 0) {
                    materials.erase(materials.begin() + static_cast<int>(previous->index.value()));
                }
            }

            auto material = std::make_shared<OBJMaterial>();
            material->index = materials.size();
            material->name = mname;
            material->mtlib = !libraries.empty() ? libraries.back() : "",
            material->smooth = previous ? previous->smooth : smooth,
            material->groupStart = previous ? previous->groupEnd : 0,
            material->groupCount = -1,
            material->groupEnd = -1,
            material->inherited = false;

            materials.emplace_back(material);

            return materials.back();
        }

        std::shared_ptr<OBJMaterial> finalize(bool end) {
            auto lastMultiMaterial = currentMaterial();
            if (lastMultiMaterial && lastMultiMaterial->groupEnd == -1) {

                lastMultiMaterial->groupEnd = static_cast<int>(geometry.vertices.size()) / 3;
                lastMultiMaterial->groupCount = lastMultiMaterial->groupEnd - lastMultiMaterial->groupStart;
                lastMultiMaterial->inherited = false;
            }

            if (end && !materials.empty()) {
                for (int mi = static_cast<int>(materials.size()) - 1; mi >= 0; --mi) {
                    if (materials.at(mi)->groupCount <= 0) {
                        materials.erase(materials.begin() + mi);
                    }
                }
            }

            if (end && materials.empty()) {
                auto m = std::make_shared<OBJMaterial>();
                m->name = "";
                m->smooth = smooth;
                materials.emplace_back(m);
            }

            return lastMultiMaterial;
        }
    };


    class ParserState {

    public:
        std::shared_ptr<OBJObject> object;
        std::vector<std::shared_ptr<OBJObject>> objects;

        std::vector<float> vertices;
        std::vector<float> normals;
        std::vector<float> colors;
        std::vector<float> uvs;

        std::vector<std::string> materialLibraries;

        // Faces/points dropped because an index did not address a declared
        // element. Reported once after parsing rather than per occurrence — a
        // broken file tends to repeat the same mistake on every line.
        size_t badIndexCount = 0;

        ParserState() {
            startObject("", false);
        }

        // fromDeclaration: an `o` or `g` line of the file names it. The object there is before the first of
        // them has no name of its own and takes that one's.
        void startObject(const std::string& name, bool fromDeclaration) {

            if (object) {
                if (!object->fromDeclaration) {
                    object->name = name;
                    object->fromDeclaration = fromDeclaration;
                    return;
                }
            }

            // The material and the smoothing hold until the next `usemtl` and `s`.
            std::shared_ptr<OBJMaterial> previousMaterial;
            bool smooth = true;
            if (object) {
                previousMaterial = object->currentMaterial();
                smooth = object->smooth;
                object->finalize(true);
            }

            object = std::make_shared<OBJObject>(name, fromDeclaration, smooth);
            if (previousMaterial && !previousMaterial->name.empty()) {

                auto declared = std::make_shared<OBJMaterial>(*previousMaterial);
                declared->index = 0;
                declared->groupStart = 0;
                declared->groupEnd = -1;
                declared->groupCount = -1;
                declared->inherited = true;
                object->materials.emplace_back(declared);
            }

            objects.emplace_back(object);
        }

        void finalize() const {
            object->finalize(true);
        }

        void addVertex(size_t a, size_t b, size_t c) {

            auto& src = vertices;
            auto& dst = object->geometry.vertices;

            dst.insert(dst.end(), {src[a + 0], src[a + 1], src[a + 2],
                                   src[b + 0], src[b + 1], src[b + 2],
                                   src[c + 0], src[c + 1], src[c + 2]});
        }

        void addVertexPointOrLine(size_t a) {

            auto& src = vertices;
            auto& dst = object->geometry.vertices;

            dst.insert(dst.end(), {src[a + 0], src[a + 1], src[a + 2]});

            // Colours are index-parallel with the vertices (see the `v` parse).
            if (a + 2 < colors.size()) {
                object->geometry.colors.insert(object->geometry.colors.end(),
                                               {colors[a + 0], colors[a + 1], colors[a + 2]});
            }
        }

        void addNormal(size_t a, size_t b, size_t c) {

            auto& src = normals;
            auto& dst = object->geometry.normals;

            dst.insert(dst.end(), {src[a + 0], src[a + 1], src[a + 2],
                                   src[b + 0], src[b + 1], src[b + 2],
                                   src[c + 0], src[c + 1], src[c + 2]});
        }

        void addColor(size_t a, size_t b, size_t c) {

            auto& src = colors;
            auto& dst = object->geometry.colors;

            dst.insert(dst.end(), {src[a + 0], src[a + 1], src[a + 2],
                                   src[b + 0], src[b + 1], src[b + 2],
                                   src[c + 0], src[c + 1], src[c + 2]});
        }

        void addUv(size_t a, size_t b, size_t c) {

            auto& src = uvs;
            auto& dst = object->geometry.uvs;

            dst.insert(dst.end(), {src[a + 0], src[a + 1],
                                   src[b + 0], src[b + 1],
                                   src[c + 0], src[c + 1]});
        }

        void addUvLine(size_t a) {

            auto& src = uvs;
            auto& dst = object->geometry.uvs;

            dst.insert(dst.end(), {src[a + 0], src[a + 1]});
        }

        void addFace(const FaceVertex& first, const FaceVertex& second, const FaceVertex& third) {

            const auto [a, ua, na] = first;
            const auto [b, ub, nb] = second;
            const auto [c, uc, nc] = third;

            // Resolve EVERY index before appending anything. The per-vertex
            // arrays (vertices/uvs/normals/colors) are written in parallel, so
            // emitting a vertex and then bailing on a bad uv would leave them
            // permanently out of step. A face with any unresolvable index is
            // dropped whole instead.
            const auto vLen = vertices.size();
            const auto ia = parseVertexOrNormalIndex(a, vLen);
            const auto ib = parseVertexOrNormalIndex(b, vLen);
            const auto ic = parseVertexOrNormalIndex(c, vLen);
            if (!ia || !ib || !ic) {
                ++badIndexCount;
                return;
            }

            std::optional<size_t> ta, tb, tc;
            if (!ua.empty() && !ub.empty() && !uc.empty()) {
                const auto uvLen = uvs.size();
                ta = parseUvIndex(ua, uvLen);
                tb = parseUvIndex(ub, uvLen);
                tc = parseUvIndex(uc, uvLen);
                if (!ta || !tb || !tc) {
                    ++badIndexCount;
                    return;
                }
            }

            std::optional<size_t> nia, nib, nic;
            if (!na.empty() && !nb.empty() && !nc.empty()) {
                const auto nLen = normals.size();
                nia = parseVertexOrNormalIndex(na, nLen);
                nib = (na == nb) ? nia : parseVertexOrNormalIndex(nb, nLen);
                nic = (na == nc) ? nia : parseVertexOrNormalIndex(nc, nLen);
                if (!nia || !nib || !nic) {
                    ++badIndexCount;
                    return;
                }
            }

            // Vertex colors come from a 6-float `v` line, so they are addressed
            // by the VERTEX index at stride 3 — not by whatever ia/ib/ic held
            // after the uv block above reassigned them at stride 2.
            std::optional<size_t> ca, cb, cc;
            if (!colors.empty()) {
                const auto cLen = colors.size();
                ca = resolveIndex(a, cLen, 3);
                cb = resolveIndex(b, cLen, 3);
                cc = resolveIndex(c, cLen, 3);
                if (!ca || !cb || !cc) {
                    ++badIndexCount;
                    return;
                }
            }

            addVertex(*ia, *ib, *ic);
            if (ta) addUv(*ta, *tb, *tc);
            if (nia) addNormal(*nia, *nib, *nic);
            if (ca) addColor(*ca, *cb, *cc);
        }

        void addPointGeometry(const std::vector<std::string_view>& verts) {

            object->geometry.type = "Points";

            // Indices address the accumulated vertex array, not this line's
            // token list — `verts.size()` here silently mis-resolved every
            // negative (relative) index.
            const auto vLen = vertices.size();

            for (const auto& v : verts) {
                if (const auto i = parseVertexOrNormalIndex(v, vLen)) {
                    addVertexPointOrLine(*i);
                } else {
                    ++badIndexCount;
                }
            }
        }

        // A polyline. The object becomes a LineSegments below, so every
        // consecutive pair of vertices is emitted as one segment. (three.js
        // pushes the bare vertex run, which LineSegments then pairs up wrongly
        // for anything longer than two vertices.) Texture coordinates travel
        // with the vertices only when every vertex of the record has one.
        void addLineGeometry(const std::vector<std::string_view>& verts, const std::vector<std::string_view>& uvTokens) {

            object->geometry.type = "Line";

            const auto vLen = vertices.size();
            const auto uvLen = uvs.size();

            // Resolve everything first, so a record with one bad index is
            // dropped whole instead of leaving half a segment behind.
            std::vector<size_t> vi;
            vi.reserve(verts.size());
            for (const auto& v : verts) {
                if (const auto i = parseVertexOrNormalIndex(v, vLen)) {
                    vi.push_back(*i);
                } else {
                    ++badIndexCount;
                    return;
                }
            }
            std::vector<size_t> ti;
            if (!uvTokens.empty() && uvTokens.size() == verts.size()) {
                ti.reserve(uvTokens.size());
                for (const auto& t : uvTokens) {
                    if (const auto i = parseUvIndex(t, uvLen)) {
                        ti.push_back(*i);
                    } else {
                        ++badIndexCount;
                        return;
                    }
                }
            }

            for (size_t k = 0; k + 1 < vi.size(); ++k) {
                addVertexPointOrLine(vi[k]);
                addVertexPointOrLine(vi[k + 1]);
                if (!ti.empty()) {
                    addUvLine(ti[k]);
                    addUvLine(ti[k + 1]);
                }
            }
        }
    };

}// namespace

struct OBJLoader::Impl {

    OBJLoader& scope;
    std::shared_ptr<MaterialCreator> materials;// from setMaterials; a file's own .mtl takes precedence for that load
    std::unordered_map<std::string, std::weak_ptr<Group>> cache_;

    explicit Impl(OBJLoader& scope): scope(scope) {}

    std::shared_ptr<Group> load(const std::filesystem::path& path, bool tryLoadMtl) {

        const auto cacheKey = path.string() + (tryLoadMtl ? ":mtl" : ":nomtl");

        if (scope.useCache && cache_.contains(cacheKey)) {

            if (auto cached = cache_.at(cacheKey); !cached.expired()) {
                return cached.lock()->clone<Group>();
            }
            cache_.erase(cacheKey);
        }

        if (!std::filesystem::exists(path)) {
            THREEPP_LOG(kLog, Error) << "Cannot load " << absolute(path).string() << ": the file does not exist";
            return nullptr;
        }

        LineReader reader(path);

        ParserState state;
        size_t shortLines = 0;

        std::vector<FaceVertex> face;// one `f` line's, kept for its capacity
        std::string joined;

        std::string_view line;
        while (reader.next(line)) {
            line = trimmed(line);

            if (line.empty()) continue;

            auto lineFirstChar = line.front();

            if (lineFirstChar == '#') continue;

            if (line.back() == '\\') {// goes on in the next line

                joined.clear();
                while (!line.empty() && line.back() == '\\') {
                    joined.append(line.substr(0, line.size() - 1)).push_back(' ');
                    if (!reader.next(line)) line = {};
                    line = trimmed(line);
                }
                joined.append(line);
                line = trimmed(joined);
                if (line.empty()) continue;
            }

            if (lineFirstChar == 'v') {

                // Fields are separated by any run of whitespace. Nothing is read
                // past the seventh: the keyword, x y z and r g b.
                std::array<std::string_view, 7> data;
                size_t fields = 0;
                for (auto rest = line; fields < data.size(); ++fields) {
                    data[fields] = nextField<isSpace>(rest);
                    if (data[fields].empty()) break;
                }
                // A component that is missing or is not a number reads as 0 (the
                // spec's default for a texture coordinate's v). The line is still
                // kept, because dropping it would shift every later index.
                bool unreadable = false;
                auto component = [&](size_t i) {
                    return i < fields ? parseCoordinate(data[i], unreadable) : 0.f;
                };

                if (data[0] == "v") {
                    if (fields < 4) ++shortLines;
                    state.vertices.insert(state.vertices.end(), {component(1), component(2), component(3)});

                    // `v x y z r g b`. Colours are kept index-parallel with the
                    // vertices: once one vertex has a colour, the vertices before
                    // it and any later vertex without one are white.
                    if (fields >= 7 && data[4].front() != '#' && data[5].front() != '#') {
                        state.colors.resize(state.vertices.size() - 3, 1.f);
                        state.colors.insert(state.colors.end(), {component(4), component(5), component(6)});
                    } else if (!state.colors.empty()) {
                        state.colors.insert(state.colors.end(), {1.f, 1.f, 1.f});
                    }
                } else if (data[0] == "vn") {
                    if (fields < 4) ++shortLines;
                    state.normals.insert(state.normals.end(), {component(1), component(2), component(3)});
                } else if (data[0] == "vt") {
                    if (fields < 2) ++shortLines;
                    state.uvs.insert(state.uvs.end(), {component(1), component(2)});
                }
                if (unreadable) ++shortLines;
            } else if (lineFirstChar == 'f') {

                // A face's fields are separated by any run of spaces or tabs.
                face.clear();
                for (auto rest = trimmed(line.substr(1));;) {
                    const auto token = nextField<isSpaceOrTab>(rest);
                    if (token.empty() || token.front() == '#') break;
                    face.push_back(splitFaceVertex(token));
                }

                // A face needs at least 3 vertices; skip malformed faces.
                if (face.size() < 3) continue;

                for (size_t j = 1; j + 1 < face.size(); ++j) {
                    state.addFace(face[0], face[j], face[j + 1]);
                }


            } else if (lineFirstChar == 'l') {

                // `l v1 v2 v3 ...` or `l v1/vt1 v2/vt2 ...`: a polyline.
                std::vector<std::string_view> lineVertices;
                std::vector<std::string_view> lineUvs;
                for (auto rest = line.substr(1);;) {
                    const auto token = nextField<isSpaceOrTab>(rest);
                    if (token.empty() || token.front() == '#') break;
                    const auto vertex = splitFaceVertex(token);
                    if (!vertex.v.empty()) lineVertices.push_back(vertex.v);
                    if (!vertex.vt.empty()) lineUvs.push_back(vertex.vt);
                }
                state.addLineGeometry(lineVertices, lineUvs);

            } else if (lineFirstChar == 'p') {

                std::vector<std::string_view> points;
                for (auto rest = line.substr(1);;) {
                    const auto token = nextField<isSpaceOrTab>(rest);
                    if (token.empty() || token.front() == '#') break;
                    points.push_back(token);
                }
                state.addPointGeometry(points);

            } else if (lineFirstChar == 's') {

                auto result = utils::split(std::string{line}, ' ');

                if (result.size() > 1) {

                    auto value = utils::trim(result[1]);
                    utils::toLowerInplace(value);
                    state.object->smooth = (value != "0" && value != "off");

                } else {

                    state.object->smooth = true;
                }

                auto material = state.object->currentMaterial();
                if (material) {
                    material->smooth = state.object->smooth;
                }

            } else if ((lineFirstChar == 'o' || lineFirstChar == 'g') && (line.size() == 1 || isSpace(line[1]))) {

                // `o name` or `g name`. A `g` alone is the default group, which has no name.
                state.startObject(std::string(trimmed(line.substr(1))), true);

            } else {
                const std::string statement{line};
                if (statement.find("usemtl ") != std::string::npos) {
                    state.object->startMaterial(utils::trim(statement.substr(7)), state.materialLibraries);
                    continue;
                }
                if (statement.find("mtllib ") != std::string::npos) {
                    state.materialLibraries.emplace_back(utils::trim(statement.substr(7)));
                    continue;
                }


                if (statement == "\\0") continue;

                THREEPP_LOG(kLog, Warn) << path.string() << ": the line '" << statement << "' is not understood and is skipped";
            }
        }

        state.finalize();

        if (shortLines > 0) {
            THREEPP_LOG(kLog, Warn) << path.string() << ": " << shortLines
                                    << " v, vn or vt lines have a number that is missing or cannot be read; it reads as 0";
        }

        if (state.badIndexCount > 0) {
            THREEPP_LOG(kLog, Warn) << path.string() << ": " << state.badIndexCount
                                 << " faces or points have out-of-range indices and are dropped";
        }

        // The libraries the file names with mtllib (beside the file), or its
        // <stem>.mtl when it names none; else the creator setMaterials gave.
        // Local to the load: assigning the member let one file's materials
        // outlive it, and the next .obj without an .mtl looked its names up in
        // them (ModelLoader keeps one thread_local OBJLoader for every .obj).
        std::unordered_map<std::string, std::shared_ptr<MaterialCreator>> libraries;
        std::shared_ptr<MaterialCreator> firstLibrary;
        if (tryLoadMtl) {
            auto loadLibrary = [](const std::filesystem::path& file) {
                auto creator = MTLLoader().load(absolute(file));
                creator->preload();
                return creator;
            };
            for (const auto& name : state.materialLibraries) {
                if (libraries.contains(name)) continue;
                const auto file = path.parent_path() / name;
                if (!std::filesystem::exists(file)) {
                    THREEPP_LOG(kLog, Warn) << path.string() << ": the material library '" << name << "' does not exist";
                    libraries[name] = nullptr;
                    continue;
                }
                libraries[name] = loadLibrary(file);
                if (!firstLibrary) firstLibrary = libraries[name];
            }
            if (state.materialLibraries.empty()) {
                const auto mtlFile = path.parent_path() / (path.stem().string() + ".mtl");
                if (std::filesystem::exists(mtlFile)) firstLibrary = loadLibrary(mtlFile);
            }
        }
        // A material comes from the library named last before its usemtl.
        const auto creatorFor = [&](const OBJMaterial& sourceMaterial) {
            if (const auto it = libraries.find(sourceMaterial.mtlib); it != libraries.end() && it->second) {
                return it->second;
            }
            return firstLibrary ? firstLibrary : materials;
        };
        // A creator hands every mesh that names a material the same instance, so
        // a mesh's vertex colours and flat shading go on a copy, one per state.
        std::map<std::tuple<const Material*, bool, bool>, std::shared_ptr<Material>> adjustedCopies;

        auto container = Group::create();

        for (const auto& object : state.objects) {

            auto& geometry = object->geometry;
            auto& materials = object->materials;
            bool isLine = geometry.type == "Line";
            bool isPoints = geometry.type == "Points";

            if (geometry.vertices.empty()) continue;

            auto bufferGeometry = BufferGeometry::create();

            // The parsed arrays are moved into the attributes, not copied.
            const auto positionFloats = geometry.vertices.size();
            bufferGeometry->setAttribute("position", FloatBufferAttribute::create(std::move(geometry.vertices), 3));

            if (!geometry.normals.empty() && geometry.normals.size() != positionFloats) {
                // Some of the object's faces named a normal and some did not. A
                // normal attribute shorter than position reads past its buffer.
                THREEPP_LOG(kLog, Warn) << "Object '" << object->name
                                        << "' has normals on only some of its faces; its normals are dropped";
                geometry.normals.clear();
            }

            if (!geometry.normals.empty()) {

                bufferGeometry->setAttribute("normal", FloatBufferAttribute::create(std::move(geometry.normals), 3));

            } else if (!isLine && !isPoints) {

                // The triangles are not indexed, so these are per-face normals.
                bufferGeometry->computeVertexNormals();
            }

            bool hasVertexColors = false;
            if (!geometry.colors.empty()) {

                if (geometry.colors.size() != positionFloats) {
                    // Colours began part way through this object's records. A
                    // color attribute shorter than position reads past its buffer.
                    THREEPP_LOG(kLog, Warn) << "Object '" << object->name
                                            << "' has colours on only some of its vertices; its colours are dropped";
                } else {
                    bufferGeometry->setAttribute("color", FloatBufferAttribute::create(std::move(geometry.colors), 3));
                    hasVertexColors = true;
                }
            }

            if (!geometry.uvs.empty()) {

                if (geometry.uvs.size() / 2 != positionFloats / 3) {
                    // Some records carried texture coordinates and some did not. A
                    // uv attribute shorter than position reads past its buffer.
                    THREEPP_LOG(kLog, Warn) << "Object '" << object->name
                                            << "' has a different number of uvs and vertices; its uvs are dropped";
                } else {
                    bufferGeometry->setAttribute("uv", FloatBufferAttribute::create(std::move(geometry.uvs), 2));
                }
            }

            std::vector<std::shared_ptr<Material>> createdMaterials;

            for (auto& sourceMaterial : materials) {

                std::shared_ptr<Material> material;
                bool shared = false;

                if (const auto creator = creatorFor(*sourceMaterial)) {
                    material = creator->create(sourceMaterial->name);
                    shared = material != nullptr;

                    if (isLine && material && !material->is<LineBasicMaterial>()) {

                        // The .mtl described a surface; lines need a line material.
                        auto lineMaterial = LineBasicMaterial::create();
                        lineMaterial->name = material->name;
                        if (const auto* c = material->as<MaterialWithColor>()) lineMaterial->color.copy(c->color);
                        material = lineMaterial;
                        shared = false;

                    } else if (isPoints && material && !material->is<PointsMaterial>()) {

                        auto pointsMaterial = PointsMaterial::create();
                        pointsMaterial->name = material->name;
                        pointsMaterial->size = 10;
                        pointsMaterial->sizeAttenuation = false;
                        if (const auto* c = material->as<MaterialWithColor>()) pointsMaterial->color.copy(c->color);
                        material = pointsMaterial;
                        shared = false;
                    }
                }

                if (!material) {

                    if (isLine) {
                        material = LineBasicMaterial::create();
                    } else if (isPoints) {
                        auto pointsMaterial = PointsMaterial::create();
                        pointsMaterial->size = 1;
                        pointsMaterial->sizeAttenuation = false;
                        material = std::move(pointsMaterial);
                    } else {
                        material = MeshPhongMaterial::create();
                    }

                    material->name = sourceMaterial->name;
                }

                const bool flatShading = !sourceMaterial->smooth;
                const auto* withFlatShading = material->as<MaterialWithFlatShading>();
                if (material->vertexColors != hasVertexColors ||
                    (withFlatShading && withFlatShading->flatShading != flatShading)) {

                    if (shared) {
                        auto& copy = adjustedCopies[{material.get(), hasVertexColors, flatShading}];
                        if (!copy) copy = material->clone();
                        material = copy;
                    }

                    material->vertexColors = hasVertexColors;
                    if (auto* f = material->as<MaterialWithFlatShading>()) f->flatShading = flatShading;
                }

                createdMaterials.emplace_back(material);
            }

            std::shared_ptr<Object3D> mesh;

            if (!createdMaterials.empty()) {

                for (unsigned mi = 0; mi < materials.size(); ++mi) {

                    auto& sourceMaterial = materials.at(mi);
                    bufferGeometry->addGroup(sourceMaterial->groupStart, sourceMaterial->groupCount, mi);
                }

                if (isLine) {
                    mesh = LineSegments::create(bufferGeometry, createdMaterials.front());
                } else if (isPoints) {
                    mesh = Points::create(bufferGeometry, createdMaterials.front());
                } else {
                    mesh = Mesh::create(bufferGeometry, createdMaterials);
                }

            } else {

                if (isLine) {
                    mesh = LineSegments::create(bufferGeometry, createdMaterials.front());
                } else if (isPoints) {
                    mesh = Points::create(bufferGeometry, createdMaterials.front());
                } else {
                    mesh = Mesh::create(bufferGeometry, createdMaterials.front());
                }
            }

            mesh->name = object->name;

            container->add(mesh);
        }

        if (scope.useCache) cache_[cacheKey] = container;

        return container;
    }
};

OBJLoader::OBJLoader()
    : pimpl_(std::make_unique<Impl>(*this)) {}

std::shared_ptr<Group> OBJLoader::load(const std::filesystem::path& path, bool tryLoadMtl) {

    return pimpl_->load(path, tryLoadMtl);
}

void OBJLoader::clearCache() {

    pimpl_->cache_.clear();
}

OBJLoader& OBJLoader::setMaterials(const std::shared_ptr<MaterialCreator>& materials) {

    pimpl_->materials = materials;

    return *this;
}

OBJLoader::~OBJLoader() = default;
