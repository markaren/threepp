#ifndef THREEPP_VULKAN_MATERIALPARTS_HPP
#define THREEPP_VULKAN_MATERIALPARTS_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace threepp::vulkan {

    // Meshes with several materials. GLRenderer draws such a mesh once per
    // geometry group, with the material the group names. Everything in this
    // backend is per mesh with ONE material and ONE geometry (an entry, its
    // BLAS, its rows in the descriptor tables), so the mesh is drawn as
    // "parts": one mesh per material index, made and owned here, with the
    // triangles of the groups that name it in a geometry of its own. The scene
    // walks meet the parts as if they were the mesh's first children; the
    // scene graph is not touched.
    //
    // A part follows its mesh: transform, layers, fade, pose, instances and the
    // contents of the geometry's attributes, copied by sync().
    class MaterialParts {
    public:
        MaterialParts() = default;
        ~MaterialParts();
        MaterialParts(const MaterialParts&) = delete;
        MaterialParts& operator=(const MaterialParts&) = delete;

        [[nodiscard]] bool empty() const { return records_.empty(); }

        // The parts `mesh` has, or null if none were made for it.
        [[nodiscard]] const std::vector<Object3D*>* find(const Object3D& mesh) const;

        // Makes `mesh`'s parts, or brings them up to date with it. Returns
        // whether the list of parts, or a part's geometry, is another one than
        // before. No part for a group without a material, and none at all
        // without groups: GLRenderer draws nothing of those either.
        bool sync(Mesh& mesh);

        // Drops the parts of a mesh that is drawn as itself again.
        void forget(const Mesh& mesh);

        // For tables keyed by Object3D::id that the application fills (instance
        // and class ids, glow-only objects): the mesh a part belongs to, or
        // `id` itself when it is no part's.
        [[nodiscard]] unsigned int ownerId(unsigned int id) const {
            if (ownerOf_.empty()) return id;
            const auto it = ownerOf_.find(id);
            return it == ownerOf_.end() ? id : it->second;
        }

        // The scene as last walked holds these meshes with parts: the parts of
        // any other are dropped once it has been gone for some hundred frames
        // (it may be in a scene drawn in turn with this one).
        void retain(const std::unordered_set<const Object3D*>& present, uint64_t frame);
        void sweep(uint64_t frame);

    private:
        struct Attribute {
            const BufferAttribute* from = nullptr;// the mesh's; read while the geometry's attributesVersion stands
            std::shared_ptr<BufferAttribute> to;
        };
        struct Part {
            std::shared_ptr<Mesh> mesh;
            InstancedMesh* inst = nullptr;// `mesh`, typed
            SkinnedMesh* skin = nullptr;
            unsigned int materialIndex = 0;
            std::vector<uint32_t> verts;// the mesh's vertex each of the part's is a copy of
            std::vector<Attribute> attributes;
            unsigned int seenMatrix = 0, seenColor = 0, seenFade = 0;
            bool seenInstances = false;
        };
        struct Record {
            unsigned int meshId = 0;
            InstancedMesh* inst = nullptr;// the mesh, typed
            SkinnedMesh* skin = nullptr;
            std::weak_ptr<BufferGeometry> geometry;
            unsigned int geometryId = 0, attributesVersion = 0, indexVersion = 0;
            DrawRange range;
            std::vector<GeometryGroup> groups;
            std::vector<const Material*> materials;
            std::vector<unsigned int> versions;// of the mesh's attributes, in the order of Part::attributes
            std::vector<Part> parts;
            std::vector<Object3D*> list;
            uint64_t missingSince = 0;// frame it was first not in the scene (0: it is)
        };

        void build(Mesh& mesh, Record& rec, const std::shared_ptr<BufferGeometry>& geometry);
        void follow(Mesh& mesh, Record& rec, Part& part);
        static void followInstances(const InstancedMesh& from, Part& part);
        void drop(Record& rec);
        void dropPart(Part& part);

        std::unordered_map<const Object3D*, Record> records_;
        std::unordered_map<unsigned int, unsigned int> ownerOf_;
        size_t missing_ = 0;
        uint64_t sweptAt_ = 0;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_MATERIALPARTS_HPP
