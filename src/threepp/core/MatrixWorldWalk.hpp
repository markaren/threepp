// Object3D::updateMatrixWorld() of a whole scene, from a list of its nodes.
//
// At a node that did not move the update is one compare, but what it compares
// is spread over nine cache lines, and the recursion learns where a node lies
// only when it gets there. A scene of 6,000 nodes, more than the cache holds
// beside the rest of a frame, waited for memory line by line: 0.8 ms a frame.
// The list says ahead where the next nodes lie, and their lines are on the way
// while this one is compared.
//
// What comes out is updateMatrixWorld()'s own: the same step at each node
// (Object3D::updateOwnMatrixWorld), in the same order. A node whose type has
// its own updateMatrixWorld has that called, and goes over its children itself.

#ifndef THREEPP_MATRIXWORLDWALK_HPP
#define THREEPP_MATRIXWORLDWALK_HPP

#include "threepp/core/Object3D.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace threepp {

    class MatrixWorldWalk {

    public:
        // root.updateMatrixWorld(). The list is made once nothing was added or
        // removed below `root` between two calls, and kept until something is
        // (Object3D::structureVersion): a scene that changes every frame is
        // updated by the recursion, and pays for no list.
        void update(Object3D& root);

    private:
        struct Node {
            Object3D* object = nullptr;
            uint32_t parent = 0;// its place in the list
            bool own = false;   // its type has an updateMatrixWorld of its own (its children are not listed)
        };

        void list(Object3D& object, uint32_t parent);
        void finish(uint32_t at);

        std::vector<Node> nodes_;
        std::vector<uint8_t> follow_;// per node, this update: its children's matrixWorld is to be written
        const Object3D* root_ = nullptr;
        unsigned int rootId_ = 0;
        uint64_t version_ = 0;
    };

    inline void Object3D::composeOwnMatrix() {

        // Early-out when nothing moved since the last compose. matrixAutoUpdate
        // recomposes EVERY object EVERY frame, so a large static scene paid
        // thousands of composes plus the cascading world multiplies (the compose
        // unconditionally raised matrixWorldNeedsUpdate) — several ms/frame of
        // pure CPU on scenes like Bistro. Comparing the source values keeps the
        // three.js polling contract bit-identical: mutations to position/
        // rotation/quaternion/scale are picked up on the very next frame with no
        // user-side notification; comparing the composed matrix bytes too means a
        // direct user write to `matrix` while matrixAutoUpdate is on still gets
        // clobbered by the recompose, exactly as before. (NaN compares unequal,
        // so degenerate values safely fall through to the recompose.)
        const std::array<float, 10> pqs{position.x, position.y, position.z,
                                        quaternion.x, quaternion.y, quaternion.z, quaternion.w,
                                        scale.x, scale.y, scale.z};
        if (composedValid_ && pqs == composedPqs_ &&
            std::memcmp(matrix->elements.data(), composedMatrix_.data(), sizeof(composedMatrix_)) == 0) {
            return;// unchanged — matrixWorldNeedsUpdate stays as-is, subtree multiply skipped
        }

        this->matrix->compose(this->position, this->quaternion, this->scale);

        composedPqs_ = pqs;
        std::memcpy(composedMatrix_.data(), matrix->elements.data(), sizeof(composedMatrix_));
        composedValid_ = true;

        this->matrixWorldNeedsUpdate = true;
    }

    inline bool Object3D::updateOwnMatrixWorld(bool force) {

        if (this->matrixAutoUpdate) {

            this->composeOwnMatrix();

        } else if (!composedValid_ ||
                   std::memcmp(matrix->elements.data(), composedMatrix_.data(), sizeof(composedMatrix_)) != 0) {

            // matrixAutoUpdate == false means `matrix` is driven externally:
            // it may alias another object's matrixWorld, loaders bake static transforms, users write it directly.
            // These writes used to propagate only because the unconditional
            // every-frame compose at the scene root force-cascaded the world
            // multiply to every descendant; with updateMatrix()'s early-out that
            // cascade is gone, so poll the matrix bytes here instead. Mutations
            // still show up on the very next frame, unchanged matrices still skip
            // the multiply.
            std::memcpy(composedMatrix_.data(), matrix->elements.data(), sizeof(composedMatrix_));
            // Poison the PQS snapshot: if matrixAutoUpdate is re-enabled, the
            // external matrix must be clobbered by a recompose (NaN never
            // compares equal, so updateMatrix() cannot early-out on it).
            composedPqs_.fill(std::numeric_limits<float>::quiet_NaN());
            composedValid_ = true;

            this->matrixWorldNeedsUpdate = true;
        }

        if (!this->matrixWorldNeedsUpdate && !force) return false;

        if (!this->parent) {

            this->matrixWorld->copy(*this->matrix);

        } else {

            this->matrixWorld->multiplyMatrices(*this->parent->matrixWorld, *this->matrix);
        }

        this->matrixWorldNeedsUpdate = false;

        return true;
    }

}// namespace threepp

#endif//THREEPP_MATRIXWORLDWALK_HPP
