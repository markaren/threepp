// Several objects moved as one, by a gizmo that stands on one of them.
//
// The gizmo drives the pivot and knows nothing of the others. follow() gives
// them the same change about the pivot's origin, always worked out from where
// they stood at begin(): nothing accumulates over a long drag, and a drag that
// comes back to where it started leaves them where they were.

#ifndef THREEPP_EDITOR_GROUPTRANSFORM_HPP
#define THREEPP_EDITOR_GROUPTRANSFORM_HPP

#include "threepp/extras/editor/EditorCommands.hpp"

#include "threepp/math/Matrix4.hpp"

#include <memory>
#include <string>
#include <vector>

namespace threepp::editor {

    class GroupTransform {

    public:
        // `objects` are those to move, none of them inside another (topLevel()).
        // The pivot moves whether it is among them or not.
        void begin(Object3D& pivot, const std::vector<Object3D*>& objects);

        // After the pivot's position, quaternion or scale has been changed.
        //
        // A move and a rotation are exact. So is a scaling by one factor. One
        // along single axes takes the distances along the pivot's axes and each
        // object along its own: for an object that is turned another way than
        // the pivot it would otherwise be a shear, which position, rotation and
        // scale cannot express.
        void follow();

        // The change since begin() as one undo step called `label`, or nullptr
        // when nothing has moved. It has been applied already: CommandStack::push().
        [[nodiscard]] std::unique_ptr<Command> end(const std::string& label);

        // Lets go of the objects and leaves them as they are.
        void cancel() { members_.clear(); pivot_ = nullptr; }

        [[nodiscard]] bool active() const { return pivot_ != nullptr; }

    private:
        struct Member {
            Object3D* object;
            SetTransformCommand::Trs before;
            // From the space of its parent to the pivot's parent's and back. Not
            // used between siblings, whose numbers then stay exact.
            bool sibling;
            Matrix4 toPivot, fromPivot;
        };

        Object3D* pivot_ = nullptr;
        SetTransformCommand::Trs pivotBefore_;
        std::vector<Member> members_;// without the pivot
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_GROUPTRANSFORM_HPP
