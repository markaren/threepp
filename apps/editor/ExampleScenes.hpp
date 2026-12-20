// The scenes the editor ships with, compiled into the binary.
//
// File ▸ Open Example lists these. They are in the binary for the reason
// ViewportMarkers.cpp embeds its SVG: the editor does not depend on locating
// asset files at runtime. Opening one yields an UNTITLED document, so the first
// Save asks where to put it and nothing can overwrite a shipped example in place.
//
// This header is separate from the app so that a headless test opens the same
// scenes the menu does, without linking it.

#ifndef THREEPP_EDITOR_EXAMPLESCENES_HPP
#define THREEPP_EDITOR_EXAMPLESCENES_HPP

#include <string>
#include <string_view>
#include <vector>

namespace threepp::editor {

    class SceneDocument;

}

namespace threepp::editor::examples {

    struct Example {
        // Stable identity: the menu label may be reworded, this may not. Also
        // what `threepp_editor --example=<slug>` takes.
        std::string_view slug;
        std::string_view label;
        // One line for the console, saying what the scene is for.
        std::string_view summary;
    };

    // Every shipped example, in menu order.
    [[nodiscard]] const std::vector<Example>& all();

    // nullptr when nothing ships under that slug.
    [[nodiscard]] const Example* find(std::string_view slug);

    // Opens it in `document`: untitled and without unsaved changes. False, with
    // `error` set and the document as it was, for an unknown slug.
    bool open(std::string_view slug, SceneDocument& document, std::string* error = nullptr);

}// namespace threepp::editor::examples

#endif//THREEPP_EDITOR_EXAMPLESCENES_HPP
