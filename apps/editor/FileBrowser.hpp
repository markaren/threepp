// The editor's file dialogs: threepp::ui::FileDialog in the editor's own threepp::ui
// document, drawn over the ImGui panels.
//
// Usage:
//   browser.open("Open Scene", Mode::Open, startDir, {".json"});
//   if (browser.draw(scale)) { use(browser.result()); }
//
// The dialog answers when the user does, between two frames; draw() hands the
// answer on at the place in the frame where the editor acts on it.
#ifndef THREEPP_EDITOR_FILEBROWSER_HPP
#define THREEPP_EDITOR_FILEBROWSER_HPP

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace threepp::ui {
    class Document;
    class Element;
}// namespace threepp::ui

namespace threepp::editor {

    // ImGui text is UTF-8, while path::string() narrows through the ANSI code
    // page on Windows (and throws for a name outside it). These convert at
    // that boundary.
    [[nodiscard]] std::string toUtf8(const std::filesystem::path& path);
    [[nodiscard]] std::filesystem::path fromUtf8(const std::string& text);

    class FileBrowser {

    public:
        enum class Mode {
            Open,
            Save
        };

        // Where the dialogs are opened: the editor's threepp::ui document.
        void setDocument(ui::Document& document) { document_ = &document; }

        // `extensions` are lower-case and include the dot (".json"). Empty means
        // "show every file". `defaultName` is UTF-8.
        void open(std::string title,
                  Mode mode,
                  const std::filesystem::path& startDirectory,
                  std::vector<std::string> extensions,
                  const std::string& defaultName = {});

        // True exactly once, on the frame after the user chose a path. `scale` is
        // not used: the document has its own.
        bool draw(float scale);

        // While the dialog, or the question about replacing a file, is up.
        [[nodiscard]] bool isOpen() const { return !dialog_.expired(); }

        // Valid on the frame draw() returned true.
        [[nodiscard]] const std::filesystem::path& result() const { return result_; }
        // The folder of the path chosen — worth persisting so the next dialog of the
        // same kind starts where the user left off.
        [[nodiscard]] const std::filesystem::path& directory() const { return directory_; }

        void close();

    private:
        ui::Document* document_ = nullptr;
        std::weak_ptr<ui::Element> dialog_;
        bool chosen_ = false;
        std::filesystem::path directory_;
        std::filesystem::path result_;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_FILEBROWSER_HPP
