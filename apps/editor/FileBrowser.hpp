// A minimal, first-party file dialog drawn with ImGui.
//
// The editor deliberately does not pull in a native-dialog library: one modal
// popup over std::filesystem covers open and save, filters by extension, and
// behaves identically on every platform threepp builds for.
//
// Usage:
//   browser.open("Open Scene", Mode::Open, startDir, {".json"});
//   if (browser.draw(scale)) { use(browser.result()); }

#ifndef THREEPP_EDITOR_FILEBROWSER_HPP
#define THREEPP_EDITOR_FILEBROWSER_HPP

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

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

        struct Entry {
            std::filesystem::path name;
            bool isDirectory;
        };

        // What the dialog lists for `directory`: its folders, then the files
        // whose extension is in `extensions` (every file when empty), each by
        // name. An entry that cannot be read is left out; `ec` is set when the
        // folder itself cannot be listed.
        [[nodiscard]] static std::vector<Entry> list(const std::filesystem::path& directory,
                                                     const std::vector<std::string>& extensions,
                                                     std::error_code& ec);

        // `extensions` are lower-case and include the dot (".json"). Empty means
        // "show every file". `defaultName` is UTF-8.
        void open(std::string title,
                  Mode mode,
                  const std::filesystem::path& startDirectory,
                  std::vector<std::string> extensions,
                  const std::string& defaultName = {});

        // Draws the modal when open. Returns true exactly once, on the frame the
        // user confirmed a path.
        bool draw(float scale);

        [[nodiscard]] bool isOpen() const { return open_; }

        // Valid on the frame draw() returned true.
        [[nodiscard]] const std::filesystem::path& result() const { return result_; }

        // The directory the browser is showing — worth persisting so the next
        // dialog of the same kind starts where the user left off.
        [[nodiscard]] const std::filesystem::path& directory() const { return directory_; }

        void close();

    private:
        void setDirectory(const std::filesystem::path& directory);
        void refresh();
        [[nodiscard]] bool matches(const std::filesystem::path& path) const;
        void confirm(const std::filesystem::path& path);

        bool open_ = false;
        bool justOpened_ = false;
        bool confirmed_ = false;
        Mode mode_ = Mode::Open;
        std::string title_ = "Select File";
        std::filesystem::path directory_;
        std::filesystem::path result_;
        // A Save onto a file that exists, waiting for the user to replace it.
        std::filesystem::path overwrite_;
        std::vector<std::string> extensions_;
        std::vector<Entry> entries_;
        std::string error_;
        int selected_ = -1;
        char nameBuffer_[512]{};
        char pathBuffer_[1024]{};
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_FILEBROWSER_HPP
