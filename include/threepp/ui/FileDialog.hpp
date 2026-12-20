// Folders and files to choose one from, to open or to save:
//
//   ui::FileDialog::open(ui, "Load preset", {.extensions = {".json"}},
//                        [&](const std::filesystem::path& file) { load(file); });
//   ui::FileDialog::open(ui, "Save preset", {.mode = ui::FileDialog::Mode::Save, .extensions = {".json"}, .name = "alpine"},
//                        [&](const std::filesystem::path& file) { save(file); });
//
// The folders of the path are along the top, each a button to go back to. A double click
// or Enter goes into a folder or takes a file, and so does a name or a path typed below.
// Saving over a file that is there asks first. Escape and Cancel close it and call nothing.
#ifndef THREEPP_UI_FILEDIALOG_HPP
#define THREEPP_UI_FILEDIALOG_HPP

#include "threepp/ui/Menu.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace threepp::ui {

    class Select;
    class Svg;
    class Table;
    class TextField;

    // A Dialog of type "panel" with the class "ui-file-dialog".
    class FileDialog: public Dialog {

    public:
        enum class Mode {
            Open,
            Save
        };

        struct Options {
            Mode mode{Mode::Open};
            // Where it starts. Empty: where the last one in this program was left, else the
            // working directory. A file in it: that folder, with the file chosen.
            std::filesystem::path folder;
            // ".json", ".glb": the files that are shown, and what a name saved without one
            // gets (the first). Empty: every file.
            std::vector<std::string> extensions;
            // The name to begin with, in UTF-8.
            std::string name;
            // Also what begins with a dot.
            bool hidden{false};
        };

        struct Entry {
            std::filesystem::path name;
            bool folder{false};
            std::uintmax_t size{0};
            std::filesystem::file_time_type modified{};
        };

        FileDialog(std::string title, Options options, std::function<void(const std::filesystem::path&)> chosen);

        // Made and opened on `document`.
        static FileDialog& open(Document& document, std::string title, Options options,
                                std::function<void(const std::filesystem::path&)> chosen);

        // Shows what is in another folder.
        void show(const std::filesystem::path& folder);
        [[nodiscard]] const std::filesystem::path& folder() const { return folder_; }
        // What is shown, in the order it was read: folders, then files.
        [[nodiscard]] const std::vector<Entry>& entries() const { return entries_; }
        [[nodiscard]] Mode mode() const { return options_.mode; }

        // What Enter and the Open or Save button do: into the folder that is named or
        // chosen, or done with the file.
        void accept();

        [[nodiscard]] Table& table() { return *table_; }
        [[nodiscard]] TextField& nameField() { return *name_; }

        void handle(InputEvent& event) override;

        // The folders in `folder`, then the files with one of `extensions` (all when it is
        // empty), each in the order of their names, "2" before "10". `error` says why a
        // folder cannot be read; a file that cannot be is left out.
        [[nodiscard]] static std::vector<Entry> list(const std::filesystem::path& folder, const std::vector<std::string>& extensions,
                                                     bool hidden, std::error_code& error);

        // A path as UTF-8 text, and back: what the interface shows and what is typed in it.
        [[nodiscard]] static std::string utf8(const std::filesystem::path& path);
        [[nodiscard]] static std::filesystem::path fromUtf8(const std::string& text);

    private:
        Options options_;
        std::function<void(const std::filesystem::path&)> chosen_;
        std::filesystem::path folder_;
        std::vector<Entry> entries_;
        bool all_{false};// every file, whatever the extensions

        Element* crumbs_;
        Table* table_;
        TextField* name_;
        Label* note_;
        Select* filter_{nullptr};
        std::shared_ptr<Svg> folderIcon_, fileIcon_;

        // The folders of the path along the top, and what is in the folder.
        void path();
        void fill();
        void up();
        // A file named or chosen: for Save, asked about first when it is there.
        void take(std::filesystem::path file);
        void done(const std::filesystem::path& file);
        void say(const std::string& text);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_FILEDIALOG_HPP
