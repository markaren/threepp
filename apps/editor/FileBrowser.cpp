#include "FileBrowser.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/FileDialog.hpp"

using namespace threepp;
using namespace threepp::editor;

std::string threepp::editor::toUtf8(const std::filesystem::path& path) {
    return ui::FileDialog::utf8(path);
}

std::filesystem::path threepp::editor::fromUtf8(const std::string& text) {
    return ui::FileDialog::fromUtf8(text);
}

void FileBrowser::open(std::string title,
                       Mode mode,
                       const std::filesystem::path& startDirectory,
                       std::vector<std::string> extensions,
                       const std::string& defaultName) {

    if (!document_) return;
    close();// one at a time, as there was one browser
    chosen_ = false;

    ui::FileDialog::Options options;
    options.mode = mode == Mode::Save ? ui::FileDialog::Mode::Save : ui::FileDialog::Mode::Open;
    options.folder = startDirectory;
    options.extensions = std::move(extensions);
    options.name = defaultName;
    auto& dialog = ui::FileDialog::open(*document_, std::move(title), std::move(options), [this](const std::filesystem::path& file) {
        result_ = file;
        directory_ = file.parent_path();
        chosen_ = true;
    });
    dialog_ = dialog.weak_from_this();
}

bool FileBrowser::draw(float) {
    if (!chosen_) return false;
    chosen_ = false;
    return true;
}

void FileBrowser::close() {
    if (const auto dialog = std::dynamic_pointer_cast<ui::Dialog>(dialog_.lock())) dialog->close();
    dialog_.reset();
}
