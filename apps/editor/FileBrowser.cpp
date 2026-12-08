
#include "FileBrowser.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <imgui.h>

#ifdef __EMSCRIPTEN__
#include "WebFiles.hpp"
#endif

#include <algorithm>
#include <cstring>

using namespace threepp::editor;

namespace {

    void copyInto(char* buffer, std::size_t size, const std::string& text) {

        auto n = std::min(text.size(), size - 1);
        // Never cut a UTF-8 sequence in half: the rest would not decode.
        while (n > 0 && n < text.size() && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
        std::memcpy(buffer, text.data(), n);
        buffer[n] = '\0';
    }

    bool matchesAny(const std::filesystem::path& path, const std::vector<std::string>& extensions) {

        if (extensions.empty()) return true;
        const auto extension = threepp::utils::toLower(toUtf8(path.extension()));
        return std::find(extensions.begin(), extensions.end(), extension) != extensions.end();
    }

}// namespace

std::string threepp::editor::toUtf8(const std::filesystem::path& path) {

    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

std::filesystem::path threepp::editor::fromUtf8(const std::string& text) {

    return std::u8string(text.begin(), text.end());
}

std::vector<FileBrowser::Entry> FileBrowser::list(const std::filesystem::path& directory,
                                                  const std::vector<std::string>& extensions,
                                                  std::error_code& ec) {

    std::vector<Entry> entries;
    std::filesystem::directory_iterator it(directory, ec);
    if (ec) return entries;

    // increment(ec) rather than a range-for, whose ++ throws.
    for (std::error_code stepEc; it != std::filesystem::directory_iterator(); it.increment(stepEc)) {
        if (stepEc) break;
        try {
            std::error_code entryEc;
            const bool isDirectory = it->is_directory(entryEc);
            if (entryEc) continue;
            if (!isDirectory && !matchesAny(it->path(), extensions)) continue;
            entries.push_back({it->path().filename(), isDirectory});
        } catch (const std::exception&) {
            // One entry the platform cannot describe costs that entry, not the listing.
        }
    }

    // Directories first, then files, each alphabetically — the ordering every
    // file dialog uses, and the one users scan fastest.
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.isDirectory != b.isDirectory) return a.isDirectory;
        return threepp::utils::toLower(toUtf8(a.name)) < threepp::utils::toLower(toUtf8(b.name));
    });
    return entries;
}


void FileBrowser::open(std::string title,
                       Mode mode,
                       const std::filesystem::path& startDirectory,
                       std::vector<std::string> extensions,
                       const std::string& defaultName) {

    title_ = std::move(title);
    mode_ = mode;
    extensions_.clear();
    for (auto& extension : extensions) extensions_.push_back(threepp::utils::toLower(extension));

    std::error_code ec;
    auto directory = startDirectory;
    if (directory.empty() || !std::filesystem::is_directory(directory, ec)) {
        directory = std::filesystem::current_path(ec);
    }
    setDirectory(directory);

    copyInto(nameBuffer_, sizeof(nameBuffer_), defaultName);
    result_.clear();
    error_.clear();
    selected_ = -1;
    open_ = true;
    justOpened_ = true;
    confirmed_ = false;
}

void FileBrowser::close() {

    open_ = false;
}

void FileBrowser::setDirectory(const std::filesystem::path& directory) {

    std::error_code ec;
    auto resolved = std::filesystem::weakly_canonical(directory, ec);
    directory_ = ec ? directory : resolved;
    copyInto(pathBuffer_, sizeof(pathBuffer_), toUtf8(directory_));
    selected_ = -1;
    overwrite_.clear();
    refresh();
}

void FileBrowser::refresh() {

    error_.clear();

    std::error_code ec;
    entries_ = list(directory_, extensions_, ec);
    if (ec) error_ = "cannot list " + toUtf8(directory_);
}

bool FileBrowser::matches(const std::filesystem::path& path) const {

    return matchesAny(path, extensions_);
}

void FileBrowser::confirm(const std::filesystem::path& path) {

    result_ = path;
    confirmed_ = true;
    open_ = false;
}

bool FileBrowser::draw(float scale) {

    if (!open_) return false;

    confirmed_ = false;

    if (justOpened_) {
        ImGui::OpenPopup(title_.c_str());
        justOpened_ = false;
    }

    const ImVec2 centre = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(centre, ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({640 * scale, 460 * scale}, ImGuiCond_Appearing);

    bool stayOpen = true;
    if (!ImGui::BeginPopupModal(title_.c_str(), &stayOpen, ImGuiWindowFlags_NoSavedSettings)) {
        // The popup was dismissed (Esc / title-bar close).
        if (!ImGui::IsPopupOpen(title_.c_str())) open_ = false;
        return false;
    }

#ifdef __EMSCRIPTEN__
    // The page's disk is in memory and starts empty: what there is to open
    // comes from the visitor's computer, into the folder being shown. One file
    // that fits the filter is opened at once; several (a .gltf and its .bin)
    // are listed, with the first that fits selected.
    if (mode_ == Mode::Open) {
        if (ImGui::Button("Upload from your computer...")) web::requestUpload(directory_);
        ImGui::SameLine();
        ImGui::TextDisabled("files are kept in this page until it is closed");
        if (const auto uploaded = web::takeUploaded(); !uploaded.empty()) {
            refresh();
            std::vector<std::filesystem::path> fitting;
            for (const auto& path : uploaded) {
                if (matches(path)) fitting.push_back(path);
            }
            if (fitting.size() == 1 && uploaded.size() == 1) {
                confirm(fitting.front());
                ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
                return true;
            }
            if (!fitting.empty()) {
                copyInto(nameBuffer_, sizeof(nameBuffer_), toUtf8(fitting.front().filename()));
            }
        }
    } else {
        ImGui::TextDisabled("saving also downloads the file to your computer");
    }
#endif

    // --- location bar -------------------------------------------------------
    if (ImGui::Button("Up")) {
        if (directory_.has_parent_path() && directory_.parent_path() != directory_) {
            setDirectory(directory_.parent_path());
        }
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-70 * scale);
    if (ImGui::InputText("##path", pathBuffer_, sizeof(pathBuffer_),
                         ImGuiInputTextFlags_EnterReturnsTrue)) {
        setDirectory(fromUtf8(pathBuffer_));
    }
    ImGui::SameLine();
    if (ImGui::Button("Go")) setDirectory(fromUtf8(pathBuffer_));

    if (!error_.empty()) {
        ImGui::TextColored({0.9f, 0.4f, 0.4f, 1.f}, "%s", error_.c_str());
    }

    // --- listing ------------------------------------------------------------
    const float footer = ImGui::GetFrameHeightWithSpacing() * 2.f + ImGui::GetStyle().ItemSpacing.y;
    if (ImGui::BeginChild("##entries", {0, -footer}, ImGuiChildFlags_Borders)) {

        for (int i = 0; i < static_cast<int>(entries_.size()); ++i) {
            const auto& entry = entries_[i];
            const std::string label = (entry.isDirectory ? "[ ] " : "    ") + toUtf8(entry.name);
            const bool selected = selected_ == i;
            if (ImGui::Selectable(label.c_str(), selected, ImGuiSelectableFlags_AllowDoubleClick)) {
                selected_ = i;
                if (!entry.isDirectory) copyInto(nameBuffer_, sizeof(nameBuffer_), toUtf8(entry.name));
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    if (entry.isDirectory) {
                        setDirectory(directory_ / entry.name);
                        break;
                    }
                    // A listed file exists: saving onto it is asked below.
                    if (mode_ == Mode::Save) {
                        overwrite_ = directory_ / entry.name;
                        break;
                    }
                    confirm(directory_ / entry.name);
                    ImGui::CloseCurrentPopup();
                    ImGui::EndChild();
                    ImGui::EndPopup();
                    return true;
                }
            }
        }
    }
    ImGui::EndChild();

    // --- filename + actions -------------------------------------------------
    ImGui::SetNextItemWidth(-1);
    const bool submitted = ImGui::InputText("##filename", nameBuffer_, sizeof(nameBuffer_),
                                            ImGuiInputTextFlags_EnterReturnsTrue);

    const bool hasName = nameBuffer_[0] != '\0';
    if (!hasName) ImGui::BeginDisabled();
    const bool accept = ImGui::Button(mode_ == Mode::Save ? "Save" : "Open", {110 * scale, 0}) || submitted;
    if (!hasName) ImGui::EndDisabled();

    ImGui::SameLine();
    if (ImGui::Button("Cancel", {110 * scale, 0})) {
        open_ = false;
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return false;
    }

    if (accept && hasName) {
        auto chosen = directory_ / fromUtf8(nameBuffer_);
        std::error_code ec;
        if (std::filesystem::is_directory(chosen, ec)) {
            setDirectory(chosen);
        } else {
            // Save with no extension typed: adopt the filter's first one, so
            // "myscene" becomes "myscene.json" rather than an extensionless file
            // the editor cannot reopen.
            if (mode_ == Mode::Save && !extensions_.empty() && !chosen.has_extension()) {
                chosen += extensions_.front();
            }
            if (mode_ == Mode::Save && std::filesystem::exists(chosen, ec)) {
                overwrite_ = chosen;
            } else {
                confirm(chosen);
                ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
                return true;
            }
        }
    }

    // Saving over a file that is already there is asked first.
    if (!overwrite_.empty() && !ImGui::IsPopupOpen("Replace File")) ImGui::OpenPopup("Replace File");
    bool replace = false;
    if (ImGui::BeginPopupModal("Replace File", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("%s already exists. Replace it?", toUtf8(overwrite_.filename()).c_str());
        if (ImGui::Button("Replace", {110 * scale, 0})) {
            replace = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", {110 * scale, 0})) {
            overwrite_.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    if (replace) {
        confirm(overwrite_);
        overwrite_.clear();
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return true;
    }

    ImGui::EndPopup();

    if (!stayOpen) open_ = false;
    return false;
}
