// A lock between processes, on a file that is made for it.

#ifndef THREEPP_FILELOCK_HPP
#define THREEPP_FILELOCK_HPP

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

namespace threepp::utils {

    // Held from construction to destruction, against every other FileLock on
    // the same path, in this process and in others. The operating system holds
    // it, so it ends with the process, also when that is killed. The file is
    // empty and stays: removing it would let two processes hold "the" lock, one
    // on the old file and one on a new one.
    class FileLock {

    public:
        // Tries for `wait` at most; without the lock after that, held() is false.
        // A folder that takes no such file gives up at once.
        FileLock(const std::filesystem::path& path, std::chrono::milliseconds wait) {
            if (path.empty()) return;
            const auto deadline = std::chrono::steady_clock::now() + wait;
            while (!tryLock(path) && busy_ && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        ~FileLock() {
            if (fd_ < 0) return;
#ifdef _WIN32
            _close(fd_);
#else
            close(fd_);
#endif
        }

        FileLock(const FileLock&) = delete;
        FileLock& operator=(const FileLock&) = delete;

        [[nodiscard]] bool held() const { return fd_ >= 0; }

        // Not held because someone else has it, rather than because there is no
        // such file to be had.
        [[nodiscard]] bool busy() const { return busy_; }

    private:
        int fd_ = -1;
        bool busy_ = false;

        bool tryLock(const std::filesystem::path& path) {
            busy_ = false;
#ifdef _WIN32
            // Opened so that no one else can open it.
            const errno_t e = _wsopen_s(&fd_, path.c_str(), _O_RDWR | _O_CREAT | _O_NOINHERIT, _SH_DENYRW,
                                        _S_IREAD | _S_IWRITE);
            if (e == 0) return true;
            fd_ = -1;
            busy_ = e == EACCES;
#else
            fd_ = open(path.c_str(), O_RDONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0666);
            if (fd_ < 0) return false;
            if (flock(fd_, LOCK_EX | LOCK_NB) == 0) return true;
            busy_ = errno == EWOULDBLOCK || errno == EINTR;
            close(fd_);
            fd_ = -1;
#endif
            return false;
        }
    };

}// namespace threepp::utils

#endif//THREEPP_FILELOCK_HPP
