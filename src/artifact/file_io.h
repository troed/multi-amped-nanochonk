#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>

namespace ninfer::artifact {

// A read-only view of contiguous bytes in one input file. The shared pointer owns the mapping
// (or other backing) and keeps the bytes valid after the owning InputFile or Reader is gone.
struct MappedRange {
    std::shared_ptr<const std::byte> data;
    std::uint64_t bytes = 0;

    explicit operator bool() const noexcept { return data != nullptr; }
};

// Direct reads require aligned offsets and buffers. A short final direct block is allowed;
// read_exact always requires the complete requested byte range. Both may run on several threads
// at once.
class InputFile {
public:
    enum class Access { Normal, Random };
    explicit InputFile(std::filesystem::path path, Access access = Access::Normal);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    // Device uploads can reuse a fully resident block. Host staging stays on direct I/O.
    [[nodiscard]] std::size_t read_upload(std::uint64_t offset,
                                          std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;
    // Map a read-only range of this file, or return an empty range when mapping is unavailable,
    // fails, or the range exceeds the file.
    [[nodiscard]] MappedRange map_readonly(std::uint64_t offset, std::uint64_t bytes) const;

private:
    std::filesystem::path path_;
    mutable std::mutex direct_open_; // the direct handle opens on the first direct read
#ifdef _WIN32
    // Win32 HANDLEs, kept opaque so this header does not pull in <windows.h>.
    void* file_                = nullptr;
    mutable void* direct_file_ = nullptr;
#else
#    ifdef __linux__
    bool can_probe_ = false;
#    endif
    int fd_                = -1;
    mutable int direct_fd_ = -1;
#endif
    std::uint64_t bytes_ = 0;
};

} // namespace ninfer::artifact
