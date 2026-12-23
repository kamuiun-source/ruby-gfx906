#pragma once
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
extern "C" {
#include "hash/sha256/sha256.h"
}

namespace prefix_disk {
namespace fs = std::filesystem;
struct Hash {
    sha256_t state;
    Hash() { sha256_init(&state); }
    void add(const void * p, size_t n) {
        sha256_update(&state, static_cast<const unsigned char *>(p), n);
    }
    std::string finish() {
        unsigned char digest[32];
        sha256_final(&state, digest);
        std::string hex;
        for (auto byte : digest) {
            const char * digits = "0123456789abcdef";
            hex += digits[byte >> 4];
            hex += digits[byte & 15];
        }
        return hex;
    }
};

inline std::string fingerprint(const std::string & model, int context, bool q8, int depth, const std::string & head) {
    // Only explicit PLE files are supported. Fail closed for implicit split resolution.
    if (!getenv("G9_IMAGE_CACHE_DIR") || !getenv("G9_PLE") || !*getenv("G9_PLE")) return {};
    json identity = {"ruby-prefix-v2", context, q8, depth};
    std::vector<std::string> files = {model, "/proc/self/exe"};
    if (depth && !head.empty()) files.push_back(head);
    for (auto name : {"G9_PLE", "G9_ATTENTION_LORA", "G9_OUTPUT_LORA"}) {
        const char * path = getenv(name);
        if (path && *path) files.emplace_back(path);
    }
    for (const auto & path : files) {
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode)) return {};
        identity.push_back({path, st.st_ino, st.st_size, st.st_mtim.tv_sec, st.st_mtim.tv_nsec,
                            st.st_ctim.tv_sec, st.st_ctim.tv_nsec});
    }
    std::vector<std::string> flags;
    for (auto e = environ; *e; ++e)
        if (strncmp(*e, "G9_", 3) == 0) flags.emplace_back(*e);
    std::sort(flags.begin(), flags.end());
    identity.push_back(flags);
    return identity.dump();
}

// Use buffered file I/O so the OS can evict clean pages. A short read (even
// after some device rows have been copied) forces a reset and cold prefill.
class File {
    int fd = -1;
    fs::path temporary;
    bool transfer(void * ptr, size_t size, bool saving) {
        auto p = static_cast<unsigned char *>(ptr);
        while (size) {
            const auto n = saving ? write(fd, p, size) : read(fd, p, size);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            size -= n;
            p += n;
        }
        return true;
    }
public:
    ~File() {
        if (fd >= 0) close(fd);
        if (!temporary.empty()) unlink(temporary.c_str());
    }
    bool copy(const fs::path & path, const std::vector<StateRegion> & regions,
              size_t bytes, const std::string & key, bool saving,
              bool (*verify)(int, const std::string &, size_t) = nullptr) {
        if (saving) {
            temporary = path.string() + ".tmp.XXXXXX";
            auto name = temporary.string();
            fd = mkstemp(name.data());
            if (fd < 0) { temporary.clear(); return false; }
            temporary = name;
            // Docker may run as root while the CLI reads files as the mount owner.
            struct stat owner{};
            if (stat(getenv("G9_IMAGE_CACHE_DIR"), &owner)) return false;
            if (geteuid() == 0 && fchown(fd, owner.st_uid, owner.st_gid)) return false;
        } else {
            fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            struct stat st{};
            if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || size_t(st.st_size) != bytes + (verify ? 128 : 64)) return false;
        }
        // Stable per-role filenames carry the actual key in the file.
        if (verify) {
            std::string header = key;
            if (!transfer(header.data(), header.size(), saving) || header != key) return false;
        }
        constexpr size_t block = 4 << 20;
        std::unique_ptr<unsigned char[]> buffer(new (std::nothrow) unsigned char[block]);
        if (!buffer) return false;
        Hash hash;
        hash.add(key.data(), key.size());
        for (auto region : regions) {
            auto device = static_cast<unsigned char *>(region.dev);
            while (region.bytes) {
                const size_t n = std::min(block, region.bytes);
                if (saving && hipMemcpy(buffer.get(), device, n, hipMemcpyDeviceToHost) != hipSuccess) return false;
                if (!transfer(buffer.get(), n, saving)) return false;
                hash.add(buffer.get(), n);
                if (!saving && hipMemcpy(device, buffer.get(), n, hipMemcpyHostToDevice) != hipSuccess) return false;
                device += n;
                region.bytes -= n;
            }
        }
        std::string digest = hash.finish();
        if (!saving) {
            std::string stored(64, ' ');
            return transfer(stored.data(), stored.size(), false) && stored == digest;
        }
        if (!transfer(digest.data(), digest.size(), true) || fsync(fd)) return false;
        if (verify && !verify(fd, key, bytes)) return false;
        const int result = close(fd);
        fd = -1;
        if (result || rename(temporary.c_str(), path.c_str())) return false;
        temporary.clear();
        return true;
    }
};
} // namespace prefix_disk
