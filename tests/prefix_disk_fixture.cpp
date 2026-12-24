// Test the deployed disk implementation with host buffers. No device or model.
#include <algorithm>
#include <cassert>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
using json = nlohmann::ordered_json;
struct StateRegion { void *dev; size_t bytes; };
enum { hipSuccess, hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
int hipMemcpy(void *dst, const void *src, size_t n, int) {
    std::memcpy(dst, src, n);
    return hipSuccess;
}
#include "../tools/g9-prefix-disk.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    namespace disk = prefix_disk;
    const std::filesystem::path root(argv[1]);
    assert(std::filesystem::create_directory(root));
    setenv("G9_IMAGE_CACHE_DIR", argv[1], 1);
    setenv("G9_PLE", "/proc/self/exe", 1);
    const auto id = disk::fingerprint("/proc/self/exe", 24576, true, 4, "");
    assert(!id.empty() && id != disk::fingerprint("/proc/self/exe", 24576, false, 4, ""));
    assert(id != disk::fingerprint("/proc/self/exe", 24576, true, 0, ""));
    assert(id == disk::fingerprint("/proc/self/exe", 65536, true, 2, ""));
    assert(id == disk::fingerprint("/proc/self/exe", 8192, true, 1, ""));
    assert(id != disk::fingerprint("/proc/self/exe", 24576, true, 4, "/proc/self/exe"));
    assert(id != disk::fingerprint("/bin/sh", 24576, true, 4, ""));
    setenv("G9_SSE_PING","20",1);
    setenv("G9_MTP_BUDGET_ROWS","8",1);
    setenv("G9_IMAGE_CACHE_DIR","/different",1);
    assert(id == disk::fingerprint("/proc/self/exe", 24576, true, 4, ""));
    setenv("G9_IMAGE_CACHE_DIR", argv[1], 1);
    for (auto name : {"G9_PCHUNK", "G9_QSA", "G9_SSE_PING_EXTRA"}) {
        setenv(name, "123", 1);
        assert(id != disk::fingerprint("/proc/self/exe", 24576, true, 4, ""));
        unsetenv(name);
    }
    std::string key(64, 'a');
    auto path = root / (key + ".kv");
    std::vector<char> a(4194317, 'x'), b(135, 'y');
    std::vector<StateRegion> regions{{a.data(), a.size()}, {b.data(), b.size()}};
    auto copy = [&](bool save) {
        return disk::File().copy(path, regions, a.size()+b.size(), key, save);
    };
    assert(!copy(false));
    assert(copy(true));
    std::fill(a.begin(), a.end(), 0);
    std::fill(b.begin(), b.end(), 0);
    assert(copy(false));
    assert(a == std::vector<char>(a.size(), 'x') && b == std::vector<char>(b.size(), 'y'));
    key[0] = 'b';
    assert(!copy(false));
    key[0] = 'a';
    std::filesystem::resize_file(path, 5);
    assert(!copy(false));
    assert(copy(true) && copy(false));
}
