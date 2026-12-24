#pragma once
#include <sys/file.h>
#include <algorithm>
#include <chrono>
#include <memory>
#include "g9-prefix-disk.h"

namespace oc_prefix {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr uint64_t max_payload = 768ULL << 20;

inline bool valid(const std::string &id) {
    return !id.empty() && id.size() <= 48 && id.front() >= 'a' && id.front() <= 'z' &&
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos;
}

template<class Request>
bool select(const Request &rq, std::string &id) {
    if (rq.has_header("X-Ruby-Skill") || rq.has_header("X-Ruby-Stage") ||
        rq.get_header_value_count("X-Ruby-Cache-Profile") != 1) return false;
    const auto name = rq.get_header_value("X-Ruby-Cache-Profile");
    if (name == "system-tools") return true;
    if (rq.has_header("X-Ruby-Cache-Prepare") || name.compare(0, 9, "opencode/") != 0 ||
        !valid(name.substr(9))) return false;
    id = name.substr(9);
    return true;
}

enum class Effort { Off, Low, High, XHigh };

inline const char *mode(Effort effort) {
    switch (effort) {
        case Effort::Off: return "off";
        case Effort::Low: return "low";
        case Effort::XHigh: return "xhigh";
        default: return "high";
    }
}

// Enpitsu uses high when enabled without an explicit level. The server
// already resolved aliases and serialized the supported level for Jinja.
inline Effort resolved_effort(const common_chat_templates_inputs &in) {
    if (!in.enable_thinking) return Effort::Off;
    auto it = in.chat_template_kwargs.find("reasoning_effort");
    if (it != in.chat_template_kwargs.end()) {
        if (it->second == R"("low")") return Effort::Low;
        if (it->second == R"("xhigh")") return Effort::XHigh;
    }
    return Effort::High;
}

inline void log(const std::string &id, Effort thinking, const char *action, const char *reason, int n,
                size_t bytes, Clock::time_point start) {
    fprintf(stderr, "opencode prefix role=%s action=%s reason=%s tokens=%d bytes=%zu ms=%.3f mode=%s\n",
            id.c_str(), action, reason, n, bytes,
            std::chrono::duration<double,std::milli>(Clock::now()-start).count(), mode(thinking));
}

struct Handle {
    int fd;
    explicit Handle(int value = -1) : fd(value) {}
    Handle(const Handle &) = delete;
    ~Handle() { if (fd >= 0) close(fd); }
    bool lock() const { return fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0; }
};

inline int subdir(int parent, const char *name) {
    if (parent < 0 || (mkdirat(parent, name, 0755) && errno != EEXIST)) return -1;
    return openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
}

inline bool managed(const std::string &name) {
    if (name.size() < 73 || name.size() > 122 || name.compare(name.size()-3, 3, ".kv")) return false;
    const auto dot = name.size()-68;
    const auto sep = name.find('.');
    if (sep == std::string::npos || sep >= dot) return false;
    const auto label = name.substr(sep+1, dot-sep-1);
    return (label == "high" || label == "off" || label == "low" || label == "xhigh") && name[dot] == '.' && valid(name.substr(0, sep)) &&
        name.substr(dot+1,64).find_first_not_of("0123456789abcdef") == std::string::npos;
}

// The marker is ordinary client text. Keep the rendered input unchanged.
// Require it inside the first system message and in exactly one rendered
// location. Match the rendered prefix against the actual ID sequence.
inline size_t boundary(const json &messages, const common_chat_params &cp, const Text &tx,
                       const std::vector<int32_t> &tokens, std::string *probe = nullptr) {
    static const std::string tag = "<!-- ruby:prefix-end:v1 -->";
    static const std::string line = "\n" + tag + "\n";
    if (!messages.is_array() || messages.empty() || !messages.front().contains("content") ||
        messages.front().value("role", json()) != "system") return 0;
    const auto &content = messages.front().at("content");
    std::string system;
    if (content.is_string()) system = content.get<std::string>();
    else if (content.is_array() && !content.empty() && content[0].is_object() &&
             content[0].value("type", json()) == "text" && content[0].contains("text") && content[0]["text"].is_string())
        system = content[0].value("text", "");
    else return 0;
    auto cut = system.find(line);
    if (!cut || cut == std::string::npos || system.find(tag) != cut+1 ||
        system.rfind(tag) != cut+1) return 0;
    if (probe) *probe = system.substr(0, cut+line.size());
    const auto prompt = cp.prompt.str();
    const auto pos = prompt.find(line);
    if (pos == std::string::npos || pos < cut || prompt.find(tag) != pos+1 ||
        prompt.rfind(tag) != pos+1 || prompt.compare(pos-cut, cut, system, 0, cut)) return 0;
    common_chat_params prefix;
    size_t left = pos;
    for (const auto &part : cp.prompt.parts) {
        if (!left) break;
        const auto length = std::min(left, part.text.size());
        prefix.prompt.parts.push_back({part.text.substr(0, length), part.is_input});
        left -= length;
    }
    if (left) return 0;
    const auto ids = tx.prompt_tokens(prefix);
    size_t n = 0;
    while (n < ids.size() && n < tokens.size() && ids[n] == tokens[n]) ++n;
    return ids.size() - n <= 4 ? n : 0;
}

// Check the fully written temporary file before atomic publication.
inline bool verify(int fd, const std::string &key, size_t bytes) {
    if (lseek(fd, 0, SEEK_SET) < 0) return false;
    std::string stored(64, ' ');
    if (read(fd, stored.data(), 64) != 64 || stored != key) return false;
    prefix_disk::Hash digest;
    digest.add(key.data(), key.size());
    std::vector<char> buffer(std::min<size_t>(bytes, 4 << 20));
    while (bytes) {
        const auto n = read(fd, buffer.data(), std::min(bytes, buffer.size()));
        if (n <= 0) return false;
        digest.add(buffer.data(), n);
        bytes -= n;
    }
    return read(fd, stored.data(), 64) == 64 && stored == digest.finish();
}

// One stable pathname per role, effective thinking mode and engine configuration. A different
// definition replaces only that role, after verification. No LRU or scan.
class Store {
    Handle directory, existing;
    fs::path target;
    bool present = false;
public:
    const char *open_cache(const fs::path &root, const std::string &id, Effort thinking, const std::string &identity) {
        if (!valid(id)) return "invalid";
        prefix_disk::Hash config;
        config.add(identity.data(), identity.size());
        const auto name = id + "." + mode(thinking) + "." + config.finish() + ".kv";
        Handle base(open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        Handle chat(subdir(base.fd, "chat"));
        directory.fd = subdir(chat.fd, "opencode");
        if (directory.fd < 0) return "directory";
        if (!directory.lock()) return "busy";
        target = fs::path("/proc/self/fd") / std::to_string(directory.fd) / name;
        existing.fd = openat(directory.fd, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (existing.fd < 0) return errno == ENOENT ? nullptr : "unsafe";
        struct stat st{};
        if (fstat(existing.fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1) return "unsafe";
        if (!existing.lock()) return "busy";
        present = true;
        return nullptr;
    }
    const fs::path &path() const { return target; }
    bool exists() const { return present; }
    const char *reserve(size_t bytes) const {
        std::error_code ec;
        const auto space = fs::space(target.parent_path(), ec);
        if (!bytes || bytes > max_payload) return "size";
        return ec || space.available < bytes + 128 + (64ULL << 20) ? "space" : nullptr;
    }
};
} // namespace oc_prefix
