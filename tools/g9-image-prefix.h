#pragma once
#include <fstream>
#include "g9-prefix-disk.h"

struct ImageProfile {
    std::string definition;
    bool batch = false;
    int length = 0;
    bool prepare_only = false;
};

// Only a fresh staged analysis can seed the snapshot. Locate the literal
// instruction in the rendered template, then verify against mtmd's real IDs.
static int image_prefix_length(const httplib::Request & request, const json & messages,
        const common_chat_params & rendered, const Text & text, const char * marker,
        const std::vector<int32_t> & tokens, const std::vector<ImgSpan> & images, ImageProfile & profile) {
    const char * root = getenv("G9_IMAGE_CACHE_DIR");
    if (!root || !*root || images.size() != 1 || messages.empty() ||
        request.get_header_value("X-Ruby-Skill") != "image-analysis" ||
        request.get_header_value("X-Ruby-Stage") != "main") return 0;
    const auto name = request.has_header("X-Ruby-Cache-Profile")
        ? request.get_header_value("X-Ruby-Cache-Profile") : "composition-pose";
    profile.batch = name == "composition-pose-batch";
    if (!profile.batch && name != "composition-pose") return 0;
    std::ifstream registry(profile.batch ? "/ruby-profiles/image-analysis/kv-cache-batch.json"
                                         : "/ruby-profiles/image-analysis/kv-cache.json");
    if (!registry) return 0;
    const auto spec = json::parse(registry, nullptr, false);
    if (!spec.is_object() || spec.value("skill", json()) != "image-analysis" ||
        spec.value("stage", json()) != "main" || spec.value("profile", json()) != name ||
        spec.value("source", json()) != "analyze_folder.staged_prompt" ||
        spec.value("boundary", json()) != "\nHints:\n" ||
        spec.value("starts_with", json()) != "[image-analysis:composition+pose]\n") return 0;
    profile.definition = spec.dump();


    for (size_t i = 0; i + 1 < messages.size(); ++i)
        if (messages[i].value("role", "") != "system" && messages[i].value("role", "") != "developer") return 0;
    const auto & last = messages.back();
    if (last.value("role", "") != "user" || !last.contains("content") || !last["content"].is_array()) return 0;
    std::string fixed;
    for (const auto & part : last["content"]) {
        if (part.value("type", "") != "text") continue;
        const auto value = part.value("text", "");
        if (!fixed.empty() || value.find(spec.at("starts_with").get<std::string>()) != 0) return 0;
        const size_t hints = value.find(spec.at("boundary").get<std::string>());
        if (hints == std::string::npos) return 0;
        fixed = value.substr(0, hints);
    }
    if (fixed.empty()) return 0;
    const std::string prompt = rendered.prompt.str();
    const size_t start = prompt.find(fixed);
    if (start == std::string::npos || prompt.find(fixed, start + 1) != std::string::npos) return 0;
    // Some clients send the attachment first. Only text before it is reusable.
    size_t remaining = std::min(start + fixed.size(), prompt.find(marker));
    common_chat_params prefix;
    for (const auto & part : rendered.prompt.parts) {
        if (!remaining) break;
        const auto length = std::min(remaining, part.text.size());
        prefix.prompt.parts.push_back({part.text.substr(0, length), part.is_input});
        remaining -= length;
    }
    const auto ids = text.prompt_tokens(prefix);
    const size_t limit = std::min(ids.size(), size_t(images.front().at));
    size_t n = 0;
    while (n < limit && ids[n] == tokens[n]) ++n;
    // A BPE token spanning the boundary belongs to the variable suffix.
    if (n < 128 || ids.size() - n > 4) return 0;
    profile.prepare_only = request.get_header_value("X-Ruby-Cache-Prepare") == "1";
    return int(n);
}

// The directory and profile are local configuration. No request supplies a path.
class ImagePrefixCache {
    std::string identity;
public:
    ImagePrefixCache(const std::string & model, int context, bool q8)
        : identity(prefix_disk::fingerprint(model, context, q8)) {}

    template<class Slot, class Feed>
    bool prepare(Qwen35 & model, Slot & slot, const std::vector<int32_t> & tokens,
                 const ImageProfile & profile, Feed & feed, size_t & reused) {
        const int n = profile.length;
        if (!n || identity.empty()) return false;
        auto regions = model.image_prefix_regions(n);
        if (regions.empty()) return false;
        prefix_disk::Hash hash;
        hash.add(identity.data(), identity.size());
        hash.add(profile.definition.data(), profile.definition.size());
        hash.add(tokens.data(), n * sizeof(int32_t));
        size_t size = 0;
        for (auto r : regions) {
            size += r.bytes;
            hash.add(&r.bytes, sizeof(r.bytes));
        }
        if (size > (768ULL << 20)) return false;
        const auto key = hash.finish();
        const auto dir = std::filesystem::path(getenv("G9_IMAGE_CACHE_DIR")) / "image-analysis" /
                         (profile.batch ? "composition-pose-batch" : "composition-pose");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;
        const auto space = std::filesystem::space(dir, ec);
        if (ec) return false;
        const auto path = dir / (key + ".kv");
        slot.ck->clear();
        slot.cur.clear();
        model.reset();
        auto before = clk::now();
        const bool hit = prefix_disk::File().copy(path, regions, size, key, false);
        if (hit) model.resume_image_prefix(tokens.data(), n);
        else {
            model.reset();
            feed(0, n);
            model.prepare_checkpoint();
            G9_CK(hipStreamSynchronize(model.stream()));
            before = clk::now();
            if (space.available < size + (64ULL << 20) || !prefix_disk::File().copy(path, regions, size, key, true)) {
                fprintf(stderr, "image prefix save failed, using live prefill\n");
                reused = 0;
                if (profile.prepare_only) throw std::runtime_error("image prefix save failed");
                return true;
            }
            // Each profile owns its own generation. Publish before retiring old snapshots.
            for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const auto & old = it->path();
                const auto stem = old.stem().string();
                if (old != path && old.extension() == ".kv" && stem.size() == 64 &&
                    stem.find_first_not_of("0123456789abcdef") == std::string::npos)
                    unlink(old.c_str());
            }
        }
        reused = hit ? n : 0;
        fprintf(stderr, "image prefix %s: %d tokens, %zu bytes, %.1f ms, %s\n",
                hit ? "restore" : "save", n, size,
                std::chrono::duration<double, std::milli>(clk::now() - before).count(), key.c_str());
        return true;
    }
};
