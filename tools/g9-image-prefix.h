#pragma once
#include <fstream>
#include "g9-prefix-disk.h"
#include "g9-opencode-prefix.h"

struct ImageProfile {
    std::string definition, role;
    bool batch = false, system = false;
    int length = 0;
    bool prepare_only = false;
    oc_prefix::Effort thinking = oc_prefix::Effort::Off;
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

// Use synthetic first turns so neither conversation history nor the
// user's first word can become part of a persistent system snapshot.
static void select_disk_prefix(const httplib::Request & rq, const json & msgs,
        const common_chat_params & cp, const Text & tx, const char * marker,
        const std::vector<int32_t> & tokens, const std::vector<ImgSpan> & images,
        ImageProfile & profile, const common_chat_templates_inputs & input) {
    const char * root = getenv("G9_IMAGE_CACHE_DIR");
    if (!root || !*root) return;
    if (!images.empty()) {
        profile.length = image_prefix_length(rq, msgs, cp, tx, marker, tokens, images, profile);
    } else if (oc_prefix::select(rq, profile.role)) {
        // Use the final template switch after defaults and effort resolution.
        if (!profile.role.empty()) profile.thinking = oc_prefix::resolved_effort(input);
        auto in = input;
        size_t i = 0;
        while (i < in.messages.size() && (in.messages[i].role == "system" || in.messages[i].role == "developer")) ++i;
        if ((!i && in.tools.empty()) || i == in.messages.size() || in.messages[i].role != "user") return;
        size_t fixed = 0;
        if (!profile.role.empty()) {
            std::string safe;
            fixed = oc_prefix::boundary(msgs, cp, tx, tokens, &safe);
            if (fixed < 1024 || fixed + 1 >= tokens.size()) {
                oc_prefix::log(profile.role, profile.thinking, "skip", "boundary", int(fixed), 0, clk::now());
                return;
            }
            // Re-render without any variable system suffix or subsequent
            // instructions. Templates must not hoist these into the prefix.
            in.messages.clear();
            in.messages.emplace_back();
            in.messages.back().role = "system";
            in.messages.back().content = safe + "probe";
        } else in.messages.resize(i);
        in.messages.emplace_back();
        in.messages.back().role = "user";
        size_t n = tokens.size();
        for (auto probe : {"Alpha", "98765"}) {
            in.messages.back().content = probe;
            try {
                const auto alt = tx.prompt_tokens(common_chat_templates_apply(tx.templates(), in));
                n = std::mismatch(tokens.begin(), tokens.begin() + std::min(n, alt.size()), alt.begin()).first - tokens.begin();
            } catch (const std::exception &) {
                if (!fixed) throw;
                oc_prefix::log(profile.role, profile.thinking, "skip", "template", 0, 0, clk::now());
                return;
            }
        }
        if (fixed > n) {
            oc_prefix::log(profile.role, profile.thinking, "skip", "token-mismatch", int(n), 0, clk::now());
            return;
        }
        if (fixed) n = fixed;
        if (n < 1024 || n + 1 >= tokens.size()) return;
        profile.system = true;
        profile.length = int(n);
        profile.definition = "system-tools-v1";
        if (!profile.role.empty()) profile.definition += "/opencode/" + profile.role + "/" + oc_prefix::mode(profile.thinking);
    }
    if (profile.length)
        profile.definition = json::array({profile.definition, common_chat_templates_source(tx.templates()),
                                          common_chat_templates_source(tx.templates(), "tool_use")}).dump();
}

// The directory and profile are local configuration. No request supplies a path.
class ImagePrefixCache {
    std::string identity;
public:
    ImagePrefixCache(const std::string & model, int context, bool q8, int depth, const std::string & head)
        : identity(prefix_disk::fingerprint(model, context, q8, depth, head)) {}

    template<class Slot, class Feed>
    bool prepare(Qwen35 & model, Slot & slot, const std::vector<int32_t> & tokens,
                 const ImageProfile & profile, Feed & feed, size_t & reused) {
        const int n = profile.length;
        const auto &role = profile.role;
        const auto started = clk::now();
        auto skip = [&](const char *reason, size_t bytes = 0) {
            if (!role.empty()) oc_prefix::log(role, profile.thinking, "skip", reason, n, bytes, started);
            return false;
        };
        if (!n || identity.empty()) return skip("identity");
        auto regions = model.image_prefix_regions(n);
        if (regions.empty()) return skip("regions");
        prefix_disk::Hash hash;
        hash.add(identity.data(), identity.size());
        hash.add(profile.definition.data(), profile.definition.size());
        hash.add(tokens.data(), n * sizeof(int32_t));
        size_t size = 0;
        for (auto r : regions) {
            size += r.bytes;
            hash.add(&r.bytes, sizeof(r.bytes));
        }
        if (size > oc_prefix::max_payload) return skip("size", size);
        const auto key = hash.finish();
        oc_prefix::Store store;
        std::filesystem::path path;
        std::filesystem::space_info space{};
        if (!role.empty()) {
            if (auto reason = store.open_cache(getenv("G9_IMAGE_CACHE_DIR"), role, profile.thinking, identity))
                return skip(reason, size);
            path = store.path();
            if (!store.exists()) {
                if (auto reason = store.reserve(size)) return skip(reason, size);
            }
        } else {
            const auto dir = std::filesystem::path(getenv("G9_IMAGE_CACHE_DIR")) /
                             (profile.system ? "chat/system-tools" : profile.batch ?
                                 "image-analysis/composition-pose-batch" : "image-analysis/composition-pose");
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec) return false;
            space = std::filesystem::space(dir, ec);
            if (ec) return false;
            path = dir / (key + ".kv");
            // Keep multiple model/template combinations. Do not delete snapshots
            // from other configurations or grow without bound on varying prompts.
            if (!std::filesystem::exists(path, ec)) {
                int count = 0;
                for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
                    if (it->path().extension() == ".kv" && ++count >= 16) return false;
                if (ec) return false;
            }
        }
        slot.ck->clear();
        slot.cur.clear();
        model.reset();
        G9_CK(hipStreamSynchronize(model.stream()));
        auto before = clk::now();
        const bool hit = (role.empty() || store.exists()) &&
            prefix_disk::File().copy(path, regions, size, key, false, role.empty() ? nullptr : oc_prefix::verify);
        if (hit) {
            model.resume_image_prefix(tokens.data(), n);
            if (!role.empty()) oc_prefix::log(role, profile.thinking, "restore", "disk",
                                              n, size, before);
        }
        else {
            model.reset();
            feed(0, n);
            model.prepare_checkpoint();
            G9_CK(hipStreamSynchronize(model.stream()));
            before = clk::now();
            if (!role.empty()) {
                const char *reason = store.exists() ? store.reserve(size) : nullptr;
                if (!reason && !prefix_disk::File().copy(path, regions, size, key, true, oc_prefix::verify)) reason = "write";
                if (reason) oc_prefix::log(role, profile.thinking, "skip", reason, n, size, before);
                else oc_prefix::log(role, profile.thinking, "save", store.exists() ? "refresh" : "miss", n, size, before);
            } else if (space.available < size + (64ULL << 20) || !prefix_disk::File().copy(path, regions, size, key, true)) {
                fprintf(stderr, "image prefix save failed, using live prefill\n");
                reused = 0;
                if (profile.prepare_only) throw std::runtime_error("image prefix save failed");
                return true;
            }
        }
        reused = hit ? n : 0;
        if (role.empty()) fprintf(stderr, "disk prefix %s: %d tokens, %zu bytes, %.1f ms, %s\n",
                hit ? "restore" : "save", n, size,
                std::chrono::duration<double, std::milli>(clk::now() - before).count(), key.c_str());
        return true;
    }
};
