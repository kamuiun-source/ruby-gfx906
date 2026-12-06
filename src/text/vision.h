// Image input. The vision encoder + projector (the mmproj GGUF) runs in vendored llama.cpp mtmd; the
// language model side is ours (Qwen35::prefill_embd). A prompt becomes segments: text tokens, or one image's
// embedding rows (n_embd floats each) on an nx x ny grid (M-RoPE positions, as llama.cpp mtmd).
#pragma once
#include <cstdint>
#include <list>
#include <string>
#include <vector>

struct mtmd_context;
struct mtmd_input_chunks;
struct llama_model;
struct common_chat_params;

namespace g9 {

class Text;

struct VisionSeg {
    bool image = false;
    std::vector<int32_t> toks;   // text segment
    std::vector<float> embd;     // image segment: nx * ny rows of n_embd floats
    int nx = 0, ny = 0;
    std::string id;              // image segment: SHA-256 of the image file (mtmd), for prefix reuse
};

class Vision {
public:
    // n_threads: encoder CPU threads (0: all cores)
    Vision(const std::string & mmproj, const Text & tx, int n_threads = 0);
    Vision(const std::string & mmproj, llama_model * model, int n_threads = 0);   // model: vocab-only or full (g9-vkld reference)
    ~Vision();
    const char * marker() const;   // put this in a message's content where an image goes
    // a rendered chat prompt (marker() once per image, in order) + the images' file bytes (jpg, png, ...) ->
    // segments, images encoded. Template text parses special tokens, user content does not (as Text).
    std::vector<VisionSeg> segments(const common_chat_params & p, const std::vector<std::string> & images, int n_embd);
    // the same prompt as llama.cpp mtmd chunks (not encoded); the caller frees them (mtmd_input_chunks_free)
    mtmd_input_chunks * chunks(const common_chat_params & p, const std::vector<std::string> & images);
    mtmd_context * ctx() const { return ctx_; }
    const char * encoder_backend() const { return encoder_backend_; }
    double encode_ms = 0;          // the last segments() call's encoder time
    int cache_hits = 0;            // the last segments() call's images taken from the encoder cache
    size_t cache_max = (size_t) 512 << 20;   // encoder cache: bytes of image rows kept (LRU by image id); 0: off
private:
    mtmd_context * ctx_ = nullptr;
    const char * encoder_backend_ = "CPU";
    std::list<std::pair<std::string, std::vector<float>>> cache_;   // image id -> its rows, most recent first
    size_t cache_bytes_ = 0;
};

} // namespace g9
