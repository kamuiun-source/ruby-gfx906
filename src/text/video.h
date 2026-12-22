// Video input for Qwen3-VL style projectors (Qwen4-35B-A3B's qwen3vl_merger): the frames of a clip go through the
// encoder two at a time (temporal patch 2: one patch embedding over a pair of frames), each pair after a
// "<T.T seconds>" timestamp (the pair's mid time), as Qwen3VLVideoProcessor + the Qwen3-VL chat template do and as
// llama.cpp mtmd's MTMD_VIDEO_TEMPLATE_QWEN3VL lays them out. A pair is an ordinary image chunk to the language model
// (M-RoPE: one temporal position, rows x columns), so Qwen35::prefill_embd needs nothing new.
// Ours, not mtmd's helper: mtmd fixes the sampling at 2 fps; here fps and the frame cap are settings, and the frame
// count shrinks to fit a token budget. Decoding is mtmd's ffmpeg/ffprobe subprocess decoder (ffmpeg on PATH).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct mtmd_context;
struct mtmd_bitmap;

namespace g9 {

struct VideoOpts {
    float fps = 2.0f;          // frames sampled a second of video (Qwen3-VL: 2)
    int max_frames = 64;       // at most this many frames (Qwen3-VL's own cap is 768)
    int max_tokens = 0;        // > 0: fewer frames until the video's image tokens fit (estimate; checked again later)
};

struct VideoInfo {             // what decode_video did, for the log
    int src_w = 0, src_h = 0, n_src = 0;
    float src_fps = 0;
    int n = 0, fw = 0, fh = 0; // frames sampled, their size
    int est_tokens = 0;        // estimated image tokens (the frame pairs only)
    double ms = 0;             // decode wall time
};

// one piece of a video's prompt: a timestamp text, or a frame (owned; mergeable + is_video set, id set)
struct VideoPart {
    std::string text;
    mtmd_bitmap * bm = nullptr;
};

// true if this projector reads videos as Qwen3-VL frame pairs, and ffmpeg + ffprobe are on PATH
bool video_supported(const mtmd_context * ctx);

// decode a video file's bytes (mp4, webm, mkv, mov, gif, ... whatever ffmpeg reads) into prompt parts.
// id: a hash of the bytes (frame ids become id:n:WxH+i, for the encoder cache and prefix reuse).
// Throws on failure. The caller frees the bitmaps (free_parts).
std::vector<VideoPart> decode_video(const mtmd_context * ctx, const std::string & bytes, const std::string & id,
                                    const VideoOpts & o, VideoInfo & info);
void free_parts(std::vector<VideoPart> & parts);

} // namespace g9
