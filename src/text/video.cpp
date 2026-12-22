#include "video.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>

#ifdef G9_VIDEO
// mtmd's ffmpeg/ffprobe subprocess decoder (tools/mtmd/mtmd-helper-video-ffmpeg.cpp, built with MTMD_VIDEO; declared
// in mtmd's internal mtmd-helper-common.h). user_data is the ffmpeg folder, nullptr: PATH.
const mtmd_helper_video_decoder * mtmd_helper_video_decoder_ffmpeg();
#endif

namespace g9 {

static bool on_path(const char * name) {
    const char * p = getenv("PATH");
    if (!p) return false;
    std::string s = p;
    size_t a = 0;
    for (;;) {
        const size_t e = s.find(':', a);
        const std::string d = s.substr(a, e == std::string::npos ? std::string::npos : e - a);
        if (!d.empty() && access((d + "/" + name).c_str(), X_OK) == 0) return true;
        if (e == std::string::npos) return false;
        a = e + 1;
    }
}

bool video_supported(const mtmd_context * ctx) {
#ifdef G9_VIDEO
    if (!ctx || !mtmd_support_vision(ctx)) return false;
    if (mtmd_get_video_config(ctx, 640, 480, 100, 25.0f).tmpl != MTMD_VIDEO_TEMPLATE_QWEN3VL) return false;
    return on_path("ffmpeg") && on_path("ffprobe");
#else
    (void) ctx; (void) on_path;
    return false;
#endif
}

void free_parts(std::vector<VideoPart> & parts) {
    for (auto & p : parts) if (p.bm) { mtmd_bitmap_free(p.bm); p.bm = nullptr; }
    parts.clear();
}

std::vector<VideoPart> decode_video(const mtmd_context * ctx, const std::string & bytes, const std::string & id,
                                    const VideoOpts & o, VideoInfo & info) {
#ifndef G9_VIDEO
    (void) ctx; (void) bytes; (void) id; (void) o; (void) info;
    throw std::runtime_error("video input: this build has no video decoder (MTMD_VIDEO off)");
#else
    const auto t0 = std::chrono::steady_clock::now();
    if (!video_supported(ctx)) throw std::runtime_error("video input needs a Qwen3-VL style projector and ffmpeg + ffprobe on the server's PATH");
    const mtmd_helper_video_decoder * dec = mtmd_helper_video_decoder_ffmpeg();
    struct Closer { const mtmd_helper_video_decoder * d; void * s; ~Closer() { if (s) d->close(s); } };
    auto open = [&](mtmd_helper_video_stream_info & si) {
        si = {0, 0, 0.0f, -1, -1.0f};
        void * s = dec->open(dec->user_data, nullptr, (const unsigned char *) bytes.data(), bytes.size(), &si);
        if (!s) throw std::runtime_error("could not read the video (ffprobe found no video stream)");
        return s;
    };
    mtmd_helper_video_stream_info si;
    Closer c{dec, open(si)};
    info.src_w = (int) si.width; info.src_h = (int) si.height; info.src_fps = si.fps;
    int n_src = si.n_frames > 0 ? si.n_frames : si.duration > 0 ? (int) std::lround(si.duration * si.fps) : 0;
    if (n_src <= 0) {   // no frame count or duration in the stream (e.g. a browser's webm): count the frames, reopen
        bool picked = false;
        if (dec->start && !dec->start(c.s, 16, 16, 0.0f, &picked)) throw std::runtime_error("could not start the video decoder");
        while (dec->read_frame(c.s, nullptr, 16, 16)) ++n_src;
        dec->close(c.s); c.s = nullptr;
        c.s = open(si);
    }
    if (n_src <= 0) throw std::runtime_error("the video has no frames");
    info.n_src = n_src;
    // Qwen3VLVideoProcessor.sample_frames: n = int(frames / video_fps * fps), at least 4 (or all), at most the cap
    const double dur = n_src / (double) si.fps;
    int n = (int) (dur * std::max(0.01f, o.fps));
    n = std::max(n, std::min(4, n_src));
    n = std::max(1, std::min({n, std::max(1, o.max_frames), n_src}));
    // frame size: the processor's smart_resize over all n frames (mtmd_get_video_config asks the projector), and the
    // token budget: fewer frames until the pairs fit (the size grows as the count falls, so recompute each time)
    int fw = 0, fh = 0, est = 0;
    for (;;) {
        const mtmd_video_config vc = mtmd_get_video_config(ctx, (int) si.width, (int) si.height, n, 2.0f);
        fw = vc.frame_width > 0 ? vc.frame_width : (int) si.width;
        fh = vc.frame_height > 0 ? vc.frame_height : (int) si.height;
        est = (n + 1) / 2 * ((fw / 32) * (fh / 32) + 8);   // patch 16 x merge 2 = 32 px a token; + timestamp + markers
        if (o.max_tokens <= 0 || est <= o.max_tokens || n <= 1) break;
        n = std::max(1, std::min(n - 1, (int) ((double) n * o.max_tokens / est)));
    }
    if (o.max_tokens > 0 && est > o.max_tokens)
        throw std::runtime_error("the video needs about " + std::to_string(est) + " tokens even as one frame; " +
                                 std::to_string(o.max_tokens) + " are left in the context");
    // which frames: round(linspace(0, frames - 1, n)) as the reference processor
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = n > 1 ? (int) std::nearbyint(i * (double) (n_src - 1) / (n - 1)) : 0;
    bool picked = false;
    if (dec->start && !dec->start(c.s, (uint32_t) fw, (uint32_t) fh, 0.0f, &picked))
        throw std::runtime_error("could not start the video decoder");
    const size_t fb = (size_t) fw * fh * 3;
    std::vector<std::vector<unsigned char>> frames;
    std::vector<unsigned char> cur(fb);
    int src = 0;   // next source frame to read
    for (int i = 0; i < n; ++i) {
        bool ok = true;
        while (src <= idx[i]) {   // skip to the wanted frame; a repeated index reuses cur
            if (!dec->read_frame(c.s, src == idx[i] ? cur.data() : nullptr, (uint32_t) fw, (uint32_t) fh)) { ok = false; break; }
            ++src;
        }
        if (!ok) break;   // fewer frames than the header said: keep what came
        frames.push_back(cur);
    }
    if (frames.empty()) throw std::runtime_error("could not decode any frame of the video");
    n = (int) frames.size();
    // parts: "<T.T seconds>" before each pair (the pair's mid time; a short last pair repeats its frame), then frames
    std::vector<VideoPart> parts;
    try {
        for (int i = 0; i < n; ++i) {
            if (i % 2 == 0) {
                const int last = std::min(i + 1, n - 1);
                char b[64];
                snprintf(b, sizeof b, "<%.1f seconds>", (idx[i] / (double) si.fps + idx[last] / (double) si.fps) / 2.0);
                parts.push_back({b, nullptr});
            }
            VideoPart p;
            p.bm = mtmd_bitmap_init((uint32_t) fw, (uint32_t) fh, frames[i].data());
            if (!p.bm) throw std::runtime_error("out of memory for video frames");
            mtmd_bitmap_set_mergeable(p.bm, true);
            mtmd_bitmap_set_is_video(p.bm, true);
            const std::string fid = id + ":" + std::to_string(n) + ":" + std::to_string(fw) + "x" + std::to_string(fh) + "+" + std::to_string(i);
            mtmd_bitmap_set_id(p.bm, fid.c_str());
            parts.push_back(std::move(p));
            std::vector<unsigned char>().swap(frames[i]);
        }
    } catch (...) { free_parts(parts); throw; }
    info.n = n; info.fw = fw; info.fh = fh; info.est_tokens = (n + 1) / 2 * ((fw / 32) * (fh / 32) + 8);
    info.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return parts;
#endif
}

} // namespace g9
