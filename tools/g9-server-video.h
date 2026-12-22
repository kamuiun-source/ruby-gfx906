// g9-server's video_url parts and /v1/models media meta (src/text/video.h does the decoding). Included by g9-server.cpp
// after its `json` alias.
#pragma once
#include "vision.h"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// a file named by a video_url: only under --video-dir (a client must not read other files of the server)
static std::string read_video_file(std::string path, const std::string & dir) {
    if (dir.empty()) throw std::runtime_error("video_url: file paths need the server started with --video-dir (else send a data: URL)");
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    char rd[PATH_MAX], rp[PATH_MAX];
    if (!realpath(dir.c_str(), rd)) throw std::runtime_error("video_url: --video-dir does not exist");
    if (path.empty() || path[0] != '/') path = std::string(rd) + "/" + path;
    if (!realpath(path.c_str(), rp)) throw std::runtime_error("video_url: no such file under --video-dir");
    const std::string d = std::string(rd) + "/", f = rp;
    if (f.compare(0, d.size(), d) != 0) throw std::runtime_error("video_url: the file is not under --video-dir");
    FILE * fp = fopen(rp, "rb");
    if (!fp) throw std::runtime_error("video_url: cannot read the file");
    std::string out;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, fp)) > 0) {
        out.append(buf, n);
        if (out.size() > ((size_t) 1 << 30)) { fclose(fp); throw std::runtime_error("video_url: the file is over 1 GiB"); }
    }
    fclose(fp);
    return out;
}

// {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..." | "/path/under/video-dir.mp4", "fps": F, "max_frames": N}}
// ("video_url" may also be the URL string itself)
static VisionMedia video_part(const json & part, const VideoOpts & def, const std::string & dir, std::string (*b64)(const std::string &)) {
    const json vu = part.contains("video_url") ? part["video_url"] : json();
    const std::string url = vu.is_string() ? vu.get<std::string>() : vu.is_object() ? vu.value("url", "") : "";
    VisionMedia m;
    m.video = true;
    m.vo = def;
    if (vu.is_object()) {
        if (vu.contains("fps") && vu["fps"].is_number()) m.vo.fps = std::min(30.0f, std::max(0.05f, vu["fps"].get<float>()));
        if (vu.contains("max_frames") && vu["max_frames"].is_number_integer()) m.vo.max_frames = std::min(768, std::max(1, vu["max_frames"].get<int>()));
    }
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
            throw std::runtime_error("video_url: data: URLs must be base64");
        m.bytes = b64(url.substr(comma + 1));
    } else if (!url.empty()) m.bytes = read_video_file(url, dir);
    if (m.bytes.empty()) throw std::runtime_error("video_url: no video (give a data: URL or a file under --video-dir)");
    return m;
}

static void video_log(const VideoInfo & v) {
    fprintf(stderr, "g9-server: video %dx%d, %d frames at %.2f fps -> %d frames %dx%d (%d pairs, ~%d tokens), decoded in %.0f ms\n",
            v.src_w, v.src_h, v.n_src, v.src_fps, v.n, v.fw, v.fh, (v.n + 1) / 2, v.est_tokens, v.ms);
}

// /v1/models data[0].meta with --mmproj: {"vision": true, "video": bool, "video_fps": F, "video_max_frames": N}
static json video_meta(const Vision & vis, const VideoOpts & def) {
    json m = {{"vision", true}, {"video", vis.video()}};
    if (vis.video()) { m["video_fps"] = def.fps; m["video_max_frames"] = def.max_frames; }
    return m;
}
