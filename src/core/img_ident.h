// Image spans by full identity (Inkling still images): what a decoder state or a checkpoint depends on beyond its
// tokens. Placeholder token ids are derived from the image hash but are not trusted alone.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace g9 {

struct ImgKey {
    int at = 0, rows = 0;   // first position, row count
    std::string id;         // the image's SHA-256 (hex)
    bool operator==(const ImgKey & o) const { return at == o.at && rows == o.rows && id == o.id; }
};

// where two span lists stop agreeing below n: the start of the first span (in either) that the other does not hold
// identically; n if they agree
inline size_t img_agree(const std::vector<ImgKey> & a, const std::vector<ImgKey> & b, size_t n) {
    size_t cut = n;
    auto one = [&](const std::vector<ImgKey> & x, const std::vector<ImgKey> & y) {
        for (auto & k : x) {
            if ((size_t) k.at >= cut) continue;
            bool same = false;
            for (auto & o : y) if (o == k) { same = true; break; }
            if (!same) cut = (size_t) k.at;
        }
    };
    one(a, b); one(b, a);
    return cut;
}

// a checkpoint's identity beyond its tokens: the spans starting below n ("" for none). Stored on the checkpoint with
// its bytes (CheckpointStore ident), so a restore takes only bytes saved with these very images
inline std::string img_ident(const std::vector<ImgKey> & spans, size_t n) {
    std::string s;
    for (auto & k : spans)
        if ((size_t) k.at < n) s += std::to_string(k.at) + "," + std::to_string(k.rows) + "," + k.id + ";";
    return s;
}

} // namespace g9
