#include "vision.h"
#include "text.h"
#include "chat.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>

#include "vision_backend.inc"

namespace g9 {

Vision::Vision(const std::string & mmproj, const Text & tx, int n_threads) : Vision(mmproj, tx.model(), n_threads) {}

Vision::Vision(const std::string & mmproj, llama_model * model, int n_threads) {
    mtmd_context_params mp = mtmd_context_params_default();
    encoder_backend_ = configure_vision_backend(mp);
    mp.n_threads = n_threads > 0 ? n_threads : (int) std::max(1u, std::thread::hardware_concurrency());
    mp.print_timings = false;
    mp.warmup = false;
    ctx_ = mtmd_init_from_file(mmproj.c_str(), model, mp);
    if (!ctx_) throw std::runtime_error("Vision: could not load " + mmproj);
    if (!mtmd_support_vision(ctx_)) throw std::runtime_error("Vision: " + mmproj + " has no vision encoder");
}

Vision::~Vision() { if (ctx_) mtmd_free(ctx_); }

const char * Vision::marker() const { return mtmd_get_marker(ctx_); }

mtmd_input_chunks * Vision::chunks(const common_chat_params & p, const std::vector<std::string> & images) {
    // bitmaps, in order
    struct BmFree { void operator()(mtmd_bitmap * b) const { mtmd_bitmap_free(b); } };
    std::vector<std::unique_ptr<mtmd_bitmap, BmFree>> bms;
    for (auto & im : images) {
        mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(ctx_, (const unsigned char *) im.data(), im.size(), false,
                                                                        mtmd_helper_init_opt_default());
        if (!w.bitmap) throw std::runtime_error("could not decode an image (supported: jpg, png, bmp, gif)");
        if (mtmd_bitmap_is_audio(w.bitmap)) { mtmd_bitmap_free(w.bitmap); throw std::runtime_error("audio input is not supported"); }
        bms.emplace_back(w.bitmap);
    }
    // parts: each prompt part split at the marker; template text parses special tokens, user content does not
    const std::string mk = marker();
    std::vector<std::string> texts;
    std::vector<std::pair<int, bool>> plan;   // (text index or -1 - bitmap index, parse_special)
    size_t nb = 0;
    for (auto & part : p.prompt.parts) {
        size_t a = 0;
        for (;;) {
            const size_t m = part.text.find(mk, a);
            const std::string t = part.text.substr(a, m == std::string::npos ? std::string::npos : m - a);
            if (!t.empty()) { texts.push_back(t); plan.push_back({(int) texts.size() - 1, !part.is_input}); }
            if (m == std::string::npos) break;
            if (nb >= bms.size()) throw std::runtime_error("more image markers than images");
            plan.push_back({-1 - (int) nb++, false});
            a = m + mk.size();
        }
    }
    if (nb != bms.size()) throw std::runtime_error("more images than image markers");
    std::vector<mtmd_input_text> it(plan.size());
    std::vector<mtmd_input_part> parts(plan.size());
    std::vector<const mtmd_input_part *> pp(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        if (plan[i].first >= 0) {
            const std::string & t = texts[plan[i].first];
            it[i] = {t.c_str(), t.size(), false, plan[i].second};
            parts[i] = {&it[i], nullptr};
        } else parts[i] = {nullptr, bms[-1 - plan[i].first].get()};
        pp[i] = &parts[i];
    }
    mtmd_input_chunks * ch = mtmd_input_chunks_init();
    // add_special: BOS per the vocab, as Text::prompt_tokens (Qwen: none)
    if (mtmd_tokenize_from_parts(ctx_, ch, pp.data(), pp.size(), true) != 0) {
        mtmd_input_chunks_free(ch);
        throw std::runtime_error("could not tokenize the prompt with images");
    }
    return ch;
}

std::vector<VisionSeg> Vision::segments(const common_chat_params & p, const std::vector<std::string> & images, int n_embd) {
    struct ChFree { void operator()(mtmd_input_chunks * c) const { mtmd_input_chunks_free(c); } };
    std::unique_ptr<mtmd_input_chunks, ChFree> ch(chunks(p, images));
    std::vector<VisionSeg> out;
    encode_ms = 0;
    cache_hits = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch.get()); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(ch.get(), i);
        const auto ty = mtmd_input_chunk_get_type(c);
        if (ty == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            if (!out.empty() && !out.back().image) out.back().toks.insert(out.back().toks.end(), t, t + n);
            else { VisionSeg s; s.toks.assign(t, t + n); out.push_back(std::move(s)); }
            continue;
        }
        if (ty != MTMD_INPUT_CHUNK_TYPE_IMAGE) throw std::runtime_error("only image media is supported");
        const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(c);
        const size_t n = mtmd_input_chunk_get_n_tokens(c);
        VisionSeg s;
        s.image = true;
        s.id = mtmd_input_chunk_get_id(c) ? mtmd_input_chunk_get_id(c) : "";
        // the grid from llama.cpp's own decoder positions (pos_0 = 0): x = col, y = row; check the layout is the
        // M-RoPE one Qwen35::prefill_embd builds (t = p, row, col, 0; n_pos = max(nx, ny))
        for (size_t k = 0; k < n; ++k) {
            const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
            s.nx = std::max(s.nx, (int) q.x + 1); s.ny = std::max(s.ny, (int) q.y + 1);
        }
        bool ok = (size_t) s.nx * s.ny == n && mtmd_image_tokens_get_n_pos(im) == std::max(s.nx, s.ny);
        for (size_t k = 0; ok && k < n; ++k) {
            const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
            ok = q.t == 0 && q.x == (int) (k % s.nx) && q.y == (int) (k / s.nx) && q.z == 0;
        }
        if (!ok) throw std::runtime_error("this mmproj's image positions are not supported (M-RoPE grid only)");
        // the encoder cache: the id is the SHA-256 of the image file (mtmd), so a repeated image skips the encoder
        const size_t ne = n * (size_t) n_embd;
        auto hit = cache_.begin();
        while (hit != cache_.end() && (hit->first != s.id || hit->second.size() != ne)) ++hit;
        if (!s.id.empty() && hit != cache_.end()) {
            s.embd = hit->second;
            cache_.splice(cache_.begin(), cache_, hit);
            ++cache_hits;
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(ctx_, c) != 0) throw std::runtime_error("image encoding failed");
            encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const float * e = mtmd_get_output_embd(ctx_);
            s.embd.assign(e, e + ne);
            if (!s.id.empty() && ne * sizeof(float) <= cache_max) {
                cache_.emplace_front(s.id, s.embd);
                cache_bytes_ += ne * sizeof(float);
                while (cache_bytes_ > cache_max) { cache_bytes_ -= cache_.back().second.size() * sizeof(float); cache_.pop_back(); }
            }
        }
        out.push_back(std::move(s));
    }
    return out;
}

} // namespace g9
