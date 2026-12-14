// Qwen3.8 (arch qwen35) forward pass, plain (unfused) decode graph: one token at a time per sequence. Also arch qwen35moe
// (QwenConfig::moe): the same blocks with layer_moe as the FFN.
// Blocks (attention, gated delta net, MLP, MTP) are separate functions so a new release can reuse what matches.
#pragma once
#include <memory>
#include <initializer_list>
#include <string>
#include <utility>
#include <set>
#include <vector>
#include "config.h"
#include "gguf_file.h"
#include "model.h"
#include "ckpt.h"

namespace g9 {

struct QwenOptions {
    int n_ctx = 4096;
    bool dflash_verify = false; // reserve one extra verification row for five DFlash2 drafts
    bool load_mtp = true;
    std::string mtp_path;   // a GGUF holding blk.<n_layer> (nextn), for files without one
    bool kv_q8 = false;     // q8_0 KV cache (272-byte rows; G9_KV=q8_0 also turns it on)
    bool kv_host = false;   // qwen4exp: K / V in pinned host RAM, a VRAM cache of the selected blocks (G9_KV_HOST=1 also)
    int prefill_chunk = 1024;  // batched GEMM prefill: tokens a chunk, halved until it fits in memory (0: off; G9_PCHUNK sets it exactly)
    int n_slots = 1;        // independent sequences, each with its own KV cache, GDN / conv state and MTP h (use_slot)
    std::string ple_path;   // qwen4exp: the GGUF holding per_layer_token_embd (default: G9_PLE, else the model's split siblings)
};

class Gemm;
struct Qwen4OutputLora;
struct Qwen4AttentionLora;

class Qwen35 {
public:
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o);
    ~Qwen35();

    const QwenConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    // RoPE position of KV row i is i + pos_off() for text. An image of n embedding rows on an nx x ny grid advances
    // the position by max(nx, ny), not n (llama.cpp mtmd M-RoPE), so pos_off() <= 0 after images. Per slot.
    int pos_off() const { return pos_off_; }
    void set_pos_off(int o) { pos_off_ = o; }

    void reset();                                   // empty sequence: zero GDN/conv state, KV length 0 (the current slot)
    // slots (QwenOptions::n_slots): every call below works on the current slot's sequence. Switching is O(1) (the
    // state buffers swap) and stream-ordered; not between a forward_n and its commit.
    int n_slots() const { return (int) park_.size(); }
    int slot() const { return slot_; }
    void use_slot(int s);
    // one decode step for B (1..BMAX) different slots: token toks[b] of slot slots[b]. The matvecs run B columns at
    // once; the GDN and attention steps run per column on that slot's state. Returns device logits, row b for slot
    // slots[b]. Per column the arithmetic is decode()'s (the multi-column matvecs are bit-identical per column).
    static constexpr int BMAX = 8;
    const float * decode_batch(const int * slots, const int32_t * toks, int B);
    // one decode step; token >= 0 looks up the embedding, else embd (n_embd floats, host) is the input row.
    // pos4: M-RoPE (t, h, w, e) position; nullptr = text (all four = n_past). Returns device logits.
    const float * decode(int token, const float * embd = nullptr, const int * pos4 = nullptr);
    void logits_to_host(float * out) const;         // n_vocab floats, synchronous
    // the K (1..64) largest logits, ids and values, largest first (equal values: lower id first), synchronous
    void topk_to_host(int K, int32_t * ids, float * vals);
    hipStream_t stream() const { return st_; }

    // ---- multi-token forward (MTP verify, chunked prefill) and the MTP head (ruby)
    static constexpr int NMAX = 5;                  // tokens a forward_n (draft depth <= 4)
    // feed n (1..NMAX) tokens at positions n_past .. n_past + n - 1 WITHOUT committing the recurrent state: logits
    // of every token (logits_n(i), device), the output-normed hidden of every token (h_n(i), device); KV rows are
    // written for all n. Per token the arithmetic is decode()'s, so the logits match decode() bit for bit.
    void forward_n(const int32_t * toks, int n);
    void dflash_forward_n(const int32_t * toks, int n);
    static constexpr int DFLASH_VERIFY_MAX = 6;
    int verify_capacity() const { return o_.dflash_verify ? DFLASH_VERIFY_MAX : NMAX; }
    using AttentionInput = void (*)(void *, int layer, int pos, int rows, const float *, hipStream_t);
    void set_attention_input(AttentionInput tap, void * data) { attention_input_ = tap; attention_input_data_ = data; }
    void commit(int a);                             // keep the first a tokens of the last forward_n (GDN / conv, n_past)
    const float * logits_n(int i) const { return logits_.as<float>() + (size_t) i * c_.n_vocab; }
    const float * h_n(int i) const { return hbuf_.as<float>() + (size_t) i * h_width(); }
    int h_width() const { return c_.qwen4 ? c_.hcw() : c_.n_embd; }   // floats an MTP h row (qwen4exp: the hc-wide residual)
    bool has_mtp() const { return mtp_on_; }
    std::vector<StateRegion> state_regions();       // recurrent state + the pending MTP h (CheckpointStore)
    std::vector<StateRegion> image_prefix_regions(int n);
    void resume_image_prefix(const int32_t * tokens, int n);
    void prepare_checkpoint();
    void restore_checkpoint_prefix(const int32_t * tokens, int n);
    void set_n_past(int n) { n_past_ = n; last_n_ = 0; if (kvh_) kvh_rewind(n); }   // host KV: rows past n come from the ring again
    void bench_depth(int n);                        // bench only: n zero KV rows before the prompt (attention cost of depth n)   // after restoring a checkpoint taken at n tokens
    // the MTP head on n (1..NMAX) pairs (h rows on the device, n_embd apart; tokens) at MTP positions pos0 ..
    // pos0 + n - 1 (its own KV cache). Leaves the last pair's shared-head-normed hidden in mtp_h(); returns the
    // last pair's device logits (nullptr unless want_logits).
    const float * mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd = nullptr);   // embd (host): input rows instead of toks
    const float * mtp_h() const { return mtph_.as<float>(); }
    hipEvent_t prof_lm = nullptr;                   // G9_MTP_PROF (g9-gen): recorded before the lm_head of forward_n / mtp
    int mtp_vocab = 0;                              // > 0: the draft lm_head scores only ids 0 .. mtp_vocab - 1 (BPE merge order)
    int mtp_nlog() const { return mtp_nlog_; }      // logits the last mtp() call wrote (n_vocab, or the reduced count)
    float * hpend() { return hpend_.as<float>(); }  // a device row for the caller's pending h (zeroed by reset)
    float * hcat() { return hcat_.as<float>(); }    // NMAX device rows for the caller to assemble pairs in
    // the K largest of each of nrows device rows (stride floats apart), nrows * K <= 512; ids / vals [row][K]
    void topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv = 0);   // nv: logits a row (0: n_vocab)

    // ---- batched prefill (ruby): n tokens at n_past .. n_past + n - 1, committed, in chunks of pchunk() tokens
    // (GEMM matmuls). mtp_pairs: also run the MTP head over the (h_{j-1}, x_j) pairs (its KV cache) and leave the
    // last h in hpend(). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last
    // token's device logits.
    int pchunk() const { return pm_; }
    const float * prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits = nullptr);
    // an image: n = nx * ny embedding rows (host, n_embd floats each, row-major over the grid) at KV rows n_past ..
    // n_past + n - 1, M-RoPE positions (p, p + row, p + col, 0) with p = n_past + pos_off; then pos_off += max(nx, ny)
    // - n. mtp_pairs: the MTP head gets the image rows as its embedding input. Committed. Returns the last row's
    // device logits.
    const float * prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs);

private:
    void layer_gdn(int il);
    void layer_gdn_n(int il, int nt);              // forward_n: no state write, saves k / v / gates for commit
    void layer_gdn_pf(int il, int nt);             // prefill: the chunk's tokens, state committed
    void layer_attn(int il, const int pos4[4], int nt, int pbase);
    void layer_ffn(int il, int nt = 1);
    // SwiGLU on xn_ (nt rows) into out: the dense FFN (ffn_gate / up / down) or qwen35moe's shared expert (*_shexp)
    void ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out);
    void layer_moe(int il, int nt);                // qwen35moe FFN into t_: routed experts + the gated shared expert
    void layer_gdn_b(int il, const int * slots, int B);                     // decode_batch: per-slot GDN state
    void layer_attn_b(int il, const int * slots, int B);                    // decode_batch: per-slot KV cache
    std::vector<DevBuf> & st_kv(int s, bool v) { return s == slot_ ? (v ? kv_v_ : kv_k_) : (v ? park_[s].kv_v : park_[s].kv_k); }
    std::vector<DevBuf> & st_ssm(int s) { return s == slot_ ? ssm_ : park_[s].ssm; }
    std::vector<DevBuf> & st_conv(int s) { return s == slot_ ? conv_ : park_[s].conv; }
    int & st_np(int s) { return s == slot_ ? n_past_ : park_[s].n_past; }
    int & st_po(int s) { return s == slot_ ? pos_off_ : park_[s].pos_off; }
    AttentionInput attention_input_ = nullptr;
    void * attention_input_data_ = nullptr;
    bool q4_short_verify_ = false;
    int mv_cols_ = NMAX;                   // matvec (not GEMM) up to this many columns (decode_batch: BMAX)
    void mv(const std::string & name, const float * x, int64_t K, float * out, int nt = 1, bool add_lora = true);   // quantise x (if needed) + matvec
    // several matrices on the same x; a prefill chunk runs them as one GEMM (G9_GEMM_NOFUSE=1: separately)
    void mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt);
    void mvq(const DevMat & W, float * out);
    int mv_split(const std::string & name, const float * x, int64_t K, float * out);   // split-K partials; returns their count
    void norm_q8(const float * add, const float * w, int nt = 1);                              // x += add; xn = rms(x) * w (+ q8)                                       // matvec on the current q8 buffer

    const DevMat & M(const std::string & n) const;     // trunk weights, else the drafter file's
    const float * Vv(const std::string & n) const;

    const GGUFFile & f_;
    std::unique_ptr<GGUFFile> mf_;         // drafter file (QwenOptions::mtp_path)
    Weights mw_;
    QwenConfig c_;
    QwenOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    int pos_off_ = 0;                      // RoPE position - KV row (images)
    const int * img_pos_ = nullptr;        // device, 4 ints a token: per-token M-RoPE positions of the current chunk (prefill_embd)
    DevBuf posb_;                          // img_pos_ storage

    // per layer state
    std::vector<DevBuf> kv_k_, kv_v_;      // f16 [n_ctx][n_head_kv][head_dim], attention layers
    std::vector<DevBuf> ssm_, conv_;       // fp32 [v_heads][128][128], [conv_dim][kernel-1], recurrent layers
    // scratch
    DevBuf xres_[2];                       // residual stream, ping-pong (the fused add+norm writes the other one)
    int cur_ = 0;
    DevBuf xn_, q8_, t_, qkv_, z_, beta_, alpha_, co_, g_, b_, go_, gn_, qg_, kk_, vv_, q_, gate_, ao_, fg_, fu_, fh_, logits_, scores_;
    std::vector<float> hrow_;
    DevBuf q8b_;                           // a second q8_1 buffer (fused kernels write it while q8_ is still read)
    DevBuf tkv_, tki_;                     // top-K: per-block candidates (topk_to_host)
    float * tk_host_ = nullptr;            // pinned: K values then K ids
    DevBuf attn_part_;                     // split-K attention partials (k_attn_split)
    bool attn_old_ = false;                // G9_ATTN_OLD=1: the one-block-a-head kernel
    bool kvq8_ = false;                    // q8_0 KV rows (QwenOptions::kv_q8)
    int64_t kv_rb_ = 0;                    // bytes a (position, kv head) KV row
    DevBuf gpf_;   // GDN prefill scratch
    DevBuf hbuf_, gsv_, qkvs_, cl_, mtpe_, cat_, mtph_, mtplog_, hpend_, hcat_;   // forward_n / commit / MTP
    int mtp_nlog_ = 0;
    size_t gsv_per_ = 0, qkvs_per_ = 0;
    int64_t qst_ = 0;                      // floats between forward_n's saved qkv rows (k_gdn_commit); 0: conv_dim
    int n_recr_ = 0, last_n_ = 0;
    bool mtp_on_ = false;
    bool fuse_ = true;                     // fused small-op kernels (G9_NO_FUSE=1: the separate kernels, for A/B)
    const float * q8_src_ = nullptr;       // what q8_ currently holds (to reuse a quantisation)
    int pm_ = 0;                           // prefill chunk (0: no GEMM prefill)
    int pf_min_ = 26;                      // prefill() below this many tokens: forward_n chunks (G9_PF_MIN)
    std::unique_ptr<Gemm> gemm_;
    // qwen35moe scratch: router logits [NB][n_expert]; ids [NB][K], weights [NB][K], shared gate [NB] (msel_); expert rows
    // (decode / forward_n: the (token, slot) pairs z = t K + k; a prefill chunk: rows grouped by expert, padded to 8):
    // q8_1 input (myq_), gate / up out, h (q8_1), down out; the shared expert's out; the row tables (prefill)
    DevBuf mlog_, msel_, myq_, mg_, mu_, mhq_, mdn_, msh_, mrow_;
    DevBuf mroute_arrivals_;              // per-token completion counters for the MXFP4 router
    std::vector<int> mids_h_, mrow_h_;
    int mrows_max_ = 0, mnb_ = 0;
    bool moe_check_ = false;               // G9_MOE_CHECK=1 (debug): grouped expert matvecs vs one mv_q8 an expert, first decode step
    std::set<int> moe_checked_;            // the layers G9_MOE_CHECK has checked
    struct SlotState {                     // a parked slot's sequence state (the current slot's lives in the members)
        std::vector<DevBuf> kv_k, kv_v, ssm, conv;
        DevBuf hpend, cl;
        int n_past = 0, pos_off = 0;
    };
    std::vector<SlotState> park_;          // n_slots entries; park_[slot_] is empty while slot_ is current
    int slot_ = 0;
    void build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl);

    // ---- qwen4exp (QwenConfig::qwen4): qwen4.inc (kernels), qwen4_host.inc (these). DRAFT: one slot, dense QSA (phase 1)
    std::unique_ptr<Qwen4AttentionLora> q4_attention_lora_;
    void q4_load_attention_lora();
    void q4_add_attention_lora(const std::string & name, const float * x, float * out, int rows, int stride);
    bool q4_try_ssm_out_lora(int layer, const DevMat & base, int rows);
    bool q4_try_ssm_out_nt6(const DevMat & base, int rows);
    bool q4_try_qkv_lora(int layer, const float * x, float * q, float * k, float * v, int rows);
    bool q4_try_qkvz_lora(int layer, const float * x, float * qkv, float * z, int rows,
                         int qkv_stride, int z_stride, bool project_base);
    void q4_add_qkvz_attention_lora(int layer, const float * x, float * out, int rows, int stride);
    std::unique_ptr<Qwen4OutputLora> q4_output_lora_;
    void q4_output(const float * hidden, float * logits, int rows = 1);
    void q4_add_output_lora(const float * hidden, float * logits, int rows, int count);
    const float * q4_decode(int token, const float * embd, const int * pos4);
    void q4_forward_n(const int32_t * toks, int n);
    const float * q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits);
    const float * q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd);
    void q4_embed(const float * rows, int nt);                   // host embedding rows -> hres_ (hc copies)
    void q4_body(int nt, const int pos4[4], int pbase, int mode); // the trunk on hres_ (mode 0 decode, 1 forward_n, 2 prefill):
                                                                 // h -> hbuf_, the final mixer's output -> xn_
    // mixer p ("blk.N.hc_attn_", "output_hc_", ..) on R -> xn_ (+ q8_), hinj_; bo (not null): first R += bo x 2 sigmoid(hinj_)
    // (the previous block's combine, fused into the mixer's norm on the decode path)
    void hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo = nullptr);
    bool q4_hc_bf16(const std::string & p, const DevMat & Wd, const DevMat & Wu, float * R, int nt, bool inject, const float * bo);
    float * q4_stage(int which, int n);   // pinned host rows (which 0: embedding, 1: PLE) for n <= pin_cap_ tokens, else null
    float * pin_ = nullptr;               // 2 pin_cap_ E floats; the last upload from it is pin_ev_ (waited before a refill)
    hipEvent_t pin_ev_ = nullptr;
    int pin_cap_ = 0;
    void hc_post(int nt);                                        // hres_ += t_ x 2 sigmoid(hinj_)
    float * q4_inj();                                            // the hinj_ half with the latest inject
    int hinj_p_ = 0;                                             // hinj_ ping-pong (fused mixer: reads one half, writes the other)
    bool q4_k_ffn(int il, int nt, const DevMat & gate, const DevMat & up, const DevMat & down,
                   const float * router, const float * shared_router, const float * x,
                   int * ids, float * weights, float * shared_gate);
    bool q4_moe(int il, int nt);                                 // the fused decode MoE (qwen4_host.inc); false: not applicable
    float * q4_qkvz(int il);                                     // GDN decode qkv + z in one matvec; returns z (null: not applicable)
    const DevMat * q4_qkvz_mat(int il);                          // its checks + tune entry: the merged qkv+z matrix, or null
    void ple_prep(const int32_t * toks, int n);                  // host: the n-gram windows (ple_all_); ple_apply gathers
    void ple_gather();                                           // host: hash + gather of ple_all_ -> pemb_ (overlaps layer 0)
    std::vector<int64_t> ple_all_;                               // ngram - 1 history tokens + the ple_n_ pending ones
    int ple_n_ = 0;
    void ple_apply(int nt);                                      // pemb_ -> hres_ (gate, dilated causal conv)
    void ple_commit(const int32_t * toks, int a);                // conv history + token history after a committed tokens
    const float * q4_prefill_image(const float * embd, int nx, int ny, bool mtp_pairs);
    void q4_record_pool_positions(int pbase, int nt);
    DevBuf q4_pool_pos_;   // position of each QSA pool’s first KV row; allocated on first image
    void qsa_index(int il, int nt, int pbase);                   // indexer cache: raw + pooled keys (phase 2 groundwork)
    std::unique_ptr<GGUFFile> pf_;                               // the file holding per_layer_token_embd (null: the model file)
    const TensorInfo * pemb_t_ = nullptr;
    DevBuf hres_, hxn_, hli_, hlo2_, hgate_, hinj_;              // hc residual [NB][hc E]; mixer: norms, down_inject out, silu(lo), gate, inject
    DevBuf pemb_, pkey_, pval_, pg_, pn_, pconv_;                // PLE: n-gram rows, key, value, gated value, conv input; conv history (2 halves)
    int pcp_ = 0;                                                // the current pconv_ half
    std::vector<int32_t> ptok_;                                  // the last ngram - 1 committed tokens, oldest first (-1: none)
    std::vector<int32_t> fwd_toks_;                              // the last forward_n's tokens (commit feeds the PLE history)
    std::vector<float> prow_;                                    // host n-gram rows
    std::vector<DevBuf> ik_, ip_;                                // per attention layer: raw [n_ctx][DI], pooled [n_ctx / P][DI] indexer keys (f16)
    DevBuf kidx_;
    bool idx_on_ = false;                                        // G9_QSA_IDX=1: fill the indexer cache (unused until phase 2)
    bool qsa_dense_ = false;                                     // G9_QSA_DENSE=1: dense past the exact range (not upstream's math)
    // QSA selection past the dense-exact range and the host-RAM KV cache (qwen4_qsa.inc)
    bool q4_attn(int il, const int pos4[4], int nt, int pbase);  // layer_attn's QSA path; false: every token in the dense range
    void qsa_init(const QwenOptions & o, size_t NB);
    void qsa_free();
    void qsa_attn_q(int il, int qt0, int a, int n);
    void qsa_bench_depth(int n);
    bool kvh_get(int il, int a, int n);
    void kvh_reset();
    void kvh_flush();
    void kvh_rewind(int n);
    static bool qsa_kv_host_env();
    static int qsa_half(const QwenOptions & o);
    static int qsa_slots();
    static int qsa_group();
public:
    static size_t qsa_kv_rows(const QwenConfig & c, const QwenOptions & o);   // rows of an attention layer's K / V buffers
    bool kv_host() const { return kvh_; }
private:
    bool qsa_on_ = false;                                        // selection past the dense-exact range (n_ctx > top_k + P - 1; G9_QSA=0: off)
    bool kvh_ = false;                                           // host KV (G9_KV_HOST=1, QwenOptions::kv_host)
    int qsa_kb_ = 0, qsa_H_ = 0, qsa_W_ = 0, qsa_S_ = 0;         // blocks picked; host KV ring half / ring rows (n_ctx without host KV) / cache slots
    int64_t qsa_ldsc_ = 0;
    int qsa_ldsel_ = 0;
    DevBuf qir_, qiq_, qsc_, qsel_, qpart_;                      // indexer q (raw, normed + rotated), scores, lists, attention partials
    std::vector<uint8_t *> hk_, hv_, hik_, hkd_, hvd_;           // host KV: pinned K / V / raw indexer rows (n_ctx), device views
    std::vector<DevBuf> kmap_, krev_, kstamp_;                   // host KV per layer: block -> slot, slot -> block, slot's last step
    DevBuf kneed_, kst_, kmiss_;
    int * kflag_ = nullptr;                                      // pinned copy of kst_
    int kstep_ = 0, hc_ = 0;                                     // host KV: step counter; rows [0, hc_) are in host RAM
};

} // namespace g9
