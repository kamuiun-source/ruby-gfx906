#include "qwen4_dflash2.h"

#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "qwen35.h"
#include "text.h"

#if defined(GGML_USE_HIP)
#include "../../../third_party/llama.cpp/ggml/src/ggml-cuda/ruby-dflash2-q8-head.cuh"
#include "../../../third_party/llama.cpp/ggml/src/ggml-cuda/ruby-dflash2-q6-head.cuh"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {
namespace {

constexpr int hidden = 2048;
constexpr int inject_batch = 256;
constexpr int max_depth = Qwen35::DFLASH_VERIFY_MAX - 1;
constexpr std::array<int64_t, 5> tap_layers{20, 24, 28, 32, 36};
constexpr size_t tap_width = hidden * tap_layers.size();

struct HostFree {
    void operator()(float * buffer) const { (void) hipHostFree(buffer); }
};

struct DeviceFree {
    void operator()(void * buffer) const { (void) hipFree(buffer); }
};
using PackedHead = std::unique_ptr<void, DeviceFree>;

struct ModelWeights {
    const GGUFFile & draft;
    const GGUFFile & target;
    PackedHead & head;

    static void upload(ggml_tensor * tensor, void * data) {
        const auto & self = *static_cast<const ModelWeights *>(data);
        const char * name = ggml_get_name(tensor);
        const TensorInfo * info = self.draft.find(name);
        const GGUFFile * file = &self.draft;
        if (!info) {
            file = &self.target;
            info = file->find(name);
            if (!info && std::strcmp(name, "output.weight") == 0)
                info = file->find("token_embd.weight");
        }
        if (!info || tensor->type != info->type || ggml_nbytes(tensor) != info->nbytes)
            throw std::runtime_error(std::string("DFlash2: invalid tensor ") + name);
        ggml_backend_tensor_set(tensor, file->data(*info), 0, info->nbytes);
#if defined(GGML_USE_HIP)
        if (!self.head) self.head.reset(ruby_prepare_dflash2_q8_head(tensor));
        if (!self.head) self.head.reset(ruby_prepare_dflash2_q6_head(tensor));
#endif
    }
};

llama_model * load_drafter(const std::string & path, const GGUFFile & target, PackedHead & head) {
    GGUFFile draft;
    draft.open(path);
    const auto layers = draft.get_int_arr("dflash.target_layers");
    const auto sliding = draft.get_int_arr("dflash.attention.sliding_window_pattern");
    const int64_t window = draft.get_int("dflash.attention.sliding_window", 0);
    if (draft.arch() != "dflash" || !std::equal(layers.begin(), layers.end(), tap_layers.begin(), tap_layers.end()) ||
        !draft.get_int("dflash.attention.causal", 0) || window != 2048 || sliding.size() != 5 ||
        !std::all_of(sliding.begin(), sliding.end(), [](int64_t v) { return v == 1; }))
        throw std::runtime_error("DFlash2: expected the causal RadixArk Qwen4-35B-A3B draft");

    ggml_context * raw_tensors = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
        gguf_init_from_file(path.c_str(), {true, &raw_tensors}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(raw_tensors, ggml_free);
    if (!metadata || !tensors) throw std::runtime_error("DFlash2: unable to read GGUF metadata");

    const std::array<const char *, 2> shared{"token_embd.weight", "output.weight"};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> shared_tensors(
        ggml_init({shared.size() * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!shared_tensors) throw std::runtime_error("DFlash2: unable to allocate tensor metadata");
    for (const char * name : shared) {
        if (draft.find(name)) continue;
        const auto * info = target.find(name);
        if (!info && std::strcmp(name, "output.weight") == 0) info = target.find(shared.front());
        if (!info) throw std::runtime_error(std::string("DFlash2: target has no ") + name);
        auto * tensor = ggml_new_tensor_2d(shared_tensors.get(), info->type, info->ne[0], info->ne[1]);
        ggml_set_name(tensor, name);
        gguf_add_tensor(metadata.get(), tensor);
    }

    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.use_extra_bufts = false;
    int device;
    G9_CK(hipGetDevice(&device));
    const auto gpu_name = "ROCm" + std::to_string(device);
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name(gpu_name.c_str()), nullptr};
    if (!devices[0]) throw std::runtime_error("DFlash2 requires a ROCm ggml backend");
    params.devices = devices;
    ModelWeights weights{draft, target, head};
    return llama_model_init_from_user(metadata.get(), ModelWeights::upload, &weights, params);
}

#include "qwen4_dflash2_p_min.inc"

} // namespace

DFlash2Options DFlash2Options::from_env() {
    DFlash2Options options;
    const char * path = std::getenv("G9_DFLASH2");
    if (!path || !*path) return options;
    options.path = path;
    options.p_min = dflash2_p_min_from_env();
    if (const char * reuse = std::getenv("G9_DFLASH2_KV_REUSE"))
        options.reuse_prefix = std::strcmp(reuse, "1") == 0;
    if (const char * depth = std::getenv("G9_DFLASH2_DEPTH")) {
        const char * end = depth + std::strlen(depth);
        const auto parsed = std::from_chars(depth, end, options.depth);
        if (parsed.ec != std::errc() || parsed.ptr != end || options.depth < 1 || options.depth > max_depth)
            throw std::runtime_error("G9_DFLASH2_DEPTH must be between 1 and 5");
    }
    return options;
}

struct Qwen4DFlash2::Impl {
    PackedHead packed_head;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::unique_ptr<float, HostFree> taps;
    Qwen35 * target = nullptr;
    int next_pos = 0;
    int capacity = 0;
    int depth = 0;
    float p_min = 0.0f;
    int mask = 0;
    int top_k = 0;
    int vocab = 0;
    bool reuse_prefix = false;
    bool prefix_ready = false;
    common_batch batch;

    static void capture(void * data, int layer, int pos, int rows, const float * x, hipStream_t stream) {
        auto & self = *static_cast<Impl *>(data);
        const auto layer_it = std::find(tap_layers.begin(), tap_layers.end(), layer);
        if (layer_it == tap_layers.end()) return;
        const int end = pos + rows;
        const int start = std::max(pos, self.next_pos);
        for (int p = start; p < end;) {
            const int index = p % self.capacity;
            const int count = std::min(end - p, self.capacity - index);
            float * dst = self.taps.get() + index * tap_width + (layer_it - tap_layers.begin()) * hidden;
            G9_CK(hipMemcpy2DAsync(dst, tap_width * sizeof(float), x + (p - pos) * hidden,
                hidden * sizeof(float), hidden * sizeof(float), count, hipMemcpyDeviceToHost, stream));
            p += count;
        }
    }

    void run() {
        const int result = llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (result != 0) throw std::runtime_error("DFlash2: llama decode returned " + std::to_string(result));
    }
};

Qwen4DFlash2::Qwen4DFlash2(const DFlash2Options & options, const GGUFFile & target, int n_ctx)
    : impl_(std::make_unique<Impl>()) {
    auto & d = *impl_;
    d.model.reset(load_drafter(options.path, target, d.packed_head));
    if (!d.model || llama_model_dflash_variant(d.model.get()) != LLAMA_DFLASH_VARIANT_DFLASH2 ||
        llama_model_n_embd(d.model.get()) != hidden)
        throw std::runtime_error("DFlash2: unable to load Qwen4 drafter");
    const auto * vocab = llama_model_get_vocab(d.model.get());
    d.vocab = llama_vocab_n_tokens(vocab);
    d.mask = llama_vocab_mask(vocab);
    d.top_k = llama_model_dflash_selector_top_k(d.model.get());
    d.depth = options.depth;
    d.p_min = options.p_min;
    d.reuse_prefix = options.reuse_prefix;
    d.capacity = llama_model_n_swa(d.model.get()) + Qwen35::DFLASH_VERIFY_MAX;
    if (d.mask < 0 || d.mask >= d.vocab || d.top_k < 1 || d.top_k > 32 || d.capacity <= Qwen35::DFLASH_VERIFY_MAX)
        throw std::runtime_error("DFlash2: invalid vocabulary, selector or attention window");
    auto params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = inject_batch;
    params.n_ubatch = inject_batch;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.swa_full = false;
    d.context.reset(llama_init_from_model(d.model.get(), params));
    if (!d.context) throw std::runtime_error("DFlash2: unable to create draft context");
    llama_set_embeddings_nextn(d.context.get(), true, false);
    llama_set_causal_attn(d.context.get(), true);
    d.batch = common_batch(d.context.get());

    float * pinned = nullptr;
    G9_CK(hipHostMalloc(reinterpret_cast<void **>(&pinned), d.capacity * tap_width * sizeof(float)));
    d.taps.reset(pinned);
    fprintf(stderr, "DFlash2: loaded Qwen4 drafter, width %d, window %d\n", d.depth, llama_model_n_swa(d.model.get()));
}

Qwen4DFlash2::~Qwen4DFlash2() = default;
int Qwen4DFlash2::depth() const { return impl_->depth; }
int Qwen4DFlash2::prefill_limit() const { return impl_->capacity - Qwen35::DFLASH_VERIFY_MAX; }

void Qwen4DFlash2::begin(Qwen35 & target, int prompt_rows) {
    auto & d = *impl_;
    discard_prefix();
    if (!target.cfg().qwen4 || target.cfg().n_embd != hidden || target.cfg().n_layer != 40 ||
        target.n_vocab() != d.vocab || target.n_past() != 0 || target.pos_off() != 0)
        throw std::runtime_error("DFlash2: expected a fresh Qwen4-35B-A3B text sequence");
    llama_memory_clear(llama_get_memory(d.context.get()), false);
    d.next_pos = std::max(0, prompt_rows - prefill_limit());
    d.target = &target;
    target.set_attention_input(Impl::capture, &d);
}

bool Qwen4DFlash2::resume(Qwen35 & target, const std::vector<int32_t> & previous, const std::vector<int32_t> & prompt) {
    auto & d = *impl_;
    if (!d.prefix_ready || d.target || target.pos_off() != 0 || d.next_pos != target.n_past() ||
        previous.empty() || previous.size() != size_t(d.next_pos) || previous.size() >= prompt.size() ||
        !std::equal(previous.begin(), previous.end(), prompt.begin()))
        return false;
    d.prefix_ready = false;
    d.target = &target;
    target.set_attention_input(Impl::capture, &d);
    return true;
}

void Qwen4DFlash2::discard_prefix() { impl_->prefix_ready = false; }

void Qwen4DFlash2::finish(bool keep_prefix) {
    auto & d = *impl_;
    if (!d.target) return;
    if (d.reuse_prefix && keep_prefix) {
        try {
            // A terminal verification step can leave committed rows in the
            // feature buffer without having injected them into the drafter.
            if (d.next_pos != d.target->n_past()) inject(d.target->n_past());
            d.prefix_ready = true;
        } catch (const std::exception & e) {
            fprintf(stderr, "DFlash2: unable to retain prefix: %s\n", e.what());
        }
    }
    d.target->set_attention_input(nullptr, nullptr);
    G9_CK(hipStreamSynchronize(d.target->stream()));
    d.target = nullptr;
}

void Qwen4DFlash2::inject(int end) {
    auto & d = *impl_;
    if (!d.target || end != d.target->n_past() || end - d.next_pos > d.capacity || end < d.next_pos)
        throw std::runtime_error("DFlash2: invalid committed range");
    G9_CK(hipStreamSynchronize(d.target->stream()));
    while (d.next_pos < end) {
        d.batch.clear();
        const int stop = std::min(end, d.next_pos + inject_batch);
        for (int p = d.next_pos; p < stop; ++p) {
            const llama_pos pos[4] = {p, p, p, 0};
            const float * row = d.taps.get() + p % d.capacity * tap_width;
            d.batch.add_embd({row, 1, tap_width}, pos, 0, false);
        }
        d.run();
        d.next_pos = stop;
    }
}

int Qwen4DFlash2::draft(int32_t anchor, int limit, int32_t * output) {
    auto & d = *impl_;
    const int start = d.next_pos;
    d.batch.clear();
    for (int i = 0; i <= limit; ++i)
        d.batch.add(i == 0 ? anchor : d.mask, start + i, 0, false);
    d.run();
    const float * lattice = llama_get_embeddings_nextn(d.context.get());
    if (!lattice) throw std::runtime_error("DFlash2: selector output missing");
    int previous = 0;
    int proposed = 0;
    for (int i = 1; i <= limit; ++i) {
        const float * row = lattice + i * hidden;
        const float * scores = row + d.top_k + previous * d.top_k;
        previous = int(std::max_element(scores, scores + d.top_k) - scores);
        if (dflash2_below_confidence(scores, d.top_k, previous, d.p_min)) break;
        const float token = row[previous];
        if (!(token >= 0 && token < d.vocab))
            throw std::runtime_error("DFlash2: selector produced an invalid token");
        output[proposed++] = static_cast<int32_t>(token);
    }
    if (!llama_memory_seq_rm(llama_get_memory(d.context.get()), 0, start, -1))
        throw std::runtime_error("DFlash2: unable to remove speculative draft KV");
    return proposed;
}

#include "qwen4_dflash2_sampling.inc"

Qwen4DFlash2::Verification Qwen4DFlash2::verify(int32_t anchor, int count, Sampler * sampler) {
    auto & d = *impl_;
    if (!d.target || count < 1 || count > d.depth ||
        d.target->n_past() != d.next_pos || d.next_pos + count >= d.target->n_ctx())
        throw std::runtime_error("DFlash2: invalid verification request");
    Verification result;
    result.count = draft(anchor, count, result.drafts.data());
    std::array<int32_t, Qwen35::DFLASH_VERIFY_MAX> tokens{}, winners{};
    std::array<float, Qwen35::DFLASH_VERIFY_MAX> scores{};
    tokens[0] = anchor;
    std::copy_n(result.drafts.begin(), result.count, tokens.begin() + 1);
    d.target->dflash_forward_n(tokens.data(), result.count + 1);
    if (sampler) {
        dflash_sample_rows(*d.target, *sampler, result);
        d.target->commit(result.accepted + 1);
        return result;
    }
    d.target->topk_rows(d.target->logits_n(0), d.vocab, result.count + 1, 1, winners.data(), scores.data());
    while (result.accepted < result.count && result.drafts[result.accepted] == winners[result.accepted])
        ++result.accepted;
    result.next = winners[result.accepted];
    d.target->commit(result.accepted + 1);
    return result;
}

int q4_dflash2_generate(Qwen4DFlash2 & draft, Qwen35 & target, Text & text,
                       const std::vector<int32_t> & prompt, int output_limit,
                       const std::string & prefix) {
    using clock = std::chrono::steady_clock;
    if (prompt.empty() || prompt.size() >= size_t(target.n_ctx()))
        throw std::runtime_error("DFlash2: prompt must leave room for generation");

    draft.begin(target, int(prompt.size()));
    struct Finish {
        Qwen4DFlash2 & draft;
        ~Finish() { draft.finish(); }
    } cleanup{draft};

    const auto start = clock::now();
    const float * logits = target.prefill(prompt.data(), int(prompt.size()), false);
    draft.inject(target.n_past());
    int32_t anchor;
    float score;
    target.topk_rows(logits, 0, 1, 1, &anchor, &score);
    const auto prefill = clock::now();
    std::fputs(prefix.c_str(), stdout);
    int emitted = 0, cycles = 0, accepted = 0, drafted = 0;
    auto emit = [&](int32_t token) {
        if (emitted >= output_limit || text.is_eog(token)) return false;
        std::fputs(text.piece(token).c_str(), stdout);
        std::fflush(stdout);
        ++emitted;
        return true;
    };
    while (emit(anchor) && emitted < output_limit && target.n_past() < target.n_ctx() - 1) {
        const int count = std::min({draft.depth(), output_limit - emitted, target.n_ctx() - target.n_past() - 1});
        const auto block = draft.verify(anchor, count);
        ++cycles;
        accepted += block.accepted;
        drafted += block.count;
        bool more = true;
        for (int i = 0; i < block.accepted && more; ++i) more = emit(block.drafts[i]);
        if (!more) break;
        anchor = block.next;
        if (emitted < output_limit && !text.is_eog(anchor)) draft.inject(target.n_past());
    }
    const double pp = std::chrono::duration<double>(prefill - start).count();
    const double tg = std::chrono::duration<double>(clock::now() - prefill).count();
    fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n",
            prompt.size(), pp, prompt.size() / pp, emitted, tg, emitted / tg);
    fprintf(stderr, "DFlash2 width %d: %d cycles, accepted %d/%d (%.1f%%)\n",
            draft.depth(), cycles, accepted, drafted, 100.0 * accepted / std::max(1, drafted));
    return 0;
}

} // namespace g9
