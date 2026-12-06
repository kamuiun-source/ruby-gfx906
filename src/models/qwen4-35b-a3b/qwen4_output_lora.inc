// Output-only GGUF LoRA for the Qwen4 trunk and its shared MTP head.
static constexpr int q4_lora_threads = 128;
static constexpr int q4_lora_max_rank = 32;

__global__ void k_q4_lora_project(const __half * a, const float * hidden, float * projected,
                                  int width, int rank) {
    const int component = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    a += (size_t) component * width;
    hidden += (size_t) row * width;
    float sum = 0.f;
    for (int i = lane; i < width; i += q4_lora_threads)
        sum = fmaf(__half2float(a[i]), hidden[i], sum);

    __shared__ float partial[q4_lora_threads];
    partial[lane] = sum;
    for (int stride = q4_lora_threads / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (lane < stride) partial[lane] += partial[lane + stride];
    }
    if (lane == 0) projected[row * rank + component] = partial[0];
}

__global__ void k_q4_lora_add(const __half * b, const float * projected, float * logits,
                              int stride, int count, int rank, float scale) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (token >= count) return;
    const float * p = projected + row * rank;
    float delta = 0.f;
    for (int i = 0; i < rank; ++i)
        delta = fmaf(__half2float(b[(size_t) i * stride + token]), p[i], delta);
    float & logit = logits[(size_t) row * count + token];
    logit = fmaf(scale, delta, logit);
}

struct Qwen4OutputLora {
    DevBuf a, b, projected;
    int rank;
    float scale;
};

static std::unique_ptr<Qwen4OutputLora> load_q4_output_lora(const GGUFFile & base, const QwenConfig & config) {
    const char * path = getenv("G9_OUTPUT_LORA");
    if (!path || !*path) return nullptr;
    if (!config.qwen4 || !base.find("output.weight"))
        throw std::runtime_error("G9_OUTPUT_LORA requires a Qwen4 model with a separate output.weight");

    GGUFFile adapter;
    adapter.open(path);
    if (adapter.arch() != base.arch() || adapter.get_str("general.type") != "adapter" ||
        adapter.get_str("adapter.type") != "lora" || adapter.tensors().size() != 2)
        throw std::runtime_error("G9_OUTPUT_LORA requires a matching output-only LoRA GGUF");
    const auto & a = adapter.at("output.weight.lora_a");
    const auto & b = adapter.at("output.weight.lora_b");
    if (a.type != GGML_TYPE_F16 || b.type != GGML_TYPE_F16 || a.n_dims != 2 || b.n_dims != 2 ||
        a.ne[0] != config.n_embd || a.ne[1] < 1 || a.ne[1] > q4_lora_max_rank ||
        b.ne[0] != a.ne[1] || b.ne[1] != config.n_vocab)
        throw std::runtime_error("G9_OUTPUT_LORA: expected two F16 output matrices with matching dimensions and rank 1..32");
    auto lora = std::make_unique<Qwen4OutputLora>();
    lora->rank = (int) a.ne[1];
    lora->scale = (float) (adapter.get_f("adapter.lora.alpha") / lora->rank);
    if (!std::isfinite(lora->scale) || lora->scale <= 0.f)
        throw std::runtime_error("G9_OUTPUT_LORA: adapter.lora.alpha must be finite and positive");

    // Make adjacent vocabulary entries contiguous for the GPU logit update.
    std::vector<uint16_t> transposed(b.nbytes / sizeof(uint16_t));
    for (int token = 0; token < config.n_vocab; ++token) {
        for (int i = 0; i < lora->rank; ++i) {
            const size_t src = ((size_t) token * lora->rank + i) * sizeof(uint16_t);
            memcpy(&transposed[(size_t) i * config.n_vocab + token], adapter.data(b) + src, sizeof(uint16_t));
        }
    }
    lora->a.alloc(a.nbytes);
    lora->b.alloc(b.nbytes);
    lora->projected.alloc((size_t) Qwen35::NMAX * lora->rank * sizeof(float));
    G9_CK(hipMemcpy(lora->a.p, adapter.data(a), a.nbytes, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(lora->b.p, transposed.data(), b.nbytes, hipMemcpyHostToDevice));
    fprintf(stderr, "qwen4: loaded output LoRA %s (rank %d, scale %g)\n", path, lora->rank, lora->scale);
    return lora;
}

static const char * q4_lm(const GGUFFile & f) { return f.find("output.weight") ? "output.weight" : "token_embd.weight"; }

void Qwen35::q4_add_output_lora(const float * hidden, float * logits, int rows, int count) {
    if (!q4_output_lora_) return;
    const auto & lora = *q4_output_lora_;
    k_q4_lora_project<<<dim3(lora.rank, rows), q4_lora_threads, 0, st_>>>(
        lora.a.as<__half>(), hidden, lora.projected.as<float>(), c_.n_embd, lora.rank);
    k_q4_lora_add<<<dim3((count + 255) / 256, rows), 256, 0, st_>>>(
        lora.b.as<__half>(), lora.projected.as<float>(), logits, c_.n_vocab, count, lora.rank, lora.scale);
}

void Qwen35::q4_output(const float * hidden, float * logits, int rows) {
    mv(q4_lm(f_), hidden, c_.n_embd, logits, rows);
    q4_add_output_lora(hidden, logits, rows, c_.n_vocab);
}
