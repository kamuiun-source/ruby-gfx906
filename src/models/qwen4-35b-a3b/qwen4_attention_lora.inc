struct Qwen4AttentionLora {
    struct Matrix {
        DevBuf a, b;
        int input, output;
    };
    static constexpr int batch = 4096;
    std::unordered_map<std::string, Matrix> matrices;
    DevBuf projected;
    int rank;
    float scale;
};

void Qwen35::q4_load_attention_lora() {
    const char * path = getenv("G9_ATTENTION_LORA");
    if (!path || !*path) return;
    if (!c_.qwen4 || c_.n_embd != 2048 || c_.n_layer != 40 || c_.ssm_k_heads != 16 ||
        c_.ssm_v_heads != 32 || c_.ssm_state != 128)
        throw std::runtime_error("G9_ATTENTION_LORA requires the Qwen4-35B-A3B attention layout");

    auto data = read_q4_attention_lora(path, c_);
    auto lora = std::make_unique<Qwen4AttentionLora>();
    lora->rank = data.rank;
    lora->scale = data.scale;
    lora->projected.alloc((size_t) Qwen4AttentionLora::batch * data.rank * sizeof(float));
    for (auto & m : data.matrices) {
        const auto & base = M(m.name);
        if (base.L.K != m.input || base.L.N != m.output)
            throw std::runtime_error("G9_ATTENTION_LORA: model shape mismatch for " + m.name);
        auto & mat = lora->matrices[m.name];
        mat.input = m.input;
        mat.output = m.output;
        mat.a.alloc(m.a.size() * sizeof(float));
        mat.b.alloc(m.b.size() * sizeof(float));
        G9_CK(hipMemcpy(mat.a.p, m.a.data(), mat.a.n, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(mat.b.p, m.b.data(), mat.b.n, hipMemcpyHostToDevice));
    }
    fprintf(stderr, "qwen4: loaded attention LoRA %s (%zu projections, rank %d, scale %g)\n",
            path, lora->matrices.size(), lora->rank, lora->scale);
    q4_attention_lora_ = std::move(lora);
}

void Qwen35::q4_add_attention_lora(const std::string & name, const float * x, float * out, int rows, int stride) {
    if (!q4_attention_lora_) return;
    const auto & lora = *q4_attention_lora_;
    const auto it = lora.matrices.find(name);
    if (it == lora.matrices.end()) return;
    const auto & m = it->second;
    for (int offset = 0; offset < rows; offset += Qwen4AttentionLora::batch) {
        const int n = std::min(Qwen4AttentionLora::batch, rows - offset);
        k_q4_lora_project<<<dim3(lora.rank, n), q4_lora_threads, 0, st_>>>(
            m.a.as<float>(), x + (size_t) offset * m.input, lora.projected.as<float>(), m.input, lora.rank);
        k_q4_lora_add<<<dim3((m.output + 255) / 256, n), 256, 0, st_>>>(
            m.b.as<float>(), lora.projected.as<float>(), out + (size_t) offset * stride,
            m.output, m.output, stride, lora.rank, lora.scale);
    }
}

#include "qwen4_qkvz_lora_fusion.inc"
#include "qwen4_qkv_lora_fusion.inc"
#include "qwen4_ssm_out_lora_fusion.inc"

void Qwen35::q4_add_qkvz_attention_lora(int layer, const float * x, float * out, int rows, int stride) {
    if (!q4_attention_lora_) return;
    float * z = out + c_.conv_dim();
    if (q4_try_qkvz_lora(layer, x, out, z, rows, stride, stride, false)) return;
    q4_add_attention_lora(L(layer, "attn_qkv.weight"), x, out, rows, stride);
    q4_add_attention_lora(L(layer, "attn_gate.weight"), x, z, rows, stride);
}
