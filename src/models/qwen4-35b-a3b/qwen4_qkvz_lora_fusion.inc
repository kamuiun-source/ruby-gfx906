// Batch the two DeltaNet input adapters after their base projections. Keep
// separate rank vectors and the same reduction and FMA order for each adapter.
__global__ void k_q4_lora_qkvz_project(const float * qkv, const float * z, const float * hidden,
        float * projected, int width, int rank, int rows) {
    const bool is_z = blockIdx.z != 0;
    const int component = blockIdx.x, row = blockIdx.y;
    __shared__ float partial[q4_lora_threads];
    const auto * a = (is_z ? z : qkv) + size_t(component) * width;
    float * p = projected + (row + (is_z ? rows : 0)) * rank + component;
    q4_lora_project_component(a, hidden + size_t(row) * width, p, width, partial);
}

struct Q4LoraOutput {
    const float * b;
    float * out;
    int width, stride;
};

__global__ void k_q4_lora_qkvz_add(Q4LoraOutput qkv, Q4LoraOutput z, const float * projected,
        int qkv_blocks, int rows, int rank, float scale) {
    const bool is_z = blockIdx.x >= unsigned(qkv_blocks);
    const auto & m = is_z ? z : qkv;
    const int block = blockIdx.x - (is_z ? qkv_blocks : 0);
    const int col = block * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= m.width) return;
    const auto * p = projected + (row + (is_z ? rows : 0)) * rank;
    q4_lora_add_column(m.b, p, m.out + size_t(row) * m.stride, m.width, col, rank, scale);
}

bool Qwen35::q4_try_qkvz_lora(int layer, const float * x, float * qkv, float * z, int rows,
                             int qkv_stride, int z_stride, bool project_base) {
    static const bool enabled = [] {
        const char * value = getenv("G9_ATTENTION_LORA_QKVZ_FUSE");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || !q4_attention_lora_ || rows < 1 || rows > mv_cols_ ||
        rows > Qwen4AttentionLora::batch / 2) return false;

    auto & lora = *q4_attention_lora_;
    const auto qkv_name = L(layer, "attn_qkv.weight"), z_name = L(layer, "attn_gate.weight");
    const auto qkv_it = lora.matrices.find(qkv_name), z_it = lora.matrices.find(z_name);
    if (qkv_it == lora.matrices.end() || z_it == lora.matrices.end()) return false;
    const auto & qkv_adapter = qkv_it->second, & z_adapter = z_it->second;
    if (qkv_adapter.input != c_.n_embd || z_adapter.input != c_.n_embd) return false;

    if (project_base) {
        mv(qkv_name, x, c_.n_embd, qkv, rows, false);
        mv(z_name, x, c_.n_embd, z, rows, false);
    }
    k_q4_lora_qkvz_project<<<dim3(lora.rank, rows, 2), q4_lora_threads, 0, st_>>>(
        qkv_adapter.a.as<float>(), z_adapter.a.as<float>(), x, lora.projected.as<float>(),
        c_.n_embd, lora.rank, rows);
    constexpr int threads = 256;
    const int qkv_blocks = (qkv_adapter.output + threads - 1) / threads;
    const int z_blocks = (z_adapter.output + threads - 1) / threads;
    const Q4LoraOutput qkv_output{qkv_adapter.b.as<float>(), qkv, qkv_adapter.output, qkv_stride};
    const Q4LoraOutput z_output{z_adapter.b.as<float>(), z, z_adapter.output, z_stride};
    k_q4_lora_qkvz_add<<<dim3(qkv_blocks + z_blocks, rows), threads, 0, st_>>>(
        qkv_output, z_output, lora.projected.as<float>(), qkv_blocks, rows, lora.rank, lora.scale);
    return true;
}
