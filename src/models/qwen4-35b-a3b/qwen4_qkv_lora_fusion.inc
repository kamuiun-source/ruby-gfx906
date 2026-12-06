// One grid for the three distinct low-rank vectors. Each workgroup uses the
// same input, partial sums and reduction order as the standalone projection.
struct Q4LoraQkvInputs {
    const float * a[3];
};

__global__ void k_q4_lora_qkv_project(Q4LoraQkvInputs inputs, const float * hidden,
        float * projected, int width, int rank, int rows) {
    const int matrix = blockIdx.z, component = blockIdx.x, row = blockIdx.y;
    __shared__ float partial[q4_lora_threads];
    q4_lora_project_component(inputs.a[matrix] + size_t(component) * width,
        hidden + size_t(row) * width, projected + (matrix * rows + row) * rank + component,
        width, partial);
}

struct Q4LoraQkvOutputs {
    Q4LoraOutput matrix[3];
    int k_start, v_start;
};

__global__ void k_q4_lora_qkv_add(Q4LoraQkvOutputs outputs, const float * projected,
        int rows, int rank, float scale) {
    const int block = blockIdx.x, row = blockIdx.y;
    const int matrix = (block >= outputs.k_start) + (block >= outputs.v_start);
    const int first = matrix == 0 ? 0 : matrix == 1 ? outputs.k_start : outputs.v_start;
    const int col = (block - first) * blockDim.x + threadIdx.x;
    const auto & m = outputs.matrix[matrix];
    if (col >= m.width) return;
    q4_lora_add_column(m.b, projected + (matrix * rows + row) * rank,
        m.out + size_t(row) * m.stride, m.width, col, rank, scale);
}

bool Qwen35::q4_try_qkv_lora(int layer, const float * x, float * q, float * k, float * v, int rows) {
    static const bool enabled = [] {
        const char * value = getenv("G9_ATTENTION_LORA_QKV_FUSE");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || !q4_attention_lora_ || rows < 1 || rows > mv_cols_ ||
        rows > Qwen4AttentionLora::batch / 3) return false;

    const auto & lora = *q4_attention_lora_;
    const std::string names[] = {L(layer, "attn_q.weight"), L(layer, "attn_k.weight"), L(layer, "attn_v.weight")};
    float * const destinations[] = {q, k, v};
    Q4LoraQkvInputs inputs{};
    Q4LoraQkvOutputs outputs{};
    constexpr int threads = 256;
    int blocks[3];
    for (int i = 0; i < 3; ++i) {
        const auto it = lora.matrices.find(names[i]);
        if (it == lora.matrices.end() || it->second.input != c_.n_embd) return false;
        const auto & m = it->second;
        inputs.a[i] = m.a.as<float>();
        outputs.matrix[i] = {m.b.as<float>(), destinations[i], m.output, m.output};
        blocks[i] = (m.output + threads - 1) / threads;
    }
    for (int i = 0; i < 3; ++i) mv(names[i], x, c_.n_embd, destinations[i], rows, false);

    outputs.k_start = blocks[0];
    outputs.v_start = blocks[0] + blocks[1];
    k_q4_lora_qkv_project<<<dim3(lora.rank, rows, 3), q4_lora_threads, 0, st_>>>(
        inputs, x, lora.projected.as<float>(), c_.n_embd, lora.rank, rows);
    k_q4_lora_qkv_add<<<dim3(outputs.v_start + blocks[2], rows), threads, 0, st_>>>(
        outputs, lora.projected.as<float>(), rows, lora.rank, lora.scale);
    return true;
}
