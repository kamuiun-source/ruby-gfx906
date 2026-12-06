static constexpr int q4_lora_threads = 128;
static constexpr int q4_lora_max_rank = 32;

__device__ inline float q4_lora_float(float x) { return x; }
__device__ inline float q4_lora_float(__half x) { return __half2float(x); }

template <typename T>
static __device__ __forceinline__ void q4_lora_project_component(
        const T * a, const float * hidden, float * projected, int width, float * partial) {
    const int lane = threadIdx.x;
    float sum = 0.f;
    for (int i = lane; i < width; i += q4_lora_threads)
        sum = fmaf(q4_lora_float(a[i]), hidden[i], sum);

    partial[lane] = sum;
    for (int stride = q4_lora_threads / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (lane < stride) partial[lane] += partial[lane + stride];
    }
    if (lane == 0) *projected = partial[0];
}

template <typename T>
__global__ void k_q4_lora_project(const T * a, const float * hidden, float * projected,
                                  int width, int rank) {
    const int component = blockIdx.x, row = blockIdx.y;
    __shared__ float partial[q4_lora_threads];
    q4_lora_project_component(a + size_t(component) * width, hidden + size_t(row) * width,
                             projected + row * rank + component, width, partial);
}

template <typename T>
static __device__ __forceinline__ void q4_lora_add_column(
        const T * b, const float * projected, float * logits, int stride, int col, int rank, float scale) {
    float delta = 0.f;
    for (int i = 0; i < rank; ++i)
        delta = fmaf(q4_lora_float(b[size_t(i) * stride + col]), projected[i], delta);
    logits[col] = fmaf(scale, delta, logits[col]);
}

template <typename T>
__global__ void k_q4_lora_add(const T * b, const float * projected, float * logits,
                              int stride, int count, int output_stride, int rank, float scale) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (token >= count) return;
    q4_lora_add_column(b, projected + row * rank, logits + size_t(row) * output_stride,
                       stride, token, rank, scale);
}

struct Q4LoraOutput {
    const float * b;
    float * out;
    int width, stride;
};
