// Reuse the gate/up scalar loads with the two Q4_K down partials.
// Each partial starts from zero, as in the V4 grouped kernel.
static __device__ __forceinline__ float qwen4_q4_down_scalar(
        const uint8_t * weights, const block_q8_1 * input, int lane) {
    return (0.0f + qwen4_q4_scalar_partial<hidden_width>(weights, input, 0, 2, lane)) +
        qwen4_q4_scalar_partial<hidden_width>(weights, input, 1, 2, lane);
}

static bool qwen4_q4_down_scalar_enabled(int tokens, int waves) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_DOWN_SLOAD");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled && tokens == 6 && waves == 2;
}
