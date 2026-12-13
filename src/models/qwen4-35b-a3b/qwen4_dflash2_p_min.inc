// The greedy DFlash2 cutoff from llama.cpp common/speculative.cpp.
// The softmax is over the selector candidates for the current predecessor.
float dflash2_p_min_from_env() {
    const char * value = std::getenv("G9_DFLASH2_P_MIN");
    if (!value) return 0.0f;

    float threshold = 0.0f;
    const char * end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, threshold);
    if (parsed.ec != std::errc() || parsed.ptr != end || !(threshold >= 0.0f && threshold <= 1.0f))
        throw std::runtime_error("G9_DFLASH2_P_MIN must be between 0 and 1");
    return threshold;
}

bool dflash2_below_confidence(const float * scores, int count, int best, float threshold) {
    if (threshold <= 0.0f) return false;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i)
        sum += std::exp(scores[i] - scores[best]);
    return 1.0f / sum < threshold;
}
