#pragma once

#include <string>
#include <vector>

namespace g9 {

struct QwenConfig;

struct Qwen4AttentionLoraMatrix {
    std::string name;
    int input, output;
    std::vector<float> a, b;
};

struct Qwen4AttentionLoraData {
    int rank = 0;
    float scale = 0;
    std::vector<Qwen4AttentionLoraMatrix> matrices;
};

Qwen4AttentionLoraData read_q4_attention_lora(const std::string & path, const QwenConfig & config);

} // namespace g9
