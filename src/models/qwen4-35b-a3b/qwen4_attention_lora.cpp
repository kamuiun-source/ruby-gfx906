#include "qwen4_attention_lora.h"
#include "config.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>

namespace g9 {
namespace {
using Json = nlohmann::json;

enum class Reorder { none, qkv, gate, output };
struct Projection {
    const char * name;
    int input, output;
    bool recurrent;
    Reorder reorder;
};

// Map a channel in GGUF's V-head order to its channel in the PEFT tensor.
int peft_v_channel(int channel, const QwenConfig & c) {
    const int head = channel / c.ssm_state;
    const int v_per_k = c.ssm_v_heads / c.ssm_k_heads;
    return ((head % c.ssm_k_heads) * v_per_k + head / c.ssm_k_heads) * c.ssm_state + channel % c.ssm_state;
}

std::vector<float> read_factor(std::ifstream & file, const Json & entry, int rows, int cols,
                               uint64_t data_start, uint64_t file_size) {
    const auto & offsets = entry.at("data_offsets");
    const uint64_t start = offsets.at(0).get<uint64_t>(), end = offsets.at(1).get<uint64_t>();
    const size_t count = (size_t) rows * cols, bytes = count * sizeof(float);
    if (entry.at("dtype") != "F32" || entry.at("shape") != Json::array({rows, cols}) ||
        end < start || end - start != bytes || end > file_size - data_start)
        throw std::runtime_error("invalid F32 LoRA tensor dimensions or offsets");
    std::vector<float> data(count);
    file.seekg(data_start + start);
    if (!file.read(reinterpret_cast<char *>(data.data()), bytes) ||
        !std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid F32 LoRA tensor data");
    return data;
}

Qwen4AttentionLoraData read_attention_adapter(const std::string & path, const QwenConfig & c) {
    std::ifstream config(std::filesystem::path(path).parent_path() / "adapter_config.json");
    if (!config) throw std::runtime_error("adapter_config.json must be beside the safetensors file");
    const Json options = Json::parse(config);
    if (options.value("base_model_name_or_path", "") != "Qwen/Qwen4-35B-A3B" ||
        options.value("peft_type", "") != "LORA" || options.value("fan_in_fan_out", false) ||
        options.value("use_dora", false) || options.value("use_rslora", false) || options.value("lora_bias", false) ||
        options.value("bias", "none") != "none" || !options.value("rank_pattern", Json::object()).empty() ||
        !options.value("alpha_pattern", Json::object()).empty() || !options.value("modules_to_save", Json()).empty())
        throw std::runtime_error("expected a Qwen4-35B-A3B PEFT LoRA with a uniform rank and no extra weights");

    Qwen4AttentionLoraData result;
    result.rank = options.at("r").get<int>();
    if (result.rank < 1 || result.rank > 32) throw std::runtime_error("supported LoRA rank is 1..32");
    result.scale = options.at("lora_alpha").get<float>() / result.rank;
    if (!std::isfinite(result.scale) || result.scale <= 0.f) throw std::runtime_error("invalid LoRA scale");

    std::ifstream weights(path, std::ios::binary);
    if (!weights) throw std::runtime_error("cannot open safetensors file");
    const uint64_t file_size = std::filesystem::file_size(path);
    uint64_t header_size = 0;
    if (!weights.read(reinterpret_cast<char *>(&header_size), sizeof(header_size)) ||
        header_size > 16 * 1024 * 1024 || header_size > file_size - sizeof(header_size))
        throw std::runtime_error("invalid safetensors header size");
    std::string header_text(header_size, '\0');
    if (!weights.read(header_text.data(), header_size)) throw std::runtime_error("truncated safetensors header");
    const Json header = Json::parse(header_text);
    if (!header.is_object()) throw std::runtime_error("invalid safetensors header");

    const int e = c.n_embd, q = c.head_dim * c.n_head, kv = c.head_dim * c.n_head_kv;
    const std::map<std::string, Projection> projections = {
        {"self_attn.q_proj", {"attn_q", e, 2 * q, false, Reorder::none}},
        {"self_attn.k_proj", {"attn_k", e, kv, false, Reorder::none}},
        {"self_attn.v_proj", {"attn_v", e, kv, false, Reorder::none}},
        {"self_attn.o_proj", {"attn_output", q, e, false, Reorder::none}},
        {"linear_attn.in_proj_qkv", {"attn_qkv", e, c.conv_dim(), true, Reorder::qkv}},
        {"linear_attn.in_proj_z", {"attn_gate", e, c.ssm_inner, true, Reorder::gate}},
        {"linear_attn.out_proj", {"ssm_out", c.ssm_inner, e, true, Reorder::output}},
    };
    const std::regex name(R"(^base_model\.model\.model\.layers\.([0-9]+)\.([a-z_]+\.[a-z_]+)\.lora_A\.weight$)");
    const uint64_t data_start = sizeof(header_size) + header_size;
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__" || it.key().find(".lora_B.weight") != std::string::npos) continue;
        std::smatch match;
        if (!std::regex_match(it.key(), match, name)) throw std::runtime_error("unexpected tensor " + it.key());
        const size_t layer = std::stoul(match[1].str());
        const auto & projection = projections.at(match[2].str());
        if (layer >= (size_t) c.n_layer || c.is_recr[layer] != projection.recurrent)
            throw std::runtime_error("LoRA layer does not match the model: " + it.key());

        const std::string b_name = it.key().substr(0, it.key().size() - sizeof(".lora_A.weight") + 1) + ".lora_B.weight";
        auto a = read_factor(weights, it.value(), result.rank, projection.input, data_start, file_size);
        auto b = read_factor(weights, header.at(b_name), projection.output, result.rank, data_start, file_size);
        Qwen4AttentionLoraMatrix m{"blk." + std::to_string(layer) + "." + projection.name + ".weight",
                                    projection.input, projection.output, std::move(a), std::vector<float>(b.size())};
        if (projection.reorder == Reorder::output) {
            const auto original = m.a;
            for (int k = 0; k < result.rank; ++k)
                for (int i = 0; i < m.input; ++i)
                    m.a[k * m.input + i] = original[k * m.input + peft_v_channel(i, c)];
        }
        const int qk = 2 * c.key_dim();
        for (int j = 0; j < m.output; ++j) {
            int source = j;
            if (projection.reorder == Reorder::gate) source = peft_v_channel(j, c);
            if (projection.reorder == Reorder::qkv && j >= qk) source = qk + peft_v_channel(j - qk, c);
            for (int k = 0; k < result.rank; ++k)
                m.b[k * m.output + j] = b[source * result.rank + k];
        }
        result.matrices.push_back(std::move(m));
    }
    if (result.matrices.empty() || 2 * result.matrices.size() + header.contains("__metadata__") != header.size())
        throw std::runtime_error("expected complete pairs of Attention/DeltaNet LoRA tensors");
    return result;
}
} // namespace

Qwen4AttentionLoraData read_q4_attention_lora(const std::string & path, const QwenConfig & config) {
    try {
        return read_attention_adapter(path, config);
    } catch (const std::exception & e) {
        throw std::runtime_error("G9_ATTENTION_LORA: " + path + ": " + e.what());
    }
}
} // namespace g9
