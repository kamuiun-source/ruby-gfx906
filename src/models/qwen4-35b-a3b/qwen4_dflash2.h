#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace g9 {

class GGUFFile;
class Qwen35;
class Text;
class Sampler;

struct DFlash2Options {
    std::string path;
    int depth = 5;
    float p_min = 0.0f;
    bool reuse_prefix = false;
    static DFlash2Options from_env();
};

class Qwen4DFlash2 {
public:
    Qwen4DFlash2(const DFlash2Options & options, const GGUFFile & target, int n_ctx);
    ~Qwen4DFlash2();

    void begin(Qwen35 & target, int prompt_rows);
    bool resume(Qwen35 & target, const std::vector<int32_t> & previous, const std::vector<int32_t> & prompt);
    void discard_prefix();
    void finish(bool keep_prefix = false);
    void inject(int end);
    int prefill_limit() const;
    struct Verification {
        std::array<int32_t, 5> drafts{};
        int count = 0;
        int accepted = 0;
        int32_t next = -1;
    };
    Verification verify(int32_t anchor, int count, Sampler * sampler = nullptr);
    int depth() const;

private:
    int draft(int32_t anchor, int limit, int32_t * output);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int q4_dflash2_generate(Qwen4DFlash2 & draft, Qwen35 & target, Text & text,
                       const std::vector<int32_t> & prompt, int output_limit,
                       const std::string & prefix);

} // namespace g9
