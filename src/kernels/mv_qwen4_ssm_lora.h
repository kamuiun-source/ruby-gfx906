#pragma once
#include "mv.h"

namespace g9 {

// Q4_K V4 ssm_out with the default wave layout and a rank-16 adapter.
void qwen4_ssm_out_lora(const DevMat & base, const void * input, const float * b,
                       const float * projected, float scale, float * out,
                       int rows, hipStream_t stream);
void qwen4_ssm_out_base(const DevMat & base, const void * input, float * out, int rows, hipStream_t stream);

} // namespace g9
