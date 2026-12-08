#pragma once

struct ggml_backend_cuda_context;
struct ggml_tensor;

// The caller owns the device allocation and keeps it alive with the model.
void * ruby_prepare_dflash2_q8_head(ggml_tensor * weights);

bool ruby_try_dflash2_q8_head(ggml_backend_cuda_context & ctx, const ggml_tensor * weights,
                             const ggml_tensor * input, ggml_tensor * output);
