#pragma once

#include "gguf.h"
#include "llama-model-loader.h"

// Ruby supplies virtual GGUF metadata when loading a DFlash2 draft.
inline bool ruby_dflash_skip_missing_tensor(const llama_model_loader & loader, int64_t tensor_id, int flags) {
    return loader.arch_name == "dflash" && tensor_id < 0 && (flags & llama_model_loader::TENSOR_NOT_REQUIRED);
}

inline bool ruby_dflash_has_virtual_selector(const llama_model_loader & loader) {
    return loader.files.empty() && gguf_find_tensor(loader.metadata, "selector_hidden.weight") >= 0;
}
