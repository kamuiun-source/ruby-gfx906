#pragma once
#include "text.h"
#include <cstdio>
#include <cstdlib>

namespace g9 {
// Preserve only reasoning delimiters. XML controls still require a tool request.
inline std::string qwen4_reasoning_piece(const Text & text, int32_t token) {
    auto piece = text.piece(token);
    if (!piece.empty()) return piece;
    auto control = text.piece(token, true);
    if (control != "<think>" && control != "</think>") return piece;
    static const bool trace = std::getenv("G9_QWEN4_TRACE_THINK") != nullptr;
    if (trace) std::fprintf(stderr, "Qwen4 boundary id=%d plain_bytes=%zu parser_piece=%s\n",
                            token, piece.size(), control.c_str());
    return control;
}
} // namespace g9
