#pragma once

#include "chat.h"
#include "text.h"

namespace g9 {

// The Qwen4 XML parser in common/chat needs the delimiters that the
// tokenizer otherwise hides when they are emitted as control tokens.
inline bool qwen4_xml_tools(const Text & text) {
    const auto source = common_chat_templates_source(text.templates());
    return source.find("<tool_call>") != std::string::npos &&
           source.find("<function=") != std::string::npos &&
           source.find("<parameter=") != std::string::npos;
}

inline std::string qwen4_tool_piece(const Text & text, int32_t token) {
    auto piece = text.piece(token);
    if (!piece.empty()) return piece;
    auto control = text.piece(token, true);
    if (control == "<tool_call>" || control == "</tool_call>" ||
        control == "<think>" || control == "</think>") return control;
    return piece;
}

} // namespace g9
