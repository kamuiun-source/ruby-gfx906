// CPU-only regression: loads vocabulary and chat template, never model weights or a GPU.
#include "text.h"
#include "chat.h"
#include <cstdio>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        g9::Text tx(argv[1]);
        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"Call capture."}])"));
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(R"([{"type":"function","function":{"name":"capture","parameters":{"type":"object","properties":{"label":{"type":"string"},"enabled":{"type":"boolean"}},"required":["label","enabled"]}}}])"));
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        in.enable_thinking = false; in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        auto cp = common_chat_templates_apply(tx.templates(), in);
        common_chat_parser_params pp(cp); pp.parser = cp.parser;
        common_json results = common_json::array();
        for (const auto & literal : {"True", "False", "true", "false"}) {
            std::string raw = std::string("<tool_call>\n<function=capture>\n<parameter=label>\nTrue\n</parameter>\n<parameter=enabled>\n") + literal + "\n</parameter>\n</function>\n</tool_call>";
            auto msg = common_chat_parse(common_chat_input(raw), false, pp);
            if (msg.tool_calls.size() != 1) throw std::runtime_error(std::string("missing structured bool call: ") + literal);
            auto args = common_json::parse(msg.tool_calls[0].arguments);
            if (args.at("label") != "True" || !args.at("enabled").is_boolean() || args.at("enabled").get<bool>() != (std::string(literal) == "True" || std::string(literal) == "true")) throw std::runtime_error("bool/string typing changed");
            results.push_back(args);
        }
        auto rejects = [&](const std::string & literal) {
            std::string raw = "<tool_call>\n<function=capture>\n<parameter=label>\nTrue\n</parameter>\n<parameter=enabled>\n" + literal + "\n</parameter>\n</function>\n</tool_call>";
            try {
                const auto msg = common_chat_parse(common_chat_input(raw), false, pp);
                for (const auto & call : msg.tool_calls) {
                    const auto args = common_json::parse(call.arguments);
                    if (args.contains("enabled") && args.at("enabled").is_boolean()) return false;
                }
                return true;
            }
            catch (const std::exception &) { return true; }
        };
        if (!rejects("Truthy")) throw std::runtime_error("invalid boolean accepted");
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(R"([{"type":"function","function":{"name":"capture","parameters":{"type":"object","properties":{"label":{"type":"string"},"enabled":{"type":"boolean","enum":[false]}},"required":["label","enabled"]}}}])"));
        cp = common_chat_templates_apply(tx.templates(), in); pp = common_chat_parser_params(cp); pp.parser = cp.parser;
        if (!rejects("True")) throw std::runtime_error("Python boolean extension applied to enum schema");
        puts("BOOL_REGRESSION_PASS positive=4 negative=2");
    } catch (const std::exception & e) { fprintf(stderr, "BOOL_REGRESSION: %s\n", e.what()); return 1; }
}
