// g9-q4fuzz chat_template.jinja: CPU only. Streams many shapes of Qwen4 tool calls byte by byte through the parser and
// reports every place where a longer prefix reads as less than a shorter one, or the parse throws.
#include "chat.h"
#include "g9-stream.h"
#include <nlohmann/json.hpp>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

static std::string js(const std::string & s) { return nlohmann::ordered_json(s).dump(); }
static std::string tail(const std::string & s) { return s.size() > 90 ? "..." + s.substr(s.size() - 90) : s; }
static std::string p(const char * k, const std::string & v) { return std::string("<parameter=") + k + ">\n" + v + "\n</parameter>\n"; }
static std::string call(const char * f, const std::string & ps) { return std::string("<tool_call>\n<function=") + f + ">\n" + ps + "</function>\n</tool_call>"; }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-q4fuzz chat_template.jinja\n"); return 2; }
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
    auto tm = common_chat_templates_init(nullptr, ss.str(), "", "");
    const char * tools = R"([
{"type":"function","function":{"name":"bash","description":"d","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}},
{"type":"function","function":{"name":"read","description":"d","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"number"}},"required":["path"]}}},
{"type":"function","function":{"name":"edit","description":"d","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object"}},"all":{"type":"boolean"},"meta":{"type":"object"}},"required":["path","edits"]}}},
{"type":"function","function":{"name":"status","description":"d","parameters":{"type":"object","properties":{}}}},
{"type":"function","function":{"name":"effort","description":"d","parameters":{"type":"object","properties":{"level":{"type":"string","enum":["low","high"]}},"required":["level"]}}}
])";
    std::vector<std::pair<std::string, std::string>> cases = {
        {"read one string", call("read", p("path", "/a/b.txt"))},
        {"read with integers", call("read", p("path", "/a/b.txt") + p("offset", "10") + p("limit", "20"))},
        {"integer first", call("read", p("offset", "10") + p("path", "/a"))},
        {"bash multiline", call("bash", p("command", "cat <<EOF\n<a>\n</b>\nEOF") + p("timeout", "5"))},
        {"bash json in string", call("bash", p("command", "echo '{\"a\": [1, 2]}' | jq ."))},
        {"edit array", call("edit", p("path", "/a") + p("edits", "[{\"old\": \"x\", \"new\": \"y\"}]") + p("all", "true"))},
        {"edit object", call("edit", p("path", "/a") + p("edits", "[]") + p("meta", "{\"k\": {\"n\": 1}}"))},
        {"no params", call("status", "")},
        {"enum", call("effort", p("level", "high"))},
        {"python bool", call("edit", p("path", "/a") + p("edits", "[]") + p("all", "True"))},
        {"empty value", call("bash", p("command", ""))},
        {"bad integer", call("read", p("path", "/a") + p("offset", "ten"))},
        {"unknown param", call("read", p("path", "/a") + p("zzz", "1"))},
        {"unknown tool", call("nope", p("x", "1"))},
        {"two calls", call("read", p("path", "/a")) + "\n" + call("bash", p("command", "ls"))},
        {"three calls", call("status", "") + "\n" + call("read", p("path", "/a") + p("limit", "1.5")) + "\n" + call("status", "")},
        {"text then call", "Let me look.\n\n" + call("read", p("path", "/a"))},
        {"text after call", call("read", p("path", "/a")) + "\n\nDone."},
        {"unicode", call("bash", p("command", "echo \xe2\x9c\x93 \xf0\x9f\x98\x80"))},
        {"quotes and backslashes", call("bash", p("command", "printf \"a\\n\\\"b\\\"\" \\\\"))},
    };
    int bad_cases = 0;
    std::map<std::string, int> kinds;
    for (int think = 1; think >= 0; --think) {
        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"hi"}])"));
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools));
        in.add_generation_prompt = true; in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.enable_thinking = think;
        for (int par = 0; par < 2; ++par) {
            in.parallel_tool_calls = par;
            common_chat_params cp = common_chat_templates_apply(tm.get(), in);
            common_chat_parser_params pp(cp);
            pp.parser = cp.parser;
            for (auto & c : cases) {
                const std::string text = think ? "I should do it.\n</think>\n\n" + c.second : c.second;
                StreamGuard g;
                int skips = 0; std::string first;
                for (size_t i = 1; i <= text.size(); ++i) {
                    if (i < text.size() && ((unsigned char) text[i] & 0xC0) == 0x80) continue;   // whole UTF-8 characters
                    const std::string pre = text.substr(0, i);
                    const bool fin = i == text.size();
                    std::string why;
                    common_chat_msg cur;
                    try {
                        cur = common_chat_parse(common_chat_input(pre), !fin, pp);
                        if (g.goes_back(cur)) why = "less: had " + std::to_string(g.prev.tool_calls.size()) + " call(s)" +
                            (g.prev.tool_calls.empty() ? "" : " args " + js(g.prev.tool_calls.back().arguments)) + ", now " +
                            std::to_string(cur.tool_calls.size()) + (cur.tool_calls.empty() ? "" : " args " + js(cur.tool_calls.back().arguments)) +
                            ", content " + js(tail(cur.content));
                        else { common_chat_msg_diff::compute_diffs(g.prev, cur); g.prev = cur; }
                    } catch (const std::exception & e) { why = std::string("throws: ") + std::string(e.what()).substr(0, 80); }
                    if (!why.empty()) {
                        ++skips;
                        if (first.empty()) first = std::string(fin ? "[FINAL] " : "") + why + "\n      at " + js(tail(pre));
                    }
                }
                if (think && !par) {   // what the whole reply parses to, and what a streaming client ends up with
                    try {
                        const common_chat_msg m = common_chat_parse(common_chat_input(text), false, pp);
                        printf("FINAL %-22s whole: %zu call(s) %s | streamed: %zu call(s) %s\n", c.first.c_str(), m.tool_calls.size(),
                               m.tool_calls.empty() ? "" : m.tool_calls.back().arguments.c_str(), g.prev.tool_calls.size(),
                               g.prev.tool_calls.empty() ? "" : g.prev.tool_calls.back().arguments.c_str());
                    } catch (const std::exception &) {
                        printf("FINAL %-22s whole: parse throws | streamed: %zu call(s) %s\n", c.first.c_str(), g.prev.tool_calls.size(),
                               g.prev.tool_calls.empty() ? "" : g.prev.tool_calls.back().arguments.c_str());
                    }
                }
                if (skips) {
                    ++bad_cases; ++kinds[c.first];
                    if (kinds[c.first] == 1) printf("think %d parallel %d, %s: %d bad prefix(es)\n      %s\n", think, par, c.first.c_str(), skips, first.c_str());
                }
            }
        }
    }
    printf("%d of %zu runs had a bad prefix; shapes:", bad_cases, cases.size() * 4);
    for (auto & k : kinds) printf(" [%s x%d]", k.first.c_str(), k.second);
    printf("\n");
    return 0;
}
