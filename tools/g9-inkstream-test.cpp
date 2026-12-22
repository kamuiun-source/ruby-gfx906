// g9-inkstream-test: CPU only. Inkling replies through g9-server's reply path: Text::inkling_parse driven by StreamGuard,
// once as the non-streaming handler does (one final step) and once as the streaming one does (every prefix, then the
// final step). The end-of-block token the parser consumed must never come back as content.
#include "g9-stream.h"
#include "text.h"
#include <cstdio>
#include <stdexcept>
#include <string>

using g9::Text;

static int fails = 0;
static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>",
                         TJ = "<|content_invoke_tool_json|>", E = "<|end_message|>";

struct Got { std::string r, c, name, args; size_t calls = 0; };

static void take(Got & g, const std::vector<common_chat_msg_diff> & d) {
    for (auto & x : d) {
        g.r += x.reasoning_content_delta; g.c += x.content_delta;
        if (x.tool_call_index != std::string::npos) {
            if (!x.tool_call_delta.name.empty()) { g.name += x.tool_call_delta.name; ++g.calls; }
            g.args += x.tool_call_delta.arguments;
        }
    }
}

static void check(const char * what, const char * mode, const Got & g, const std::string & r, const std::string & c,
                  const std::string & name, const std::string & args, bool markup_ok = false) {
    const bool leak = !markup_ok && (g.c.find("<|") != std::string::npos || g.r.find("<|") != std::string::npos);
    const bool ok = !leak && g.r == r && g.c == c && g.name == name && g.args == args;
    printf("%s %s [%s]\n", ok ? "PASS" : "FAIL", what, mode);
    if (!ok) { ++fails; printf("  reasoning [%s]\n  content [%s]\n  call [%s] args [%s]\n", g.r.c_str(), g.c.c_str(), g.name.c_str(), g.args.c_str()); }
}

static void run(const char * what, const std::string & text, bool tools, const std::string & r, const std::string & c,
                const std::string & name = "", const std::string & args = "") {
    auto parse = [tools](const std::string & t, bool partial) { return Text::inkling_parse(t, tools, partial); };
    auto consumed = [tools](const std::string & t) { size_t e; Text::inkling_parse(t, tools, false, &e); return e; };
    {   // non-streaming: g9-server runs one final step on the whole reply
        StreamGuard guard; guard.consumed_end = consumed; Got g;
        take(g, guard.step(text, true, parse));
        check(what, "non-streaming", g, r, c, name, args);
    }
    {   // streaming: every byte prefix, then the final step
        StreamGuard guard; guard.consumed_end = consumed; Got g;
        for (size_t n = 1; n < text.size(); ++n) take(g, guard.step(text.substr(0, n), false, parse));
        take(g, guard.step(text, true, parse));
        check(what, "streaming", g, r, c, name, args);
    }
}

// the parse throws on every step: the recovery fallback must still send the raw reply (v1.1.4 behaviour), with and
// without the Inkling hook (the hook is only consulted when the final parse was taken)
static void run_failing(const char * what, const std::string & text, bool hook) {
    auto parse = [](const std::string &, bool) -> common_chat_msg { throw std::runtime_error("no parse"); };
    auto consumed = [](const std::string & t) { size_t e; Text::inkling_parse(t, false, false, &e); return e; };
    for (int streaming = 0; streaming < 2; ++streaming) {
        StreamGuard guard; if (hook) guard.consumed_end = consumed; Got g;
        if (streaming) for (size_t n = 1; n < text.size(); ++n) take(g, guard.step(text.substr(0, n), false, parse));
        take(g, guard.step(text, true, parse));
        check(what, streaming ? "streaming" : "non-streaming", g, "", text, "", "", true);
    }
}

int main() {
    const std::string js = R"({"reasoning": "look it up", "action": {"tool": "lookup", "key": "a<b"}})";
    run("JSON answer, no thinking", H + TX + js + E, false, "", js);
    // text outside a block is content (inkling_parse, unchanged); only the consumed token must not come back
    run("JSON answer, trailing newline", H + TX + js + E + "\n", false, "", js + "\n");
    run("plain text answer", H + TX + "Hello there." + E, false, "", "Hello there.");
    run("thinking then answer", H + TH + "The user wants a lookup." + E + H + TX + js + E, false, "The user wants a lookup.", js);
    run("thinking only (cut off before the answer)", H + TH + "still thinking" + E, false, "still thinking", "");
    run("tool call", H + TH + "Need it." + E + H + "lookup" + TJ + R"({"name":"lookup","args":{"key":"a"}})" + E, true,
        "Need it.", "", "lookup", R"({"key":"a"})");
    // text after the last block: inkling_parse itself returns it as content (not the recovery path)
    run("text after the last block (parser reads it)", H + TX + "ok" + E + "stray", false, "", "okstray");
    // the answer is a substring of the delimiter: recovery must not find it inside <|end_message|> (fails on v1.1.4)
    run("answer is 'end'", H + TX + "end" + E, false, "", "end");
    run("answer is 'message'", H + TH + "t" + E + H + TX + "message" + E, false, "t", "message");
    // a parser that fails before consuming anything: the literal reply still comes back as content
    run_failing("failing parser, literal delimiter, no hook", E, false);
    run_failing("failing parser, literal delimiter, Inkling hook", E, true);
    run_failing("failing parser, Inkling reply, Inkling hook", H + TX + "ok" + E, true);
    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
