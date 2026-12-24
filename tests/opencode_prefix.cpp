// Isolated test with the production selector, cache and file implementation.
// The template tokenizer and device transfers are deterministic CPU doubles.
#include <cassert>
#include <map>
#include <numeric>
#include <nlohmann/json.hpp>
#include <chrono>
#include <algorithm>
#include <memory>
#include <cstring>
using clk = std::chrono::steady_clock;
using json = nlohmann::ordered_json;
struct StateRegion { void *dev; size_t bytes; };
enum { hipSuccess, hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
bool fail_write = false;
int hipMemcpy(void *dst, const void *src, size_t n, int kind) {
    if (fail_write && kind == hipMemcpyDeviceToHost) return -1;
    std::memcpy(dst, src, n);
    return hipSuccess;
}
#define G9_CK(x) ((void)(x))
int hipStreamSynchronize(int) { return 0; }
namespace httplib {
struct Request {
    std::multimap<std::string,std::string> headers;
    bool has_header(std::string k) const { return headers.count(k); }
    size_t get_header_value_count(std::string k) const { return headers.count(k); }
    std::string get_header_value(std::string k) const {
        return headers.count(k) ? headers.find(k)->second : "";
    }
};
}
struct ImgSpan { int at; };
struct Message { std::string role, content; };
struct common_chat_templates_inputs { std::vector<Message> messages; std::string tools; bool enable_thinking = false; std::map<std::string,std::string> chat_template_kwargs{}; };
struct Part { std::string text; bool is_input; };
struct common_chat_params {
    struct Prompt {
        std::vector<Part> parts;
        std::string str() const {
            std::string s;
            for (auto &p : parts) s += p.text;
            return s;
        }
    } prompt;
};
struct Text {
    int templates() const { return 0; }
    std::vector<int32_t> prompt_tokens(const common_chat_params &p) const {
        auto s = p.prompt.str();
        return {s.begin(), s.end()};
    }
};
common_chat_params common_chat_templates_apply(int, const common_chat_templates_inputs &in) {
    common_chat_params cp;
    cp.prompt.parts.push_back({in.tools,false});
    for (auto &m : in.messages) cp.prompt.parts.push_back({m.content,true});
    return cp;
}
std::string common_chat_templates_source(int, const char * = "") { return "test"; }
struct Qwen35 {
    int value = 0;
    std::vector<StateRegion> image_prefix_regions(int) { return {{&value, sizeof(value)}}; }
    void reset() { value = 0; }
    int stream() { return 0; }
    void resume_image_prefix(const int32_t *ids, int n) { assert(value == std::accumulate(ids,ids+n,0)); }
    void prepare_checkpoint() {}
};
struct Slot {
    struct Ck { void clear() {} } state;
    Ck *ck = &state;
    std::vector<int> cur;
};
#include "../tools/g9-image-prefix.h"

namespace fs = std::filesystem;
const std::string header = "X-Ruby-Cache-Profile";
fs::path root, dir;
int context=32768, depth=4;
size_t count() {
    size_t n=0;
    for (auto &e:fs::directory_iterator(dir)) n+=oc_prefix::managed(e.path().filename());
    return n;
}
int run(std::string name, std::string user, bool hit, char fixed='x', bool skip=false, bool thinking=false, std::string level="") {
    httplib::Request r;
    r.headers.emplace(header, name);
    const auto text = std::string(1100,fixed) + (name=="system-tools" ? "" :
        "\n<!-- ruby:prefix-end:v1 -->\nfolder=/test/" + user + " date=" + user);
    common_chat_templates_inputs in{{{"system",text},{"user",user},
                                     {"assistant","answer"+user},{"tool","variable"+user}}, "tools"};
    // Identical token IDs exercise the mode guard independently of the template.
    in.enable_thinking = thinking;
    if (!level.empty()) in.chat_template_kwargs["reasoning_effort"] = json(level).dump();
    json msgs = json::array({{{"role","system"},{"content",text}}});
    Text tx;
    const auto cp = common_chat_templates_apply(0,in);
    const auto ids = tx.prompt_tokens(cp);
    ImageProfile p;
    select_disk_prefix(r,msgs,cp,tx,nullptr,ids,{},p,in);
    assert(p.length == 1105 && std::string(oc_prefix::mode(p.thinking)) == (!thinking || name=="system-tools" ? "off" : level.empty() ? "high" : level));
    ImagePrefixCache cache("/proc/self/exe",context,true,depth,"");
    Slot slot;
    Qwen35 model;
    int calls=0;
    auto feed = [&](int start,int end){ assert(!start && end==1105); ++calls; model.value=std::accumulate(ids.begin(),ids.begin()+end,0); };
    size_t reused=0;
    bool handled=cache.prepare(model,slot,ids,p,feed,reused);
    assert(handled != skip && reused == (hit ? 1105u : 0u));
    assert(calls == int(!hit && !skip));
    if (!skip) {
        // Simulated output must equal processing the full, current turn.
        int result = std::accumulate(ids.begin()+p.length, ids.end(), model.value);
        assert(result == std::accumulate(ids.begin(), ids.end(), 0));
    }
    return model.value;
}
int main(int argc,char **argv) {
    assert(argc==3);
    root=argv[1]; dir=root/"chat/opencode";
    setenv("G9_IMAGE_CACHE_DIR",argv[1],1);
    setenv("G9_PLE","/proc/self/exe",1);
    if (std::string(argv[2])=="restart") {
        context=65536; depth=2;
        setenv("G9_SPEC_ADAPT","0",1);
        run("opencode/anima-image","fresh session",true,'z');
        run("opencode/main","restarted",true);
        context=16384; depth=1;
        run("opencode/other","restarted",true);
        run("opencode/main","restart high",true,'x',false,true);
        run("opencode/anima-image","restart high",true,'x',false,true);
        for (auto role: {"opencode/main","opencode/anima-image"})
            run(role,"restart low",true,'x',false,true,"low");
        run("opencode/main","restart xhigh",true,'x',false,true,"xhigh");
        assert(count()==8);
        return 0;
    }
    assert(fs::create_directory(root));
    const auto old=root/"chat/system-tools";
    fs::create_directories(old);
    run("system-tools","test",false);
    run("system-tools","new",true,'x',false,true);
    for(int i=1;i<16;++i) std::ofstream(old/(std::to_string(i)+".kv"))<<"old";
    for(std::string label:{"","opencode/","opencode/../x","opencode/A","opencode/2","opencode/a/b",
                           "opencode/abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvw"}) {
        httplib::Request rq; rq.headers.emplace(header,label);
        std::string id; assert(!oc_prefix::select(rq,id));
    }
    for (std::string other:{"X-Ruby-Stage","X-Ruby-Skill","X-Ruby-Cache-Prepare","X-Ruby-Cache-Profile"}) {
        httplib::Request rq; rq.headers.emplace(header,"opencode/main");rq.headers.emplace(other,"1");
        std::string id;assert(!oc_prefix::select(rq,id));
    }
    httplib::Request rq; rq.headers.emplace(header,"opencode/main");
    ImageProfile image;
    select_disk_prefix(rq,{}, {},Text{},"image",{},{{0}},image,{});
    assert(!image.length && image.role.empty());
    const std::string a="opencode/anima-image";
    const std::string marker="\n<!-- ruby:prefix-end:v1 -->\n";
    const std::string fixed(1100,'x');
    for (auto system : {fixed, fixed+marker+marker, fixed+"<!-- ruby:prefix-end:v1 -->", marker+"env"}) {
        common_chat_templates_inputs in{{{"system",system},{"user","input"}}, "tools"};
        const auto cp = common_chat_templates_apply(0,in);
        ImageProfile p;
        json msgs = json::array({{{"role","system"},{"content",system}}});
        select_disk_prefix(rq,msgs,cp,Text{},nullptr,Text{}.prompt_tokens(cp),{},p,in);
        assert(!p.length);
    }
    common_chat_templates_inputs in{{{"system",fixed+marker+"env"},{"user","input"}}, "tools"};
    const auto cp=common_chat_templates_apply(0,in);
    auto wrong=Text{}.prompt_tokens(cp);
    wrong[25]=0;
    json msgs=json::array({{{"role","system"},{"content",fixed+marker+"env"}}});
    assert(!oc_prefix::boundary(msgs,cp,Text{},wrong));
    msgs[0]["role"]="user";
    assert(!oc_prefix::boundary(msgs,cp,Text{},Text{}.prompt_tokens(cp)));
    run("opencode/main","first",false);
    run(a,"task A",false);
    run("opencode/other","task B",false);
    for (auto role: {std::string("opencode/main"),a}) run(role,"high",false,'x',false,true);
    for (auto role: {std::string("opencode/main"),a})
        run(role,"low",false,'x',false,true,"low");
    run("opencode/main","xhigh",false,'x',false,true,"xhigh");
    run(a,"new folder",true);
    run("opencode/main","different history",true);
    for (auto role: {std::string("opencode/main"),a}) {
        run(role,"high again",true,'x',false,true,"high");
        run(role,"low again",true,'x',false,true,"low");
    }
    assert(count()==8);
    {
        oc_prefix::Store locked;
        assert(!locked.open_cache(root,"test",oc_prefix::Effort::Off,"fixture"));
        run("opencode/main","busy",false,'x',true);
        assert(locked.reserve(oc_prefix::max_payload+1));
    }
    fail_write=true;
    run(a,"failed save",false,'z');
    fail_write=false;
    run(a,"still original",true);
    run(a,"updated",false,'z');
    run(a,"new folder",true,'z');
    run("opencode/main","unchanged",true);
    run("opencode/other","unchanged",true);
    assert(count()==8);
    for (auto &entry:fs::directory_iterator(dir))
        if(entry.path().filename().string().find("anima-image.off.")==0)
            fs::resize_file(entry.path(),1);
    run(a,"repair",false,'z');
    run(a,"repair again",true,'z');
    run(a,"other mode unchanged",true,'x',false,true);
    assert(count()==8);
    assert(std::distance(fs::directory_iterator(old),fs::directory_iterator())==16);
    auto unsafe=root/"unsafe";
    fs::create_directory(unsafe);
    fs::create_directory_symlink(old,unsafe/"chat");
    oc_prefix::Store bad;
    assert(bad.open_cache(unsafe,"main",oc_prefix::Effort::Off,"fixture"));
    assert(!fs::exists(old/"opencode"));
}
