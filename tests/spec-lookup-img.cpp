// Audit 2 (G9_LOOKUP_IMG): the n-gram and long lookups of spec_ctl.h must never offer an image row (a negative id in the
// slot's tokens) as a draft: forward_n cannot embed it and the request ends in an error. Host only.
// Run twice: as is (expects no negative draft) and with G9_LOOKUP_IMG=0 (2.1.2: expects the negative draft, the bug).
#include "spec_ctl.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    using namespace g9;
    const bool fix = lookup_img_stop();
    // a prompt "... 11 12 13 14 15 16 17 <vision_start> [image rows] <vision_end> ..." and a reply that repeats 11 .. 16:
    // the match ends one token before the image's rows, so the drafts run into them
    std::vector<int32_t> h = {5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 900};
    for (int k = 0; k < 6; ++k) h.push_back(-1 - 1000 * (k + 1));   // image rows: hash-derived negative ids
    h.push_back(901);
    for (int t : {50, 51, 52, 53}) h.push_back(t);                  // the assistant header
    for (int t : {11, 12, 13, 14, 15, 16}) h.push_back(t);          // the reply repeats the text before the image
    const int n = (int) h.size();
    auto H = [&](int i) { return h[i]; };
    int fails = 0;
    auto check = [&](const char * what, const int32_t * d, int c) {
        bool neg = false;
        printf("%-28s %d drafts:", what, c);
        for (int i = 0; i < c; ++i) { printf(" %d", d[i]); neg = neg || d[i] < 0; }
        const bool ok = fix ? !neg : neg;   // 2.1.2 (G9_LOOKUP_IMG=0) shows the bug: a negative draft
        printf("  -> %s\n", ok ? "as expected" : "UNEXPECTED");
        if (!ok) ++fails;
    };
    {   // the long lookup (LookupCtl::find, G9_LOOKUP): match length 6, up to 7 drafts
        int32_t out[8]; int c = 0;
        const int len = LookupCtl::find(H, n, out, 7, c);
        printf("long lookup: match length %d\n", len);
        if (fix && len == 0) c = 0;
        check("LookupCtl::find", out, c);
        if (!fix && len < LookupCtl::MIN) { printf("no match: test broken\n"); ++fails; }
    }
    {   // the controller's n-gram lookup (SpecCtl::lookup, G9_NGRAM): k 4..3, up to 4 drafts
        setenv("G9_SPEC_ADAPT", "1", 1);
        SpecCtl ctl;
        ctl.init(2, true);
        int32_t out[8];
        const int c = ctl.lookup(H, n, out, 4);
        check("SpecCtl::lookup", out, c);
        if (!fix && c == 0) { printf("no match: test broken\n"); ++fails; }
    }
    printf("%s (G9_LOOKUP_IMG=%d)\n", fails ? "FAIL" : "PASS", fix ? 1 : 0);
    return fails ? 1 : 0;
}
