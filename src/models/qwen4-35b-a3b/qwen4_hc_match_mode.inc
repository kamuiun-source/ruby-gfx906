// Startup option. 0: original dispatch, 1: SLOW order, 2: also fuse up/mix.
static int q4_hc_match_mode() {
    static const int mode = [] {
        const char *v = getenv("G9_HC_MATCH_SLOW");
        if (!v) return 0;
        if (!strcmp(v, "1")) return 1;
        return !strcmp(v, "2") ? 2 : 0;
    }();
    return mode;
}
