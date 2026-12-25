// Startup option. 0: original dispatch, 1: SLOW order, 2: also fuse up/mix.
// On top of 2: 3 down, 4 norm, 5 width selection, 6 down + norm, 7 all.
static int q4_hc_match_mode() {
    static const int mode = [] {
        const char *v = getenv("G9_HC_MATCH_SLOW");
        return v && v[0] >= '1' && v[0] <= '7' && !v[1] ? v[0] - '0' : 0;
    }();
    return mode;
}

static bool q4_match_down_enabled() {
    const int mode = q4_hc_match_mode();
    return mode == 3 || mode == 6 || mode == 7;
}

static bool q4_match_norm_enabled() {
    const int mode = q4_hc_match_mode();
    return mode == 4 || mode == 6 || mode == 7;
}

static bool q4_match_up_enabled(int nt) {
    const int mode = q4_hc_match_mode();
    // Only change dispatch within the profiled MTP4 range.
    if ((mode == 5 || mode == 7) && nt >= 3 && nt <= 5) return false;
    return mode >= 2;
}
