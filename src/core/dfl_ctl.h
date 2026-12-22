#pragma once
// How many of the DFlash2 drafter's 7 drafts to verify: the count w with the most expected tokens a ms,
// (1 + sum of the running products of its confidences) / (draft + verify of w + 1 columns). The confidences are scaled by
// what the verify accepted so far, the times follow the measured ones (seeded with one MI50's on UD-Q4_K_XL). It only
// picks drafts: the output does not depend on it. G9_DFLASH_W=n: always n.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace g9 {

struct DflCtl {
    static constexpr int P = 7;
    int fixed = getenv("G9_DFLASH_W") ? std::max(1, std::min(P, atoi(getenv("G9_DFLASH_W")))) : 0;
    float tv[P + 2] = {0, 7.7f, 10.0f, 11.8f, 13.6f, 15.3f, 17.3f, 19.6f, 21.9f};   // verify of n columns, ms
    float td = 2.6f;                       // the draft pass, ms
    float cal = 1.0f, sc = 8.0f, sa = 8.0f;   // confidence scale: accepted / expected over the last ~100 tried drafts
    long n_cyc = 0, n_dr = 0, n_acc = 0, hist[P + 1] = {}, tried[P] = {}, ok[P] = {};
    double cs[P] = {};
    float rate = 0;                        // the expected tokens a ms of the last pick
    int pick(const float * conf) {
        if (fixed) return fixed;
        float p = 1.0f, e = 1.0f; int w = 1; rate = 0;
        for (int k = 1; k <= P; ++k) {
            p *= std::min(1.0f, conf[k - 1] * cal); e += p;
            if (const float r = e / (td + tv[k + 1]); r > rate) { rate = r; w = k; }
        }
        return w;
    }
    void seen(const float * conf, int w, int a) {
        ++n_cyc; n_dr += w; n_acc += a; ++hist[a];
        for (int k = 0; k < w && k <= a; ++k) {   // drafts whose predecessors all held
            const bool good = k < a;
            ++tried[k]; ok[k] += good; cs[k] += conf[k];
            sc += (conf[k] - sc * 0.01f); sa += ((good ? 1.0f : 0.0f) - sa * 0.01f);
        }
        cal = std::max(0.5f, std::min(1.5f, sa / std::max(1.0f, sc)));
    }
    void time(int cols, float draft_ms, float verify_ms) {
        if (draft_ms > 0) td += (draft_ms - td) * 0.05f;
        if (cols >= 1 && cols <= P + 1 && verify_ms > 0 && verify_ms < 4 * tv[cols]) tv[cols] += (verify_ms - tv[cols]) * 0.05f;
    }
};

// MTP head or DFlash2, per cycle of one reply: the one that made more tokens a ms lately. Starts with a few cycles of each, then
// tries the other for PN cycles now and then (less often while that does not pay, at once when the current one slows down).
// Both draft for the same verify, so the text does not depend on it. G9_DFLASH_SWITCH=0: DFlash2 only.
struct DraftSwitch {
    static constexpr int PN = 6, FIRST = 12, GAP0 = 48, GAPM = 384;   // a trial; the MTP head's first stretch; cycles between trials
    bool on = !getenv("G9_DFLASH_SWITCH") || atoi(getenv("G9_DFLASH_SWITCH")) != 0;
    int cur = 0, best = 0, left = FIRST, gap = GAP0;   // cur: 0 the MTP head, 1 DFlash2; left: cycles until the next decision
    bool fresh = true, probing = true;
    double tok[2] = {}, ms[2] = {}, r0 = 0;
    long n[2] = {}, n_sw = 0;
    double rate(int m) const { return ms[m] > 0 ? tok[m] / ms[m] : 0; }
    bool dflash() const { return !on || cur == 1; }
    void go(int m) { if (m != cur) { cur = m; fresh = true; ++n_sw; } }
    void seen(int tokens, double t) {
        // Forced DFlash2 bypasses go(), so cur still points at MTP.
        if (!on) { ++n[1]; tok[1] += tokens; ms[1] += t; return; }
        ++n[cur];
        if (!fresh || n[cur] == 1) {   // the first cycle after a switch also pays for the catch-up
            const double k = cur == best ? 0.96 : 1.0;   // a trial counts whole, the one in use over its last ~25 cycles
            tok[cur] = tok[cur] * k + tokens; ms[cur] = ms[cur] * k + t;
        }
        fresh = false;
        --left;
        if (probing) {
            if (left > 0) return;
            if (ms[cur ^ 1] == 0) { go(cur ^ 1); left = PN; return; }
            const int b = rate(best ^ 1) > 1.05 * rate(best) ? best ^ 1 : best;   // a few cycles are noisy: a clear lead only
            gap = b != best ? GAP0 : std::min(gap * 2, GAPM);
            best = b; probing = false; r0 = rate(b); left = gap; go(b);
        } else if (left <= 0 || (left <= gap - 8 && rate(cur) < 0.75 * r0)) { probing = true; left = PN; go(cur ^ 1); tok[cur] = ms[cur] = 0; }
    }
};

} // namespace g9
