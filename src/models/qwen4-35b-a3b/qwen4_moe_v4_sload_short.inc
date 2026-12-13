// Only the DFlash2 verification call can opt a short batch into V4 loads.
static bool q4_moe_v4_sload_short_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_V4_SLOAD_SHORT");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

void Qwen35::dflash_forward_n(const int32_t * tokens, int n) {
    struct Restore {
        bool & setting;
        bool saved;
        ~Restore() { setting = saved; }
    } restore{q4_short_verify_, q4_short_verify_};

    q4_short_verify_ = n >= 1 && n <= 3 && q4_moe_v4_sload_short_enabled();
    forward_n(tokens, n);
}

static bool q4_moe_v4_verify_batch(int nt, bool dflash, bool short_verify) {
    return dflash && (nt == 4 || short_verify);
}

static void q4_log_moe_v4_q6_down(int nt) {
    if (nt == 4) {
        static const bool logged = [] {
            fprintf(stderr, "Qwen4 MoE: launched four-row Q6_K down with partial V4 loads\n");
            return true;
        }();
        (void) logged;
    } else {
        static const bool logged = [] {
            fprintf(stderr, "Qwen4 MoE: launched short DFlash2 Q6_K down with partial V4 loads\n");
            return true;
        }();
        (void) logged;
    }
}
