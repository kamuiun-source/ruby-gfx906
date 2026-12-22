    static bool use_dflash_sampling(const GenReq & r) {
        static const bool enabled = [] {
            const char * v = std::getenv("G9_DFLASH2_SAMPLED");
            return !v || std::string(v) != "0";
        }();
        return r.imgs.empty() && !r.grammar && r.logprobs < 0 && !r.think_room && (r.sp.temp <= 0.f || enabled);
    }

    void dflash_first(Slot & slot) {
        auto & model = *m_;
        slot.smp.reset();
        if (slot.job->r.sp.temp > 0.f) {
            slot.smp = std::make_unique<Sampler>(slot.job->r.sp, model.n_vocab());
            slot.y = pick(slot, model.logits_n(0));
            return;
        }
        float value;
        model.topk_rows(model.logits_n(0), 0, 1, 1, &slot.y, &value);
    }
