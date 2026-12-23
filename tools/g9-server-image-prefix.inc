    // Only the fixed text is persisted. The scheduler owns the remaining
    // image spans, final row, and slot completion.
    template<class Feed>
    bool prepare_image_prefix(int s, Qwen35 & m, Feed & feed_text, size_t & L, clk::time_point t0) {
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        if (!j.r.image_prefix.prepare_only && L >= size_t(j.r.image_prefix.length)) {
            if (!j.r.image_prefix.role.empty())
                oc_prefix::log(j.r.image_prefix.role, j.r.image_prefix.thinking, "reuse", "live", int(L), 0, t0);
            return false;
        }
        if (image_cache_.prepare(m, S, j.T, j.r.image_prefix, feed_text, L)) {
            S.mtp_n = mtp_d_ > 0 ? j.r.image_prefix.length : 0;
            live_[s].n_prompt_cache.store((int) L, std::memory_order_relaxed);
            out.n_reused = (int) L;
            if (j.r.image_prefix.prepare_only) {
                S.cur.assign(j.T.begin(), j.T.begin() + j.r.image_prefix.length);
                S.t1 = clk::now();
                out.t_prompt = std::chrono::duration<double>(S.t1 - t0).count();
                out.n_prompt = j.r.image_prefix.length;
                out.text = "Prepared image-analysis prefix";
                S.done = true;
                S.dirty = false;
                return true;
            }
            return true;
        } else if (j.r.image_prefix.prepare_only) {
            throw std::runtime_error("image prefix storage unavailable");
        }
        return false;
    }
