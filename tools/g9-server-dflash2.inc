    void start_dflash(Slot & slot, clk::time_point start) {
        Job & job = *slot.job;
        auto & model = *m_;
        slot.mode = 0;
        slot.bl_ok = false;
        slot.dirty = false;
        slot.mtp_n = 0;
        slot.drafted = 0;
        slot.t1 = start;
        int reused = 0;
        if (drafter_->resume(model, slot.cur, job.T)) {
            reused = int(slot.cur.size());
        } else {
            slot.ck->clear();
            model.reset();
            drafter_->begin(model, int(job.T.size()));
        }
        job.out.n_reused = reused;
        // The compatibility drafter owns the sole slot.
        live_[0].n_prompt_cache.store(reused, std::memory_order_relaxed);
        // Match the regular server's cold prefill boundary before sampling.
        const int last = int(job.T.size()) - 1;
        const int chunk = reused ? drafter_->prefill_limit() : last;
        for (int begin = reused; begin < last;) {
            const int end = std::min(begin + chunk, last);
            if (model.pchunk() > 0 && end - begin > Qwen35::NMAX && !getenv("G9_PREFILL_N")) {
                model.prefill(job.T.data() + begin, end - begin, false);
            } else {
                while (begin < end) {
                    const int count = std::min(Qwen35::NMAX, end - begin);
                    model.forward_n(job.T.data() + begin, count);
                    model.commit(count);
                    begin += count;
                }
            }
            begin = end;
            // Drain features before another chunk can wrap the pinned ring.
            if (begin < last) drafter_->inject(model.n_past());
        }
        model.forward_n(job.T.data() + last, 1);
        model.commit(1);
        drafter_->inject(model.n_past());
        live_[0].n_prompt_processed.store(int(job.T.size()) - reused, std::memory_order_relaxed);
        slot.cur = job.T;
        dflash_first(slot);
        slot.t1 = clk::now();
        job.out.t_prompt = std::chrono::duration<double>(slot.t1 - start).count();
        emit(slot, slot.y);
    }

    void dflash_cycle(Slot & slot) {
        GenOut & out = slot.job->out;
        const int count = std::min(drafter_->depth(), slot.max_new - out.n_gen);
        const auto block = drafter_->verify(slot.y, count, slot.smp.get());
        slot.cur.push_back(slot.y);
        slot.cur.insert(slot.cur.end(), block.drafts.begin(), block.drafts.begin() + block.accepted);
        ++out.cycles;
        out.accepted += block.accepted;
        slot.drafted += block.count;
        for (int i = 0; i < block.accepted && !slot.done; ++i) emit(slot, block.drafts[i]);
        slot.y = block.next;
        if (!slot.done && emit(slot, slot.y)) drafter_->inject(m_->n_past());
    }
