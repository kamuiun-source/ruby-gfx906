    void start_dflash(Slot & slot, clk::time_point start) {
        Job & job = *slot.job;
        auto & model = *m_;
        slot.mode = 0;
        slot.mtp_live = false;
        slot.mtp_n = 0;
        slot.drafted = 0;
        slot.t1 = start;
        slot.ck->clear();
        model.reset();
        drafter_->begin(model, int(job.T.size()));
        // Match the regular server's cold prefill boundary before sampling.
        const int last = int(job.T.size()) - 1;
        if (last > 0) {
            if (model.pchunk() > 0 && last > Qwen35::NMAX && !getenv("G9_PREFILL_N")) {
                model.prefill(job.T.data(), last, false);
            } else {
                for (int begin = 0; begin < last;) {
                    const int count = std::min(Qwen35::NMAX, last - begin);
                    model.forward_n(job.T.data() + begin, count);
                    model.commit(count);
                    begin += count;
                }
            }
        }
        model.forward_n(job.T.data() + last, 1);
        model.commit(1);
        drafter_->inject(model.n_past());
        slot.cur = job.T;
        float value;
        model.topk_rows(model.logits_n(0), 0, 1, 1, &slot.y, &value);
        slot.t1 = clk::now();
        job.out.t_prompt = std::chrono::duration<double>(slot.t1 - start).count();
        emit(slot, slot.y);
    }

    void dflash_cycle(Slot & slot) {
        GenOut & out = slot.job->out;
        const int count = std::min(drafter_->depth(), slot.max_new - out.n_gen);
        const auto block = drafter_->verify(slot.y, count);
        slot.cur.push_back(slot.y);
        slot.cur.insert(slot.cur.end(), block.drafts.begin(), block.drafts.begin() + block.accepted);
        ++out.cycles;
        out.accepted += block.accepted;
        slot.drafted += block.count;
        for (int i = 0; i < block.accepted && !slot.done; ++i) emit(slot, block.drafts[i]);
        slot.y = block.next;
        if (!slot.done && emit(slot, slot.y)) drafter_->inject(m_->n_past());
    }
