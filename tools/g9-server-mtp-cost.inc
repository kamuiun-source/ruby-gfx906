// Included in Engine. Based on the acceptance/step-cost policy described in
// Radiance v2.5.0 core/sched/{draft.cpp,step_cost.h} (Apache-2.0). Ruby's
// packed verifier has at most 3^4 assignments; score them directly. Only
// previously settled cycles inform the estimates, never target logits or RNG.
struct MtpCost {
    static constexpr int N = VerifyBatch::max_slots, D = VerifyBatch::max_drafts;
    using Limits = std::array<int, N>;
    bool enabled = false;
    void configure(const std::string &path) {
        // Match the deployed GGUF basename, never the user-controlled API alias.
        const auto name = path.substr(path.find_last_of("/\\") + 1);
        const char *v = getenv("G9_MTP_BUDGET_COST");
        enabled = v && !strcmp(v, "1") && verify_budget_pair() &&
                  name.rfind("Qwen4-35B-A3B-Enpitsu-JA-", 0) == 0;
    }

    struct Estimate {
        double value = 0;
        int samples = 0;
        void update(double x, int prior, double floor) {
            if (samples < 65535) ++samples;
            value += std::max(floor, 1.0 / (samples + prior)) * (x - value);
        }
    };
    struct Lane {
        std::weak_ptr<Job> request;
        Estimate p[D];
        int cap = D, held = 0;
        void bind(const std::shared_ptr<Job> &job) {
            if (request.lock() == job) return;
            request = job;
            for (auto &e : p) e = {0.8, 0};
            cap = D;
            held = 0;
        }
        void learn(int drafted, int accepted) {
            // Positions after the first rejection have no observation.
            for (int j = 0; j < drafted && j <= accepted; ++j)
                p[j].update(j < accepted ? 1.0 : 0.0, 4, 0.0424);
            for (int j = drafted; j < D; ++j)
                p[j].value += 0.0424 * (p[drafted - 1].value - p[j].value);
            if (held < 8) ++held;
        }
    } lane[N];

    struct Timing {
        Estimate ms[D+1][VerifyBatch::max_rows+1];
        unsigned rounds = 0, changed = 0;
        void learn(int depth, int rows, double elapsed) {
            auto &e = ms[depth][rows];
            e.update(e.samples >= 4 ? std::min(elapsed, 4*e.value) : elapsed, 0, 0.02143);
            ++rounds;
        }
        double predict(int depth, int rows) const {
            // Interpolate within the same number of serial MTP rounds.
            // Extrapolate using the closest measurement and a row-cost prior.
            int lo = rows, hi = rows;
            while (lo > 0 && !ms[depth][lo].samples) --lo;
            while (hi <= VerifyBatch::max_rows && !ms[depth][hi].samples) ++hi;
            if (lo == rows) return ms[depth][rows].value;
            if (lo && hi <= VerifyBatch::max_rows)
                return ms[depth][lo].value + (ms[depth][hi].value - ms[depth][lo].value)
                       * (rows - lo) / (hi - lo);
            const int nearest = lo ? lo : hi;
            if (nearest > VerifyBatch::max_rows) return 0;
            return ms[depth][nearest].value * (1 + .12*(rows-1)) / (1 + .12*(nearest-1));
        }
    } time[N+1];

    bool watching = false;
    clk::time_point start;
    void begin(int reader, size_t writers) {
        watching = enabled && writers == 2 && reader < 0;
        if (watching) start = clk::now();
    }

    // Called after the first MTP round, before the ordinary per-lane caps
    // are applied. Never extend a lane past its gap check or SpecCtl cap.
    void plan(const std::vector<int> &active, const std::vector<Slot> &slots,
              const Proposals &proposal, const bool *more, Limits &limit) {
        if (!watching) return;
        const int n = (int)active.size();
        auto &t = time[n];
        for (int i = 0; i < n; ++i) {
            if (proposal[i].ng) { watching = false; return; }
            lane[active[i]].bind(slots[active[i]].job);
        }

        Limits allowed{}, current{};
        int combinations = 1, previous_rows = n;
        double expected[N][D+1]{};
        for (int i = 0; i < n; ++i) {
            const auto &state = lane[active[i]];
            allowed[i] = more[i] ? std::min(D, slots[active[i]].ctl.mtp_depth()) : 1;
            combinations *= allowed[i];
            current[i] = std::min(allowed[i], state.cap);
            previous_rows += current[i];
            double reach = 1;
            expected[i][0] = 1;
            for (int j = 1; j <= allowed[i]; ++j) {
                reach *= state.p[j-1].value;
                expected[i][j] = expected[i][j-1] + reach;
            }
        }
        if (previous_rows > verify_budget_rows()) current = limit;
        Limits best = current;
        double highest = 0, baseline = 0;
        // A few bounded probes cover depths the gap gate rarely chooses.
        // Thereafter the observed depth, not the planned cap, keys the cost.
        const bool probe = t.rounds < 6;
        if (probe) {
            best = limit;
            for (int i = 0; i < n; ++i) best[i] = std::min(best[i], 1 + int(t.rounds % D));
        } else {
            for (int code = 0; code < combinations; ++code) {
                int v = code, rows = n, depth = 1;
                double tokens = 0;
                Limits candidate{};
                for (int i = 0; i < n; ++i) {
                    const int d = 1 + v % allowed[i];
                    v /= allowed[i];
                    candidate[i] = d;
                    rows += d;
                    depth = std::max(depth, d);
                    tokens += expected[i][d];
                }
                if (rows > verify_budget_rows()) continue;
                const double cost = t.predict(depth, rows);
                if (cost <= 0) continue;
                const double gain = tokens / cost;
                if (std::equal(candidate.begin(), candidate.begin()+n, current.begin())) baseline = gain;
                if (gain > highest) { best = candidate; highest = gain; }
            }
            bool hold = false;
            for (int i = 0; i < n; ++i)
                if (best[i] != current[i] && lane[active[i]].held < 8) hold = true;
            if (hold || !baseline || highest < 1.02 * baseline) best = current;
        }
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            auto &state = lane[active[i]];
            if (!probe && current[i] != best[i]) {
                state.cap = best[i];
                state.held = 0;
            }
            changed |= best[i] != limit[i];
            limit[i] = best[i];
        }
        if (changed) ++t.changed;
    }

    void observe(const VerifyBatch &batch, const std::vector<Slot> &slots, const Limits &keep) {
        if (!watching) return;
        const double elapsed = std::chrono::duration<double, std::milli>(clk::now()-start).count();
        auto &t = time[batch.count];
        int depth = 1;
        for (int i = 0; i < batch.count; ++i) {
            const auto &l = batch.lanes[i];
            depth = std::max(depth, l.width-1);
            if (!slots[l.slot].done) lane[l.slot].learn(l.width-1, keep[i]-1);
        }
        t.learn(depth, batch.rows, elapsed);
        if (t.rounds <= 6 || t.rounds % 64 == 0)
            fprintf(stderr, "g9-server: MTP cost writers=%d rounds=%u changed=%u rows=%d depth=%d mean_ms=%.3f\n",
                    batch.count, t.rounds, t.changed, batch.rows, depth, t.ms[depth][batch.rows].value);
    }
} mtp_cost_;
