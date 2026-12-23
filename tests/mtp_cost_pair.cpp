// Standalone C++17 test of the server policy with mock slots (no GPU).
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../src/core/verify_budget.h"
#include "../src/core/verify_batch.h"
using namespace g9;

struct Fixture {
    using clk = std::chrono::steady_clock;
    struct Job {};
    struct Slot {
        struct Control { int mtp_depth() const { return 4; } } ctl;
        std::shared_ptr<Job> job = std::make_shared<Job>();
        bool done = false;
    };
    struct Proposal { int ng = 0; };
    using Proposals = std::array<Proposal, VerifyBatch::max_slots>;
#include "../tools/g9-server-mtp-cost.inc"
};

int main() {
    setenv("G9_MTP_BUDGET", "1", 1);
    setenv("G9_MTP_BUDGET_PAIR", "1", 1);
    setenv("G9_MTP_BUDGET_COST", "1", 1);
    Fixture f;
    auto &policy = f.mtp_cost_;
    const char *model = "/models/Qwen4-35B-A3B-Enpitsu-JA-UD-Q4_K_XL-00001-of-00002.gguf";
    policy.configure(model);
    for (int n : {1, 2, 3, 4}) {
        policy.begin(-1, n);
        assert(policy.watching == (n == 2));
    }
    policy.begin(0, 2);
    assert(!policy.watching);
    policy.configure("/models/Qwen4-35B-A3B-Enpitsu-JA-dir/Prompt-Omni.gguf");
    policy.begin(-1, 2);
    assert(!policy.watching);
    setenv("G9_MTP_BUDGET_COST", "0", 1);
    policy.configure(model);
    policy.begin(-1, 2);
    assert(!policy.watching);
}
