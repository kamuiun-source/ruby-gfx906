// Included inside namespace g9 by mv.hip and qwen4_verify_batch.inc.
// Only the current host thread's packed target verification may opt into
// wider kernels. In particular, do not change short prefill or other models.
#pragma once
struct MvVerify16Scope {
    static inline thread_local int active_rows = 0;
    const int previous;
    explicit MvVerify16Scope(int rows) : previous(active_rows) { active_rows = rows; }
    ~MvVerify16Scope() { active_rows = previous; }
    MvVerify16Scope(const MvVerify16Scope &) = delete;
    MvVerify16Scope & operator=(const MvVerify16Scope &) = delete;
};
