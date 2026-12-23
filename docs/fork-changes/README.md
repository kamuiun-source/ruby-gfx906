# Fork changes

Each change has its own page with usage, validation, and benchmark results where available.

- [Ruby KV cache CLI](qwen4-image-prefix.md) covers standalone setup, profile distribution, prepared requests and integrity checks.
- [OpenCode fixed prefixes](opencode-prefix.md) documents explicit boundaries and separate snapshots per role, thinking mode and configuration.
- [Enpitsu-JA default launch and MI50 benchmarks](enpitsu-ja-mtp.md) covers four slots, MTP depth 4, and DFlash2 comparisons.
- [Qwen4 MTP budget and eight-row verification](qwen4-mtp-budget.md) covers the 1–4 request MI50 comparison and kernel dispatch audit.
- [Qwen4 eight-row MTP optimizations](qwen4-verify8.md) covers the Q6_K head, DeltaNet, MoE down, and MI50 flag comparisons.
- [Qwen4 configurable MTP verification](qwen4-verify16.md) covers 8, 12 and 16 rows, numerical checks and measured acceptance.
- [Qwen4 batched draft and top-k](qwen4-packed-mtp.md) covers MTP proposal batching, GPU synchronization and Q8_0 and Q6_K kernels.
- [Qwen4 two-writer verification and continuous batching](qwen4-continuous-pair.md) compares the scheduler and variable-width pairs.
- [Qwen4 packed verification during prefill and Q8_0 KV sharing](qwen4-overlap-kv.md) covers MI50 continuous batching at 8, 12 and 16 rows.
- [Qwen4 four-writer optimizations](qwen4-four-writers.md) covers shared Expert groups, HC, PLE and GDN commits.
- [Enpitsu-JA MTP cost policy](qwen4-radiance-review.md) covers two-writer selection, MI50 repeat runs and discarded experiments.
- [Prompt-Omni Q4_K_M](qwen4-prompt-omni.md) covers quantized PLE, Expert groups, HyperConnections and DeltaNet on MI50.
- [Qwen4 MXFP4 MoE prefill](qwen4-mxfp4-mmq.md) covers the opt-in flags, numerical comparison, and 32K cold-PLE benchmark on MI50.
- [Qwen4 MXFP4 gate/up decode](qwen4-mxfp4-gate-up.md) covers the opt-in kernel, bitwise checks, and MI50 decode benchmarks with MTP off and at depth 2.
- [Qwen4 MXFP4 down decode](qwen4-mxfp4-down.md) covers the opt-in kernel, bitwise checks, and MI50 measurements.
- [Qwen4 MXFP4 router fusion](qwen4-mxfp4-router.md) covers the opt-in flags, dispatch, and combined 32K measurements.
- [Qwen4 HC three-column BF16 matvec](qwen4-bf16-hc-nt3.md) covers shared weight loads during MTP verification.
- [Qwen4 BF16 HyperConnections fusion](qwen4-bf16-hc-fusion.md) covers the fusion flags and MI50 A/B results.
- [Qwen4 Q4_K_M MoE decode](qwen4-k-moe.md) covers the fused router, the startup flag, and MI50 A/B results.
- [Qwen4 Q4_K_M MoE FFN fusion](qwen4-k-moe-ffn.md) covers the startup flag and the gate/up and down validation.
- [Qwen4 six-row ROW matvecs](qwen4-k-row-nt6.md) covers the QKV/Z and output projection paths during DFlash2 verification.
- [Qwen4 DFlash2](qwen4-dflash2.md) covers the drafter, startup flags, and verification.
