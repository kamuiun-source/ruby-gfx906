# Qwen4 six-row ROW matvecs for DFlash2

Set `G9_QWEN4_ROW_NT6=1` before startup, or pass
`-e G9_QWEN4_ROW_NT6=1` before the Docker image name. The flag defaults
to off. It applies the existing ROW matvec kernel to all six verification
rows in one launch for eligible DeltaNet QKV/Z and output projections.
The supported matrices are 2,048-wide native ROW Q4_K and Q6_K.

The existing split dispatch handles other layouts, smaller batches,
ROW tuning overrides, and devices where the six-row kernel needs
scratch memory. The per-row accumulation order is preserved.

## MI50 validation

The A/B used the same executable, split-PLE dealignai Q4_K_M with both
LoRAs disabled, a Q8_0 DFlash2 drafter at width 5, and a 128K context
with F16 KV. The Q6_K down and base `ssm_out` optimizations stayed enabled.
Both flag settings matched single-token decode bit for bit across all
248,320 FP32 logits of 170 rows, including partial commits.

In a separate 512-input-token trace, both arms generated the same text
using 27 verification cycles. Neither six-row ROW kernel reported
private scratch memory.

| Projection | Off launches | On launches | Off GPU ms/cycle | On GPU ms/cycle |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet QKV/Z | 3,240 | 1,620 | 2.627 | 1.857 |
| Output head | 54 | 27 | 1.270 | 0.752 |

| Short workload | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Six English prompts, arithmetic mean | 108.52 | 112.79 |
| Three Japanese prompts, arithmetic mean | 65.09 | 68.17 |

The short benchmark ran off/on/on/off with two warm-up requests per
session. Each prompt produced identical text, token counts, verification
cycles, and draft acceptance in all four sessions.
