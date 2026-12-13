# Qwen4 Q4_K_M MoE FFN fusion

## Startup flag

Set `G9_QWEN4_K_MOE_FFN=1` before starting Ruby, or pass
`-e G9_QWEN4_K_MOE_FFN=1` before the image name in Docker. Set it to
`0` or leave it unset to use the existing kernels. The startup flag
is independent of the [router flag](qwen4-k-moe.md). Both respect
`G9_MOE_FUSE=0`.

Eligible short Qwen4 batches use 2,048 embedding values, 512 expert
intermediates, 256 routed experts and eight picks. The routed gate/up
matrices use Q4_K v4, with Q4_K or Q6_K v4 down. The shared expert uses
the corresponding native ROW weights. The FP32 split-K partials,
the ROW chunk reduction, SwiGLU and Q8_1 rounding, and the final
accumulation in expert-slot order follow the existing calculation.
The Q8_0 external MTP draft layer and full prefill use their regular
FFN paths.

The existing kernels also handle unsupported layouts, grouped
wave-count overrides or tunes, ROW persistent-kernel overrides, and
the `G9_SHEXP_SLOW` and `G9_MOE_CHECK` diagnostic settings.

## MI50 validation

The MI50 32 GB A/B held the router fusion on and toggled only
`G9_QWEN4_K_MOE_FFN`. It used dealignai Qwen4-35B-A3B Q4_K_M,
split PLE, HanaLLM and LPFchan LoRAs, external Q8_0 MTP at depth 2,
and FP16 Vision on HIP. The API server used a 131,072-token context.

The numerical probe used a fixed 569-token prefix and three fixed
continuation tokens. All 248,320 logits matched bit for bit on
one prefill row, three direct decode rows, one draft row and three
MTP verification rows. ROCm tracing confirmed the routed gate/up,
shared gate/up and fused down/sum kernels each ran 120 times for
single-token decode and 40 times for three-token verification.
Both Q4_K and Q6_K down ran in each batch width.

| Text workload | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Japanese story | 63.33 | 64.28 |
| English essay | 84.13 | 85.54 |
| Python code | 98.40 | 100.48 |
| Mean of all nine runs | 81.96 | 83.43 |

Each workload ran three times with greedy decoding and 128 generated
tokens. The mean improved by 1.8%. Generated text matched byte for byte
for all nine runs. The 1920 × 1080 image check returned `青い円です。`
with each setting.

## Q6_K down in six-row DFlash2 verification

The Q6_K down projection in a six-row batch uses the existing
`G9_QWEN4_K_MOE_FFN=1` setting. Ruby ports the block-at-a-time V4
load and aligned byte reads from `mv_fast.inc` into the fused down
kernel. Each GGML block keeps the existing Q6_K dot-product and
accumulation order. The Q4_K down path, smaller batches, and MTP use
their existing kernels.

The MI50 A/B used dealignai Q4_K_M with split PLE, both LoRAs
disabled, Q8_0 DFlash2 at width 5, and a 128K context with F16 KV.
The numerical probe compared all 248,320 FP32 logits in 170 rows
against single-token decode and matched bit for bit. In a separate
512-token trace, 540 full-batch Q6_K down launches fell from
92.91 to 46.38 ms of total GPU time. Private memory dropped from
208 to 0 bytes per work item.

| Width-5 decode workload | Before (tok/s) | After (tok/s) |
| --- | ---: | ---: |
| English six-prompt mean | 99.79 | 105.08 |
| Japanese three-prompt mean | 59.84 | 62.64 |
| 32,769-token input, 128 generated tokens | 97.6 | 101.6 |

The short tests ran once per binary after two warm-up requests.
The 32K replay ran once per binary. Generated text, verification cycle
counts, and draft acceptance matched across the two binaries.

## Q4_K gate/up scalar loads in six-row DFlash2 verification

Set `G9_QWEN4_K_GATE_UP_SLOAD=1` before startup, or pass
`-e G9_QWEN4_K_GATE_UP_SLOAD=1` before the Docker image name. The flag
defaults to off and requires the eligible fused FFN path enabled by
`G9_QWEN4_K_MOE_FFN=1`. It affects only six-row routed Q4_K gate/up
batches.

The kernel uses wave-uniform Q8_1 scalar loads from the existing V4
matvec technique. It keeps the packed Q4_K weights, the original MMVQ
dot and split-K reduction order, and the fused SwiGLU quantization.

The MI50 A/B used the same three short Japanese prompts with both
LoRAs disabled, DFlash2 width 5, split PLE, and 128K configured context
with F16 KV. There were two sessions per arm, in off/on/on/off order,
with two warm-up requests per session and zero reused prompt tokens.

| Metric | Off | On |
| --- | ---: | ---: |
| Short story | 50.27 tok/s | 50.97 tok/s |
| Instructions | 55.66 tok/s | 56.13 tok/s |
| Python | 97.98 tok/s | 99.06 tok/s |
| Total tokens divided by total decode time | 57.02 tok/s | 57.66 tok/s |
| Mean decode time per cycle | 29.75 ms | 29.42 ms |
| Draft acceptance | 14.03% | 14.03% |

Both arms produced identical text and draft counts on all three
prompts. All 248,320 FP32 logits per row matched single-token decode
bit for bit across 170 verification rows in each arm.

A separate kernel trace with HIP graph replay disabled confirmed the
scalar-load dispatch. Routed gate/up GPU time moved from 3.69 to
3.65 ms per cycle. The trace and server A/B used separate passes.

## Q4_K down scalar loads in six-row DFlash2 verification

Set `G9_QWEN4_K_DOWN_SLOAD=1` before startup, or pass
`-e G9_QWEN4_K_DOWN_SLOAD=1` before the Docker image name. The flag
defaults to off. It requires the fused FFN path enabled by
`G9_QWEN4_K_MOE_FFN=1` and applies to six-row routed Q4_K down
projections with two split-K partials. The gate/up scalar-load flag
controls a separate dispatch.

The down path reuses the V4 wave-uniform Q8_1 scalar loads and keeps
both split-K partials and the expert-slot accumulation order. Shared
expert down and Q6_K use their existing paths.

On one MI50 with both LoRAs disabled, DFlash2 width 5, split PLE,
and 128K configured context with F16 KV, both arms enabled the gate/up
scalar loads. The same three short Japanese prompts were measured in
off/on/on/off session order, with two warm-ups per session and zero
reused prompt tokens.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Short story | 50.77 | 51.11 |
| Instructions | 55.91 | 56.29 |
| Python | 98.20 | 99.31 |
| Total tokens divided by total decode time | 57.41 | 57.82 |

Both arms generated the same text and accepted 500 of 3,564 proposed
tokens. All 248,320 FP32 logits per row matched single-token decode
bit for bit across 170 verification rows in each arm.

In a separate GPU trace with HIP graph replay disabled, the Q4_K
down/sum kernels decreased from 1.30 to 1.18 ms per DFlash2 cycle,
including the fallback for batches under six rows. The Q6_K down/sum
kernels took 1.68 ms per cycle in both arms.

## V4 scalar loads for Enpitsu-JA at DFlash2 width 3

Set `G9_QWEN4_K_MOE_V4_SLOAD=1` before startup, or pass
`-e G9_QWEN4_K_MOE_V4_SLOAD=1` before the Docker image name. It
defaults to off. It applies to four-row DFlash2 verification batches
accepted by Ruby's existing V4 FFN fusion with a Q8_0 shared expert.
That fusion is enabled by default and respects `G9_MOE_FUSE=0`.
The ROW FFN flag is independent.

The fused gate/up and down kernels use the existing V4 wave-uniform
loads for the routed Q5_K projections and the shared Q8_0 projections.
They retain the original K-quant integer sums, split-K partition,
SwiGLU quantization, and weighted expert reduction.

On one MI50, the same three Japanese prompts were measured with
Enpitsu-JA UD-Q4_K_XL, DFlash2 width 3, both LoRAs disabled,
128K configured context, F16 KV, and the FP16 projector loaded.
The order was off/on/on/off with two warm-up requests per session.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Short story | 74.97 | 76.29 |
| Instructions | 90.32 | 91.55 |
| Python | 141.49 | 142.84 |
| Total tokens divided by total decode time | 87.32 | 88.65 |

The text, verification cycles, and draft acceptance matched. The
separate fixed-input probe compared all 248,320 FP32 logits in 361
draft rows and 361 target rows, including 87 four-row batches.
Both sets of logits matched bit for bit.

### Block-at-a-time V4 loads for Q6_K down

Set `G9_QWEN4_K_MOE_Q6_DOWN_V4=1` before startup, or pass
`-e G9_QWEN4_K_MOE_Q6_DOWN_V4=1` before the Docker image name.
It defaults to off and depends on `G9_QWEN4_K_MOE_V4_SLOAD=1`.
It applies to the routed Q6_K down projections in four-row DFlash2
verification batches with a Q8_0 shared expert. Enpitsu-JA has 24
such layers. The port loads one 210-byte block at a time and
retains the original Q6_K dot and expert accumulation order.

With the existing scalar-load path on in both arms, the same MI50
Japanese short-text test ran off/on/on/off, with DFlash2 width 3,
both LoRAs off, 128K F16 KV, and the FP16 projector loaded.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Short story | 76.32 | 77.34 |
| Instructions | 91.42 | 92.71 |
| Python | 142.40 | 144.51 |
| Total tokens divided by total decode time | 88.59 | 89.82 |

The same 498 of 2,096 proposed tokens were accepted in both arms.
Generated text matched on every prompt. A fixed-input probe compared
all 248,320 FP32 logits in 361 draft rows and 361 target rows.
Both sets matched bit for bit. The probe included 87 four-row batches.

A separate GPU trace with HIP graph replay disabled measured 6,192
four-row Q6_K down launches per arm, including warm-ups. Mean kernel
time decreased from 54.69 to 45.74 microseconds. Private memory
decreased from 24 to 0 bytes per work item.

### V4 loads for one- to three-row DFlash2 verification

Set `G9_QWEN4_K_MOE_V4_SLOAD_SHORT=1` at startup, or pass
`-e G9_QWEN4_K_MOE_V4_SLOAD_SHORT=1` before the Docker image name.
It defaults to off and requires `G9_QWEN4_K_MOE_V4_SLOAD=1` and an
eligible fused V4 MoE layer with a Q8_0 shared expert. Set
`G9_QWEN4_K_MOE_Q6_DOWN_V4=1` to include the existing Q6_K block
loads. The additional dispatch applies only during DFlash2 target
verification, including the one-row anchor when the selector returns
zero draft candidates. The four-row path remains available through
the existing settings.

The MI50 A/B used Enpitsu-JA UD-Q4_K_XL, DFlash2 width 3,
`G9_DFLASH2_P_MIN=0.4`, 128K F16 KV and the standard three Japanese
prompts. The four-row V4 path and Q8_0 HyperConnections sharing were
enabled in both arms. The off/on/on/off measurements span two boots
because an NVMe read failure interrupted the run after the first pair.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Short story | 89.20 | 90.27 |
| Instructions | 104.79 | 105.46 |
| Python | 157.06 | 157.85 |
| Total tokens divided by total decode time | 102.16 | 103.07 |

The pooled decode gain was 0.90%. Generated text and verification
counters matched for all three prompts. A separate 64-token probe
compared every FP32 logit for all 248,320 vocabulary items across
276 target rows, including 20 one-row, 15 two-row, 10 three-row and
49 four-row verification batches. All logits matched bit for bit.

### Routed expert gate/up weight sharing

Set `G9_QWEN4_K_MOE_GATE_UP_SHARE=1` at startup, or pass
`-e G9_QWEN4_K_MOE_GATE_UP_SHARE=1` before the Docker image name.
The flag defaults to off. It requires `G9_QWEN4_K_MOE_V4_SLOAD=1`
and an eligible fused V4 layer with a Q8_0 shared expert.
`G9_QWEN4_K_MOE_V4_SLOAD_SHORT=1` also enables eligibility for
two- and three-row verification batches. The four-row dispatch
follows the existing V4 path when DFlash2 is enabled.

For Q4_K and Q5_K gate/up, consecutive selections of the same
routed expert are paired within each eligible batch. Each pair
loads the same weight block once and keeps each row's original
dot product, split-K reduction and SwiGLU quantization. The fixed
shared expert, one-row batches, and down projection use their
existing dispatch.

The MI50 Enpitsu-JA UD-Q4_K_XL trace used DFlash2 width 3,
`G9_DFLASH2_P_MIN=0.4` and three Japanese short-text prompts.
Across 363 verification batches and 40 layers, 132,541 of
322,560 routed slots repeated an expert within the same layer and
batch (41.1%). The pairing rule can eliminate 95,673 slot-level
weight reads (29.7%). With wider DFlash2, the cutoff may also yield
eligible batches of two to four rows.

With both LoRAs off, DFlash2 width 3 and `p_min=0.4`, the final
gate/up-only change raised pooled decode speed from 103.78 to
105.96 tok/s (+2.10%) across two runs of the three prompts per arm.
Generated text, accepted candidates and verification row counts
matched. A separate 64-token probe compared all 248,320 FP32
logits across 276 target rows and matched bit for bit.
At width 5 with the same cutoff, a one-pass check of the three
prompts measured 88.48 tok/s off and 92.16 tok/s on. Generated text
and verification counts matched for the width 5 pair.

The gate/up and down prototype matched the same logit probe.
Down sharing added an ordered reduction launch and the generated
down kernels spilled registers. In the smaller-block prototype,
down sharing alone lowered decode speed to 83.33 tok/s against
103.75 tok/s for the corresponding baseline.
