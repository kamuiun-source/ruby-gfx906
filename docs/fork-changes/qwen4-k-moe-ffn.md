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
