# Qwen4 BF16 HyperConnections fusion

## Flags

Set `G9_HC_BF16_FUSE=1` to use the fused mixer for eligible Qwen4 BF16
HyperConnections in decode and short MTP batches. For Docker, pass
`-e G9_HC_BF16_FUSE=1` before the image name. Set it to `0` or leave it
unset to use the existing path. Set `G9_HC_BF16_FUSE_LOG=1` to log the
first fused launch. The existing `G9_HC_FUSE=0` and `G9_HC_SLOW` gates
also bypass this path.

The fused path uses the original residual update and RMS normalization.
It shares the BF16 down weights across up to four tokens, then folds
the down reduction, SiLU, inject update, BF16 up projection, stream
mixing, and Q8_1 output into one kernel. The intermediate activations
remain FP32. The path preserves the reference BF16 wave partition and
reduction order and falls back when matvec tuning selects other wave
counts. It requires the Qwen4 2048-embedding, four-stream, rank-256
layout with both projections in BF16 v4. When both HC optimizations are
enabled, eligible calls use fusion. The
[three-column BF16 matvec](qwen4-bf16-hc-nt3.md) can still handle eligible
matvec calls on the fallback path.

## Three-token weight sharing in the fused mixer

Set `G9_HC_BF16_FUSE_NT3=1` together with `G9_HC_BF16_FUSE=1` to
share the BF16 up-projection weight loads across all three tokens in
eligible MTP verification batches. For Docker, pass both with `-e`.
The existing fused down projection already shares its weights across
tokens. Leave `G9_HC_BF16_FUSE_NT3` unset or set it to `0` to compare
against the original fused mixer. Other token counts use the original
fused mixer. With `G9_HC_BF16_FUSE_LOG=1`, the first three-token launch
logs `Qwen4 HC: launched fused BF16 mixer with 3-token up weight sharing`.

An MI50 kernel-level comparison with synthetic BF16 weights and FP32
inputs matched all 6,144 FP32 mix values and all 192 Q8_1 blocks
bit for bit, with and without inject. All 12 FP32 inject values also
matched bit for bit. A HIP-event measurement rotating through eight
weight matrices measured a mean of 26.85 µs for the original fused
up/mix kernel and 17.18 µs with three-token sharing. This measurement
covers the up/mix kernel only.

### End-to-end MI50 A/B for three-token sharing

Measured on 2026-12-06 on one Instinct MI50 32 GiB (gfx906) using the
same `f3589e8` binary and short prompt in both conditions. The run used
the [Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md), 512 input
tokens, 128 output tokens, a 131,072-token context, F16 KV, MTP depth 2,
temperature 0, and seed 12345. BF16 HC fusion, MXFP4 prefill MMQ,
gate/up, down, and router fusion were enabled throughout. After a
warm-up run, `G9_HC_BF16_FUSE_NT3` was toggled off/on/on/off with
warm PLE pages.

| Three-token sharing | Decode throughput by run | Mean decode throughput | Mean MTP verify body per cycle |
|---|---:|---:|---:|
| Off | 150.1, 144.1 tok/s | 147.1 tok/s | 14.97 ms |
| On | 157.2, 157.2 tok/s | 157.2 tok/s | 13.78 ms |

Three-token sharing improved mean decode throughput by 6.9%.
Generated text matched byte for byte across all four runs. Each run
used 47 MTP cycles with 87.2% draft acceptance. The three-token launch
marker appeared in both enabled runs.

## MI50 A/B

Measured on 2026-12-06 on one Instinct MI50 32 GiB (gfx906) with the
[Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md). Both conditions
used the same binary from `b7ee2af`, with 512 input tokens, 128 output
tokens, a 131,072-token context, F16 KV, MTP depth 2, temperature 0, and
seed 12345. MXFP4 prefill MMQ, gate/up, down, and router fusion were
enabled throughout. After warm-up, each condition ran twice in
off/on/on/off order with warm PLE pages.

| Condition | Mean decode throughput | MTP verify body per cycle | MTP draft acceptance |
|---|---:|---:|---:|
| BF16 HC fusion off | 130.55 tok/s | 17.21 ms | 87.2% |
| BF16 HC fusion on | 152.55 tok/s | 14.32 ms | 87.2% |
| Three-column BF16 matvec, earlier measurement | 146.20 tok/s | 15.00 ms | 87.2% |

Fusion improved mean decode throughput by 16.9% in the same-binary A/B.
The earlier three-column measurement used the same workload with that
optimization enabled on its own. Generated text matched byte for byte
in all fusion A/B runs and matched the three-column output. Both enabled
runs logged a fused launch.

## Q4_K_M with both LoRAs on MI50

For a Q4_K_M server already using the
[router and FFN fusion settings](qwen4-k-moe-ffn.md), add both Docker
options before the image name.

```bash
-e G9_HC_BF16_FUSE=1 -e G9_HC_BF16_FUSE_NT3=1
```

Set both to `0` for the baseline. Both runs keep
`G9_QWEN4_K_MOE_FUSE=1` and `G9_QWEN4_K_MOE_FFN=1`. Setting
`G9_HC_BF16_FUSE_LOG=1` adds the two startup-run dispatch markers.

Measured on 2026-12-07 on one MI50 32 GiB with dealignai
Qwen4-35B-A3B Q4_K_M, split PLE, HanaLLM attention LoRA, LPFchan
output LoRA, external Q8_0 MTP at depth 2, and HIP Vision. The API
server used a 131,072-token context, F16 KV, and a 2,048-token
prefill chunk. Both arms used the same binary.

The numerical probe used a fixed 569-token prefix and three fixed
continuation tokens. All 248,320 logits matched bit for bit for each
of the eight rows: one prefill, three direct decode, one MTP draft,
and three MTP verification rows. With both flags enabled, ROCm tracing
recorded 243 single-token BF16 HC up/mix launches and 81 three-token
weight-sharing launches. It also recorded 80 fused Q4_K FFN down/sum
launches and 80 fused Q6_K FFN down/sum launches.

| Text workload | Both off (tok/s) | Both on (tok/s) |
| --- | ---: | ---: |
| Japanese story | 64.19 | 73.92 |
| English essay | 85.38 | 98.53 |
| Python code | 100.38 | 115.65 |
| Mean of all nine runs | 83.32 | 96.03 |

After warm-up, each workload ran three times per setting with greedy
decoding, seed 12345, and 128 generated tokens. The combined change
improved the mean by 15.3%. All nine corresponding text outputs,
MTP cycle counts, and draft acceptance summaries matched. The image
request also returned the same answer in both conditions.

## Four- and five-row DFlash2 verification

`G9_HC_BF16_FUSE=1` also selects the existing shared-weight up/mix
kernel for four- and five-row DFlash2 verification batches. The
five-row path uses the same fused down projection as the existing
six-row path. `G9_HC_BF16_FUSE_NT6=1` continues to control full
six-row batches. There is no additional startup switch.

On MI50, the Q4_K_M split-PLE target ran a Q8_0 drafter with both
HanaLLM and LPFchan, 128K context, and F16 KV. A width-3 A/B kept
the flags identical and changed only the binary. The short workloads
ran once per binary, after two warm-up requests. The 32K test used
32,769 input tokens and generated 128 tokens per binary.

| Width 3 decode workload | Before (tok/s) | After (tok/s) |
| --- | ---: | ---: |
| English six-prompt mean | 103.00 | 106.47 |
| Japanese three-prompt mean | 68.33 | 70.32 |
| 32K input | 95.7 | 98.3 |

The 32K outputs matched byte for byte, with 44 verification cycles
and a 65.1% acceptance rate in both runs.

In a separate 512-token trace, the width-4 HyperConnections kernels
used 8.757 ms per verification cycle before the port and 5.323 ms
after it. The trace confirmed shared up/mix launches at both widths.

With both LoRAs disabled, the same width-3 comparison measured
104.94 to 108.04 tok/s for the English six-prompt mean, 72.55 to
75.46 tok/s for the Japanese three-prompt mean, and 108.4 to
107.6 tok/s for 32K decode. The 32K output, 40 verification cycles,
and 72.5% draft acceptance were identical.

The numerical probe matched single-token decode bit for bit across
the full 248,320-token vocabulary at widths 3, 4, and 5. It checked
170, 181, and 170 rows respectively, including partial commits.
